"""Exercise the local HTTP boundary, authentication, and background report lifecycle."""
import copy
import http.client
from http.cookies import SimpleCookie
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import recommender
import webui


REFERENCE = json.loads((webui.HERE / "reference_results.json").read_text(encoding="utf-8"))
TEST_PASSWORD = "a sufficiently long test password"


class WebUITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        catalog = {
            "S1": {"artist": "OneRepublic", "title": "Secrets", "tags": ["pop", "rock"]},
            "S2": {"artist": "Coldplay", "title": "The Scientist", "tags": ["rock"]},
            "S3": {"artist": "Radiohead", "title": "Creep", "tags": ["rock", "alternative"]},
        }
        counts = np.array([[5, 4, 0], [4, 5, 3], [0, 3, 5]], dtype=np.int32)
        self.recommender = recommender.RecommenderEngine.from_cohort(
            catalog, ["S1", "S2", "S3"], ["listener_one", "listener_two", "listener_three"], counts,
            similarity_fn=recommender.reproduce.cosine_similarity,
        )
        self.server = webui.make_server(
            out_dir=self.output,
            port=0,
            auth_db=self.output / "users.sqlite3",
            recommender=self.recommender,
        )
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.cookie = None

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, path, method="GET", headers=None, body=None, use_cookie=False):
        request_headers = dict(headers or {})
        if use_cookie and self.cookie and "Cookie" not in request_headers:
            request_headers["Cookie"] = self.cookie
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request(method, path, body=body, headers=request_headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def post_json(self, path, payload, headers=None, use_cookie=True):
        request_headers = {"Content-Type": "application/json"}
        if headers:
            request_headers.update(headers)
        return self.request(path, "POST", request_headers, json.dumps(payload), use_cookie=use_cookie)

    def sign_in(self, username="tester", password=TEST_PASSWORD):
        status, headers, body = self.post_json(
            "/api/register",
            {"username": username, "password": password},
            use_cookie=False,
        )
        self.assertEqual(status, 200)
        cookies = SimpleCookie()
        cookies.load(headers["Set-Cookie"])
        self.cookie = f"{webui.SESSION_COOKIE}={cookies[webui.SESSION_COOKIE].value}"
        return headers, json.loads(body)

    def run_analysis(self):
        return self.post_json("/api/run", {})

    def wait_for_run(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            snapshot = self.server.report.snapshot()
            if snapshot["status"] != "running":
                return snapshot
            time.sleep(0.01)
        self.fail("Analysis did not finish")

    def fake_analysis(self, **kwargs):
        module = types.ModuleType("reproduce")
        module.analyze = Mock(return_value=copy.deepcopy(REFERENCE), **kwargs)
        module.compare = Mock()
        return module

    def test_unauthenticated_access_is_blocked_until_sign_in(self):
        self.server.report.state.update(result=REFERENCE, checked=True, updated_at="saved")
        for static_path in ("/", "/style.css", "/app.js"):
            self.assertEqual(self.request(static_path)[0], 200)
        status, _, body = self.request("/api/session")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"authenticated": False, "username": None})
        self.assertEqual(self.request("/api/status")[0], 401)
        self.assertEqual(self.request("/api/catalog")[0], 401)
        self.assertEqual(self.request("/api/profile")[0], 401)
        self.assertEqual(self.request("/downloads/results.json")[0], 401)
        self.assertEqual(self.request("/downloads/model_metrics.csv")[0], 401)
        self.assertEqual(self.post_json("/api/run", {}, use_cookie=False)[0], 401)
        self.assertEqual(self.post_json("/api/ratings", {"song_id": "S1", "rating": 5}, use_cookie=False)[0], 401)
        self.assertEqual(self.post_json("/api/ratings/delete", {"song_id": "S1"}, use_cookie=False)[0], 401)
        self.assertEqual(self.post_json("/api/ratings/sample", {}, use_cookie=False)[0], 401)
        self.assertEqual(self.server.report.snapshot()["status"], "idle")

    def test_ratings_recommendations_and_similar_users_endpoints(self):
        self.sign_in("Alice", TEST_PASSWORD)
        status, _, body = self.request("/api/catalog", use_cookie=True)
        self.assertEqual(status, 200)
        catalog_payload = json.loads(body)
        self.assertEqual(len(catalog_payload["songs"]), 3)
        self.assertGreaterEqual(len(catalog_payload["samples"]), 1)

        self.assertEqual(self.post_json("/api/ratings", {"song_id": "UNKNOWN", "rating": 5})[0], 404)
        self.assertEqual(self.post_json("/api/ratings", {"song_id": "S1", "rating": 9})[0], 400)
        self.assertEqual(self.request("/api/profile?method=invalid", use_cookie=True)[0], 400)

        status, _, body = self.post_json("/api/ratings", {"song_id": "S1", "rating": 5, "method": "hybrid"})
        self.assertEqual(status, 200)
        profile = json.loads(body)
        self.assertEqual([r["song_id"] for r in profile["ratings"]], ["S1"])
        rec_ids = [r["song_id"] for r in profile["recommendations"]]
        self.assertNotIn("S1", rec_ids)
        self.assertIn("S2", rec_ids)
        self.assertTrue(profile["similar_users"])

        for method in ("item", "user", "hybrid"):
            status, _, body = self.request(f"/api/profile?method={method}", use_cookie=True)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)["method"], method)

        status, _, body = self.post_json("/api/ratings/delete", {"song_id": "S1"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["ratings"], [])

        listener_id = catalog_payload["samples"][0]["listener_id"]
        status, _, body = self.post_json("/api/ratings/sample", {"listener_id": listener_id})
        self.assertEqual(status, 200)
        self.assertGreater(len(json.loads(body)["ratings"]), 0)

    def test_register_login_logout_and_cookie_attributes(self):
        headers, session_payload = self.sign_in("Test.User", TEST_PASSWORD)
        self.assertEqual(session_payload, {"authenticated": True, "username": "Test.User"})
        set_cookie = headers["Set-Cookie"]
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=Strict", set_cookie)
        self.assertIn("Path=/", set_cookie)
        self.assertIn(f"Max-Age={webui.SESSION_SECONDS}", set_cookie)

        status, _, body = self.request("/api/session", use_cookie=True)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"authenticated": True, "username": "Test.User"})

        self.assertEqual(
            self.post_json("/api/register", {"username": "test.user", "password": TEST_PASSWORD})[0],
            409,
        )
        self.assertEqual(self.post_json("/api/login", {"username": "Test.User"})[0], 400)
        self.assertEqual(
            self.post_json("/api/login", {"username": "Test.User", "password": "wrong password value"})[0],
            401,
        )

        old_cookie = self.cookie
        status, headers, body = self.post_json(
            "/api/login",
            {"username": "test.user", "password": TEST_PASSWORD},
            use_cookie=True,
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"authenticated": True, "username": "Test.User"})
        cookies = SimpleCookie()
        cookies.load(headers["Set-Cookie"])
        new_cookie = f"{webui.SESSION_COOKIE}={cookies[webui.SESSION_COOKIE].value}"
        self.assertNotEqual(new_cookie, old_cookie)
        self.assertEqual(self.request("/api/status", headers={"Cookie": old_cookie})[0], 401)
        self.cookie = new_cookie
        self.assertEqual(self.request("/api/status", use_cookie=True)[0], 200)

        self.assertEqual(self.post_json("/api/logout", {"extra": True})[0], 400)
        status, headers, body = self.post_json("/api/logout", {})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"authenticated": False, "username": None})
        self.assertIn("Max-Age=0", headers["Set-Cookie"])
        self.assertEqual(self.request("/api/status", use_cookie=True)[0], 401)
        self.assertEqual(
            json.loads(self.request("/api/session", use_cookie=True)[2]),
            {"authenticated": False, "username": None},
        )

    def test_no_results_and_unknown_routes(self):
        self.sign_in()
        status, _, body = self.request("/api/status", use_cookie=True)
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(body)["result"])
        for path in ("/downloads/results.json", "/data/triplets_file.csv.gz", "/../reproduce.py",
                     "/%2e%2e/reproduce.py", "/reference_results.json"):
            self.assertEqual(self.request(path, use_cookie=True)[0], 404)

    def test_hadoop_failure_is_returned_as_a_recommendation_error(self):
        self.sign_in()
        with patch.object(self.recommender, "profile", side_effect=RuntimeError("Hadoop stage failed")):
            status, _, body = self.request("/api/profile", use_cookie=True)
        self.assertEqual(status, 500)
        self.assertIn("Hadoop stage failed", body.decode("utf-8"))

    def test_host_origin_and_content_type_protect_runs_and_auth(self):
        self.sign_in()
        cases = [({"Host": "untrusted.example", "Content-Type": "application/json"}, 403),
                 ({"Origin": "https://untrusted.example", "Content-Type": "application/json"}, 403),
                 ({"Origin": "null", "Content-Type": "application/json"}, 403),
                 ({"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}, 403),
                 ({"Content-Type": "text/plain"}, 415),
                 ({"Content-Type": "application/x-www-form-urlencoded"}, 415)]
        for endpoint, payload in (
            ("/api/run", "{}"),
            ("/api/login", json.dumps({"username": "tester", "password": TEST_PASSWORD})),
            ("/api/register", json.dumps({"username": "other", "password": TEST_PASSWORD})),
            ("/api/logout", "{}"),
        ):
            for headers, expected in cases:
                self.assertEqual(
                    self.request(endpoint, "POST", headers, payload, use_cookie=True)[0],
                    expected,
                )
        self.assertEqual(self.server.report.snapshot()["status"], "idle")
        self.assertEqual(
            self.request("/api/run", "POST", {"Content-Type": "application/json"}, "{", use_cookie=True)[0],
            400,
        )

    def test_success_persists_and_downloads_the_displayed_result(self):
        self.sign_in()
        module = self.fake_analysis()
        # analyze() returns tuples from Counter.most_common and song summaries.
        module.analyze.return_value["info"]["catalog_tag_counts"] = [
            tuple(row) for row in REFERENCE["info"]["catalog_tag_counts"]]
        module.analyze.return_value["info"]["topsongs"] = [
            tuple(row) for row in REFERENCE["info"]["topsongs"]]
        with patch.dict(sys.modules, reproduce=module):
            status, _, body = self.run_analysis()
            self.assertEqual(status, 202)
            self.assertEqual(json.loads(body)["status"], "running")
            snapshot = self.wait_for_run()
        self.assertEqual(snapshot["status"], "complete")
        self.assertTrue(snapshot["checked"])
        module.compare.assert_called_once_with(module.analyze.return_value, REFERENCE)
        self.assertEqual(json.loads((self.output / "results.json").read_text(encoding="utf-8")), REFERENCE)
        for filename in ("results.json", "model_metrics.csv"):
            status, headers, body = self.request("/downloads/" + filename, use_cookie=True)
            self.assertEqual(status, 200)
            self.assertIn("attachment", headers["Content-Disposition"])
            self.assertEqual(body, (self.output / filename).read_bytes())
        (self.output / "results.json").write_text("{}", encoding="utf-8")
        self.assertEqual(json.loads(self.request("/downloads/results.json", use_cookie=True)[2]), REFERENCE)
        self.assertFalse(list(self.output.glob("*.tmp")))

    def test_only_one_run_and_failure_keeps_last_report(self):
        self.sign_in()
        entered, release = threading.Event(), threading.Event()

        def failing_analysis(_):
            entered.set()
            release.wait(timeout=3)
            raise ValueError("Missing listening records")

        self.server.report.state.update(result=REFERENCE, checked=True, updated_at="saved")
        module = self.fake_analysis(side_effect=failing_analysis)
        with patch.dict(sys.modules, reproduce=module):
            try:
                self.assertEqual(self.run_analysis()[0], 202)
                self.assertTrue(entered.wait(timeout=2))
                self.assertEqual(self.run_analysis()[0], 409)
                self.assertEqual(self.request("/api/status", use_cookie=True)[0], 200)
            finally:
                release.set()
            snapshot = self.wait_for_run()
        self.assertEqual(snapshot["status"], "error")
        self.assertIn("Missing listening records", snapshot["message"])
        self.assertEqual(snapshot["result"], REFERENCE)
        self.assertEqual(snapshot["updated_at"], "saved")
        self.assertTrue(snapshot["checked"])
        module.analyze.assert_called_once()

    def test_custom_data_skips_reference_check(self):
        self.sign_in()
        self.server.report.data_dir = self.output / "custom-data"
        module = self.fake_analysis()
        with patch.dict(sys.modules, reproduce=module):
            self.assertEqual(self.run_analysis()[0], 202)
            snapshot = self.wait_for_run()
        self.assertEqual(snapshot["status"], "complete")
        self.assertIsNone(snapshot["checked"])
        module.compare.assert_not_called()

    def test_reference_mismatch_does_not_publish_or_overwrite_results(self):
        self.sign_in()
        saved = self.output / "results.json"
        saved.write_bytes(webui.json_bytes(REFERENCE))
        self.server.report.state.update(result=REFERENCE, updated_at="saved")
        module = self.fake_analysis()
        module.analyze.return_value["models"]["Popularity"]["recall"] = 0.5
        module.compare.side_effect = ValueError("Reference results do not match")
        with patch.dict(sys.modules, reproduce=module):
            self.assertEqual(self.run_analysis()[0], 202)
            snapshot = self.wait_for_run()
        self.assertEqual(snapshot["status"], "error")
        self.assertEqual(snapshot["result"], REFERENCE)
        self.assertEqual(snapshot["updated_at"], "saved")
        self.assertEqual(json.loads(saved.read_bytes()), REFERENCE)
        self.assertFalse((self.output / "model_metrics.csv").exists())

    def test_saved_results_are_validated_and_loaded_without_claiming_a_check(self):
        saved = self.output / "results.json"
        saved.write_bytes(webui.json_bytes(REFERENCE))
        state = webui.ReportState(webui.HERE / "data", self.output).snapshot()
        self.assertEqual(state["result"], REFERENCE)
        self.assertIsNone(state["checked"])
        for content in ("invalid JSON", "{}", '{"info":null}'):
            saved.write_text(content, encoding="utf-8")
            state = webui.ReportState(webui.HERE / "data", self.output).snapshot()
            self.assertEqual(state["status"], "error")
            self.assertIsNone(state["result"])
        malformed = copy.deepcopy(REFERENCE)
        malformed["models"]["Unexpected model"] = None
        saved.write_text(json.dumps(malformed), encoding="utf-8")
        self.assertIsNone(webui.ReportState(webui.HERE / "data", self.output).snapshot()["result"])
        malformed = copy.deepcopy(REFERENCE)
        malformed["models"]["Popularity"]["recall"] = float("nan")
        saved.write_text(json.dumps(malformed), encoding="utf-8")
        self.assertIsNone(webui.ReportState(webui.HERE / "data", self.output).snapshot()["result"])


if __name__ == "__main__":
    unittest.main()

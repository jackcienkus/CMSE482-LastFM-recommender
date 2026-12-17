"""Serve the local, text-only report UI. Run: python webui.py"""
import argparse
import csv
import io
import json
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from auth import AuthError, AuthStore
from recommender import METHODS, RecommenderEngine


HERE = Path(__file__).resolve().parent
STATIC = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}
SESSION_COOKIE = "lastfm_session"
SESSION_SECONDS = 8 * 60 * 60


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def metrics_csv(result):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["method", "recall_at_10", "ndcg_at_10", "hits", "distinct_songs_shown"])
    for name, metrics in result["models"].items():
        writer.writerow([name, metrics["recall"], metrics["ndcg"], metrics["hits"], metrics["shown"]])
    return stream.getvalue().encode("utf-8")


def validate_result(value, template):
    """Reject incomplete saved reports before handing them to the UI."""
    if isinstance(template, dict):
        if not isinstance(value, dict) or template.keys() != value.keys():
            raise ValueError("Unexpected or missing report fields")
        for key, expected in template.items():
            validate_result(value[key], expected)
    elif isinstance(template, list):
        if not isinstance(value, (list, tuple)):
            raise ValueError("Expected a report list")
        # Outer lists (tags and neighbors) can vary; labels and numeric tuples cannot.
        if all(isinstance(item, list) for item in template):
            for item in value:
                validate_result(item, template[0])
        else:
            if len(value) != len(template):
                raise ValueError("Incomplete report list")
            for item, expected in zip(value, template):
                validate_result(item, expected)
    elif isinstance(template, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Expected a finite report number")
    elif not isinstance(value, type(template)):
        raise ValueError("Unexpected report field type")


def atomic_write(path, content):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ReportState:
    def __init__(self, data_dir, out_dir):
        self.data_dir, self.out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
        self.lock = threading.Lock()
        self.started = None
        self.state = dict(status="idle", message="Run the analysis to generate results.",
                          result=None, checked=None, updated_at=None, elapsed_seconds=None)
        self.reference = json.loads((HERE / "reference_results.json").read_text(encoding="utf-8"))
        saved = self.out_dir / "results.json"
        try:
            result = json.loads(saved.read_text(encoding="utf-8"))
            validate_result(result, self.reference)
            self.state.update(result=result, message="Saved results loaded. Run the analysis to verify them.",
                              updated_at=datetime.fromtimestamp(saved.stat().st_mtime, timezone.utc).isoformat())
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError):
            self.state.update(status="error", message="Saved results could not be loaded. Run the analysis to rebuild them.")

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        snapshot = self.state.copy()
        if snapshot["status"] == "running":
            snapshot["elapsed_seconds"] = round(time.monotonic() - self.started, 1)
        return snapshot

    def start(self):
        with self.lock:
            if self.state["status"] == "running":
                return False, self._snapshot()
            self.started = time.monotonic()
            self.state.update(status="running", message="Reading the data and evaluating four methods…",
                              elapsed_seconds=0)
            threading.Thread(target=self._run, daemon=True, name="lastfm-analysis").start()
            return True, self._snapshot()

    def _run(self):
        started = self.started
        try:
            # Loading saved reports does not require importing NumPy or ReportLab.
            from reproduce import analyze, compare
            result = analyze(self.data_dir)
            validate_result(result, self.reference)
            checked = None
            if self.data_dir == (HERE / "data").resolve():
                compare(result, self.reference)
                checked = True
            result_json, result_csv = json_bytes(result), metrics_csv(result)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            atomic_write(self.out_dir / "model_metrics.csv", result_csv)
            atomic_write(self.out_dir / "results.json", result_json)
            with self.lock:
                self.state.update(status="complete", result=result, checked=checked,
                                  message="Analysis complete. All reference checks passed." if checked else
                                   "Analysis complete. Custom inputs were not checked against the recorded Hadoop baseline.",
                                  updated_at=datetime.now(timezone.utc).isoformat(),
                                  elapsed_seconds=round(time.monotonic() - started, 1))
        except Exception as error:
            with self.lock:
                self.state.update(status="error", message=f"Analysis failed: {error}",
                                  elapsed_seconds=round(time.monotonic() - started, 1))


class ReportHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, format, *args):
        pass

    def reply(self, status, body, content_type="application/json", filename=None, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'none'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.reply(status, json_bytes({"error": message}))

    def trusted_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if (host not in hosts or (origin is not None and origin != f"http://{host}")
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self.error(403, "Only requests from this local page are allowed.")
            return False
        return True

    def session_token(self):
        cookies = SimpleCookie()
        try:
            cookies.load(self.headers.get("Cookie", ""))
        except CookieError:
            return ""
        token = cookies.get(SESSION_COOKIE)
        return token.value if token else ""

    def require_user(self):
        username = self.server.auth.session(self.session_token())
        if username is None:
            self.error(401, "Sign in to continue.")
            return None
        return username

    def _profile_payload(self, username, method="hybrid"):
        ratings = self.server.auth.get_ratings(username)
        other_ratings = self.server.auth.all_user_ratings()
        return self.server.recommender.profile(username, ratings, other_ratings, method=method)

    def session_reply(self, username=None, token=None):
        cookie = None
        if token is not None:
            age = SESSION_SECONDS if token else 0
            cookie = f"{SESSION_COOKIE}={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={age}"
        self.reply(200, json_bytes({"authenticated": username is not None, "username": username}), cookie=cookie)

    def do_GET(self):
        if not self.trusted_request():
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/api/session":
            self.session_reply(self.server.auth.session(self.session_token()))
        elif path == "/api/status":
            if self.require_user() is not None:
                self.reply(200, json_bytes(self.server.report.snapshot()))
        elif path == "/api/catalog":
            if self.require_user() is None:
                return
            try:
                payload = {
                    "songs": self.server.recommender.catalog_entries(),
                    "samples": self.server.recommender.sample_profiles(),
                }
            except (OSError, ValueError, RuntimeError) as error:
                self.error(500, f"Catalog is unavailable: {error}")
                return
            self.reply(200, json_bytes(payload))
        elif path == "/api/profile":
            username = self.require_user()
            if username is None:
                return
            method = parse_qs(parsed.query).get("method", ["hybrid"])[0]
            if method not in METHODS:
                self.error(400, "Choose hybrid, item, or user recommendations.")
                return
            try:
                payload = self._profile_payload(username, method)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                self.error(500, f"Recommendations are unavailable: {error}")
                return
            self.reply(200, json_bytes(payload))
        elif path in STATIC:
            name, content_type = STATIC[path]
            try:
                content = (HERE / "web" / name).read_bytes()
            except OSError:
                self.error(404, "Page file not found.")
                return
            self.reply(200, content, content_type)
        elif path in {"/downloads/results.json", "/downloads/model_metrics.csv"}:
            if self.require_user() is None:
                return
            result = self.server.report.snapshot()["result"]
            if result is None:
                self.error(404, "No results yet. Run the analysis first.")
                return
            name = path.rsplit("/", 1)[-1]
            body = json_bytes(result) if name.endswith(".json") else metrics_csv(result)
            self.reply(200, body, "application/json" if name.endswith(".json") else "text/csv", name)
        else:
            self.error(404, "Not found.")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 1024 or self.headers.get("Transfer-Encoding"):
                raise ValueError
            body = self.rfile.read(length)
        except (ValueError, TimeoutError):
            self.error(400, "Expected a JSON object of at most 1,024 bytes.")
            return
        if not self.trusted_request():
            return
        path = urlsplit(self.path).path
        allowed_posts = {
            "/api/run", "/api/register", "/api/login", "/api/logout",
            "/api/ratings", "/api/ratings/delete", "/api/ratings/sample",
        }
        if path not in allowed_posts:
            self.error(404, "Not found.")
            return
        if self.headers.get_content_type() != "application/json":
            self.error(415, "Use application/json.")
            return
        try:
            data = json.loads(body) if body else {}
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, UnicodeDecodeError):
            self.error(400, "Expected a JSON object.")
            return
        if path in {"/api/register", "/api/login"}:
            if set(data) != {"username", "password"}:
                self.error(400, "Provide a username and password.")
                return
            try:
                action = self.server.auth.register if path == "/api/register" else self.server.auth.login
                session = action(data["username"], data["password"])
            except AuthError as error:
                self.error(error.status, str(error))
                return
            except sqlite3.Error:
                self.error(500, "Account storage is unavailable. Please try again.")
                return
            self.server.auth.logout(self.session_token())
            self.session_reply(session.username, session.token)
        elif path == "/api/logout":
            if data:
                self.error(400, "Expected an empty JSON object.")
                return
            self.server.auth.logout(self.session_token())
            self.session_reply(token="")
        elif path == "/api/run":
            if data:
                self.error(400, "Expected an empty JSON object.")
                return
            if self.require_user() is not None:
                started, snapshot = self.server.report.start()
                self.reply(202 if started else 409, json_bytes(snapshot))
        elif path == "/api/ratings":
            username = self.require_user()
            if username is None:
                return
            if not ({"song_id", "rating"} <= set(data) <= {"song_id", "rating", "method"}):
                self.error(400, "Provide a song_id and rating.")
                return
            method = data.get("method", "hybrid")
            if method not in METHODS:
                self.error(400, "Choose hybrid, item, or user recommendations.")
                return
            try:
                song_id = data["song_id"].strip() if isinstance(data.get("song_id"), str) else ""
                if not song_id or not self.server.recommender.has_song(song_id):
                    raise AuthError("Song not found in catalog.", 404)
                self.server.auth.set_rating(username, song_id, data["rating"])
                payload = self._profile_payload(username, method)
            except AuthError as error:
                self.error(error.status, str(error))
                return
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                self.error(500, f"Could not save rating: {error}")
                return
            self.reply(200, json_bytes(payload))
        elif path == "/api/ratings/delete":
            username = self.require_user()
            if username is None:
                return
            if not ({"song_id"} <= set(data) <= {"song_id", "method"}):
                self.error(400, "Provide a song_id.")
                return
            method = data.get("method", "hybrid")
            if method not in METHODS:
                self.error(400, "Choose hybrid, item, or user recommendations.")
                return
            try:
                self.server.auth.delete_rating(username, data["song_id"])
                payload = self._profile_payload(username, method)
            except AuthError as error:
                self.error(error.status, str(error))
                return
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                self.error(500, f"Could not remove rating: {error}")
                return
            self.reply(200, json_bytes(payload))
        elif path == "/api/ratings/sample":
            username = self.require_user()
            if username is None:
                return
            if not set(data) <= {"listener_id", "method"}:
                self.error(400, "Unexpected request fields.")
                return
            method = data.get("method", "hybrid")
            if method not in METHODS:
                self.error(400, "Choose hybrid, item, or user recommendations.")
                return
            try:
                song_ratings = self.server.recommender.listener_ratings(data.get("listener_id"))
                self.server.auth.replace_ratings(username, song_ratings)
                payload = self._profile_payload(username, method)
            except ValueError as error:
                self.error(404, str(error))
                return
            except AuthError as error:
                self.error(error.status, str(error))
                return
            except (OSError, RuntimeError, sqlite3.Error) as error:
                self.error(500, f"Could not load sample listener: {error}")
                return
            self.reply(200, json_bytes(payload))


def make_server(data_dir=HERE / "data", out_dir=HERE / "results", port=8000,
                auth_db=HERE / ".local" / "users.sqlite3", recommender=None):
    report = ReportState(data_dir, out_dir)
    auth = AuthStore(auth_db)
    if recommender is None:
        recommender = RecommenderEngine(data_dir, cache_path=Path(auth_db).resolve().parent / "cohort_cache.npz")
    server = ThreadingHTTPServer(("127.0.0.1", port), ReportHandler)
    server.report = report
    server.auth = auth
    server.recommender = recommender
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--auth-db", type=Path, default=HERE / ".local" / "users.sqlite3")
    args = parser.parse_args()
    try:
        server = make_server(args.data_dir, args.out_dir, args.port, args.auth_db)
    except (OSError, ValueError, OverflowError, sqlite3.Error) as error:
        parser.exit(1, f"Could not start the WebUI: {error}\n")
    print(f"Open http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

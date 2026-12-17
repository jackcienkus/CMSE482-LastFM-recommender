"""Local authentication persistence, session, and rate-limit regression tests."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import auth


PASSWORD = "a sufficiently long test password"


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "accounts" / "users.sqlite3"
        self.now = 100.0
        self.store = auth.AuthStore(self.path, clock=lambda: self.now)

    def assert_auth_error(self, status, operation, *args):
        with self.assertRaises(auth.AuthError) as raised:
            operation(*args)
        self.assertEqual(raised.exception.status, status)
        return str(raised.exception)

    def test_registration_persists_only_salted_hashes(self):
        session = self.store.register("Test.User", PASSWORD)
        self.assertEqual(session.username, "Test.User")
        self.assertEqual(self.store.session(session.token), "Test.User")
        self.assertGreaterEqual(len(session.token), 43)
        self.store.register("Another.User", PASSWORD)
        with closing(sqlite3.connect(self.path)) as connection:
            rows = connection.execute("SELECT salt, password_hash, iterations FROM users").fetchall()
        self.assertNotEqual(rows[0][0], rows[1][0])
        self.assertNotEqual(rows[0][1], rows[1][1])
        self.assertEqual(rows[0][2], 600_000)
        self.assertEqual(len(rows[0][0]), 16)
        self.assertEqual(len(rows[0][1]), 32)
        self.assertNotIn(PASSWORD.encode(), self.path.read_bytes())
        restarted = auth.AuthStore(self.path)
        self.assertIsNone(restarted.session(session.token))
        self.assertEqual(restarted.login("test.user", PASSWORD).username, "Test.User")

    def test_duplicate_and_case_insensitive_lookup(self):
        self.store.register("SomeOne", PASSWORD)
        self.assert_auth_error(409, self.store.register, "someone", PASSWORD)
        session = self.store.login("  SOMEONE  ", PASSWORD)
        self.assertEqual(session.username, "SomeOne")

    def test_wrong_password_and_unknown_user_share_error(self):
        self.store.register("Someone", PASSWORD)
        wrong = self.assert_auth_error(401, self.store.login, "Someone", "a wrong password")
        missing = self.assert_auth_error(401, self.store.login, "Missing", "a wrong password")
        self.assertEqual(wrong, missing)

    def test_expiry_logout_and_invalid_tokens(self):
        first = self.store.register("Someone", PASSWORD)
        second = self.store.login("Someone", PASSWORD)
        self.store.logout(first.token)
        self.assertIsNone(self.store.session(first.token))
        self.assertEqual(self.store.session(second.token), "Someone")
        self.now += auth.SESSION_SECONDS
        self.assertIsNone(self.store.session(second.token))
        self.assertIsNone(self.store.session("invalid"))
        self.assertIsNone(self.store.session(None))
        self.store.logout(None)

    def test_invalid_credentials_are_rejected(self):
        cases = [("ab", PASSWORD), ("a" * 33, PASSWORD), ("spaces here", PASSWORD),
                 ("caf\u00e9", PASSWORD), (None, PASSWORD), ("valid", "short"),
                 ("valid", "x" * 129), ("valid", None)]
        for username, password in cases:
            with self.subTest(username=username):
                self.assert_auth_error(400, self.store.register, username, password)

    def test_login_limit_is_shared_with_registration_and_expires(self):
        # A smaller test limit verifies the boundary without repeated slow hashes.
        with patch.object(auth, "MAX_ACCOUNT_ATTEMPTS", 3):
            self.store.register("Someone", PASSWORD)
            self.assert_auth_error(401, self.store.login, "SOMEONE", "a wrong password")
            self.assert_auth_error(401, self.store.login, "someone", "a wrong password")
            self.assert_auth_error(429, self.store.login, "Someone", PASSWORD)
            self.assert_auth_error(429, self.store.register, "Someone", PASSWORD)
            self.now += auth.RATE_WINDOW_SECONDS
            self.assertEqual(self.store.login("Someone", PASSWORD).username, "Someone")

    def test_global_rate_limit_and_account_memory_are_bounded(self):
        with patch.object(auth, "MAX_GLOBAL_ATTEMPTS", 4), \
                patch.object(auth, "MAX_TRACKED_ACCOUNTS", 2):
            for index in range(4):
                self.assert_auth_error(400, self.store.register, f"user{index}", "short")
            self.assert_auth_error(429, self.store.register, "another", PASSWORD)
            self.assertLessEqual(len(self.store._attempts), 2)
            self.assertEqual(len(self.store._global_attempts), 4)

    def test_concurrent_registration_has_one_winner(self):
        def register():
            try:
                return self.store.register("Concurrent", PASSWORD)
            except auth.AuthError as error:
                return error
        with ThreadPoolExecutor(max_workers=2) as executor:
            outcomes = list(executor.map(lambda _: register(), range(2)))
        self.assertEqual(sum(isinstance(value, auth.Session) for value in outcomes), 1)
        self.assertEqual([value.status for value in outcomes if isinstance(value, auth.AuthError)], [409])

    def test_session_count_is_bounded(self):
        with patch.object(auth, "MAX_SESSIONS", 2):
            first = self.store._new_session("Someone")
            second = self.store._new_session("Someone")
            third = self.store._new_session("Someone")
        self.assertIsNone(self.store.session(first.token))
        self.assertEqual(self.store.session(second.token), "Someone")
        self.assertEqual(self.store.session(third.token), "Someone")


if __name__ == "__main__":
    unittest.main()

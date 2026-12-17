"""Local accounts with salted password hashes and expiring, memory-only sessions."""
from collections import OrderedDict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time


PASSWORD_ITERATIONS = 600_000
SESSION_SECONDS = 8 * 60 * 60
RATE_WINDOW_SECONDS = 60
MAX_ACCOUNT_ATTEMPTS = 10
MAX_GLOBAL_ATTEMPTS = 60
MAX_TRACKED_ACCOUNTS = 1_024
MAX_SESSIONS = 4_096
USERNAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]{3,32}\Z")


class AuthError(ValueError):
    """An authentication error safe to display to the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Session:
    token: str
    username: str


class AuthStore:
    """Store accounts in SQLite; a server restart invalidates all sessions.

    Each database operation has its own connection. The shared lock protects
    only the small in-memory rate limits and session maps, never password work.
    """

    def __init__(self, db_path, *, clock=time.monotonic):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions = OrderedDict()
        self._attempts = OrderedDict()
        self._global_attempts = deque()
        self._last_cleanup = clock()
        self._dummy_salt = secrets.token_bytes(16)
        with closing(self._connect()) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    username_key TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    iterations INTEGER NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS ratings (
                    username_key TEXT NOT NULL,
                    song_id TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (username_key, song_id)
                )
            """)

    def _connect(self):
        return sqlite3.connect(self.db_path, timeout=5)

    def _check_rate_limit(self, username):
        # This also counts malformed requests; changing usernames cannot bypass
        # the global limit or grow the per-account map without a bound.
        key = username.strip().lower()[:32] if isinstance(username, str) else ""
        now = self._clock()
        with self._lock:
            cutoff = now - RATE_WINDOW_SECONDS
            while self._global_attempts and self._global_attempts[0] <= cutoff:
                self._global_attempts.popleft()
            attempts = self._attempts.get(key)
            if attempts is None:
                if len(self._attempts) >= MAX_TRACKED_ACCOUNTS:
                    self._attempts.popitem(last=False)
                attempts = self._attempts[key] = deque()
            self._attempts.move_to_end(key)
            while attempts and attempts[0] <= cutoff:
                attempts.popleft()
            if (len(self._global_attempts) >= MAX_GLOBAL_ATTEMPTS
                    or len(attempts) >= MAX_ACCOUNT_ATTEMPTS):
                raise AuthError("Too many sign-in attempts. Please wait a minute and try again.", 429)
            self._global_attempts.append(now)
            attempts.append(now)

    @staticmethod
    def _credentials(username, password):
        if not isinstance(username, str):
            raise AuthError("Enter a username.")
        username = username.strip()
        if USERNAME_PATTERN.fullmatch(username) is None:
            raise AuthError("Use 3–32 letters, numbers, periods, underscores, or hyphens for your username.")
        if not isinstance(password, str) or not 12 <= len(password) <= 128:
            raise AuthError("Use a password with 12–128 characters.")
        return username, username.lower()

    @staticmethod
    def _hash_password(password, salt, iterations=PASSWORD_ITERATIONS):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)

    def _new_session(self, username):
        now = self._clock()
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._cleanup_sessions(now)
            if len(self._sessions) >= MAX_SESSIONS:
                self._sessions.popitem(last=False)
            self._sessions[token] = (username, now + SESSION_SECONDS)
        return Session(token=token, username=username)

    def _cleanup_sessions(self, now):
        """Called with the lock held; total work is bounded by MAX_SESSIONS."""
        if now - self._last_cleanup < RATE_WINDOW_SECONDS:
            return
        self._last_cleanup = now
        expired = [token for token, (_, expiry) in self._sessions.items() if expiry <= now]
        for token in expired:
            del self._sessions[token]

    def register(self, username, password):
        self._check_rate_limit(username)
        username, key = self._credentials(username, password)
        salt = secrets.token_bytes(16)
        password_hash = self._hash_password(password, salt)
        try:
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    "INSERT INTO users (username_key, username, salt, password_hash, iterations) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (key, username, salt, password_hash, PASSWORD_ITERATIONS),
                )
        except sqlite3.IntegrityError as error:
            raise AuthError("That username is already registered.", 409) from error
        return self._new_session(username)

    def login(self, username, password):
        self._check_rate_limit(username)
        _, key = self._credentials(username, password)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT username, salt, password_hash, iterations FROM users WHERE username_key = ?",
                (key,),
            ).fetchone()
        # Missing accounts do the same expensive password work as existing ones.
        salt = row[1] if row else self._dummy_salt
        iterations = row[3] if row else PASSWORD_ITERATIONS
        candidate = self._hash_password(password, salt, iterations)
        expected = row[2] if row else bytes(len(candidate))
        if not hmac.compare_digest(candidate, expected) or row is None:
            raise AuthError("Incorrect username or password.", 401)
        return self._new_session(row[0])

    def session(self, token):
        if not isinstance(token, str):
            return None
        now = self._clock()
        with self._lock:
            self._cleanup_sessions(now)
            current = self._sessions.get(token)
            if current is None:
                return None
            username, expiry = current
            if expiry <= now:
                del self._sessions[token]
                return None
            return username

    def logout(self, token):
        if isinstance(token, str):
            with self._lock:
                self._sessions.pop(token, None)

    @staticmethod
    def _validate_rating(song_id, rating):
        if not isinstance(song_id, str) or not 1 <= len(song_id.strip()) <= 64:
            raise AuthError("Choose a valid song.")
        if isinstance(rating, bool) or not isinstance(rating, int) or not 1 <= rating <= 5:
            raise AuthError("Choose a rating between 1 and 5.")
        return song_id.strip(), rating

    def get_ratings(self, username):
        key = username.strip().lower()
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT song_id, rating, updated_at FROM ratings "
                "WHERE username_key = ? ORDER BY updated_at DESC, song_id ASC",
                (key,),
            ).fetchall()
        return [{"song_id": song_id, "rating": rating, "updated_at": updated_at}
                for song_id, rating, updated_at in rows]

    def set_rating(self, username, song_id, rating):
        song_id, rating = self._validate_rating(song_id, rating)
        key = username.strip().lower()
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO ratings (username_key, song_id, rating, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(username_key, song_id) DO UPDATE SET "
                "rating = excluded.rating, updated_at = excluded.updated_at",
                (key, song_id, rating, now),
            )

    def delete_rating(self, username, song_id):
        if not isinstance(song_id, str) or not song_id.strip():
            raise AuthError("Choose a valid song.")
        key = username.strip().lower()
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM ratings WHERE username_key = ? AND song_id = ?",
                (key, song_id.strip()),
            )

    def replace_ratings(self, username, song_ratings):
        key = username.strip().lower()
        now = datetime.now(timezone.utc).isoformat()
        cleaned = [self._validate_rating(song_id, rating) for song_id, rating in song_ratings]
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM ratings WHERE username_key = ?", (key,))
            connection.executemany(
                "INSERT INTO ratings (username_key, song_id, rating, updated_at) VALUES (?, ?, ?, ?)",
                [(key, song_id, rating, now) for song_id, rating in cleaned],
            )

    def all_user_ratings(self):
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT u.username, r.song_id, r.rating "
                "FROM ratings r JOIN users u ON u.username_key = r.username_key"
            ).fetchall()
        grouped = {}
        for display_name, song_id, rating in rows:
            grouped.setdefault(display_name, {})[song_id] = rating
        return grouped

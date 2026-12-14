"""Accounts and sessions.  Manage users:  python auth.py add|remove EMAIL"""
import getpass
import hashlib
import hmac
import os
import secrets
import sqlite3
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# Kept outside the project folder so it is never committed to GitHub.
DB = Path(os.environ.get("USERS_DB", Path.home() / ".price_surface_users.db"))
SESSION_SECONDS = 12 * 3600
failures = {}


@contextmanager
def db():
    con = sqlite3.connect(DB)
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY, salt BLOB, hash BLOB)")
            con.execute("CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, email TEXT, expires REAL)")
            yield con
    finally:
        con.close()


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def add_user(email, password):
    if len(password) < 12:
        raise ValueError("Password must be at least 12 characters.")
    email, salt = email.strip().lower(), os.urandom(16)
    with db() as con:
        con.execute("REPLACE INTO users VALUES(?,?,?)", (email, salt, _hash(password, salt)))
        con.execute("DELETE FROM sessions WHERE email=?", (email,))


def remove_user(email):
    email = email.strip().lower()
    with db() as con:
        con.execute("DELETE FROM users WHERE email=?", (email,))
        con.execute("DELETE FROM sessions WHERE email=?", (email,))


def locked(email):
    recent = [t for t in failures.get(email, []) if time.time() - t < 900]
    failures[email] = recent
    return len(recent) >= 5


def login(email, password):
    """Return a new session token, or None if the details are wrong."""
    email = email.strip().lower()
    with db() as con:
        row = con.execute("SELECT salt, hash FROM users WHERE email=?", (email,)).fetchone()
        salt, stored = row or (b"0" * 16, b"")
        if not hmac.compare_digest(_hash(password, salt), stored):
            if len(failures) > 10_000:
                failures.clear()
            failures.setdefault(email, []).append(time.time())
            return None
        failures.pop(email, None)
        token = secrets.token_urlsafe(32)
        con.execute("DELETE FROM sessions WHERE expires<?", (time.time(),))
        con.execute("INSERT INTO sessions VALUES(?,?,?)",
                    (_digest(token), email, time.time() + SESSION_SECONDS))
    return token


def valid(token):
    if not token:
        return False
    with db() as con:
        return con.execute("SELECT 1 FROM sessions WHERE token=? AND expires>?",
                           (_digest(token), time.time())).fetchone() is not None


def logout(token):
    with db() as con:
        con.execute("DELETE FROM sessions WHERE token=?", (_digest(token or ""),))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("add", "remove"):
        sys.exit("Usage: python auth.py add|remove EMAIL")
    if sys.argv[1] == "remove":
        remove_user(sys.argv[2])
        print("Removed.")
    else:
        first = getpass.getpass("Password (12+ characters, typing is hidden): ")
        if first != getpass.getpass("Repeat password: "):
            sys.exit("Passwords do not match.")
        try:
            add_user(sys.argv[2], first)
        except ValueError as err:
            sys.exit(str(err))
        print("Account saved.")

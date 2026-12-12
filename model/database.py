"""SQLite storage for Grasp Trainer."""

import sqlite3
from contextlib import contextmanager

import pandas as pd

from .errors import AppError

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
    password_hash BLOB NOT NULL, salt BLOB NOT NULL, role TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS grasps (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id), created TEXT,
    run INTEGER, gripper TEXT, object TEXT,
    x REAL, y REAL, z REAL, roll REAL, pitch REAL, yaw REAL,
    label INTEGER);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id), created TEXT,
    run INTEGER, gripper TEXT, object TEXT, classifier TEXT,
    samples INTEGER, validation_accuracy REAL, confusion TEXT,
    test_accuracy REAL, test_grasps INTEGER, pickle BLOB);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id), created TEXT,
    content TEXT);
CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id),
    created TEXT, action TEXT);
"""


class Database:
    """Each database call opens its own SQLite connection.

    This keeps the GUI and worker threads from sharing a connection.
    """

    def __init__(self, path):
        """Create any missing tables when the app starts."""
        self._path = str(path)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    def query(self, sql, params=()):
        """Return the query results as a DataFrame."""
        with self._connect() as connection:
            return pd.read_sql_query(sql, connection, params=params)

    def execute(self, sql, params=(), many=False):
        """Write one or more records in a single transaction.

        For batches, pass multiple parameter sets and set many=True.
        """
        with self._connect() as connection:
            if many:
                connection.executemany(sql, params)
            else:
                connection.execute(sql, params)

    @contextmanager
    def _connect(self):
        """Close the connection after a commit or rollback."""
        try:
            connection = sqlite3.connect(self._path)
            try:
                with connection:
                    yield connection
            finally:
                connection.close()
        except (sqlite3.Error, pd.errors.DatabaseError) as error:
            raise AppError(
                f"The database could not be used: {error}") from error

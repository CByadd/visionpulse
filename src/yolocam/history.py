"""Optional local log of announcements and sessions. Never stores frames."""

import sqlite3
import time
from pathlib import Path
from typing import Mapping

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY, started REAL NOT NULL, ended REAL,
    source TEXT NOT NULL, model TEXT NOT NULL, avg_fps REAL);
CREATE TABLE IF NOT EXISTS events (
    ts REAL NOT NULL, session_id INTEGER NOT NULL REFERENCES sessions(id),
    label TEXT NOT NULL, count INTEGER NOT NULL);
"""


class History:
    """Used from the GUI thread only, so one connection is enough."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(_SCHEMA)

    def start_session(self, source: str, model: str) -> int:
        with self._db:
            return self._db.execute("INSERT INTO sessions (started, source, model) VALUES (?, ?, ?)",
                                    (time.time(), source, model)).lastrowid

    def end_session(self, session_id: int, avg_fps: float | None) -> None:
        with self._db:
            self._db.execute("UPDATE sessions SET ended = ?, avg_fps = ? WHERE id = ?",
                             (time.time(), avg_fps, session_id))

    def record(self, session_id: int, counts: Mapping[str, int]) -> None:
        now = time.time()
        with self._db:
            self._db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)",
                                 [(now, session_id, label, n) for label, n in counts.items()])

    def event_count(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def clear(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM events")
            self._db.execute("DELETE FROM sessions")
        self._db.execute("VACUUM")  # actually drop the data from the file

    def close(self) -> None:
        self._db.close()

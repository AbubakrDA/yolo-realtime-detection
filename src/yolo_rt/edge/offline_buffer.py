"""SQLite-backed FIFO for MQTT messages that must survive offline periods."""

import sqlite3
import threading
import time
from pathlib import Path


class OfflineBuffer:
    """Durable SQLite queue that deletes messages only after confirmed delivery."""

    def __init__(self, path: str | Path = "results/iot/offline.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mqtt_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    payload BLOB NOT NULL,
                    qos INTEGER NOT NULL CHECK(qos BETWEEN 0 AND 2),
                    retain INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS mqtt_queue_created ON mqtt_queue(id)"
            )

    def enqueue(self, topic: str, payload: bytes | str, qos: int = 1, retain: bool = False) -> int:
        """Persist a message and return its queue ID."""
        if not topic or qos not in (0, 1, 2):
            raise ValueError("A non-empty topic and QoS 0, 1, or 2 are required")
        encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO mqtt_queue(topic, payload, qos, retain, created_at) VALUES (?, ?, ?, ?, ?)",
                (topic, encoded, qos, int(retain), time.time()),
            )
            return int(cursor.lastrowid)

    def pending(self, limit: int = 100) -> list[tuple[int, str, bytes, int, bool]]:
        """Read pending rows oldest-first without removing them."""
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT id, topic, payload, qos, retain FROM mqtt_queue ORDER BY id LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            (int(row[0]), str(row[1]), bytes(row[2]), int(row[3]), bool(row[4])) for row in rows
        ]

    def acknowledge(self, message_id: int) -> bool:
        """Remove one message after successful broker delivery."""
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM mqtt_queue WHERE id = ?", (message_id,))
            return cursor.rowcount == 1

    def size(self) -> int:
        """Return the number of queued messages."""
        with self._lock, self._connect() as connection:
            result = connection.execute("SELECT COUNT(*) FROM mqtt_queue").fetchone()
        return int(result[0])

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

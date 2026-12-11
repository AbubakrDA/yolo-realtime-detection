"""SQLite query/index storage shared by the ingest and REST API services."""

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


class SQLiteStore:
    """Thread-safe small-footprint storage for devices, events, rules, and models."""

    def __init__(self, path: str | Path = "results/iot/events.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS devices (
                    site TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY(site, device_id)
                );
                CREATE TABLE IF NOT EXISTS events (
                    message_id TEXT PRIMARY KEY,
                    site TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    e2e_latency_ms REAL,
                    payload_bytes INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_timestamp ON events(timestamp);
                CREATE TABLE IF NOT EXISTS detections (
                    message_id TEXT PRIMARY KEY,
                    site TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    e2e_latency_ms REAL,
                    payload_bytes INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS detections_timestamp ON detections(timestamp);
                CREATE TABLE IF NOT EXISTS rules (
                    id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS models (
                    name TEXT PRIMARY KEY,
                    format TEXT NOT NULL,
                    path TEXT,
                    metadata_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS commands (
                    command_id TEXT PRIMARY KEY,
                    device_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def ingest_device(
        self, site: str, device_id: str, status: str, timestamp: str, payload: dict[str, Any]
    ) -> None:
        """Insert or update a device's last observed retained status."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO devices(site, device_id, status, last_seen, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(site, device_id) DO UPDATE SET
                    status=excluded.status, last_seen=excluded.last_seen,
                    payload_json=excluded.payload_json
                """,
                (site, device_id, status, timestamp, _json(payload)),
            )

    def ingest_message(
        self,
        table: str,
        payload: dict[str, Any],
        received_at: str,
        e2e_latency_ms: float | None,
        payload_bytes: int,
    ) -> None:
        """Persist a validated detection/event payload in its corresponding table."""
        if table not in {"events", "detections"}:
            raise ValueError(f"Unsupported message table: {table}")
        with self._lock, self._connect() as connection:
            if table == "events":
                connection.execute(
                    """
                    INSERT OR REPLACE INTO events
                    (message_id, site, device_id, camera_id, event_type, timestamp,
                     e2e_latency_ms, payload_bytes, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["message_id"],
                        payload["site"],
                        payload["device_id"],
                        payload["camera_id"],
                        payload["event_type"],
                        received_at,
                        e2e_latency_ms,
                        payload_bytes,
                        _json(payload),
                    ),
                )
            else:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO detections
                    (message_id, site, device_id, camera_id, timestamp,
                     e2e_latency_ms, payload_bytes, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload["message_id"],
                        payload["site"],
                        payload["device_id"],
                        payload["camera_id"],
                        received_at,
                        e2e_latency_ms,
                        payload_bytes,
                        _json(payload),
                    ),
                )

    def list_devices(self, limit: int = 500) -> list[dict[str, Any]]:
        """Return the latest device rows in reverse recency order."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM devices ORDER BY last_seen DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            _row_dict(row, ("site", "device_id", "status", "last_seen", "payload_json"))
            for row in rows
        ]

    def get_device(self, device_id: str) -> dict[str, Any] | None:
        """Return the most recently seen device matching an ID."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM devices WHERE device_id = ? ORDER BY last_seen DESC LIMIT 1",
                (device_id,),
            ).fetchone()
        return (
            _row_dict(row, ("site", "device_id", "status", "last_seen", "payload_json"))
            if row
            else None
        )

    def list_events(
        self,
        limit: int = 500,
        device_id: str | None = None,
        camera_id: str | None = None,
        event_type: str | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent events using optional device, camera, type, and time filters."""
        filters: list[str] = []
        values: list[Any] = []
        for column, value in (
            ("device_id", device_id),
            ("camera_id", camera_id),
            ("event_type", event_type),
        ):
            if value:
                filters.append(f"{column} = ?")
                values.append(value)
        if since:
            filters.append("timestamp >= ?")
            values.append(since)
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        values.append(limit)
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM events{where} ORDER BY timestamp DESC LIMIT ?", values
            ).fetchall()
        return [
            _row_dict(
                row,
                (
                    "message_id",
                    "site",
                    "device_id",
                    "camera_id",
                    "event_type",
                    "timestamp",
                    "e2e_latency_ms",
                    "payload_bytes",
                    "payload_json",
                ),
            )
            for row in rows
        ]

    def list_detections(
        self, limit: int = 500, device_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Return recent detection messages for research exports."""
        with self._lock, self._connect() as connection:
            if device_id:
                rows = connection.execute(
                    "SELECT * FROM detections WHERE device_id = ? ORDER BY timestamp DESC LIMIT ?",
                    (device_id, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM detections ORDER BY timestamp DESC LIMIT ?", (limit,)
                ).fetchall()
        return [
            _row_dict(
                row,
                (
                    "message_id",
                    "site",
                    "device_id",
                    "camera_id",
                    "timestamp",
                    "e2e_latency_ms",
                    "payload_bytes",
                    "payload_json",
                ),
            )
            for row in rows
        ]

    def upsert_rule(self, rule_id: str, payload: dict[str, Any]) -> None:
        """Create or replace one JSON rule."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO rules(id, payload_json, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(id) DO UPDATE SET
                    payload_json=excluded.payload_json, updated_at=CURRENT_TIMESTAMP
                """,
                (rule_id, _json(payload)),
            )

    def delete_rule(self, rule_id: str) -> bool:
        """Delete a rule and report whether it existed."""
        with self._lock, self._connect() as connection:
            cursor = connection.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
        return cursor.rowcount == 1

    def list_rules(self) -> list[dict[str, Any]]:
        """Return all stored rules."""
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT id, payload_json FROM rules ORDER BY id").fetchall()
        return [{"id": row[0], **json.loads(row[1])} for row in rows]

    def upsert_model(
        self, name: str, model_format: str, path: str | None, metadata: dict[str, Any]
    ) -> None:
        """Create or update a model registry entry."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO models(name, format, path, metadata_json) VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    format=excluded.format, path=excluded.path,
                    metadata_json=excluded.metadata_json, updated_at=CURRENT_TIMESTAMP
                """,
                (name, model_format, path, _json(metadata)),
            )

    def list_models(self) -> list[dict[str, Any]]:
        """Return model registry entries."""
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT name, format, path, metadata_json, updated_at FROM models ORDER BY name"
            ).fetchall()
        return [
            {
                "name": row[0],
                "format": row[1],
                "path": row[2],
                "metadata": json.loads(row[3]),
                "updated_at": row[4],
            }
            for row in rows
        ]

    def upsert_command_ack(
        self, command_id: str, device_id: str, status: str, payload: dict[str, Any]
    ) -> None:
        """Store the latest command acknowledgement."""
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO commands(command_id, device_id, status, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(command_id) DO UPDATE SET
                    device_id=excluded.device_id, status=excluded.status,
                    payload_json=excluded.payload_json, updated_at=CURRENT_TIMESTAMP
                """,
                (command_id, device_id, status, _json(payload)),
            )

    def list_commands(self, device_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent command acknowledgements."""
        with self._lock, self._connect() as connection:
            query = "SELECT command_id, device_id, status, payload_json, updated_at FROM commands"
            if device_id:
                query += " WHERE device_id = ? ORDER BY updated_at DESC LIMIT ?"
                rows = connection.execute(query, (device_id, limit)).fetchall()
            else:
                query += " ORDER BY updated_at DESC LIMIT ?"
                rows = connection.execute(query, (limit,)).fetchall()
        return [
            {
                "command_id": row[0],
                "device_id": row[1],
                "status": row[2],
                "ack": json.loads(row[3]),
                "updated_at": row[4],
            }
            for row in rows
        ]

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _row_dict(row: sqlite3.Row, names: tuple[str, ...]) -> dict[str, Any]:
    result = dict(zip(names, row, strict=True))
    for key in ("payload_json",):
        if key in result:
            result[key.removesuffix("_json")] = json.loads(result.pop(key))
    return result

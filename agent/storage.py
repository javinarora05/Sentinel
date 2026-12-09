"""Lightweight SQLite persistence for live Sentinel cockpit records and advisor audit logs.

Durability semantics (by deployment environment):
- Same-container process restart (e.g. uvicorn worker reload): durable when SENTINEL_DB_PATH
  points to a writable filesystem path.
- Container replacement / Render free-tier spin-down or redeploy: ephemeral unless
  SENTINEL_DB_PATH is mounted on a Render Persistent Disk (or external volume).
- Read-only filesystem fallback: falls back cleanly to `:memory:` without crashing.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional


class CockpitStorage:
    """Thread-safe SQLite store for live ticket records and advisor audit entries."""

    def __init__(self, db_path: str):
        self.requested_path = db_path
        self.effective_path = db_path
        self.persistent_mode = "sqlite_file"
        self._lock = threading.RLock()
        self._conn = self._open_connection(db_path)
        self._init_schema()

    def _open_connection(self, db_path: str) -> sqlite3.Connection:
        if db_path == ":memory:":
            self.persistent_mode = "memory"
            return sqlite3.connect(":memory:", check_same_thread=False, timeout=15.0)
        try:
            target = Path(db_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(target), check_same_thread=False, timeout=15.0)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            return conn
        except OSError:
            self.effective_path = ":memory:"
            self.persistent_mode = "memory_fallback"
            return sqlite3.connect(":memory:", check_same_thread=False, timeout=15.0)

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS live_tickets (
                    thread_id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    record_json TEXT NOT NULL,
                    advisor_status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_thread_ts ON audit_log(thread_id, ts)"
            )

    def integrity_ok(self) -> bool:
        with self._lock:
            row = self._conn.execute("PRAGMA integrity_check;").fetchone()
            return bool(row and row[0] == "ok")

    def upsert_record(self, thread_id: str, record_dict: dict[str, Any]) -> None:
        now = time.time()
        payload = json.dumps(record_dict, ensure_ascii=False)
        status = str(record_dict.get("advisor_status", "pending"))
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT seq, created_at FROM live_tickets WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            if existing is not None:
                seq, created_at = int(existing[0]), float(existing[1])
            else:
                max_row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) FROM live_tickets").fetchone()
                seq = int(max_row[0]) + 1 if max_row else 1
                created_at = now
            self._conn.execute(
                """
                INSERT INTO live_tickets(thread_id, seq, record_json, advisor_status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    record_json = excluded.record_json,
                    advisor_status = excluded.advisor_status,
                    updated_at = excluded.updated_at
                """,
                (thread_id, seq, payload, status, created_at, now),
            )

    def get_record(self, thread_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM live_tickets WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def list_records(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT record_json FROM live_tickets ORDER BY seq ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for (raw,) in rows:
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return out

    def append_audit(
        self,
        thread_id: str,
        action: str,
        actor: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log(thread_id, action, actor, details_json, ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, action, actor, json.dumps(details or {}, ensure_ascii=False), now),
            )

    def get_audit_log(self, thread_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT action, actor, details_json, ts FROM audit_log WHERE thread_id = ? ORDER BY id ASC",
                (thread_id,),
            ).fetchall()
        return [
            {
                "action": action,
                "actor": actor,
                "details": json.loads(details_json),
                "ts": ts,
            }
            for action, actor, details_json, ts in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

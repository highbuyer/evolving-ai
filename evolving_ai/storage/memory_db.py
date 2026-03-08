"""SQLite-backed persistence for LEARNED and EPISODIC memory records."""
from __future__ import annotations
import json
import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(".codebuddy/memory.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_records (
    id          TEXT PRIMARY KEY,
    content     TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    embedding   BLOB,
    metadata    TEXT NOT NULL DEFAULT '{}',
    source      TEXT NOT NULL DEFAULT '',
    session_id  TEXT,
    created_at  REAL NOT NULL,
    expires_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_memory_type ON memory_records(memory_type);
CREATE INDEX IF NOT EXISTS idx_session_id  ON memory_records(session_id);
"""


class MemoryDB:
    """Synchronous SQLite interface; called from async context via run_in_executor."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def insert(self, record_id: str, content: str, memory_type: str,
               embedding: list[float], metadata: dict[str, Any],
               source: str, session_id: str | None,
               created_at: float, expires_at: float | None) -> None:
        blob = pickle.dumps(embedding) if embedding else None
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO memory_records
                   (id, content, memory_type, embedding, metadata,
                    source, session_id, created_at, expires_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (record_id, content, memory_type, blob,
                 json.dumps(metadata, ensure_ascii=False),
                 source or "", session_id, created_at, expires_at),
            )

    def load_all(self, memory_types: list[str]) -> list[dict]:
        now = time.time()
        placeholders = ",".join("?" * len(memory_types))
        with self._connect() as conn:
            rows = conn.execute(
                f"""SELECT * FROM memory_records
                    WHERE memory_type IN ({placeholders})
                    AND (expires_at IS NULL OR expires_at > ?)""",
                (*memory_types, now),
            ).fetchall()
        result = []
        for row in rows:
            d = dict(row)
            d["embedding"] = pickle.loads(d["embedding"]) if d["embedding"] else []
            d["metadata"] = json.loads(d["metadata"])
            result.append(d)
        return result

    def delete_expired(self) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM memory_records WHERE expires_at IS NOT NULL AND expires_at <= ?",
                (time.time(),),
            )
            return cursor.rowcount

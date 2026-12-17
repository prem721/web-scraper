"""SQLite-backed TTL cache for scraped profiles and entity-resolution results."""

import asyncio
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class SQLiteTTLCache:
    """Thread/async-safe SQLite TTL cache requiring zero external services."""

    def __init__(self, db_path: str | Path, default_ttl_seconds: int = 21600) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.default_ttl_seconds = default_ttl_seconds
        self._lock = asyncio.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_cache (
                    cache_key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_kv_expires ON kv_cache(expires_at)"
            )
            conn.commit()

    @staticmethod
    def make_key(namespace: str, raw_identifier: str) -> str:
        """Build a stable hashed key for a namespace and identifier."""
        digest = hashlib.sha256(raw_identifier.strip().lower().encode("utf-8")).hexdigest()
        return f"{namespace}:{digest}"

    async def get(self, namespace: str, raw_identifier: str) -> Any | None:
        """Fetch a non-expired JSON value from cache, or return None."""
        key = self.make_key(namespace, raw_identifier)
        now = time.time()
        async with self._lock:
            return await asyncio.to_thread(self._get_sync, key, now)

    def _get_sync(self, key: str, now: float) -> Any | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload, expires_at FROM kv_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_str, expires_at = row
            if expires_at <= now:
                conn.execute("DELETE FROM kv_cache WHERE cache_key = ?", (key,))
                conn.commit()
                return None
            return json.loads(payload_str)

    async def set(
        self,
        namespace: str,
        raw_identifier: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        """Store a JSON-serializable value with TTL."""
        key = self.make_key(namespace, raw_identifier)
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds
        now = time.time()
        expires_at = now + max(1, ttl)
        payload = json.dumps(value, ensure_ascii=False)
        async with self._lock:
            await asyncio.to_thread(
                self._set_sync, key, namespace, payload, expires_at, now
            )

    def _set_sync(
        self,
        key: str,
        namespace: str,
        payload: str,
        expires_at: float,
        created_at: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_cache (cache_key, namespace, payload, expires_at, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload = excluded.payload,
                    expires_at = excluded.expires_at,
                    created_at = excluded.created_at
                """,
                (key, namespace, payload, expires_at, created_at),
            )
            conn.commit()

    async def clear_expired(self) -> int:
        """Remove all expired entries and return count deleted."""
        now = time.time()
        async with self._lock:
            return await asyncio.to_thread(self._clear_expired_sync, now)

    def _clear_expired_sync(self, now: float) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM kv_cache WHERE expires_at <= ?", (now,))
            conn.commit()
            return cur.rowcount

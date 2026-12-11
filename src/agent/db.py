"""SQLite persistence layer for user profiles, threads, messages, bookings, search history, and LangGraph checkpoints."""

from __future__ import annotations

import json
import os
import random
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)

DEFAULT_DB_RELATIVE_PATH = "data/booking_agent.db"


def get_default_db_path() -> str:
    """Return the configured SQLite database path from environment or default."""
    return os.getenv("BOOKING_DB_PATH", DEFAULT_DB_RELATIVE_PATH)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    """Serialize Python objects safely to JSON strings."""
    return json.dumps(value, default=str, ensure_ascii=False)


def _json_loads(raw: str | None, default: Any) -> Any:
    """Deserialize JSON text with a safe fallback."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class BookingDatabase:
    """Thread-safe SQLite store for users, conversations, bookings, search history, and checkpoints."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = str(db_path) if db_path is not None else get_default_db_path()
        self.db_path = raw_path
        self._lock = threading.RLock()

        if raw_path != ":memory:":
            parent = Path(raw_path).expanduser().resolve().parent
            parent.mkdir(parents=True, exist_ok=True)
            resolved_path = str(Path(raw_path).expanduser().resolve())
        else:
            resolved_path = ":memory:"

        self.resolved_path = resolved_path
        self._conn = sqlite3.connect(resolved_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.resolved_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT,
                    email TEXT,
                    phone TEXT,
                    preferred_location TEXT,
                    preferred_cabin_class TEXT,
                    preferred_hotel_tier TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS threads (
                    thread_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    intent TEXT,
                    booking_status TEXT,
                    slots_json TEXT NOT NULL DEFAULT '{}',
                    missing_slots_json TEXT NOT NULL DEFAULT '[]',
                    tools_used_json TEXT NOT NULL DEFAULT '[]',
                    last_message TEXT,
                    final_response TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS bookings (
                    confirmation_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    domain TEXT NOT NULL,
                    intent TEXT,
                    status TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS search_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    domain TEXT NOT NULL,
                    query_json TEXT NOT NULL DEFAULT '{}',
                    result_summary TEXT NOT NULL,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL DEFAULT 'msgpack',
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT,
                    blob BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );

                CREATE INDEX IF NOT EXISTS idx_threads_user_updated
                    ON threads(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_thread_id
                    ON messages(thread_id, id ASC);
                CREATE INDEX IF NOT EXISTS idx_bookings_user_created
                    ON bookings(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_bookings_thread
                    ON bookings(thread_id);
                CREATE INDEX IF NOT EXISTS idx_search_history_user_created
                    ON search_history(user_id, created_at DESC);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    def ensure_user(self, user_id: str = "default") -> dict[str, Any]:
        """Ensure a user row exists and return it."""
        clean_id = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO users (user_id, metadata_json, created_at, updated_at)
                VALUES (?, '{}', ?, ?)
                """,
                (clean_id, now, now),
            )
            self._conn.commit()
        return self.get_user(clean_id)  # type: ignore[return-value]

    def upsert_user(
        self,
        user_id: str = "default",
        *,
        name: str | None = None,
        email: str | None = None,
        phone: str | None = None,
        preferred_location: str | None = None,
        preferred_cabin_class: str | None = None,
        preferred_hotel_tier: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or update a user profile and preferences."""
        clean_id = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            existing = self.get_user(clean_id)
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO users (
                        user_id, name, email, phone,
                        preferred_location, preferred_cabin_class, preferred_hotel_tier,
                        metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_id,
                        name,
                        email,
                        phone,
                        preferred_location,
                        preferred_cabin_class,
                        preferred_hotel_tier,
                        _json_dumps(metadata or {}),
                        now,
                        now,
                    ),
                )
            else:
                merged_meta = dict(existing.get("metadata") or {})
                if metadata:
                    merged_meta.update(metadata)
                self._conn.execute(
                    """
                    UPDATE users
                    SET name = COALESCE(?, name),
                        email = COALESCE(?, email),
                        phone = COALESCE(?, phone),
                        preferred_location = COALESCE(?, preferred_location),
                        preferred_cabin_class = COALESCE(?, preferred_cabin_class),
                        preferred_hotel_tier = COALESCE(?, preferred_hotel_tier),
                        metadata_json = ?,
                        updated_at = ?
                    WHERE user_id = ?
                    """,
                    (
                        name,
                        email,
                        phone,
                        preferred_location,
                        preferred_cabin_class,
                        preferred_hotel_tier,
                        _json_dumps(merged_meta),
                        now,
                        clean_id,
                    ),
                )
            self._conn.commit()
        return self.get_user(clean_id)  # type: ignore[return-value]

    def _row_to_user(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "user_id": row["user_id"],
            "name": row["name"],
            "email": row["email"],
            "phone": row["phone"],
            "preferred_location": row["preferred_location"],
            "preferred_cabin_class": row["preferred_cabin_class"],
            "preferred_hotel_tier": row["preferred_hotel_tier"],
            "metadata": _json_loads(row["metadata_json"], {}),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """Fetch a user profile by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return self._row_to_user(row) if row else None

    def list_users(self, limit: int = 50) -> list[dict[str, Any]]:
        """List stored users ordered by most recently updated."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM users ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_user(r) for r in rows]

    # ------------------------------------------------------------------
    # Threads & Messages
    # ------------------------------------------------------------------

    def upsert_thread(
        self,
        thread_id: str,
        *,
        user_id: str = "default",
        intent: str | None = None,
        booking_status: str | None = None,
        slots: dict[str, Any] | None = None,
        missing_slots: list[str] | None = None,
        tools_used: list[str] | None = None,
        last_message: str | None = None,
        final_response: str | None = None,
    ) -> dict[str, Any]:
        """Create or update conversation thread metadata and latest state snapshot."""
        clean_user = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            self.ensure_user(clean_user)
            existing = self.get_thread(thread_id)
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO threads (
                        thread_id, user_id, intent, booking_status,
                        slots_json, missing_slots_json, tools_used_json,
                        last_message, final_response, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        clean_user,
                        intent,
                        booking_status,
                        _json_dumps(slots or {}),
                        _json_dumps(missing_slots or []),
                        _json_dumps(tools_used or []),
                        last_message,
                        final_response,
                        now,
                        now,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE threads
                    SET user_id = COALESCE(?, user_id),
                        intent = COALESCE(?, intent),
                        booking_status = COALESCE(?, booking_status),
                        slots_json = COALESCE(?, slots_json),
                        missing_slots_json = COALESCE(?, missing_slots_json),
                        tools_used_json = COALESCE(?, tools_used_json),
                        last_message = COALESCE(?, last_message),
                        final_response = COALESCE(?, final_response),
                        updated_at = ?
                    WHERE thread_id = ?
                    """,
                    (
                        clean_user,
                        intent,
                        booking_status,
                        _json_dumps(slots) if slots is not None else None,
                        _json_dumps(missing_slots) if missing_slots is not None else None,
                        _json_dumps(tools_used) if tools_used is not None else None,
                        last_message,
                        final_response,
                        now,
                        thread_id,
                    ),
                )
            self._conn.commit()
        return self.get_thread(thread_id)  # type: ignore[return-value]

    def _row_to_thread(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "thread_id": row["thread_id"],
            "user_id": row["user_id"],
            "intent": row["intent"],
            "booking_status": row["booking_status"],
            "slots": _json_loads(row["slots_json"], {}),
            "missing_slots": _json_loads(row["missing_slots_json"], []),
            "tools_used": _json_loads(row["tools_used_json"], []),
            "last_message": row["last_message"],
            "final_response": row["final_response"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        """Fetch a conversation thread record by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM threads WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            return self._row_to_thread(row) if row else None

    def list_threads(
        self,
        *,
        user_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List conversation threads ordered by most recently updated."""
        with self._lock:
            if user_id:
                rows = self._conn.execute(
                    "SELECT * FROM threads WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM threads ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_thread(r) for r in rows]

    def delete_thread_records(self, thread_id: str) -> None:
        """Delete thread metadata and messages (checkpoints are cleared by checkpointer)."""
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM threads WHERE thread_id = ?", (thread_id,))
            self._conn.commit()

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        user_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append a chat message to the SQLite message log."""
        clean_user = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            self.upsert_thread(thread_id, user_id=clean_user, last_message=content)
            cur = self._conn.execute(
                """
                INSERT INTO messages (thread_id, user_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    clean_user,
                    role,
                    content,
                    _json_dumps(metadata or {}),
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def get_messages(self, thread_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Retrieve ordered chat messages for a thread."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, thread_id, user_id, role, content, metadata_json, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (thread_id, limit),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "thread_id": row["thread_id"],
                    "user_id": row["user_id"],
                    "role": row["role"],
                    "content": row["content"],
                    "metadata": _json_loads(row["metadata_json"], {}),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    # ------------------------------------------------------------------
    # Bookings
    # ------------------------------------------------------------------

    def save_booking(
        self,
        confirmation_id: str,
        domain: str,
        status: str,
        details: dict[str, Any],
        summary: str,
        *,
        intent: str | None = None,
        thread_id: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        """Insert or update a booking confirmation record."""
        clean_user = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            self.ensure_user(clean_user)
            existing = self.get_booking(confirmation_id)
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO bookings (
                        confirmation_id, thread_id, user_id, domain, intent,
                        status, details_json, summary, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        confirmation_id,
                        thread_id,
                        clean_user,
                        domain,
                        intent,
                        status,
                        _json_dumps(details),
                        summary,
                        now,
                        now,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE bookings
                    SET thread_id = COALESCE(?, thread_id),
                        user_id = COALESCE(?, user_id),
                        domain = ?,
                        intent = COALESCE(?, intent),
                        status = ?,
                        details_json = ?,
                        summary = ?,
                        updated_at = ?
                    WHERE confirmation_id = ?
                    """,
                    (
                        thread_id,
                        clean_user,
                        domain,
                        intent,
                        status,
                        _json_dumps(details),
                        summary,
                        now,
                        confirmation_id,
                    ),
                )
            self._conn.commit()
        return self.get_booking(confirmation_id)  # type: ignore[return-value]

    def _row_to_booking(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "confirmation_id": row["confirmation_id"],
            "thread_id": row["thread_id"],
            "user_id": row["user_id"],
            "domain": row["domain"],
            "intent": row["intent"],
            "status": row["status"],
            "details": _json_loads(row["details_json"], {}),
            "summary": row["summary"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_booking(self, confirmation_id: str) -> dict[str, Any] | None:
        """Fetch a booking record by confirmation ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM bookings WHERE confirmation_id = ?",
                (confirmation_id,),
            ).fetchone()
            return self._row_to_booking(row) if row else None

    def list_bookings(
        self,
        *,
        user_id: str | None = None,
        thread_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List stored bookings filtered optionally by user_id and/or thread_id."""
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if thread_id:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM bookings {where_sql} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_booking(r) for r in rows]

    def update_booking_status(self, confirmation_id: str, status: str) -> bool:
        """Update status of an existing booking."""
        now = _utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE bookings SET status = ?, updated_at = ? WHERE confirmation_id = ?",
                (status, now, confirmation_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Search & Weather History
    # ------------------------------------------------------------------

    def save_search_history(
        self,
        domain: str,
        query: dict[str, Any],
        result_summary: str,
        result: dict[str, Any],
        *,
        thread_id: str | None = None,
        user_id: str = "default",
    ) -> int:
        """Persist a search or utility tool result (flights, hotels, clinical, weather)."""
        clean_user = (user_id or "default").strip() or "default"
        now = _utc_now_iso()
        with self._lock:
            self.ensure_user(clean_user)
            cur = self._conn.execute(
                """
                INSERT INTO search_history (
                    thread_id, user_id, domain, query_json,
                    result_summary, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    clean_user,
                    domain,
                    _json_dumps(query),
                    result_summary,
                    _json_dumps(result),
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def list_search_history(
        self,
        *,
        user_id: str | None = None,
        thread_id: str | None = None,
        domain: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Retrieve stored search and weather lookup history."""
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if thread_id:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if domain:
            clauses.append("domain = ?")
            params.append(domain)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM search_history {where_sql} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "thread_id": row["thread_id"],
                    "user_id": row["user_id"],
                    "domain": row["domain"],
                    "query": _json_loads(row["query_json"], {}),
                    "result_summary": row["result_summary"],
                    "result": _json_loads(row["result_json"], {}),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]


class SqliteCheckpointSaver(BaseCheckpointSaver[str]):
    """LangGraph BaseCheckpointSaver backed by SQLite (via BookingDatabase)."""

    def __init__(
        self,
        db: BookingDatabase | None = None,
        *,
        db_path: str | Path | None = None,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.db = db or get_database(db_path)

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}
        result: dict[str, Any] = {}
        with self.db._lock:
            for channel, ver in versions.items():
                row = self.db._conn.execute(
                    """
                    SELECT type, blob
                    FROM checkpoint_blobs
                    WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                    """,
                    (thread_id, checkpoint_ns, channel, str(ver)),
                ).fetchone()
                if row is None or row["type"] == "empty":
                    continue
                result[channel] = self.serde.loads_typed((row["type"], row["blob"]))
        return result

    def _load_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
    ) -> list[tuple[str, str, Any]]:
        with self.db._lock:
            rows = self.db._conn.execute(
                """
                SELECT task_id, idx, channel, type, blob, task_path
                FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            ).fetchall()
        ordered = sorted(
            rows,
            key=lambda r: writes_sort_key(r["task_path"] or "", r["task_id"], r["idx"]),
        )
        return [
            (r["task_id"], r["channel"], self.serde.loads_typed((r["type"], r["blob"])))
            for r in ordered
        ]

    def _row_to_tuple(self, row: sqlite3.Row) -> CheckpointTuple:
        thread_id = row["thread_id"]
        checkpoint_ns = row["checkpoint_ns"]
        checkpoint_id = row["checkpoint_id"]
        parent_id = row["parent_checkpoint_id"]
        checkpoint_data: Checkpoint = self.serde.loads_typed(
            (row["type"] or "msgpack", row["checkpoint"])
        )
        metadata_data: CheckpointMetadata = self.serde.loads_typed(
            (row["metadata_type"] or "msgpack", row["metadata"])
        )

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint={
                **checkpoint_data,
                "channel_values": self._load_blobs(
                    thread_id,
                    checkpoint_ns,
                    checkpoint_data["channel_versions"],
                ),
            },
            metadata=metadata_data,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=self._load_writes(thread_id, checkpoint_ns, checkpoint_id),
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)
        with self.db._lock:
            if checkpoint_id:
                row = self.db._conn.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self.db._conn.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()
        if row is None:
            return None
        return self._row_to_tuple(row)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []
        if config:
            clauses.append("thread_id = ?")
            params.append(config["configurable"]["thread_id"])
            if "checkpoint_ns" in config["configurable"]:
                clauses.append("checkpoint_ns = ?")
                params.append(config["configurable"]["checkpoint_ns"])
            if cp_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cp_id)
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.db._lock:
            rows = self.db._conn.execute(
                f"SELECT * FROM checkpoints {where_sql} ORDER BY checkpoint_id DESC",
                params,
            ).fetchall()

        remaining = limit
        for row in rows:
            tup = self._row_to_tuple(row)
            if filter and not all(
                tup.metadata.get(k) == v for k, v in filter.items()
            ):
                continue
            if remaining is not None:
                if remaining <= 0:
                    break
                remaining -= 1
            yield tup

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_bytes = self.serde.dumps_typed(c)
        meta_type, meta_bytes = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        parent_id = config["configurable"].get("checkpoint_id")

        with self.db._lock:
            for channel, ver in new_versions.items():
                if channel in values:
                    blob_type, blob_bytes = self.serde.dumps_typed(values[channel])
                else:
                    blob_type, blob_bytes = ("empty", b"")
                self.db._conn.execute(
                    """
                    INSERT OR REPLACE INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (thread_id, checkpoint_ns, channel, str(ver), blob_type, blob_bytes),
                )

            self.db._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_id,
                    cp_type,
                    cp_bytes,
                    meta_type,
                    meta_bytes,
                ),
            )
            self.db._conn.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]

        with self.db._lock:
            for idx, (channel, value) in enumerate(writes):
                mapped_idx = WRITES_IDX_MAP.get(channel, idx)
                val_type, val_bytes = self.serde.dumps_typed(value)
                stmt = (
                    "INSERT OR IGNORE" if mapped_idx >= 0 else "INSERT OR REPLACE"
                )
                self.db._conn.execute(
                    f"""
                    {stmt} INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob, task_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        mapped_idx,
                        channel,
                        val_type,
                        val_bytes,
                        task_path,
                    ),
                )
            self.db._conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        with self.db._lock:
            self.db._conn.execute(
                "DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,)
            )
            self.db._conn.execute(
                "DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,)
            )
            self.db._conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
            )
            self.db._conn.commit()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"


# ------------------------------------------------------------------
# Shared database registry & context override
# ------------------------------------------------------------------

_DB_LOCK = threading.RLock()
_DB_INSTANCES: dict[str, BookingDatabase] = {}
_ACTIVE_DB: ContextVar[BookingDatabase | None] = ContextVar("active_booking_db", default=None)


def get_database(db_path: str | Path | None = None) -> BookingDatabase:
    """Return the active context BookingDatabase, or a cached instance for db_path."""
    if db_path is None:
        ctx_db = _ACTIVE_DB.get()
        if ctx_db is not None:
            return ctx_db

    raw_path = str(db_path) if db_path is not None else get_default_db_path()
    key = (
        ":memory:"
        if raw_path == ":memory:"
        else str(Path(raw_path).expanduser().resolve())
    )
    with _DB_LOCK:
        existing = _DB_INSTANCES.get(key)
        if existing is None:
            existing = BookingDatabase(db_path=raw_path)
            _DB_INSTANCES[key] = existing
        return existing


@contextmanager
def use_database(db: BookingDatabase) -> Iterator[BookingDatabase]:
    """Temporarily bind a BookingDatabase instance to the current context."""
    token = _ACTIVE_DB.set(db)
    try:
        yield db
    finally:
        _ACTIVE_DB.reset(token)


def reset_database_cache() -> None:
    """Close and clear cached BookingDatabase instances (primarily for tests)."""
    with _DB_LOCK:
        for db in _DB_INSTANCES.values():
            db.close()
        _DB_INSTANCES.clear()

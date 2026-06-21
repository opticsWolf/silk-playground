# chat_db.py
"""SQLite chat log with message-tree branching.

Every message is a node in a tree via ``parent_message_id``.  A
"conversation" is just a container (folder) for one message tree.
A linear chat is a root→leaf path; branching happens when multiple
messages share the same parent.

Schema:
  conversations : id, name, created_at
  messages      : id, conversation_id, parent_message_id, role, content, timestamp
  message_stats : message_id, input_tokens, output_tokens, tps, finish_reason
"""
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from config import BASE_DIR

CHAT_DB_PATH = Path(BASE_DIR) / "chat_log.db"


class ChatDB:
    """SQLite database for storing conversations as message trees."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(CHAT_DB_PATH)
        self._conn: sqlite3.Connection | None = None
        self._ensure_tables()

    def _ensure_tables(self):
        """Create tables if they don't exist.

        Note: the conversations table no longer carries ``parent_id``.
        Branching is handled entirely by ``parent_message_id`` in
        the messages table.  Existing dbs with the old schema will be
        dropped and recreated (data is lost — this is a playground).
        """
        conn = self._connect()
        conn.executescript("""
            DROP TABLE IF EXISTS message_stats;
            DROP TABLE IF EXISTS messages;
            DROP TABLE IF EXISTS conversations;

            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                parent_message_id INTEGER,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                FOREIGN KEY (parent_message_id) REFERENCES messages(id)
            );

            CREATE TABLE message_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER UNIQUE NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                tps REAL,
                finish_reason TEXT,
                FOREIGN KEY (message_id) REFERENCES messages(id)
            );
        """)
        conn.commit()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def close(self):
        """Close the database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Conversation operations ──────────────────────────────────────────

    def create_conversation(self, name: str) -> int:
        """Create a new conversation (a container for a message tree)."""
        conn = self._connect()
        cursor = conn.execute(
            "INSERT INTO conversations (name, created_at) VALUES (?, ?)",
            (name, datetime.now().isoformat()),
        )
        conn.commit()
        return cursor.lastrowid

    def get_conversation(self, conv_id: int) -> dict | None:
        """Get a single conversation by ID."""
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conv_id,)
        ).fetchone()
        return dict(row) if row else None

    def rename_conversation(self, conv_id: int, name: str):
        """Rename an existing conversation."""
        conn = self._connect()
        conn.execute("UPDATE conversations SET name = ? WHERE id = ?", (name, conv_id))
        conn.commit()

    def list_conversations(self) -> list[dict]:
        """List all conversations, ordered by creation time."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY created_at"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation_tree(self) -> list[dict]:
        """Get all conversations as a flat list (UI builds tree)."""
        return self.list_conversations()

    def delete_conversation(self, conv_id: int):
        """Delete a conversation and all its messages and stats."""
        conn = self._connect()
        conn.execute("DELETE FROM message_stats WHERE message_id IN (SELECT id FROM messages WHERE conversation_id = ?)", (conv_id,))
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        conn.commit()

    # ── Message operations ───────────────────────────────────────────────

    def add_message(self, conversation_id: int, role: str, content: str,
                    parent_message_id: int | None = None) -> int:
        """Add a message to a conversation. Returns the message ID."""
        conn = self._connect()
        cursor = conn.execute(
            """INSERT INTO messages (conversation_id, parent_message_id, role, content, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, parent_message_id, role, content, datetime.now().isoformat()),
        )
        conn.commit()
        return cursor.lastrowid

    def get_messages(self, conversation_id: int) -> list[dict]:
        """Get all messages for a conversation, ordered by timestamp."""
        conn = self._connect()
        rows = conn.execute(
            """SELECT m.*, ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
               FROM messages m
               LEFT JOIN message_stats ms ON m.id = ms.message_id
               WHERE m.conversation_id = ?
               ORDER BY m.timestamp, m.id""",
            (conversation_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_message_tree(self, conversation_id: int) -> list[dict]:
        """Get all messages for a conversation (caller builds the tree)."""
        return self.get_messages(conversation_id)

    # ── Path loading (recursive CTE) ────────────────────────────────────

    def load_conversation_path(self, target_message_id: int) -> list[dict]:
        """Load the linear history from root down to *target_message_id*.

        Uses a recursive CTE to walk ``parent_message_id`` backwards from
        the target node to the root, then returns the path in chronological
        order.
        """
        conn = self._connect()
        rows = conn.execute("""
            WITH RECURSIVE message_path AS (
                SELECT m.id, m.conversation_id, m.parent_message_id,
                       m.role, m.content, m.timestamp,
                       ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
                FROM messages m
                LEFT JOIN message_stats ms ON m.id = ms.message_id
                WHERE m.id = ?

                UNION ALL

                SELECT m.id, m.conversation_id, m.parent_message_id,
                       m.role, m.content, m.timestamp,
                       ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
                FROM messages m
                LEFT JOIN message_stats ms ON m.id = ms.message_id
                INNER JOIN message_path mp ON m.id = mp.parent_message_id
            )
            SELECT * FROM message_path ORDER BY timestamp ASC, id ASC
        """, (target_message_id,)).fetchall()

        return [dict(r) for r in rows]

    def find_leaf_message(self, conversation_id: int) -> int | None:
        """Return the id of the leaf (latest) message in a conversation tree,
        or ``None`` if the conversation has no messages."""
        conn = self._connect()
        row = conn.execute("""
            SELECT m.id FROM messages m
            WHERE m.conversation_id = ?
              AND m.id NOT IN (SELECT DISTINCT parent_message_id FROM messages WHERE parent_message_id IS NOT NULL)
            ORDER BY m.timestamp DESC, m.id DESC
            LIMIT 1
        """, (conversation_id,)).fetchone()
        return row[0] if row else None

    # ── Metadata operations ──────────────────────────────────────────────

    def add_message_stats(self, message_id: int, input_tokens: int | None = None,
                          output_tokens: int | None = None, tps: float | None = None,
                          finish_reason: str | None = None):
        """Add or update stats for a message."""
        conn = self._connect()
        conn.execute(
            """INSERT INTO message_stats (message_id, input_tokens, output_tokens, tps, finish_reason)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(message_id) DO UPDATE SET
                   input_tokens = COALESCE(excluded.input_tokens, message_stats.input_tokens),
                   output_tokens = COALESCE(excluded.output_tokens, message_stats.output_tokens),
                   tps = COALESCE(excluded.tps, message_stats.tps),
                   finish_reason = COALESCE(excluded.finish_reason, message_stats.finish_reason)""",
            (message_id, input_tokens, output_tokens, tps, finish_reason),
        )
        conn.commit()

    def get_message_stats(self, message_id: int) -> dict | None:
        """Get stats for a specific message."""
        conn = self._connect()
        row = conn.execute(
            "SELECT * FROM message_stats WHERE message_id = ?", (message_id,)
        ).fetchone()
        return dict(row) if row else None

    # ── Integration with ChatEngine ──────────────────────────────────────

    def load_conversation(self, conversation_id: int) -> list[dict]:
        """Load a conversation from the database and return as history format.

        Loads the full path to the leaf (latest) message.
        """
        leaf_id = self.find_leaf_message(conversation_id)
        if leaf_id is None:
            return []
        messages = self.load_conversation_path(leaf_id)
        history = []
        for msg in messages:
            history.append({
                "role": msg["role"],
                "content": msg["content"],
                "timestamp": msg["timestamp"],
                "tokens": msg.get("output_tokens"),
                "tokens_per_sec": msg.get("tps"),
                "finish_reason": msg.get("finish_reason"),
            })
        return history

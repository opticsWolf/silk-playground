# chat_db.py
"""SQLite chat log with message-tree branching.

Every message is a node in a tree via ``parent_message_id``.  A
"conversation" is just a container (folder) for one message tree.
A linear chat is a root->leaf path; branching happens when several
messages share the same parent (e.g. a regeneration forks a sibling).

Schema:
  conversations : id, name, created_at
  messages      : id, conversation_id, parent_message_id, role, content, timestamp
  message_stats : message_id, input_tokens, output_tokens, tps, finish_reason

The database is shared between the GUI thread (reads, when browsing the tree)
and the generation worker thread (writes, when a turn finishes), so every
operation is guarded by a re-entrant lock and the connection is opened in
WAL mode with ``check_same_thread=False``.  Tables are created with
``IF NOT EXISTS`` -- an existing log is **never** dropped.

Branching helpers (added for the tree dock)
-------------------------------------------
* ``get_children``        - direct children of a node (the fork candidates)
* ``count_messages``      - total nodes in a conversation
* ``count_branches``      - number of leaves == number of distinct branches
* ``branch_layout``       - the whole tree resolved into UI-ready rows with a
                            stable ``branch_index`` per node, computed in one
                            pass so the dock does not have to re-derive it.
"""
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from config import BASE_DIR

CHAT_DB_PATH = Path(BASE_DIR) / "chat_log.db"


class ChatDB:
    """Thread-safe SQLite database for storing conversations as message trees."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(CHAT_DB_PATH)
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._ensure_tables()

    # ── Connection / schema ──────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            # Better read/write concurrency between the UI and worker threads.
            try:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA foreign_keys=ON;")
                self._conn.execute("PRAGMA busy_timeout=5000;")
            except sqlite3.Error:
                pass
        return self._conn

    def _ensure_tables(self):
        """Create tables if they don't already exist (existing data is kept)."""
        with self._lock:
            conn = self._connect()
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    parent_message_id INTEGER,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id),
                    FOREIGN KEY (parent_message_id) REFERENCES messages(id)
                );

                CREATE TABLE IF NOT EXISTS message_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER UNIQUE NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    tps REAL,
                    finish_reason TEXT,
                    FOREIGN KEY (message_id) REFERENCES messages(id)
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv
                    ON messages(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_messages_parent
                    ON messages(parent_message_id);
            """)
            conn.commit()

    def close(self):
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None

    # ── Conversation operations ──────────────────────────────────────────

    def create_conversation(self, name: str) -> int:
        with self._lock:
            conn = self._connect()
            cur = conn.execute(
                "INSERT INTO conversations (name, created_at) VALUES (?, ?)",
                (name, datetime.now().isoformat()),
            )
            conn.commit()
            return cur.lastrowid

    def get_conversation(self, conv_id: int) -> dict | None:
        with self._lock:
            row = self._connect().execute(
                "SELECT * FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            return dict(row) if row else None

    def rename_conversation(self, conv_id: int, name: str):
        with self._lock:
            conn = self._connect()
            conn.execute("UPDATE conversations SET name = ? WHERE id = ?", (name, conv_id))
            conn.commit()

    def list_conversations(self) -> list[dict]:
        with self._lock:
            rows = self._connect().execute(
                "SELECT * FROM conversations ORDER BY created_at"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation_tree(self) -> list[dict]:
        return self.list_conversations()

    def delete_conversation(self, conv_id: int):
        with self._lock:
            conn = self._connect()
            conn.execute(
                "DELETE FROM message_stats WHERE message_id IN "
                "(SELECT id FROM messages WHERE conversation_id = ?)", (conv_id,))
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            conn.commit()

    def is_conversation_empty(self, conv_id: int) -> bool:
        """True if the conversation has no messages (used to prune abandoned ones)."""
        with self._lock:
            row = self._connect().execute(
                "SELECT 1 FROM messages WHERE conversation_id = ? LIMIT 1", (conv_id,)
            ).fetchone()
            return row is None

    # ── Message operations ───────────────────────────────────────────────

    def add_message(self, conversation_id: int, role: str, content: str,
                    parent_message_id: int | None = None) -> int:
        with self._lock:
            conn = self._connect()
            cur = conn.execute(
                """INSERT INTO messages
                   (conversation_id, parent_message_id, role, content, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                (conversation_id, parent_message_id, role, content,
                 datetime.now().isoformat()),
            )
            conn.commit()
            return cur.lastrowid

    def get_message(self, message_id: int) -> dict | None:
        with self._lock:
            row = self._connect().execute(
                "SELECT * FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_parent_message_id(self, message_id: int) -> int | None:
        msg = self.get_message(message_id)
        return msg["parent_message_id"] if msg else None

    def get_children(self, message_id: int | None, conversation_id: int | None = None) -> list[dict]:
        """Direct children of *message_id* (or the roots when ``message_id`` is None).

        When asking for roots (``message_id is None``) a ``conversation_id`` must
        be supplied so we don't mix trees from different conversations.
        """
        with self._lock:
            conn = self._connect()
            if message_id is None:
                rows = conn.execute(
                    """SELECT m.*, ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
                       FROM messages m
                       LEFT JOIN message_stats ms ON m.id = ms.message_id
                       WHERE m.parent_message_id IS NULL AND m.conversation_id = ?
                       ORDER BY m.id""",
                    (conversation_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT m.*, ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
                       FROM messages m
                       LEFT JOIN message_stats ms ON m.id = ms.message_id
                       WHERE m.parent_message_id = ?
                       ORDER BY m.id""",
                    (message_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_messages(self, conversation_id: int) -> list[dict]:
        with self._lock:
            rows = self._connect().execute(
                """SELECT m.*, ms.input_tokens, ms.output_tokens, ms.tps, ms.finish_reason
                   FROM messages m
                   LEFT JOIN message_stats ms ON m.id = ms.message_id
                   WHERE m.conversation_id = ?
                   ORDER BY m.timestamp, m.id""",
                (conversation_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_message_tree(self, conversation_id: int) -> list[dict]:
        return self.get_messages(conversation_id)

    # ── Counting / branch shape ──────────────────────────────────────────

    def count_messages(self, conversation_id: int) -> int:
        with self._lock:
            row = self._connect().execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return int(row[0]) if row else 0

    def count_branches(self, conversation_id: int) -> int:
        """Number of leaves == number of distinct root->leaf branches.

        A conversation with no forks has exactly one leaf (one branch).
        """
        with self._lock:
            row = self._connect().execute(
                """SELECT COUNT(*) FROM messages m
                   WHERE m.conversation_id = ?
                     AND m.id NOT IN (
                         SELECT DISTINCT parent_message_id FROM messages
                         WHERE parent_message_id IS NOT NULL
                           AND conversation_id = ?)""",
                (conversation_id, conversation_id),
            ).fetchone()
            return int(row[0]) if row else 0

    def branch_layout(self, conversation_id: int) -> list[dict]:
        """Resolve a conversation's tree into UI-ready rows in one pass.

        Returns a flat list of dicts (one per message) in display order. Each
        row carries the original message fields plus:

          depth          - UI nesting depth (linear continuations keep the same
                           depth; each fork increases it by one)
          branch_index   - a stable integer id for the branch the node lives on.
                           The main spine is 0; every fork mints a new index.
          is_branch_point- True when this node has more than one child (the
                           place where alternatives diverge)
          child_count    - number of direct children
          ui_parent_id   - id of the node this row should nest under in the tree
                           widget, or None for a top-level (conversation child)

        The traversal mirrors the dock's own "linear runs stay flat, forks
        nest" rule, but lives here so storage and presentation agree on the
        branch numbering.
        """
        messages = self.get_messages(conversation_id)
        if not messages:
            return []

        lookup = {m["id"]: m for m in messages}
        children: dict[int | None, list[int]] = {}
        for m in messages:
            children.setdefault(m.get("parent_message_id"), []).append(m["id"])
        for pid in children:
            children[pid].sort()

        rows: list[dict] = []
        counter = {"next": 0}  # mutable closure cell for the branch id generator

        def walk(msg_id, depth, branch_index, ui_parent_id):
            msg = lookup[msg_id]
            child_ids = children.get(msg_id, [])
            row = dict(msg)
            row["depth"] = depth
            row["branch_index"] = branch_index
            row["is_branch_point"] = len(child_ids) > 1
            row["child_count"] = len(child_ids)
            row["ui_parent_id"] = ui_parent_id
            rows.append(row)

            if not child_ids:
                return
            # First child continues this branch at the same depth/level.
            walk(child_ids[0], depth, branch_index, ui_parent_id)
            # Extra children fork: new branch id, nested under this node.
            for fork_id in child_ids[1:]:
                counter["next"] += 1
                walk(fork_id, depth + 1, counter["next"], msg_id)

        root_ids = children.get(None, [])
        # Roots whose parent simply isn't in this conversation also count.
        root_ids += [
            m["id"] for m in messages
            if m.get("parent_message_id") is not None
            and m.get("parent_message_id") not in lookup
        ]
        root_ids = sorted(set(root_ids))
        for rid in root_ids:
            walk(rid, 0, 0, None)
        return rows

    # ── Path loading (recursive CTE) ────────────────────────────────────

    def load_conversation_path(self, target_message_id: int) -> list[dict]:
        """Load the linear history from root down to *target_message_id*."""
        with self._lock:
            rows = self._connect().execute("""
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
        """Id of the latest leaf message in a conversation tree, or None."""
        with self._lock:
            row = self._connect().execute("""
                SELECT m.id FROM messages m
                WHERE m.conversation_id = ?
                  AND m.id NOT IN (
                      SELECT DISTINCT parent_message_id FROM messages
                      WHERE parent_message_id IS NOT NULL)
                ORDER BY m.timestamp DESC, m.id DESC
                LIMIT 1
            """, (conversation_id,)).fetchone()
            return row[0] if row else None

    # ── Stats operations ─────────────────────────────────────────────────

    def add_message_stats(self, message_id: int, input_tokens: int | None = None,
                          output_tokens: int | None = None, tps: float | None = None,
                          finish_reason: str | None = None):
        with self._lock:
            conn = self._connect()
            conn.execute(
                """INSERT INTO message_stats
                   (message_id, input_tokens, output_tokens, tps, finish_reason)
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
        with self._lock:
            row = self._connect().execute(
                "SELECT * FROM message_stats WHERE message_id = ?", (message_id,)
            ).fetchone()
            return dict(row) if row else None

    # ── Integration with ChatEngine ──────────────────────────────────────

    def load_history_path(self, message_id: int) -> list[dict]:
        """Load the path from root to *message_id* as engine-history dicts."""
        messages = self.load_conversation_path(message_id)
        history = []
        for msg in messages:
            history.append({
                "role": msg["role"],
                "content": msg["content"],
                "timestamp": msg["timestamp"],
                "tokens": msg.get("output_tokens"),
                "tokens_per_sec": msg.get("tps"),
                "finish_reason": msg.get("finish_reason"),
                # Tree identity is preserved so the UI can map a loaded turn
                # straight back to its node.
                "message_id": msg.get("id"),
                "conversation_id": msg.get("conversation_id"),
            })
        return history

    def load_conversation(self, conversation_id: int) -> list[dict]:
        """Load a conversation as engine-history dicts (path to the latest leaf)."""
        leaf_id = self.find_leaf_message(conversation_id)
        if leaf_id is None:
            return []
        return self.load_history_path(leaf_id)

# chat_log_dock.py
"""Right-side dock: tree view for browsing conversations and their message trees.

Shows all saved conversations (flat list).  Each conversation expands to show
its messages as a nested tree driven by ``parent_message_id``.

Double-clicking a conversation loads the path to its latest (leaf) message.
Double-clicking a message loads the path from root to that message, and the
next reply will branch from that point.
"""
from datetime import datetime

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QPushButton, QHBoxLayout, QMessageBox, QMenu,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from chat_db import ChatDB

# Message role display names and colors
USER_DISPLAY = "\U0001f991 You"
ASSISTANT_DISPLAY = "\U0001f916 Assistant"
SYSTEM_DISPLAY = "\u2699\ufe0f System"
USER_COLOR = "#2d7dd2"
ASSISTANT_COLOR = "#3aa657"
SYSTEM_COLOR = "#8a8f98"


class ChatLogDock(QWidget):
    """Tree view widget for browsing and loading conversations with message trees."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.chat_db = ChatDB()
        self.current_conversation_id = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Header
        header = QHBoxLayout()
        header.addWidget(QLabel("<b>Conversation Log</b>"))
        self.new_btn = QPushButton("+")
        self.new_btn.setFixedSize(28, 28)
        self.new_btn.setToolTip("New conversation")
        self.new_btn.clicked.connect(self._create_new_conversation)
        header.addWidget(self.new_btn, alignment=Qt.AlignRight)
        layout.addLayout(header)

        # Tree view
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.tree, 1)

        # Action buttons
        btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load Selected")
        self.load_btn.clicked.connect(self._load_selected)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_layout.addWidget(self.load_btn)
        btn_layout.addWidget(self.delete_btn)
        layout.addLayout(btn_layout)

        self._populate_tree()

    # ── Timestamp formatting ─────────────────────────────────────────────

    def _format_timestamp(self, ts_str: str) -> str:
        try:
            dt = datetime.fromisoformat(ts_str)
            return dt.strftime("%y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            return ""

    # ── Tree population ──────────────────────────────────────────────────

    def _populate_tree(self):
        """Populate the tree: conversations (flat) with nested message trees."""
        self.tree.clear()
        conversations = self.chat_db.list_conversations()

        for conv in sorted(conversations, key=lambda c: c["created_at"]):
            conv_item = self._create_conv_item(conv)
            self._add_message_tree(conv_item, conv["id"])
            self.tree.addTopLevelItem(conv_item)

    def _create_conv_item(self, conv: dict) -> QTreeWidgetItem:
        name = conv["name"] or f"Conversation {conv['id']}"
        created = self._format_timestamp(conv.get("created_at", ""))
        display = f"{name}  ({created})" if created else name
        item = QTreeWidgetItem([display])
        item.setData(0, Qt.UserRole, {"type": "conversation", "conv_id": conv["id"]})
        return item

    def _add_message_tree(self, parent_item: QTreeWidgetItem, conversation_id: int):
        """Build a flat-branch message tree under a conversation node.

        Linear sequences are flattened (first child continues on the same UI
        level).  Forks create a new nested sub-level inside the parent message.
        """
        messages = self.chat_db.get_message_tree(conversation_id)
        if not messages:
            return

        # 1. Build relationships
        msg_lookup = {msg["id"]: msg for msg in messages}
        children_map: dict[int, list[int]] = {}
        for msg in messages:
            pid = msg.get("parent_message_id")
            children_map.setdefault(pid, []).append(msg["id"])

        # Sort children by ID so the oldest branch is always the "main" branch
        for pid in children_map:
            children_map[pid].sort()

        # 2. Recursive UI builder — flat linear, nested forks
        def build_branch(ui_parent: QTreeWidgetItem, msg_id: int):
            msg = msg_lookup[msg_id]
            msg_item = self._create_message_item(msg)
            ui_parent.addChild(msg_item)

            child_ids = children_map.get(msg_id, [])
            if not child_ids:
                return

            # FLAT LEVEL: first child continues the linear path on same UI level
            build_branch(ui_parent, child_ids[0])

            # FORK LEVEL: additional children nest inside the parent message
            for fork_id in child_ids[1:]:
                build_branch(msg_item, fork_id)

        # 3. Start from root messages (no parent in this conversation)
        root_ids = [
            mid for mid in msg_lookup
            if msg_lookup[mid]["parent_message_id"] not in msg_lookup
        ]
        root_ids.sort()
        for root_id in root_ids:
            build_branch(parent_item, root_id)

    def _create_message_item(self, msg: dict) -> QTreeWidgetItem:
        role = msg["role"]
        if role == "user":
            icon = USER_DISPLAY
            color = USER_COLOR
        elif role == "assistant":
            icon = ASSISTANT_DISPLAY
            color = ASSISTANT_COLOR
        else:
            icon = SYSTEM_DISPLAY
            color = SYSTEM_COLOR

        ts = self._format_timestamp(msg.get("timestamp", ""))
        content = msg.get("content", "")
        preview = (content[:197] + "...") if len(content) > 200 else content

        # Stats
        stats_parts = []
        if msg.get("input_tokens") is not None:
            stats_parts.append(f"{msg['input_tokens']} in")
        if msg.get("output_tokens") is not None:
            stats_parts.append(f"{msg['output_tokens']} out")
        if msg.get("tps") is not None:
            stats_parts.append(f"{msg['tps']:.1f} tok/s")
        stats_str = f"  [{', '.join(stats_parts)}]" if stats_parts else ""

        display = f"{icon}  {ts}  \u2500  {preview}{stats_str}"

        item = QTreeWidgetItem([display])
        item.setData(0, Qt.UserRole, {
            "type": "message",
            "message_id": msg["id"],
            "conversation_id": msg["conversation_id"],
            "role": role,
            "content": content,
        })
        item.setForeground(0, QColor(color))
        return item

    # ── Event handlers ───────────────────────────────────────────────────

    def _on_item_double_clicked(self, item: QTreeWidgetItem):
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return

        if tag["type"] == "conversation":
            self._load_conversation(tag["conv_id"])
        elif tag["type"] == "message":
            self._load_path_to_message(tag["conversation_id"], tag["message_id"])

    def _on_context_menu(self, pos):
        item = self.tree.itemAt(pos)
        if not item:
            return

        menu = QMenu()
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return

        if tag["type"] == "conversation":
            load_action = menu.addAction("Load")
            load_action.triggered.connect(lambda: self._load_conversation(tag["conv_id"]))
            menu.addSeparator()
            delete_action = menu.addAction("Delete")
            delete_action.triggered.connect(lambda: self._delete_conversation(tag["conv_id"]))
        elif tag["type"] == "message":
            load_action = menu.addAction("Load path to here")
            load_action.triggered.connect(
                lambda: self._load_path_to_message(tag["conversation_id"], tag["message_id"])
            )
            menu.addSeparator()
            copy_action = menu.addAction("Copy content")
            copy_action.triggered.connect(lambda: self._copy_message_content(tag["content"]))

        menu.exec_(self.tree.mapToGlobal(pos))

    def _copy_message_content(self, content: str):
        from PySide6.QtGui import QClipboard
        app = self.window().application()
        app.clipboard().setText(content)

    # ── Actions ──────────────────────────────────────────────────────────

    def _create_new_conversation(self):
        name = f"Conversation {datetime.now().strftime('%H:%M')}"
        conv_id = self.chat_db.create_conversation(name)
        self._populate_tree()
        self._load_conversation(conv_id)

    def _delete_conversation(self, conv_id: int):
        reply = QMessageBox.question(
            self, "Delete Conversation",
            "Delete this conversation and all its messages?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.chat_db.delete_conversation(conv_id)
            if self.current_conversation_id == conv_id:
                self.current_conversation_id = None
            self._populate_tree()

    def _load_selected(self):
        current = self.tree.currentItem()
        if not current:
            return
        tag = current.data(0, Qt.UserRole)
        if not tag:
            return
        if tag["type"] == "conversation":
            self._load_conversation(tag["conv_id"])
        elif tag["type"] == "message":
            self._load_path_to_message(tag["conversation_id"], tag["message_id"])

    def _delete_selected(self):
        current = self.tree.currentItem()
        if not current:
            return
        tag = current.data(0, Qt.UserRole)
        if not tag or tag["type"] != "conversation":
            return
        self._delete_conversation(tag["conv_id"])

    # ── Loading into the engine ──────────────────────────────────────────

    def _get_main_window(self):
        parent = self.parent()
        while parent and not hasattr(parent, "engine"):
            parent = parent.parent()
        return parent

    def _load_conversation(self, conv_id: int):
        """Load the full path to the latest message in a conversation."""
        conv = self.chat_db.get_conversation(conv_id)
        if not conv:
            return

        self.current_conversation_id = conv_id
        mw = self._get_main_window()
        if not mw or not hasattr(mw, "engine"):
            return

        history = self.chat_db.load_conversation(conv_id)
        mw.engine.history = history
        mw.engine.current_conversation_id = conv_id

        # Update parent pointer to last message (or None if empty)
        if history:
            # Find the last message's DB id
            all_msgs = self.chat_db.get_messages(conv_id)
            leaf_id = self.chat_db.find_leaf_message(conv_id)
            mw.engine.current_parent_message_id = leaf_id
        else:
            mw.engine.current_parent_message_id = None

        # Refresh UI
        mw.transcript.clear()
        mw._rebuild_transcript_from_history()
        self._populate_tree()
        mw._update_buttons()

        if hasattr(mw, "statusBar"):
            mw.statusBar().showMessage(f"Loaded: {conv['name']}", 3000)

    def _load_path_to_message(self, conv_id: int, message_id: int):
        """Load the path from root to a specific message.

        The next reply will branch from that message.
        """
        conv = self.chat_db.get_conversation(conv_id)
        if not conv:
            return

        self.current_conversation_id = conv_id
        mw = self._get_main_window()
        if not mw or not hasattr(mw, "engine"):
            return

        # Use engine's path loader (sets parent pointer automatically)
        mw.engine.load_history_path(message_id)

        # Refresh UI
        mw.transcript.clear()
        mw._rebuild_transcript_from_history()
        self._populate_tree()
        mw._update_buttons()

        if hasattr(mw, "statusBar"):
            mw.statusBar().showMessage(
                f"Loaded path to message · next reply branches from here", 5000
            )

    # ── Public helpers ───────────────────────────────────────────────────

    def clear(self):
        self.tree.clear()

    def update_history(self, engine):
        """Rebuild the tree after a new exchange was saved."""
        self._populate_tree()

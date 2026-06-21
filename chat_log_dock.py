# chat_log_dock.py
"""Right-side dock: tree view for browsing conversations and their message trees.

Shows all saved conversations (flat list).  Each conversation expands to show
its messages as a nested tree driven by ``parent_message_id``.  Every message
node carries a child node holding its *full* text, so a long reply can be read
in place by expanding it.

Refreshing the tree preserves the current expansion, selection and scroll
position, so saving a new turn never collapses what you were looking at.
"""
from datetime import datetime

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QPushButton, QHBoxLayout, QMessageBox, QMenu, QApplication,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from chat_db import ChatDB

USER_DISPLAY = "\U0001f991 You"
ASSISTANT_DISPLAY = "\U0001f916 Assistant"
SYSTEM_DISPLAY = "\u2699\ufe0f System"
USER_COLOR = "#2d7dd2"
ASSISTANT_COLOR = "#3aa657"
SYSTEM_COLOR = "#8a8f98"
CONTENT_COLOR = "#555555"


class ChatLogDock(QWidget):
    """Tree view widget for browsing and loading conversations with message trees."""

    def __init__(self, parent=None, chat_db: ChatDB | None = None):
        super().__init__(parent)
        self.chat_db = chat_db or ChatDB()
        self.current_conversation_id = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        header = QHBoxLayout()
        header.addWidget(QLabel("<b>Conversation Log</b>"))
        self.new_btn = QPushButton("+")
        self.new_btn.setFixedSize(28, 28)
        self.new_btn.setToolTip("New conversation")
        self.new_btn.clicked.connect(self._create_new_conversation)
        header.addWidget(self.new_btn, alignment=Qt.AlignRight)
        layout.addLayout(header)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setWordWrap(True)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        layout.addWidget(self.tree, 1)

        btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load Selected")
        self.load_btn.clicked.connect(self._load_selected)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.clicked.connect(self._delete_selected)
        btn_layout.addWidget(self.load_btn)
        btn_layout.addWidget(self.delete_btn)
        layout.addLayout(btn_layout)

        self._populate_tree(preserve=False)

    # ── Timestamp formatting ─────────────────────────────────────────────

    def _format_timestamp(self, ts_str: str) -> str:
        try:
            return datetime.fromisoformat(ts_str).strftime("%y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            return ""

    # ── Expansion / selection state preservation ─────────────────────────

    @staticmethod
    def _item_key(tag):
        """Stable identity for an item across rebuilds (or None)."""
        if not tag:
            return None
        t = tag.get("type")
        if t == "conversation":
            return ("conv", tag["conv_id"])
        if t == "message":
            return ("msg", tag["message_id"])
        if t == "content":
            return ("content", tag["message_id"])
        return None

    def _walk_items(self):
        def rec(item):
            yield item
            for i in range(item.childCount()):
                yield from rec(item.child(i))
        for i in range(self.tree.topLevelItemCount()):
            yield from rec(self.tree.topLevelItem(i))

    def _snapshot_state(self):
        expanded = set()
        for item in self._walk_items():
            if item.isExpanded():
                key = self._item_key(item.data(0, Qt.UserRole))
                if key:
                    expanded.add(key)
        cur = self.tree.currentItem()
        selected = self._item_key(cur.data(0, Qt.UserRole)) if cur else None
        scroll = self.tree.verticalScrollBar().value()
        return expanded, selected, scroll

    def _restore_state(self, expanded, selected, scroll):
        to_select = None
        for item in self._walk_items():
            key = self._item_key(item.data(0, Qt.UserRole))
            if key in expanded:
                item.setExpanded(True)
            if selected is not None and key == selected:
                to_select = item
        if to_select is not None:
            self.tree.setCurrentItem(to_select)
        self.tree.verticalScrollBar().setValue(scroll)

    # ── Tree population ──────────────────────────────────────────────────

    def _populate_tree(self, preserve=True):
        """Rebuild the tree, keeping expansion/selection/scroll by default."""
        expanded, selected, scroll = (
            self._snapshot_state() if preserve else (set(), None, 0))

        self.tree.clear()
        for conv in sorted(self.chat_db.list_conversations(), key=lambda c: c["created_at"]):
            conv_item = self._create_conv_item(conv)
            self._add_message_tree(conv_item, conv["id"])
            self.tree.addTopLevelItem(conv_item)

        if preserve:
            self._restore_state(expanded, selected, scroll)

    def _create_conv_item(self, conv: dict) -> QTreeWidgetItem:
        name = conv["name"] or f"Conversation {conv['id']}"
        # Keep the displayed name to a single tidy line.
        name = " ".join(str(name).split())
        if len(name) > 80:
            name = name[:79] + "…"
        created = self._format_timestamp(conv.get("created_at", ""))
        display = f"{name}  ({created})" if created else name
        item = QTreeWidgetItem([display])
        item.setData(0, Qt.UserRole, {"type": "conversation", "conv_id": conv["id"]})
        return item

    def _add_message_tree(self, parent_item: QTreeWidgetItem, conversation_id: int):
        """Build the message tree: linear runs stay flat, forks nest."""
        messages = self.chat_db.get_message_tree(conversation_id)
        if not messages:
            return

        msg_lookup = {msg["id"]: msg for msg in messages}
        children_map: dict[int, list[int]] = {}
        for msg in messages:
            children_map.setdefault(msg.get("parent_message_id"), []).append(msg["id"])
        for pid in children_map:
            children_map[pid].sort()

        def build_branch(ui_parent: QTreeWidgetItem, msg_id: int):
            msg = msg_lookup[msg_id]
            msg_item = self._create_message_item(msg)
            ui_parent.addChild(msg_item)
            self._add_full_content_child(msg_item, msg)  # full text, expandable

            child_ids = children_map.get(msg_id, [])
            if not child_ids:
                return
            build_branch(ui_parent, child_ids[0])         # linear continuation, same level
            for fork_id in child_ids[1:]:                 # forks nest inside this message
                build_branch(msg_item, fork_id)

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
            icon, color = USER_DISPLAY, USER_COLOR
        elif role == "assistant":
            icon, color = ASSISTANT_DISPLAY, ASSISTANT_COLOR
        else:
            icon, color = SYSTEM_DISPLAY, SYSTEM_COLOR

        ts = self._format_timestamp(msg.get("timestamp", ""))
        content = msg.get("content", "")
        preview = " ".join(content.split())
        preview = (preview[:117] + "…") if len(preview) > 120 else preview

        stats_parts = []
        if msg.get("input_tokens") is not None:
            stats_parts.append(f"{msg['input_tokens']} in")
        if msg.get("output_tokens") is not None:
            stats_parts.append(f"{msg['output_tokens']} out")
        if msg.get("tps") is not None:
            stats_parts.append(f"{msg['tps']:.1f} tok/s")
        stats_str = f"   [{', '.join(stats_parts)}]" if stats_parts else ""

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

    def _add_full_content_child(self, msg_item: QTreeWidgetItem, msg: dict):
        """Nest the message's full text as a readable child node."""
        content = msg.get("content", "") or "(empty)"
        child = QTreeWidgetItem([content])
        child.setData(0, Qt.UserRole, {
            "type": "content",
            "message_id": msg["id"],
            "content": msg.get("content", ""),
        })
        child.setForeground(0, QColor(CONTENT_COLOR))
        child.setToolTip(0, content)
        child.setFirstColumnSpanned(True)
        msg_item.addChild(child)

    # ── Focus helpers (after a new exchange) ─────────────────────────────

    def _find_item_by_key(self, key):
        for item in self._walk_items():
            if self._item_key(item.data(0, Qt.UserRole)) == key:
                return item
        return None

    def _focus_current(self, engine):
        """Expand to and select the active branch tip without collapsing anything."""
        tip_id = getattr(engine, "current_parent_message_id", None)
        target = self._find_item_by_key(("msg", tip_id)) if tip_id is not None else None
        if target is None:
            conv_id = getattr(engine, "current_conversation_id", None)
            target = self._find_item_by_key(("conv", conv_id)) if conv_id else None
        if target is None:
            return
        parent = target.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(target)
        self.tree.scrollToItem(target)

    # ── Event handlers ───────────────────────────────────────────────────

    def _on_item_double_clicked(self, item: QTreeWidgetItem):
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return
        if tag["type"] == "conversation":
            self._load_conversation(tag["conv_id"])
        elif tag["type"] == "message":
            self._load_path_to_message(tag["conversation_id"], tag["message_id"])
        # "content" nodes are read-only; double-click does nothing.

    def _on_context_menu(self, pos):
        item = self.tree.itemAt(pos)
        if not item:
            return
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return

        menu = QMenu()
        if tag["type"] == "conversation":
            menu.addAction("Load").triggered.connect(
                lambda: self._load_conversation(tag["conv_id"]))
            menu.addSeparator()
            menu.addAction("Delete").triggered.connect(
                lambda: self._delete_conversation(tag["conv_id"]))
        elif tag["type"] == "message":
            menu.addAction("Load path to here").triggered.connect(
                lambda: self._load_path_to_message(tag["conversation_id"], tag["message_id"]))
            menu.addSeparator()
            menu.addAction("Copy content").triggered.connect(
                lambda: self._copy_message_content(tag.get("content", "")))
        elif tag["type"] == "content":
            menu.addAction("Copy content").triggered.connect(
                lambda: self._copy_message_content(tag.get("content", "")))

        menu.exec(self.tree.mapToGlobal(pos))

    def _copy_message_content(self, content: str):
        QApplication.clipboard().setText(content or "")

    # ── Actions ──────────────────────────────────────────────────────────

    def _create_new_conversation(self):
        name = f"Conversation {datetime.now().strftime('%H:%M')}"
        conv_id = self.chat_db.create_conversation(name)
        self._populate_tree()
        self._load_conversation(conv_id)
        mw = self._get_main_window()
        if mw is not None:
            mw.engine._needs_title = True  # auto-title after its first exchange

    def _delete_conversation(self, conv_id: int):
        reply = QMessageBox.question(
            self, "Delete Conversation",
            "Delete this conversation and all its messages?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.chat_db.delete_conversation(conv_id)
            mw = self._get_main_window()
            if self.current_conversation_id == conv_id:
                self.current_conversation_id = None
            if mw is not None and getattr(mw.engine, "current_conversation_id", None) == conv_id:
                mw.engine.clear_history()
                mw.transcript.clear()
                mw._update_buttons()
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
        elif tag["type"] in ("message", "content"):
            self._load_path_to_message(tag["conversation_id"] if "conversation_id" in tag
                                       else self._conv_of_message(tag["message_id"]),
                                       tag["message_id"])

    def _conv_of_message(self, message_id):
        msg = self.chat_db.get_message(message_id)
        return msg["conversation_id"] if msg else None

    def _delete_selected(self):
        current = self.tree.currentItem()
        if not current:
            return
        tag = current.data(0, Qt.UserRole)
        if not tag or tag["type"] != "conversation":
            QMessageBox.information(
                self, "Delete", "Select a conversation (top-level item) to delete.")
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
        import sys
        print(f"[DEBUG dock] _load_conversation({conv_id})", file=sys.stderr)
        conv = self.chat_db.get_conversation(conv_id)
        if not conv:
            return
        self.current_conversation_id = conv_id
        mw = self._get_main_window()
        if not mw or not hasattr(mw, "engine"):
            return

        history = self.chat_db.load_conversation(conv_id)
        print(f"[DEBUG dock] loaded {len(history)} messages from DB", file=sys.stderr)
        mw.engine.history = history
        mw.engine.current_conversation_id = conv_id
        mw.engine.current_parent_message_id = self.chat_db.find_leaf_message(conv_id)
        mw.engine._needs_title = False  # existing conversation already named

        mw.transcript.clear()
        mw.transcript.rebuild_from_history(history)
        self._populate_tree()
        self._focus_current(mw.engine)
        mw._update_buttons()
        if hasattr(mw, "statusBar"):
            mw.statusBar().showMessage(f"Loaded: {conv['name'][:40]}", 3000)

    def _load_path_to_message(self, conv_id: int, message_id: int):
        """Load the path from root to a specific message (next reply branches here)."""
        conv = self.chat_db.get_conversation(conv_id) if conv_id else None
        mw = self._get_main_window()
        if not mw or not hasattr(mw, "engine"):
            return
        self.current_conversation_id = conv_id

        # Load the specific root→target path and set engine state
        history = self.chat_db.load_history_path(message_id)
        mw.engine.history = history
        mw.engine.current_conversation_id = conv_id
        mw.engine.current_parent_message_id = message_id
        mw.engine._needs_title = False

        mw.transcript.clear()
        mw.transcript.rebuild_from_history(history)
        self._populate_tree()
        self._focus_current(mw.engine)
        mw._update_buttons()
        if hasattr(mw, "statusBar"):
            mw.statusBar().showMessage(
                "Loaded path to message · next reply branches from here", 5000)

    # ── Public helpers ───────────────────────────────────────────────────

    def clear(self):
        self.tree.clear()

    def update_history(self, engine):
        """Rebuild after a new exchange, preserving state and focusing the tip."""
        self._populate_tree()
        self._focus_current(engine)

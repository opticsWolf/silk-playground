# chat_log_dock.py
"""Right-side dock: browse branching conversations as a colour-coded tree.

Layout
------
    +-----------------------------------------------+
    |  Conversation Log                        [+]  |
    +-----------------------------------------------+
    |  tree of conversations / message branches     |
    |  (each node shows ~3 lines of preview text,    |
    |   colour-tinted by which branch it lives on)   |
    +-----------------------------------------------+
    |  Preview    [ Selected message v ]            |
    |  full text of the selection, with code blocks  |
    |  syntax-highlighted                            |
    +-----------------------------------------------+
    |            [ Load Selected ] [ Delete ]        |
    +-----------------------------------------------+

Branching
---------
The tree is driven by ``parent_message_id``.  Linear runs stay flat; every
fork (a node with more than one child, e.g. a regeneration) nests its
alternative branches and mints a new branch colour.  ``ChatDB.branch_layout``
does the heavy lifting so storage and presentation agree on the numbering.

* Each message node carries a coloured **left accent bar** + a faint **full-row
  tint** in its branch colour, so a glance shows which turns belong together.
* Fork points get a ``branch`` badge announcing how many alternatives diverge.

Only ~3 lines of preview live in the tree; the **full text** of whatever is
selected is shown in the preview pane at the bottom, where the user can switch
between *just the selected message* and *the whole conversation path* leading
to it.  Code fences are syntax-highlighted there.

Refreshing the tree preserves expansion, selection and scroll position, so
saving a new turn never collapses what you were looking at.
"""
from datetime import datetime

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QTreeWidget, QTreeWidgetItem,
    QPushButton, QMessageBox, QMenu, QApplication, QStyledItemDelegate,
    QStyle, QSplitter, QTextEdit, QComboBox,
)
from PySide6.QtCore import Qt, QRect, QSize
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QTextCursor, QTextCharFormat, QTextBlockFormat,
)

from chat_db import ChatDB

# Code highlighting in the preview pane is optional; degrade gracefully.
try:
    from code_highlighter import CodeHighlighter
except Exception:  # pragma: no cover - missing optional dependency
    CodeHighlighter = None


# ── Roles ────────────────────────────────────────────────────────────────
USER_DISPLAY = "\U0001f991 You"
ASSISTANT_DISPLAY = "\U0001f916 Assistant"
SYSTEM_DISPLAY = "\u2699\ufe0f System"
USER_COLOR = "#2d7dd2"
ASSISTANT_COLOR = "#3aa657"
SYSTEM_COLOR = "#8a8f98"
MUTED_COLOR = "#8b8f98"

# ── Branch colours ─────────────────────────────────────────────────────────
# Branch 0 is the calm "spine"; every fork picks a vivid colour so alternatives
# pop out of the tree.
_SPINE_COLOR = "#5b6b7b"
_FORK_PALETTE = (
    "#e67e22", "#9b59b6", "#16a085", "#e84393",
    "#f1c40f", "#1abc9c", "#e74c3c", "#2d7dd2",
)
CONV_ACCENT = "#7a8290"          # left bar for conversation (folder) rows
CONV_ROW_TINT = QColor(128, 128, 128, 30)
FORK_BADGE_COLOR = "#e67e22"


def branch_color(index: int) -> QColor:
    if not index:
        return QColor(_SPINE_COLOR)
    return QColor(_FORK_PALETTE[(index - 1) % len(_FORK_PALETTE)])


def _role_style(role: str):
    if role == "user":
        return USER_DISPLAY, USER_COLOR
    if role == "assistant":
        return ASSISTANT_DISPLAY, ASSISTANT_COLOR
    return SYSTEM_DISPLAY, SYSTEM_COLOR


# ── Custom tree widget: full-row branch tint ───────────────────────────────

class BranchTreeWidget(QTreeWidget):
    """QTreeWidget that paints a faint full-row background in each node's
    branch colour, so a whole branch reads as one coloured stripe (the gutter
    included, which the per-item delegate cannot reach)."""

    def drawRow(self, painter, option, index):
        tag = index.data(Qt.UserRole) or {}
        selected = bool(option.state & QStyle.State_Selected)
        if not selected:
            t = tag.get("type")
            if t == "conversation":
                painter.fillRect(option.rect, CONV_ROW_TINT)
            elif t == "message":
                tint = branch_color(tag.get("branch_index", 0))
                tint.setAlpha(30)
                painter.fillRect(option.rect, tint)
        super().drawRow(painter, option, index)


# ── Custom delegate: colourful multi-line node rendering ────────────────────

class BranchItemDelegate(QStyledItemDelegate):
    """Renders each node as a coloured header line plus ~3 preview lines,
    with a branch-coloured accent bar and a fork badge at branch points."""

    PAD_TOP = 6
    PAD_BOTTOM = 6
    GAP = 3
    ACCENT_W = 4
    TEXT_GAP = 8           # space between accent bar and text
    MSG_PREVIEW_LINES = 3
    CONV_PREVIEW_LINES = 2

    def __init__(self, tree: QTreeWidget):
        super().__init__(tree)
        self.tree = tree
        base = tree.font()
        self.header_font = QFont(base)
        self.header_font.setBold(True)
        self.preview_font = QFont(base)
        self.preview_font.setPointSizeF(max(7.0, base.pointSizeF() - 1.0))
        self.badge_font = QFont(base)
        self.badge_font.setBold(True)
        self.badge_font.setPointSizeF(max(7.0, base.pointSizeF() - 1.0))
        self._hfm = QFontMetrics(self.header_font)
        self._pfm = QFontMetrics(self.preview_font)
        self._bfm = QFontMetrics(self.badge_font)

    # -- sizing ----------------------------------------------------------

    def sizeHint(self, option, index):
        tag = index.data(Qt.UserRole) or {}
        lines = (self.CONV_PREVIEW_LINES if tag.get("type") == "conversation"
                 else self.MSG_PREVIEW_LINES)
        h = (self.PAD_TOP + self._hfm.height() + self.GAP
             + lines * self._pfm.lineSpacing() + self.PAD_BOTTOM)
        return QSize(option.rect.width() if option.rect.width() > 0 else 240, h)

    # -- painting --------------------------------------------------------

    def paint(self, painter, option, index):
        tag = index.data(Qt.UserRole) or {}
        painter.save()
        rect = option.rect
        selected = bool(option.state & QStyle.State_Selected)

        if selected:
            painter.fillRect(rect, option.palette.highlight())

        # Accent bar (branch colour for messages, neutral for conversations)
        if tag.get("type") == "conversation":
            accent = QColor(CONV_ACCENT)
        else:
            accent = branch_color(tag.get("branch_index", 0))
        painter.fillRect(
            QRect(rect.left() + 3, rect.top() + 4,
                  self.ACCENT_W, rect.height() - 8),
            accent,
        )

        text_x = rect.left() + 3 + self.ACCENT_W + self.TEXT_GAP
        text_w = max(20, rect.right() - text_x - 8)
        y = rect.top() + self.PAD_TOP

        text_color = (option.palette.highlightedText().color()
                      if selected else None)

        if tag.get("type") == "conversation":
            self._paint_conversation(painter, tag, text_x, y, text_w, text_color)
        else:
            self._paint_message(painter, tag, rect, text_x, y, text_w,
                                 text_color, selected)
        painter.restore()

    def _paint_message(self, painter, tag, rect, text_x, y, text_w,
                       sel_color, selected):
        role = tag.get("role", "assistant")
        _, role_color = _role_style(role)
        header_color = sel_color or QColor(role_color)

        # Fork badge sits at the far right of the header line.
        badge_w = 0
        if tag.get("is_branch_point"):
            badge = f"\u2442 {tag.get('child_count', 2)} branches"
            badge_w = self._bfm.horizontalAdvance(badge) + 6
            painter.setFont(self.badge_font)
            painter.setPen(sel_color or QColor(FORK_BADGE_COLOR))
            painter.drawText(
                QRect(rect.right() - badge_w - 8, y, badge_w, self._hfm.height()),
                Qt.AlignRight | Qt.AlignVCenter, badge,
            )

        painter.setFont(self.header_font)
        painter.setPen(header_color)
        painter.drawText(
            QRect(text_x, y, text_w - badge_w, self._hfm.height()),
            Qt.AlignLeft | Qt.AlignVCenter, tag.get("header", ""),
        )

        y += self._hfm.height() + self.GAP
        preview_color = sel_color or QColor(MUTED_COLOR)
        painter.setFont(self.preview_font)
        painter.setPen(preview_color)
        for line in self._wrap(tag.get("preview", ""), self._pfm, text_w,
                               self.MSG_PREVIEW_LINES):
            painter.drawText(QRect(text_x, y, text_w, self._pfm.height()),
                             Qt.AlignLeft | Qt.AlignVCenter, line)
            y += self._pfm.lineSpacing()

    def _paint_conversation(self, painter, tag, text_x, y, text_w, sel_color):
        painter.setFont(self.header_font)
        painter.setPen(sel_color or QColor("#cfd6e0") if sel_color else QColor("#444b54"))
        # name (strong)
        painter.setPen(sel_color or QColor("#3b4654"))
        painter.drawText(
            QRect(text_x, y, text_w, self._hfm.height()),
            Qt.AlignLeft | Qt.AlignVCenter,
            self._hfm.elidedText(tag.get("name", ""), Qt.ElideRight, text_w),
        )
        y += self._hfm.height() + self.GAP

        painter.setFont(self.preview_font)
        painter.setPen(sel_color or QColor(MUTED_COLOR))
        # subtitle: created · N msgs · B branches
        painter.drawText(QRect(text_x, y, text_w, self._pfm.height()),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         self._pfm.elidedText(tag.get("subtitle", ""),
                                              Qt.ElideRight, text_w))
        y += self._pfm.lineSpacing()
        # one preview line of the opening message
        painter.drawText(QRect(text_x, y, text_w, self._pfm.height()),
                         Qt.AlignLeft | Qt.AlignVCenter,
                         self._pfm.elidedText(tag.get("preview", ""),
                                              Qt.ElideRight, text_w))

    @staticmethod
    def _wrap(text: str, fm: QFontMetrics, width: int, max_lines: int):
        """Collapse whitespace and word-wrap *text* to at most *max_lines*,
        eliding the last line if more remains."""
        text = " ".join((text or "").split())
        if not text:
            return []
        words = text.split(" ")
        lines, cur, i = [], "", 0
        while i < len(words):
            trial = words[i] if not cur else cur + " " + words[i]
            if not cur or fm.horizontalAdvance(trial) <= width:
                cur, i = trial, i + 1
            else:
                lines.append(cur)
                cur = ""
                if len(lines) == max_lines:
                    break
        if cur and len(lines) < max_lines:
            lines.append(cur)
            i = len(words)
        if i < len(words) and lines:                 # truncated
            lines[-1] = lines[-1] + " \u2026"
        return [fm.elidedText(ln, Qt.ElideRight, width) for ln in lines]


# ── Dock ────────────────────────────────────────────────────────────────

class ChatLogDock(QWidget):
    """Tree view for browsing and loading branching conversations."""

    def __init__(self, parent=None, chat_db: ChatDB | None = None):
        super().__init__(parent)
        self.chat_db = chat_db or ChatDB()
        self.current_conversation_id = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        header = QHBoxLayout()
        header.addWidget(QLabel("<b>Conversation Log</b>"))
        header.addStretch(1)
        self.new_btn = QPushButton("+")
        self.new_btn.setFixedSize(28, 28)
        self.new_btn.setToolTip("New conversation")
        self.new_btn.clicked.connect(self._create_new_conversation)
        header.addWidget(self.new_btn)
        layout.addLayout(header)

        # Splitter: tree on top, preview pane below.
        splitter = QSplitter(Qt.Vertical)

        self.tree = BranchTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setWordWrap(False)               # delegate handles wrapping
        self.tree.setUniformRowHeights(False)
        self.tree.setIndentation(18)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.setItemDelegate(BranchItemDelegate(self.tree))
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.currentItemChanged.connect(lambda *_: self._update_preview())
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        splitter.addWidget(self.tree)

        # Preview pane
        preview_box = QWidget()
        pv = QVBoxLayout(preview_box)
        pv.setContentsMargins(0, 0, 0, 0)
        pv.setSpacing(2)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("<b>Preview</b>"))
        prow.addStretch(1)
        self.preview_mode = QComboBox()
        self.preview_mode.addItems(["Selected message", "Full conversation"])
        self.preview_mode.setToolTip(
            "Show only the selected message, or the whole path leading to it")
        self.preview_mode.currentIndexChanged.connect(lambda *_: self._update_preview())
        prow.addWidget(self.preview_mode)
        pv.addLayout(prow)
        self.preview = QTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QTextEdit.WidgetWidth)
        pv.addWidget(self.preview, 1)
        splitter.addWidget(preview_box)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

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

    @staticmethod
    def _stats_text(input_tokens=None, output_tokens=None, tps=None) -> str:
        parts = []
        if input_tokens is not None:
            parts.append(f"{input_tokens} in")
        if output_tokens is not None:
            parts.append(f"{output_tokens} out")
        if tps is not None:
            try:
                parts.append(f"{float(tps):.1f} tok/s")
            except (TypeError, ValueError):
                pass
        return " · ".join(parts)

    # ── Expansion / selection state preservation ─────────────────────────

    @staticmethod
    def _item_key(tag):
        if not tag:
            return None
        t = tag.get("type")
        if t == "conversation":
            return ("conv", tag["conv_id"])
        if t == "message":
            return ("msg", tag["message_id"])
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

        self.tree.blockSignals(True)
        self.tree.clear()
        for conv in sorted(self.chat_db.list_conversations(),
                           key=lambda c: c["created_at"]):
            layout_rows = self.chat_db.branch_layout(conv["id"])
            conv_item = self._create_conv_item(conv, layout_rows)
            self._add_message_tree(conv_item, layout_rows)
            self.tree.addTopLevelItem(conv_item)

        if preserve:
            self._restore_state(expanded, selected, scroll)
        self.tree.blockSignals(False)
        self._update_preview()

    def _create_conv_item(self, conv: dict, layout_rows: list) -> QTreeWidgetItem:
        name = " ".join(str(conv["name"] or f"Conversation {conv['id']}").split())
        created = self._format_timestamp(conv.get("created_at", ""))
        msg_count = len(layout_rows)
        branch_count = sum(1 for r in layout_rows if r.get("child_count", 0) == 0) or (
            1 if msg_count else 0)
        bits = []
        if created:
            bits.append(created)
        bits.append(f"{msg_count} msg" + ("s" if msg_count != 1 else ""))
        if branch_count > 1:
            bits.append(f"{branch_count} branches")
        subtitle = "  ·  ".join(bits)

        # Opening message preview (first root message).
        first = next((r for r in layout_rows if r.get("ui_parent_id") is None), None)
        preview = " ".join((first.get("content", "") if first else "").split())

        item = QTreeWidgetItem()
        item.setData(0, Qt.UserRole, {
            "type": "conversation",
            "conv_id": conv["id"],
            "name": name,
            "subtitle": subtitle,
            "preview": preview,
        })
        return item

    def _add_message_tree(self, conv_item: QTreeWidgetItem, layout_rows: list):
        """Build message nodes from the DB's resolved branch layout.

        ``ui_parent_id`` says which message a node nests under (None == directly
        under the conversation), so we just map ids to created tree items.
        """
        if not layout_rows:
            return
        item_by_id: dict[int, QTreeWidgetItem] = {}
        for row in layout_rows:
            msg_item = self._create_message_item(row)
            item_by_id[row["id"]] = msg_item
            parent_id = row.get("ui_parent_id")
            if parent_id is None or parent_id not in item_by_id:
                conv_item.addChild(msg_item)
            else:
                item_by_id[parent_id].addChild(msg_item)

    def _create_message_item(self, row: dict) -> QTreeWidgetItem:
        role = row["role"]
        icon, _ = _role_style(role)
        ts = self._format_timestamp(row.get("timestamp", ""))
        stats = self._stats_text(row.get("input_tokens"),
                                 row.get("output_tokens"), row.get("tps"))
        header = f"{icon}    {ts}" + (f"    {stats}" if stats else "")
        preview = " ".join((row.get("content", "") or "").split())

        item = QTreeWidgetItem()
        item.setData(0, Qt.UserRole, {
            "type": "message",
            "message_id": row["id"],
            "conversation_id": row["conversation_id"],
            "role": role,
            "header": header,
            "preview": preview,
            "content": row.get("content", ""),
            "branch_index": row.get("branch_index", 0),
            "is_branch_point": row.get("is_branch_point", False),
            "child_count": row.get("child_count", 0),
        })
        return item

    # ── Preview pane ─────────────────────────────────────────────────────

    def _update_preview(self):
        item = self.tree.currentItem()
        self.preview.clear()
        if not item:
            return
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return

        full = self.preview_mode.currentIndex() == 1

        if tag["type"] == "conversation":
            leaf = self.chat_db.find_leaf_message(tag["conv_id"])
            if leaf is None:
                self._render_segments([("system", "(empty conversation)", "", "")])
                return
            self._render_segments(self._history_segments(
                self.chat_db.load_history_path(leaf)))
            return

        # message node
        if full:
            self._render_segments(self._history_segments(
                self.chat_db.load_history_path(tag["message_id"])))
        else:
            msg = self.chat_db.get_message(tag["message_id"]) or {}
            st = self.chat_db.get_message_stats(tag["message_id"]) or {}
            seg = (
                msg.get("role", tag.get("role", "assistant")),
                msg.get("content", tag.get("content", "")),
                self._format_timestamp(msg.get("timestamp", "")),
                self._stats_text(st.get("input_tokens"),
                                 st.get("output_tokens"), st.get("tps")),
            )
            self._render_segments([seg])

    def _history_segments(self, history: list) -> list:
        segs = []
        for m in history:
            segs.append((
                m.get("role", "assistant"),
                m.get("content", ""),
                self._format_timestamp(m.get("timestamp", "")),
                self._stats_text(None, m.get("tokens"), m.get("tokens_per_sec")),
            ))
        return segs

    def _render_segments(self, segments: list):
        """Render (role, content, ts, stats) tuples into the preview pane with
        code-block syntax highlighting."""
        doc = self.preview.document()
        cursor = QTextCursor(doc)
        first = True
        for role, content, ts, stats in segments:
            if not first:
                cursor.insertBlock(QTextBlockFormat())   # spacer
            first = False
            self._insert_header(cursor, role, ts, stats)
            self._insert_body(cursor, content or "")
        self.preview.moveCursor(QTextCursor.Start)

    def _insert_header(self, cursor: QTextCursor, role: str, ts: str, stats: str):
        icon, color = _role_style(role)
        cursor.setBlockFormat(QTextBlockFormat())
        fmt = QTextCharFormat()
        f = QFont(self.preview.font())
        f.setBold(True)
        fmt.setFont(f)
        fmt.setForeground(QColor(color))
        label = icon + (f"    {ts}" if ts else "") + (f"    ·    {stats}" if stats else "")
        cursor.insertText(label, fmt)
        cursor.insertBlock(QTextBlockFormat())

    def _insert_body(self, cursor: QTextCursor, content: str):
        # Reset formatting so the header style never bleeds into the body.
        cursor.setCharFormat(QTextCharFormat())
        cursor.setBlockFormat(QTextBlockFormat())
        if CodeHighlighter is not None:
            try:
                CodeHighlighter().render(content, cursor)
                return
            except Exception:
                pass
        cursor.insertText(content)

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
            menu.addAction("Rename").triggered.connect(
                lambda: self._rename_conversation(tag["conv_id"]))
            menu.addSeparator()
            menu.addAction("Delete").triggered.connect(
                lambda: self._delete_conversation(tag["conv_id"]))
        elif tag["type"] == "message":
            menu.addAction("Load path to here").triggered.connect(
                lambda: self._load_path_to_message(
                    tag["conversation_id"], tag["message_id"]))
            menu.addSeparator()
            menu.addAction("Copy content").triggered.connect(
                lambda: self._copy_message_content(tag.get("content", "")))
        menu.exec(self.tree.mapToGlobal(pos))

    def _copy_message_content(self, content: str):
        QApplication.clipboard().setText(content or "")

    def _rename_conversation(self, conv_id: int):
        from PySide6.QtWidgets import QInputDialog
        conv = self.chat_db.get_conversation(conv_id)
        if not conv:
            return
        name, ok = QInputDialog.getText(
            self, "Rename Conversation", "Name:", text=conv["name"])
        if ok and name.strip():
            self.chat_db.rename_conversation(conv_id, name.strip())
            self._populate_tree()

    # ── Actions ──────────────────────────────────────────────────────────

    def _create_new_conversation(self):
        name = f"Conversation {datetime.now().strftime('%H:%M')}"
        conv_id = self.chat_db.create_conversation(name)
        self._populate_tree()
        self._load_conversation(conv_id)
        mw = self._get_main_window()
        if mw is not None and hasattr(mw, "engine"):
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
        elif tag["type"] == "message":
            self._load_path_to_message(tag["conversation_id"], tag["message_id"])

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
        mw = self._get_main_window()
        if not mw or not hasattr(mw, "engine"):
            return
        self.current_conversation_id = conv_id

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
        self.preview.clear()

    def update_history(self, engine):
        """Rebuild after a new exchange, preserving state and focusing the tip."""
        self._populate_tree()
        self._focus_current(engine)

# transcript_view.py
"""Read-only transcript pane: renders conversation turns with role headers,
code-highlighted assistant body text, and token-stat footers."""
from PySide6.QtWidgets import QTextEdit
from PySide6.QtGui import (
    QTextCursor, QTextCharFormat, QTextBlockFormat, QColor, QFont,
)

from code_highlighter import CodeHighlighter
import theme

# Legacy hex names kept so existing imports keep working; the live colours come
# from ``theme`` (palette-aware) at render time.
USER_COLOR = "#2d7dd2"
ASSISTANT_COLOR = "#3aa657"
ERROR_COLOR = "#c0392b"


class TranscriptView(QTextEdit):
    """Displays the conversation transcript with styled headers, body, and footers.

    Owns a ``CodeHighlighter`` instance for live syntax colouring of
    assistant output.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlaceholderText("Your conversation will appear here…")
        self._init_formats()
        self._code_highlighter = CodeHighlighter()

    # ── Formats ──────────────────────────────────────────────────────────

    def _init_formats(self):
        self._gap_block = QTextBlockFormat()
        self._gap_block.setTopMargin(12)
        self._body_block = QTextBlockFormat()
        self._body_block.setTopMargin(2)
        self._meta_block = QTextBlockFormat()
        self._meta_block.setTopMargin(2)

        self._meta_fmt = QTextCharFormat()
        self._meta_fmt.setForeground(theme.muted_text())
        self._body_fmt = QTextCharFormat()

    @staticmethod
    def _role_fmt(color):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        f = QFont()
        f.setBold(True)
        fmt.setFont(f)
        return fmt

    # ── Helpers ──────────────────────────────────────────────────────────

    def _cursor_at_end(self):
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.End)
        return cursor

    def _scroll_bottom(self):
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ── Public API ───────────────────────────────────────────────────────

    def insert_header(self, name: str, color: str, ts: str):
        """Insert a role header (e.g. **You   12:34:56**)."""
        cursor = self._cursor_at_end()
        if not self.document().isEmpty():
            cursor.insertBlock(self._gap_block)
        else:
            cursor.setBlockFormat(self._gap_block)
        cursor.insertText(name, self._role_fmt(color))
        cursor.insertText("   " + ts, self._meta_fmt)
        cursor.insertBlock(self._body_block)
        cursor.setCharFormat(self._body_fmt)
        self.setTextCursor(cursor)
        self._scroll_bottom()

    def append_body_text(self, text: str):
        """Append plain body text (used for user messages)."""
        cursor = self._cursor_at_end()
        cursor.insertText(text, self._body_fmt)
        self.setTextCursor(cursor)
        self._scroll_bottom()

    def insert_footer(self, text: str, color=None):
        """Insert a footer line (token stats, errors, etc.)."""
        cursor = self._cursor_at_end()
        cursor.insertBlock(self._meta_block)
        fmt = QTextCharFormat()
        fmt.setForeground(theme.muted_text() if color is None else QColor(color))
        cursor.insertText(text, fmt)
        self.setTextCursor(cursor)
        self._scroll_bottom()

    def feed_token(self, delta: str):
        """Feed a streaming token delta through the code highlighter."""
        cursor = self._cursor_at_end()
        self._code_highlighter.feed(delta, cursor)
        self.setTextCursor(cursor)
        self._scroll_bottom()

    def flush(self):
        """Finalise any unclosed code block at end of stream."""
        cursor = self._cursor_at_end()
        self._code_highlighter.flush(cursor)
        self.setTextCursor(cursor)
        self._scroll_bottom()

    def clear(self):
        """Clear the transcript and reset the code highlighter.

        Re-initialises the cached formats too, so a rebuild after a system
        light/dark switch picks up the fresh palette colours.
        """
        super().clear()
        self._init_formats()
        self._code_highlighter = CodeHighlighter()

    def rebuild_from_history(self, history: list[dict]):
        """Re-render the full transcript from a list of message dicts.

        Each dict is expected to have at least ``role`` and ``content`` keys,
        optionally ``timestamp``, ``tokens``, ``tokens_per_sec``,
        ``finish_reason``.
        """
        self.clear()
        for msg in history:
            role = msg["role"]
            if role == "user":
                self.insert_header("You", theme.role_color("user"),
                                   msg.get("timestamp", ""))
                self.append_body_text(msg.get("content", ""))
            elif role == "assistant":
                self.insert_header("Assistant", theme.role_color("assistant"),
                                   msg.get("timestamp", ""))
                cursor = self._cursor_at_end()
                content = msg.get("content", "")
                self._code_highlighter.render(content, cursor)
                self.setTextCursor(cursor)
                self._scroll_bottom()
                tok = msg.get("tokens")
                tps = msg.get("tokens_per_sec")
                if tok is not None and tps is not None:
                    foot = f"Output: {tok} tok · {tps:.1f} tok/s"
                    fr = msg.get("finish_reason")
                    if fr and fr not in ("stop", None):
                        foot += f" · {fr}"
                    self.insert_footer(foot)

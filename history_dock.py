# history_dock.py
"""Right-side dock: a compact, safe log of every turn with its stats."""
from html import escape

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTextEdit

_ROLE_COLORS = {
    "user": "#2d7dd2",
    "assistant": "#3aa657",
    "system": "#9a6dd7",
}


class HistoryDock(QWidget):
    """Displays the full conversation with timestamps and token stats."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(QLabel("<b>Session log</b>"))
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        layout.addWidget(self.text_edit, 1)

    def clear(self):
        self.text_edit.clear()

    def update_history(self, engine):
        """Rebuild the HTML display from engine history (content is escaped)."""
        blocks = []
        for msg in engine.history:
            role = msg.get("role", "?")
            color = _ROLE_COLORS.get(role, "#666")
            ts = escape(str(msg.get("timestamp", "")))
            content = escape(msg.get("content", "")) or "<i>(empty)</i>"

            header = (
                f'<span style="color:{color};font-weight:bold;">{escape(role)}</span>'
                f' <span style="color:#888;font-size:11px;">{ts}</span>'
            )
            tok = msg.get("tokens")
            tps = msg.get("tokens_per_sec")
            if tok is not None and tps is not None:
                header += (
                    f' <span style="color:#888;font-size:11px;">| {tok} tok'
                    f' | {tps:.1f} tok/s</span>'
                )
            fr = msg.get("finish_reason")
            if fr and fr not in ("stop", None):
                header += f' <span style="color:#c0392b;font-size:11px;">[{escape(str(fr))}]</span>'

            body = content.replace("\n", "<br>")
            blocks.append(
                f'<div style="margin:0 0 10px 0;">{header}'
                f'<div style="margin-top:2px;white-space:pre-wrap;'
                f'font-family:monospace;font-size:12px;">{body}</div></div>'
            )

        self.text_edit.setHtml("".join(blocks))
        scrollbar = self.text_edit.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

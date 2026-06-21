# chat_input.py
"""Multi-line chat input where Enter sends and Shift+Enter inserts a newline."""
from PySide6.QtWidgets import QPlainTextEdit
from PySide6.QtCore import Qt, Signal


class ChatInput(QPlainTextEdit):
    sendRequested = Signal()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            mods = event.modifiers()
            if mods & Qt.ShiftModifier:
                super().keyPressEvent(event)          # newline
            else:
                self.sendRequested.emit()              # send (plain or Ctrl+Enter)
            return
        super().keyPressEvent(event)

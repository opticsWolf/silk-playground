# main_window.py
import os
import sys

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton, QSplitter, QPlainTextEdit, QLabel,
    QMessageBox, QFileDialog,
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QTextCursor, QTextCharFormat, QTextBlockFormat, QColor, QFont,
    QAction, QKeySequence,
)

from model_loader import LlamaModel, LLAMA_AVAILABLE, LLAMA_IMPORT_ERROR
from chat_db import ChatDB
from chat_engine import ChatEngine
from workers import GenerationWorker, ModelLoadWorker, TitleWorker
from settings_dock import SettingsDock
from chat_log_dock import ChatLogDock

USER_COLOR = "#2d7dd2"
ASSISTANT_COLOR = "#3aa657"
ERROR_COLOR = "#c0392b"


class ChatInput(QPlainTextEdit):
    """Multi-line input where Enter sends and Shift+Enter inserts a newline."""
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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Llama Playground")
        self.resize(1280, 820)

        # Core components — a single shared chat database for engine + dock
        self.model = LlamaModel()
        self.chat_db = ChatDB()
        self.engine = ChatEngine(self.model, self.chat_db)

        # State
        self.worker = None
        self._load_worker = None
        self._title_worker = None
        self.streaming = False

        # Side panels
        self.settings_dock = SettingsDock(self)
        self.settings_dock.setMinimumWidth(180)
        self.chat_log_dock = ChatLogDock(self, chat_db=self.chat_db)

        # Text formats for the transcript
        self._init_formats()

        # Central chat pane
        central_widget = self._build_central_pane()
        self.setCentralWidget(self._build_horizontal_splitter(central_widget))

        self._build_menu()
        self._build_status_bar()
        self._update_buttons()

        if not LLAMA_AVAILABLE:
            self.settings_dock.log_message(
                "llama_cpp not installed — header inspection works, "
                "but loading a model needs `pip install llama-cpp-python`."
            )
            self.settings_dock.log_message(f"(import error: {LLAMA_IMPORT_ERROR})")

    # ── Formats ──────────────────────────────────────────────────────────

    def _init_formats(self):
        self._gap_block = QTextBlockFormat()
        self._gap_block.setTopMargin(12)
        self._body_block = QTextBlockFormat()
        self._body_block.setTopMargin(2)
        self._meta_block = QTextBlockFormat()
        self._meta_block.setTopMargin(2)

        self._meta_fmt = QTextCharFormat()
        self._meta_fmt.setForeground(QColor("#8a8f98"))
        self._body_fmt = QTextCharFormat()

    def _role_fmt(self, color):
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        f = QFont()
        f.setBold(True)
        fmt.setFont(f)
        return fmt

    # ── Pane builders ────────────────────────────────────────────────────

    def _build_central_pane(self):
        central_widget = QWidget()
        central_layout = QVBoxLayout(central_widget)
        central_layout.setContentsMargins(6, 6, 6, 6)

        self.central_splitter = QSplitter(Qt.Vertical, central_widget)
        self.central_splitter.addWidget(self._build_transcript_view())
        self.central_splitter.addWidget(self._build_input_area())

        lh = self._line_height()
        margin = 12
        initial_input_height = 4 * lh + margin

        self.central_splitter.setStretchFactor(0, 1)
        self.central_splitter.setStretchFactor(1, 0)
        self.central_splitter.setSizes([820 - initial_input_height, initial_input_height])
        self.central_splitter.setCollapsible(1, False)

        central_layout.addWidget(self.central_splitter, 1)
        return central_widget

    def _line_height(self):
        return QPlainTextEdit().fontMetrics().height()

    def _build_transcript_view(self):
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("Your conversation will appear here…")
        return self.transcript

    def _build_input_area(self):
        self.input_area = QWidget()
        outer = QVBoxLayout(self.input_area)
        outer.setContentsMargins(0, 0, 0, 0)

        self.input_edit = ChatInput()
        self.input_edit.setPlaceholderText("Type your message…  (Enter to send · Shift+Enter for newline)")
        self.input_edit.sendRequested.connect(self.on_send)

        btn_row = QHBoxLayout()
        self.send_btn = QPushButton("Send")
        self.send_btn.clicked.connect(self.on_send)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.on_stop)
        self.regenerate_btn = QPushButton("Regenerate")
        self.regenerate_btn.clicked.connect(self.on_regenerate)
        self.clear_btn = QPushButton("Clear chat")
        self.clear_btn.clicked.connect(self.on_clear)

        btn_row.addWidget(self.send_btn)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.regenerate_btn)
        btn_row.addWidget(self.clear_btn)

        outer.addWidget(self.input_edit, 1)
        outer.addLayout(btn_row)

        lh = self._line_height()
        self.input_area.setMinimumHeight(2 * lh + 40)
        return self.input_area

    def _build_horizontal_splitter(self, central_widget):
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.settings_dock)
        splitter.addWidget(central_widget)
        splitter.addWidget(self.chat_log_dock)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([220, 820, 280])
        splitter.setMinimumSize(180, 0)
        self._main_splitter = splitter
        return splitter

    def _build_menu(self):
        menubar = self.menuBar()

        file_menu = menubar.addMenu("&File")
        act_load = QAction("&Load Model", self)
        act_load.setShortcut(QKeySequence("Ctrl+L"))
        act_load.triggered.connect(self.load_model_from_settings)
        file_menu.addAction(act_load)

        act_unload = QAction("&Unload Model", self)
        act_unload.triggered.connect(self.unload_model)
        file_menu.addAction(act_unload)

        file_menu.addSeparator()
        act_export = QAction("&Export Chat…", self)
        act_export.setShortcut(QKeySequence("Ctrl+E"))
        act_export.triggered.connect(self.on_export_chat)
        file_menu.addAction(act_export)

        file_menu.addSeparator()
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = menubar.addMenu("&View")
        self.act_settings = QAction("Show &Settings panel", self, checkable=True, checked=True)
        self.act_settings.triggered.connect(
            lambda v: self.settings_dock.setVisible(v))
        view_menu.addAction(self.act_settings)
        self.act_chat_log = QAction("Show &Chat Log panel", self, checkable=True, checked=True)
        self.act_chat_log.triggered.connect(
            lambda v: self.chat_log_dock.setVisible(v))
        view_menu.addAction(self.act_chat_log)

        chat_menu = menubar.addMenu("&Chat")
        act_regen = QAction("&Regenerate", self)
        act_regen.setShortcut(QKeySequence("Ctrl+R"))
        act_regen.triggered.connect(self.on_regenerate)
        chat_menu.addAction(act_regen)
        act_clear = QAction("&Clear", self)
        act_clear.triggered.connect(self.on_clear)
        chat_menu.addAction(act_clear)

        help_menu = menubar.addMenu("&Help")
        act_about = QAction("&About", self)
        act_about.triggered.connect(self.on_about)
        help_menu.addAction(act_about)

    def _build_status_bar(self):
        self.statusBar()
        self.model_label = QLabel("No model loaded")
        self.statusBar().addPermanentWidget(self.model_label)

    # ── Transcript rendering ─────────────────────────────────────────────

    def _cursor_at_end(self):
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.End)
        return cursor

    def _scroll_bottom(self):
        sb = self.transcript.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _insert_header(self, name, color, ts):
        cursor = self._cursor_at_end()
        if not self.transcript.document().isEmpty():
            cursor.insertBlock(self._gap_block)
        else:
            cursor.setBlockFormat(self._gap_block)
        cursor.insertText(name, self._role_fmt(color))
        cursor.insertText("   " + ts, self._meta_fmt)
        cursor.insertBlock(self._body_block)
        cursor.setCharFormat(self._body_fmt)
        self.transcript.setTextCursor(cursor)
        self._scroll_bottom()

    def _append_body_text(self, text):
        cursor = self._cursor_at_end()
        cursor.insertText(text, self._body_fmt)
        self.transcript.setTextCursor(cursor)
        self._scroll_bottom()

    def _insert_footer(self, text, color="#8a8f98"):
        cursor = self._cursor_at_end()
        cursor.insertBlock(self._meta_block)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.insertText(text, fmt)
        self.transcript.setTextCursor(cursor)
        self._scroll_bottom()

    def _rebuild_transcript_from_history(self):
        self.transcript.clear()
        for msg in self.engine.history:
            role = msg["role"]
            if role == "user":
                self._insert_header("You", USER_COLOR, msg.get("timestamp", ""))
                self._append_body_text(msg.get("content", ""))
            elif role == "assistant":
                self._insert_header("Assistant", ASSISTANT_COLOR, msg.get("timestamp", ""))
                self._append_body_text(msg.get("content", ""))
                tok = msg.get("tokens")
                tps = msg.get("tokens_per_sec")
                if tok is not None and tps is not None:
                    foot = f"Output: {tok} tok · {tps:.1f} tok/s"
                    fr = msg.get("finish_reason")
                    if fr and fr not in ("stop", None):
                        foot += f" · {fr}"
                    self._insert_footer(foot)

    # ── Button / state management ────────────────────────────────────────

    def _update_buttons(self):
        loaded = self.model.is_loaded()
        has_history = bool(self.engine.history)
        self.send_btn.setEnabled(loaded and not self.streaming)
        self.stop_btn.setEnabled(self.streaming)
        self.regenerate_btn.setEnabled(loaded and not self.streaming and has_history)
        self.clear_btn.setEnabled(not self.streaming and has_history)

    # ── Model loading (threaded) ─────────────────────────────────────────

    def load_model_from_settings(self):
        if self._load_worker is not None and self._load_worker.isRunning():
            return
        if self.streaming:
            QMessageBox.information(self, "Busy", "Finish or stop generation first.")
            return

        path = self.settings_dock.get_model_path()
        if not path:
            QMessageBox.warning(self, "Missing path", "Please specify a GGUF model path.")
            return
        if not LLAMA_AVAILABLE:
            QMessageBox.critical(
                self, "llama_cpp missing",
                "llama_cpp is not installed.\n\n"
                "Install it with:\n    pip install llama-cpp-python")
            return
        if not os.path.isfile(path):
            QMessageBox.warning(self, "Not found", f"File does not exist:\n{path}")
            return

        params = self.settings_dock.get_loader_params()
        self.settings_dock.set_loading_state(True)
        self.settings_dock.log_message(f"Loading model: {path}")
        self.statusBar().showMessage("Loading model…")

        self._load_worker = ModelLoadWorker(self.model, path, params)
        self._load_worker.progress.connect(self.settings_dock.log_message)
        self._load_worker.succeeded.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_load_failed)
        self._load_worker.start()

    def _on_model_loaded(self, info):
        self.settings_dock.set_loading_state(False)
        self.settings_dock.log_message(info.get("status", "Model loaded"))

        n_ctx = info.get("n_ctx")
        n_ctx_train = info.get("n_ctx_train")
        if n_ctx_train:
            self.settings_dock.log_message(f"Model trained context: {n_ctx_train}")
            self.settings_dock.update_model_limits(n_ctx_train)

        name = info.get("name") or "model"
        bits = [name]
        if info.get("quant"):
            bits.append(info["quant"])
        if n_ctx:
            bits.append(f"ctx {n_ctx}")
        self.model_label.setText("  ·  ".join(bits))
        self.settings_dock.update_status(f"Loaded: {name}")
        self.statusBar().showMessage("Model ready.", 4000)

        path = self.settings_dock.get_model_path()
        self.settings_dock.record_model_path(path)
        self.settings_dock.save_settings()
        self._update_buttons()

    def _on_model_load_failed(self, message):
        self.settings_dock.set_loading_state(False)
        self.settings_dock.log_message(f"Load failed: {message}")
        self.statusBar().showMessage("Load failed.", 4000)
        QMessageBox.critical(self, "Load error", message)
        self._update_buttons()

    def unload_model(self):
        if self.streaming:
            QMessageBox.information(self, "Busy", "Stop generation first.")
            return
        status = self.model.unload()
        self.settings_dock.log_message(status)
        self.settings_dock.update_status(status)
        self.model_label.setText("No model loaded")
        self._update_buttons()

    # ── Generation ───────────────────────────────────────────────────────

    def _ensure_conversation(self, user_text=""):
        """Lazy conversation creation — only when a message is actually sent."""
        if not self.engine.current_conversation_id:
            user_text = (user_text or "").strip()
            title = " ".join(user_text.split()[:6]) or "New conversation"
            conv_id = self.engine.chat_db.create_conversation(title)
            self.engine.current_conversation_id = conv_id
            self.engine.current_parent_message_id = None
            self.engine._needs_title = True       # flag: rename after first exchange
            self.chat_log_dock._populate_tree()

    def on_send(self):
        if self.streaming:
            return
        if not self.model.is_loaded():
            QMessageBox.information(self, "No model", "Load a model first (Settings panel).")
            return
        user_text = self.input_edit.toPlainText().strip()
        if not user_text:
            return
        self.input_edit.clear()
        self._ensure_conversation(user_text)
        self._start_generation(user_text)

    def on_regenerate(self):
        if self.streaming or not self.model.is_loaded():
            return
        # Branch-aware: re-points the active node so the new reply forks as a
        # sibling of the last user turn instead of chaining onto the old reply.
        last_user = self.engine.begin_regenerate()
        if not last_user:
            return
        self._rebuild_transcript_from_history()
        self._start_generation(last_user)

    def _start_generation(self, user_text):
        self.engine.set_system_prompt(self.settings_dock.get_system_prompt())
        gen_params = self.settings_dock.get_gen_params()

        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self._insert_header("You", USER_COLOR, ts)
        self._append_body_text(user_text)
        self._insert_header("Assistant", ASSISTANT_COLOR, ts)

        # Note: messages are saved by chat_engine.stream_response() in its finally block
        self.streaming = True
        self._update_buttons()
        self.statusBar().showMessage("Generating…")

        try:
            self.engine.clear_stop()
            self.worker = GenerationWorker(self.engine, user_text, gen_params)
            self.worker.token.connect(self._on_token)
            self.worker.progress.connect(self._on_progress)
            self.worker.finished_ok.connect(self._on_generation_finished)
            self.worker.failed.connect(self._on_generation_failed)
            self.worker.start()
        except Exception as e:
            self.streaming = False
            self._update_buttons()
            QMessageBox.critical(self, "Worker error", str(e))

    def on_stop(self):
        if self.worker is not None and self.worker.isRunning():
            self.statusBar().showMessage("Stopping…")
            self.worker.stop()

    def _on_token(self, delta):
        self._append_body_text(delta)

    def _on_progress(self, token_count, tps):
        self.statusBar().showMessage(f"Generating…   {token_count} tok  ·  {tps:.1f} tok/s")

    def _on_generation_finished(self, final_text, tokens, input_tokens, tps, finish_reason):
        n_ctx = self.model.n_ctx() or 0
        total_tokens = input_tokens + tokens
        pct = (total_tokens / n_ctx * 100) if n_ctx > 0 else 0

        foot = f"Input: {input_tokens} tok · Output: {tokens} tok · Total: {total_tokens} tok ({pct:.1f}% of {n_ctx:,}) · {tps:.1f} tok/s"
        if finish_reason and finish_reason not in ("stop", None):
            foot += f" · {finish_reason}"
        self._insert_footer(foot)

        self.streaming = False
        self._update_buttons()
        self.chat_log_dock.update_history(self.engine)
        msg = "Stopped." if finish_reason == "stopped" else "Done."
        self.statusBar().showMessage(f"{msg}   Input: {input_tokens} · Output: {tokens} · Total: {total_tokens}", 6000)

        # Auto-generate conversation title after first exchange
        if self.engine._needs_title:
            self.engine._needs_title = False
            self._generate_title(final_text)

    def _on_generation_failed(self, message):
        self._insert_footer(f"[Error] {message}", color=ERROR_COLOR)
        self.streaming = False
        self._update_buttons()
        self.chat_log_dock.update_history(self.engine)
        self.statusBar().showMessage("Generation error.", 6000)

    # ── Auto title generation ────────────────────────────────────────────

    def _generate_title(self, assistant_text: str):
        """Generate a short summary title for the conversation using the model.

        Runs in a background thread; on completion the conversation is renamed
        and the tree is refreshed.
        """
        user_msg = self.engine.history[0]["content"] if self.engine.history else ""
        self._title_worker = TitleWorker(self.engine, user_msg, assistant_text)
        self._title_worker.title_ready.connect(self._on_title_generated)
        self._title_worker.finished.connect(self._title_worker.deleteLater)
        self._title_worker.start()

    def _on_title_generated(self, title: str):
        """Apply the generated title to the current conversation."""
        if not self.engine.current_conversation_id:
            return
        if not title:
            # Fallback to first-message preview
            user_msg = self.engine.history[0]["content"] if self.engine.history else ""
            title = " ".join(user_msg.split()[:5]) + "..."

        from datetime import datetime
        date_str = datetime.now().strftime("%Y-%m-%d")
        full_name = f"{title}  ({date_str})"

        self.engine.chat_db.rename_conversation(
            self.engine.current_conversation_id, full_name
        )
        self.chat_log_dock._populate_tree()

    # ── Chat utilities ───────────────────────────────────────────────────

    def on_clear(self):
        if self.streaming:
            return
        # Clear state without creating a database entry.
        # A new conversation is created lazily when the next message is sent.
        self.engine.clear_history()
        self.transcript.clear()
        self.statusBar().showMessage("Chat cleared.", 3000)
        self._update_buttons()

    def on_export_chat(self):
        if not self.engine.history:
            QMessageBox.information(self, "Nothing to export", "The conversation is empty.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export chat", "chat.md", "Markdown (*.md);;Text (*.txt)")
        if not path:
            return
        lines = []
        for msg in self.engine.history:
            role = msg["role"].capitalize()
            lines.append(f"### {role}  ({msg.get('timestamp','')})")
            lines.append(msg.get("content", ""))
            lines.append("")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self.statusBar().showMessage(f"Exported to {os.path.basename(path)}", 4000)
        except OSError as e:
            QMessageBox.warning(self, "Export failed", str(e))

    def on_about(self):
        QMessageBox.about(
            self, "About Llama Playground",
            "<b>Llama Playground</b><br>"
            "A small desktop playground for local GGUF models via llama-cpp-python.<br><br>"
            "Built with PySide6. Model header inspection, threaded loading, "
            "streaming chat with stop / regenerate, and live token stats.")

    # ── Window lifecycle ─────────────────────────────────────────────────

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(2000)
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.wait(3000)
        if self._title_worker is not None and self._title_worker.isRunning():
            self._title_worker.wait(3000)
        self.settings_dock.save_settings()
        # Saves happen inline after each generation — nothing extra needed here
        self.chat_db.close()
        super().closeEvent(event)


# ── Entry point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

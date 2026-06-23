# settings_dock.py
"""Left-side dock: model path, loader params, generation params, system prompt.

When the path points at an existing .gguf, its header is read on a *background*
thread (debounced) and the detected architecture / context length / layer count
are shown and used to bound the sliders — all before the model is loaded.
"""
import json
import os
from collections import deque
from datetime import datetime
from html import escape
import psutil

from PySide6.QtWidgets import (
    QWidget, QGroupBox, QHBoxLayout, QVBoxLayout,
    QCheckBox, QFileDialog, QStyle, QToolButton,
    QMessageBox, QComboBox, QSlider, QFormLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton,
)
from PySide6.QtCore import Qt, QTimer

from config import (
    LOADER_DEFAULTS, GENERATION_DEFAULTS,
    SYSTEM_PROMPT_CACHE_FILE, SETTINGS_FILE,
    CTX_SLIDER_CEIL, MAXTOK_SLIDER_CEIL,
)
from workers import MetadataWorker
import theme


class SettingsDock(QWidget):
    """Left-side dock for model path, loader params, generation params, and system prompt."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window

        self._meta_worker = None
        self._meta_timer = QTimer(self)
        self._meta_timer.setSingleShot(True)
        self._meta_timer.setInterval(400)  # debounce keystrokes
        self._meta_timer.timeout.connect(self._start_metadata_read)
        self._pending_path = ""

        layout = QVBoxLayout(self)
        self._build_model_path_group(layout)
        self._build_loader_params_group(layout)
        self._build_generation_params_group(layout)
        self._build_system_prompt_group(layout)
        self._build_action_buttons(layout)
        self._build_log_area(layout)

        self.load_cached_system_prompt()
        self.load_settings()

    # ── small widget helpers ─────────────────────────────────────────────

    @staticmethod
    def _make_slider(min_v, max_v, default, name):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(default)
        label = QLabel(f"{name}: {default}")
        slider._base_name = name
        slider.valueChanged.connect(
            lambda v, lbl=label, nm=name: lbl.setText(f"{nm}: {v}")
        )
        return slider, label

    @staticmethod
    def _make_float_slider(min_v, max_v, default, name, factor):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(default)
        label = QLabel(f"{name}: {default / factor:.2f}")
        slider._base_name = name
        slider.valueChanged.connect(
            lambda v, lbl=label, nm=name, f=factor: lbl.setText(f"{nm}: {v / f:.2f}")
        )
        slider.factor = factor
        return slider, label

    # ── UI construction ──────────────────────────────────────────────────

    def _build_model_path_group(self, layout):
        path_group = QGroupBox("Model")
        outer = QVBoxLayout()

        path_layout = QHBoxLayout()
        self.path_combo = QComboBox()
        self.path_combo.setEditable(True)
        self.path_combo.setInsertPolicy(QComboBox.NoInsert)
        self.path_combo.lineEdit().setPlaceholderText("Path to .gguf model")
        self.path_history = deque(maxlen=12)

        browse_btn = QToolButton()
        browse_btn.setIcon(self.style().standardIcon(QStyle.SP_DirOpenIcon))
        browse_btn.setToolTip("Browse for a .gguf file")
        browse_btn.clicked.connect(self.browse_model_path)

        path_layout.addWidget(self.path_combo, 1)
        path_layout.addWidget(browse_btn)
        outer.addLayout(path_layout)

        self.detected_label = QLabel("No model selected")
        self.detected_label.setWordWrap(True)
        self.detected_label.setTextFormat(Qt.RichText)
        outer.addWidget(self.detected_label)

        path_group.setLayout(outer)
        layout.addWidget(path_group)

        self.path_combo.currentTextChanged.connect(self._on_model_path_changed)

    def _build_loader_params_group(self, layout):
        load_group = QGroupBox("Loader Parameters")
        load_form = QFormLayout()

        self.ctx_slider = self._make_slider(
            256, CTX_SLIDER_CEIL, LOADER_DEFAULTS["n_ctx"], "Context (n_ctx)")
        self.batch_slider = self._make_slider(
            1, 2048, LOADER_DEFAULTS["n_batch"], "Batch (n_batch)")
        self.threads_slider = self._make_slider(
            1, os.cpu_count() or 4, LOADER_DEFAULTS["n_threads"], "Threads")
        self.gpu_slider = self._make_slider(
            0, 100, LOADER_DEFAULTS["n_gpu_layers"], "GPU Layers")

        # --- RAM Cache Detection and Slider ---
        total_ram_gb = 8  # Safe fallback
        try:
            total_ram_gb = int(psutil.virtual_memory().total / (1024 ** 3))
        except Exception:
            pass

        max_cache_gb = max(0, total_ram_gb - 2)
        default_cache_gb = min(2, max_cache_gb)

        self.cache_slider = self._make_slider(0, max_cache_gb, default_cache_gb, "RAM Cache (GB)")
        # ---------------------------------------

        load_form.addRow(self.ctx_slider[1], self.ctx_slider[0])
        load_form.addRow(self.batch_slider[1], self.batch_slider[0])
        load_form.addRow(self.threads_slider[1], self.threads_slider[0])
        load_form.addRow(self.gpu_slider[1], self.gpu_slider[0])
        load_form.addRow(self.cache_slider[1], self.cache_slider[0])

        # Seed row: slider + "random" checkbox (-1).
        self.seed_slider = self._make_slider(0, 99999, max(0, LOADER_DEFAULTS["seed"]), "Seed")
        self.random_seed_check = QCheckBox("Random")
        self.random_seed_check.setChecked(LOADER_DEFAULTS["seed"] < 0)
        self.random_seed_check.toggled.connect(
            lambda checked: self.seed_slider[0].setEnabled(not checked))
        self.seed_slider[0].setEnabled(not self.random_seed_check.isChecked())
        seed_row = QHBoxLayout()
        seed_row.addWidget(self.seed_slider[0], 1)
        seed_row.addWidget(self.random_seed_check)
        load_form.addRow(self.seed_slider[1], seed_row)

        self.mlock_check = QCheckBox()
        self.mlock_check.setChecked(LOADER_DEFAULTS["use_mlock"])
        self.mmap_check = QCheckBox()
        self.mmap_check.setChecked(LOADER_DEFAULTS["use_mmap"])
        load_form.addRow("Use mlock", self.mlock_check)
        load_form.addRow("Use mmap", self.mmap_check)

        load_group.setLayout(load_form)
        layout.addWidget(load_group)

    def _build_generation_params_group(self, layout):
        gen_group = QGroupBox("Generation")
        gen_form = QFormLayout()

        self.temp_slider = self._make_float_slider(
            0, 200, int(GENERATION_DEFAULTS["temperature"] * 100), "Temperature", 100)
        self.top_p_slider = self._make_float_slider(
            0, 100, int(GENERATION_DEFAULTS["top_p"] * 100), "Top-p", 100)
        self.top_k_slider = self._make_slider(
            1, 200, GENERATION_DEFAULTS["top_k"], "Top-k")
        self.rep_pen_slider = self._make_float_slider(
            100, 200, int(GENERATION_DEFAULTS["repeat_penalty"] * 100), "Rep. penalty", 100)
        self.max_tok_slider = self._make_slider(
            16, MAXTOK_SLIDER_CEIL, GENERATION_DEFAULTS["max_tokens"], "Max tokens")
        self.stop_edit = QLineEdit()
        self.stop_edit.setPlaceholderText("Comma separated")

        gen_form.addRow(self.temp_slider[1], self.temp_slider[0])
        gen_form.addRow(self.top_p_slider[1], self.top_p_slider[0])
        gen_form.addRow(self.top_k_slider[1], self.top_k_slider[0])
        gen_form.addRow(self.rep_pen_slider[1], self.rep_pen_slider[0])
        gen_form.addRow(self.max_tok_slider[1], self.max_tok_slider[0])
        gen_form.addRow("Stop sequences", self.stop_edit)
        gen_group.setLayout(gen_form)
        layout.addWidget(gen_group)

    def _build_system_prompt_group(self, layout):
        sys_group = QGroupBox("System Prompt")
        sys_layout = QVBoxLayout()
        self.system_prompt_edit = QPlainTextEdit()
        self.system_prompt_edit.setMaximumHeight(100)
        self.system_prompt_edit.setPlaceholderText("Optional system instructions…")
        sys_layout.addWidget(self.system_prompt_edit)

        btn_row = QHBoxLayout()
        self.cache_sys_btn = QPushButton("Cache Prompt")
        self.cache_sys_btn.clicked.connect(self.cache_system_prompt)
        self.load_cached_btn = QPushButton("Load Cached")
        self.load_cached_btn.clicked.connect(self.load_cached_system_prompt)
        btn_row.addWidget(self.cache_sys_btn, 1)
        btn_row.addWidget(self.load_cached_btn, 1)
        sys_layout.addLayout(btn_row)
        sys_group.setLayout(sys_layout)
        layout.addWidget(sys_group)

    def _build_action_buttons(self, layout):
        btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Load Model")
        self.load_btn.clicked.connect(self.main_window.load_model_from_settings)
        self.unload_btn = QPushButton("Unload")
        self.unload_btn.clicked.connect(self.main_window.unload_model)
        btn_layout.addWidget(self.load_btn, 1)
        btn_layout.addWidget(self.unload_btn, 1)
        layout.addLayout(btn_layout)

    def _build_log_area(self, layout):
        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout()
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(120)
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        # Stretch factor 1 (and no trailing addStretch) lets the log grow to
        # fill whatever vertical space the panel has left.
        layout.addWidget(log_group, 1)

    # ── Loading-state gating (called by MainWindow) ──────────────────────

    def set_loading_state(self, loading):
        self.load_btn.setEnabled(not loading)
        self.load_btn.setText("Loading…" if loading else "Load Model")
        self.path_combo.setEnabled(not loading)

    # ── Persistence ──────────────────────────────────────────────────────

    def load_settings(self):
        if not os.path.exists(SETTINGS_FILE):
            return
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            return

        history = data.get("model_path_history", [])
        self.path_combo.blockSignals(True)
        for path in history:
            self.path_combo.addItem(path)
        self.path_combo.setCurrentIndex(0 if history else -1)
        self.path_combo.blockSignals(False)

        loader = data.get("loader_params", {})
        if loader:
            self.ctx_slider[0].setValue(loader.get("n_ctx", self.ctx_slider[0].value()))
            self.batch_slider[0].setValue(loader.get("n_batch", self.batch_slider[0].value()))
            self.threads_slider[0].setValue(loader.get("n_threads", self.threads_slider[0].value()))
            self.gpu_slider[0].setValue(loader.get("n_gpu_layers", self.gpu_slider[0].value()))
            seed = loader.get("seed", -1)
            if seed is not None and seed >= 0:
                self.random_seed_check.setChecked(False)
                self.seed_slider[0].setValue(min(seed, self.seed_slider[0].maximum()))
            else:
                self.random_seed_check.setChecked(True)
            self.mlock_check.setChecked(loader.get("use_mlock", self.mlock_check.isChecked()))
            self.mmap_check.setChecked(loader.get("use_mmap", self.mmap_check.isChecked()))

            # Restore Cache Slider
            cache_bytes = loader.get("cache_capacity_bytes")
            if cache_bytes is not None:
                self.cache_slider[0].setValue(int(cache_bytes / (1024 ** 3)))

        gen = data.get("generation_params", {})
        if gen:
            self.temp_slider[0].setValue(int(gen.get("temperature", 0.7) * 100))
            self.top_p_slider[0].setValue(int(gen.get("top_p", 0.95) * 100))
            self.top_k_slider[0].setValue(gen.get("top_k", self.top_k_slider[0].value()))
            self.rep_pen_slider[0].setValue(int(gen.get("repeat_penalty", 1.1) * 100))
            self.max_tok_slider[0].setValue(gen.get("max_tokens", self.max_tok_slider[0].value()))
            stop = gen.get("stop", [])
            if stop:
                self.stop_edit.setText(", ".join(stop))

        sys_prompt = data.get("system_prompt", "")
        if sys_prompt:
            self.system_prompt_edit.setPlainText(sys_prompt)

        self.update_status("Settings restored")
        # Trigger detection for the restored path (debounced, off-thread).
        if history:
            self._on_model_path_changed(self.path_combo.currentText())

    def save_settings(self):
        history = []
        for i in range(self.path_combo.count()):
            item = self.path_combo.itemText(i).strip()
            if item and item not in history:
                history.append(item)

        data = {
            "model_path_history": history,
            "loader_params": self.get_loader_params(),
            "generation_params": self.get_gen_params(),
            "system_prompt": self.get_system_prompt(),
        }
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except OSError as e:
            self.update_status(f"Failed to save settings: {e}")

    # ── Path / metadata handling ─────────────────────────────────────────

    def browse_model_path(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GGUF Model", "",
            "GGUF Files (*.gguf);;All Files (*)")
        if path:
            self.path_combo.setEditText(path)

    def record_model_path(self, path):
        path = path.strip()
        if not path:
            return
        self.path_combo.blockSignals(True)
        for i in range(self.path_combo.count()):
            if self.path_combo.itemText(i) == path:
                self.path_combo.removeItem(i)
                break
        self.path_combo.insertItem(0, path)
        self.path_combo.setCurrentIndex(0)
        self.path_combo.blockSignals(False)

    def _on_model_path_changed(self, text):
        """Debounce, then read metadata off-thread if the path is a real .gguf."""
        path = (text or "").strip()
        self._pending_path = path
        if not path.lower().endswith(".gguf") or not os.path.isfile(path):
            self.detected_label.setText("No model selected" if not path
                                        else "Waiting for a valid .gguf path…")
            self._meta_timer.stop()
            return
        self.detected_label.setText("Reading model header…")
        self._meta_timer.start()

    def _start_metadata_read(self):
        path = self._pending_path
        if not path or not os.path.isfile(path):
            return
        self.log_message(f"Inspecting header: {os.path.basename(path)}")
        self._meta_worker = MetadataWorker(path)
        self._meta_worker.result.connect(self._on_metadata_ready)
        self._meta_worker.failed.connect(self._on_metadata_failed)
        self._meta_worker.start()

    def _on_metadata_ready(self, summary):
        # Ignore results for a path the user has since changed away from.
        if summary.get("_path") != self._pending_path:
            return

        arch = summary.get("arch") or "unknown"
        ctx = summary.get("context_length")
        layers = summary.get("n_layers")
        quant = summary.get("quant") or "?"
        size = summary.get("size_label")
        name = summary.get("name")
        has_tmpl = summary.get("has_chat_template")

        bits = [f"<b>{escape(arch)}</b>"]
        if size:
            bits.append(escape(str(size)))
        if quant:
            bits.append(escape(str(quant)))
        line1 = " · ".join(bits)

        details = []
        if ctx:
            details.append(f"ctx&nbsp;{ctx:,}")
        if layers:
            details.append(f"{layers}&nbsp;layers")
        details.append("chat&nbsp;template&nbsp;✓" if has_tmpl else "no&nbsp;chat&nbsp;template")
        line2 = " · ".join(details)

        html = line1
        muted = theme.muted_text().name()
        if name and (not arch or name.lower() != arch.lower()):
            html += f'<br><span style="color:{muted};">{escape(name)}</span>'
        html += f'<br><span style="color:{muted};">{line2}</span>'
        self.detected_label.setText(html)

        # Apply detected limits to the sliders (raise maxima, clamp if needed).
        if ctx and ctx > 0:
            self.update_model_limits(ctx)
        if layers and layers > 0:
            self.gpu_slider[0].setMaximum(layers)
            self.gpu_slider[0].setValue(layers)

        self.log_message(
            f"Detected {arch} · {quant}"
            + (f" · ctx {ctx:,}" if ctx else "")
            + (f" · {layers} layers" if layers else "")
        )

    def _on_metadata_failed(self, path, message):
        if path != self._pending_path:
            return
        err = theme.role_color("error").name()
        self.detected_label.setText(f"<span style='color:{err};'>{escape(message)}</span>")
        self.log_message(f"Header read failed: {message}")

    def update_model_limits(self, max_context):
        """Bound Context and Max-tokens sliders by the model's trained context."""
        if not max_context or max_context <= 0:
            return
        self.ctx_slider[0].setMaximum(max_context)
        self.max_tok_slider[0].setMaximum(max_context)
        if self.ctx_slider[0].value() > max_context:
            self.ctx_slider[0].setValue(max_context)
        if self.max_tok_slider[0].value() > max_context:
            self.max_tok_slider[0].setValue(min(max_context, MAXTOK_SLIDER_CEIL))

    # ── System prompt cache ──────────────────────────────────────────────

    def cache_system_prompt(self):
        prompt = self.system_prompt_edit.toPlainText()
        try:
            with open(SYSTEM_PROMPT_CACHE_FILE, "w", encoding="utf-8") as f:
                f.write(prompt)
            QMessageBox.information(self, "Cached", "System prompt cached.")
        except Exception as e:
            QMessageBox.warning(self, "Error", str(e))

    def load_cached_system_prompt(self):
        if not os.path.exists(SYSTEM_PROMPT_CACHE_FILE):
            return
        try:
            with open(SYSTEM_PROMPT_CACHE_FILE, "r", encoding="utf-8") as f:
                self.system_prompt_edit.setPlainText(f.read())
        except Exception:
            pass

    # ── Getters ──────────────────────────────────────────────────────────

    def get_model_path(self):
        return self.path_combo.currentText().strip()

    def _seed_value(self):
        return -1 if self.random_seed_check.isChecked() else self.seed_slider[0].value()

    def get_loader_params(self):
        return {
            "n_ctx": self.ctx_slider[0].value(),
            "n_batch": self.batch_slider[0].value(),
            "n_threads": self.threads_slider[0].value(),
            "n_gpu_layers": self.gpu_slider[0].value(),
            "seed": self._seed_value(),
            "use_mlock": self.mlock_check.isChecked(),
            "use_mmap": self.mmap_check.isChecked(),
            "cache_capacity_bytes": self.cache_slider[0].value() * (1024 ** 3),
        }

    def get_gen_params(self):
        stop_text = self.stop_edit.text()
        stop_list = [s.strip() for s in stop_text.split(",") if s.strip()] if stop_text else []
        return {
            "temperature": self.temp_slider[0].value() / 100.0,
            "top_p": self.top_p_slider[0].value() / 100.0,
            "top_k": self.top_k_slider[0].value(),
            "repeat_penalty": self.rep_pen_slider[0].value() / 100.0,
            "max_tokens": self.max_tok_slider[0].value(),
            "stop": stop_list,
            "seed": self._seed_value(),
        }

    def get_system_prompt(self):
        return self.system_prompt_edit.toPlainText()

    # ── Log / status ─────────────────────────────────────────────────────

    def log_message(self, text):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.appendPlainText(f"[{ts}] {text}")

    def update_status(self, text):
        # Status now lives in the log; kept as a thin alias so callers
        # (MainWindow) don't need to change.
        self.log_message(text)
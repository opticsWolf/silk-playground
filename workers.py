# workers.py
"""Background QThread workers.

Every slow operation runs here so the GUI thread never blocks:
 * MetadataWorker  – read & summarise a GGUF header (path inspection)
 * ModelLoadWorker – construct the llama_cpp model
 * GenerationWorker – stream a chat response

Workers communicate via Qt signals, which are delivered to the main thread
through queued connections automatically. No QMetaObject string-dispatch.
"""
import os
import time

from PySide6.QtCore import QThread, Signal

from model_loader import LlamaModel


class MetadataWorker(QThread):
    """Read a GGUF header and emit a structured summary."""
    result = Signal(dict)    # summary dict, includes "_path"
    failed = Signal(str, str)  # (path, message)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            raw = LlamaModel.read_gguf_metadata(self.path)
            if not raw:
                self.failed.emit(self.path, "No GGUF metadata found")
                return
            summary = LlamaModel.summarize_metadata(raw)
            summary["_path"] = self.path
            self.result.emit(summary)
        except Exception as exc:
            self.failed.emit(self.path, str(exc))


class ModelLoadWorker(QThread):
    """Load a model into the shared LlamaModel instance off the UI thread."""
    progress = Signal(str)
    succeeded = Signal(dict)   # describe() info
    failed = Signal(str)

    def __init__(self, model: LlamaModel, path, params):
        super().__init__()
        self.model = model
        self.path = path
        self.params = params

    def run(self):
        try:
            self.progress.emit(f"Loading {os.path.basename(self.path)} …")
            status = self.model.load(self.path, **self.params)
            info = self.model.describe()
            info["status"] = status
            self.succeeded.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class GenerationWorker(QThread):
    """Stream a chat response from the engine."""
    token = Signal(str)                       # incremental delta
    progress = Signal(int, float)             # (token_count, tokens_per_sec) live
    finished_ok = Signal(str, int, int, float, str)  # (full_text, tokens, input_tokens, tps, finish_reason)
    failed = Signal(str)

    def __init__(self, engine, user_input, gen_params):
        super().__init__()
        self.engine = engine
        self.user_input = user_input
        self.gen_params = gen_params

    def run(self):
        start = time.time()
        count = 0
        try:
            for delta in self.engine.stream_response(self.user_input, self.gen_params):
                count += 1
                self.token.emit(delta)
                elapsed = time.time() - start
                self.progress.emit(count, (count / elapsed) if elapsed > 0 else 0.0)

            stats = self.engine.last_stats or {}
            if stats.get("error"):
                self.failed.emit(stats["error"])
                return
            self.finished_ok.emit(
                stats.get("text", ""),
                int(stats.get("tokens", count) or 0),
                int(stats.get("input_tokens", 0) or 0),
                float(stats.get("tps", 0.0) or 0.0),
                str(stats.get("finish_reason", "stop")),
            )
        except Exception as exc:
            self.failed.emit(str(exc))

    def stop(self):
        """Request a graceful stop; the engine breaks at the next token."""
        self.engine.request_stop()


class TitleWorker(QThread):
    """Generate a short summary title for a conversation using the model."""
    finished = Signal(str)  # generated title

    def __init__(self, engine, user_message: str, assistant_message: str):
        super().__init__()
        self.engine = engine
        self.user_message = user_message
        self.assistant_message = assistant_message

    def run(self):
        prompt = (
            "Summarize this conversation in a short, descriptive title "
            "(max 50 characters). Output ONLY the title, nothing else.\n\n"
            f"User: {self.user_message[:300]}\n"
            f"Assistant: {self.assistant_message[:300]}"
        )
        try:
            stream = self.engine.model.create_chat_completion(
                [
                    {"role": "system", "content": "You are a concise title generator."},
                    {"role": "user", "content": prompt},
                ],
                stream=False,
                temperature=0.2,
                max_tokens=30,
            )
            choices = stream.get("choices", [])
            if choices:
                title = choices[0].get("message", {}).get("content", "").strip()
                # Clean up: remove surrounding quotes, limit length
                title = title.strip('"\'')[:60]
                self.finished.emit(title)
            else:
                self.finished.emit("")
        except Exception:
            self.finished.emit("")

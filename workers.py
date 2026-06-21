# workers.py
"""Background QThread workers.

Every slow operation runs here so the GUI thread never blocks:
 * MetadataWorker  - read & summarise a GGUF header (path inspection)
 * ModelLoadWorker - construct the llama_cpp model
 * GenerationWorker - stream a chat response
 * TitleWorker      - generate a short conversation title

Workers communicate via Qt signals, delivered to the main thread through
queued connections automatically.
"""
import os
import re
import time

from PySide6.QtCore import QThread, Signal

from model_loader import LlamaModel


class MetadataWorker(QThread):
    """Read a GGUF header and emit a structured summary."""
    result = Signal(dict)      # summary dict, includes "_path"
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
            self.progress.emit(f"Loading {os.path.basename(self.path)} ...")
            status = self.model.load(self.path, **self.params)
            info = self.model.describe()
            info["status"] = status
            self.succeeded.emit(info)
        except Exception as exc:
            self.failed.emit(str(exc))


class GenerationWorker(QThread):
    """Stream a chat response from the engine."""
    token = Signal(str)                              # incremental delta
    progress = Signal(int, float)                    # (token_count, tokens_per_sec) live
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
    """Generate a short, clean conversation title using the model.

    Robust against "thinking" models: any <think>...</think> reasoning is
    stripped, and if nothing usable remains an empty string is emitted so the
    caller can fall back to a preview of the first user message.
    """
    title_ready = Signal(str)   # NOT 'finished' - that collides with QThread.finished

    def __init__(self, engine, user_message: str, assistant_message: str):
        super().__init__()
        self.engine = engine
        self.user_message = user_message or ""
        self.assistant_message = assistant_message or ""

    def run(self):
        if not self.engine.model.is_loaded():
            self.title_ready.emit("")
            return

        prompt = (
            "Write a short, specific title for the conversation below.\n"
            "Rules: 6 to 12 words, no quotation marks, no trailing punctuation, "
            "and reply with ONLY the title.\n\n"
            f"User: {self.user_message.strip()[:400]}\n"
            f"Assistant: {self.assistant_message.strip()[:400]}\n\n"
            "Title:"
        )
        try:
            resp = self.engine.model.create_chat_completion(
                [
                    {
                        "role": "system",
                        "content": (
                            "/no_think\n"
                            "You generate concise conversation titles. "
                            "Output only the title, nothing else."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                stream=False, temperature=0.6, top_p=0.9, max_tokens=512,
            )
            choices = resp.get("choices", []) if isinstance(resp, dict) else []
            raw = ""
            if choices:
                raw = (choices[0].get("message") or {}).get("content", "") or ""
            self.title_ready.emit(self._clean_title(raw))
        except Exception:
            self.title_ready.emit("")

    # Lines starting like these are reasoning, not a title.
    _PREAMBLE = re.compile(
        r"^(okay|ok|so|well|let me|i need|i'?ll|i will|first|the user|here'?s|"
        r"here is|sure|alright|thinking|analysis|reasoning|hmm|step\s*\d|\d+[.)])",
        re.I,
    )

    @classmethod
    def _clean_title(cls, raw: str) -> str:
        if not raw:
            return ""
        text = raw

        # Drop complete <think>...</think> blocks.
        text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
        # If a closing tag survived (opening was truncated away), keep what follows.
        if "</think>" in text.lower():
            text = text[text.lower().rfind("</think>") + len("</think>"):]
        # An unclosed <think> means the model never reached a title.
        if "<think>" in text.lower():
            return ""

        candidates = []
        for line in text.splitlines():
            s = line.strip()
            if not s or s.endswith(":"):       # blanks and headings ("Thinking Process:")
                continue
            # Strip leading slash-commands (/no_think, /think, etc.)
            s = re.sub(r"^/\w+\s*", "", s)
            if not s.strip():
                continue
            c = s.strip('"\'`""''').strip()
            c = re.sub(r"^\s*(conversation\s+)?title\s*[:\-–]\s*", "", c, flags=re.I)
            c = re.sub(r"[*_#]+", "", c)
            c = re.sub(r"\s+", " ", c).strip(" .,:;—-")
            if not c or cls._PREAMBLE.match(c):
                continue
            if len(c) > 100 or len(c.split()) > 12:   # too long → stray prose
                continue
            candidates.append(c)

        # Reasoning models put the final answer last; clean models emit one line.
        return candidates[-1] if candidates else ""

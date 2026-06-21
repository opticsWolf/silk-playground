# chat_engine.py
"""Conversation state + streaming generation.

The engine uses ``create_chat_completion`` so the model's own chat template
(ChatML / Llama-3 / Gemma / etc., embedded in the GGUF) is applied. It falls
back to a generic text template only if chat completion is unavailable.

``stream_response`` is a generator that yields incremental text deltas. It is
written so that finalisation (writing the turn into history + the database,
computing token stats) happens in a ``finally`` block — meaning it runs whether
the stream ends naturally, is stopped by the user, or raises.  That is the
reliable "generation finished" signal, and it guarantees every completed turn
is persisted exactly once.
"""
import time
import threading
from datetime import datetime

from model_loader import LlamaModel
from chat_db import ChatDB

_GEN_KEYS = ("temperature", "top_p", "top_k", "repeat_penalty", "max_tokens", "stop", "seed")


class ChatEngine:
    def __init__(self, model: LlamaModel, chat_db: ChatDB | None = None):
        self.model = model
        self.history = []        # list of {role, content, timestamp, tokens, tokens_per_sec, finish_reason}
        self.system_prompt = ""
        self._stop = threading.Event()
        self.last_stats = {}
        # A single shared ChatDB is injected by MainWindow so the engine
        # (worker thread) and the dock (UI thread) talk to the same store.
        self.chat_db = chat_db or ChatDB()
        self.current_conversation_id = None
        self.current_parent_message_id = None  # active branch node in the message tree
        self._needs_title = False               # set when a new conversation needs an auto title

    # ── Configuration ────────────────────────────────────────────────────

    def set_system_prompt(self, prompt: str):
        self.system_prompt = prompt or ""

    def clear_history(self):
        """Clear in-memory state without touching the database.

        The conversation is only created lazily when the next message is sent.
        """
        self.history = []
        self.current_conversation_id = None
        self.current_parent_message_id = None
        self._needs_title = False

    def load_history_path(self, message_id: int):
        """Load the linear history from root to *message_id*.

        Sets ``current_parent_message_id`` so the next reply branches
        from that point.
        """
        history_dicts = self.chat_db.load_conversation_path(message_id)
        self.history = history_dicts
        self.current_parent_message_id = message_id
        self._needs_title = False  # existing conversation already has a title
        if history_dicts:
            self.current_conversation_id = history_dicts[0]["conversation_id"]

    def request_stop(self):
        """Ask the in-flight generation to stop at the next token."""
        self._stop.set()

    def clear_stop(self):
        """Reset the stop flag. Call on the main thread *before* starting a
        worker so an early Stop click can't be swallowed by the worker thread."""
        self._stop.clear()

    def last_user_message(self):
        for msg in reversed(self.history):
            if msg["role"] == "user":
                return msg["content"]
        return None

    def drop_last_exchange(self):
        """Remove the trailing assistant turn and its user turn (for regenerate)."""
        if self.history and self.history[-1]["role"] == "assistant":
            self.history.pop()
        if self.history and self.history[-1]["role"] == "user":
            return self.history.pop()["content"]
        return None

    def begin_regenerate(self):
        """Prepare a regeneration as a *new branch*.

        Re-points ``current_parent_message_id`` to the parent of the most recent
        user turn so the fresh attempt forks as a sibling of that turn (instead
        of being chained onto the reply we're replacing), then drops the last
        exchange from the in-memory history.

        Returns the user text to resend, or ``None`` if there's nothing to do.
        """
        last_user = self.last_user_message()
        if last_user is None:
            return None

        tip = self.current_parent_message_id
        if tip is not None:
            msg = self.chat_db.get_message(tip)
            if msg is not None:
                if msg["role"] == "assistant":
                    user_id = msg["parent_message_id"]
                elif msg["role"] == "user":
                    user_id = tip
                else:
                    user_id = None
                if user_id is not None:
                    parent = self.chat_db.get_message(user_id)
                    self.current_parent_message_id = (
                        parent["parent_message_id"] if parent else None)
                else:
                    self.current_parent_message_id = None

        self.drop_last_exchange()
        return last_user

    # ── Prompt building ──────────────────────────────────────────────────

    def _build_messages(self, user_input):
        messages = []
        if self.system_prompt.strip():
            messages.append({"role": "system", "content": self.system_prompt})
        for msg in self.history:
            if msg["role"] in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_input})
        return messages

    def _build_raw_prompt(self, user_input):
        """Generic fallback template when chat completion is unavailable."""
        parts = []
        if self.system_prompt.strip():
            parts.append(f"System: {self.system_prompt.strip()}")
        for msg in self.history:
            if msg["role"] == "user":
                parts.append(f"User: {msg['content']}")
            elif msg["role"] == "assistant":
                parts.append(f"Assistant: {msg['content']}")
        parts.append(f"User: {user_input}")
        parts.append("Assistant:")
        return "\n".join(parts)

    def _count_prompt_tokens(self, user_input):
        """Best-effort input-token count for the prompt (system + history + input)."""
        if not self.model.is_loaded():
            return 0
        parts = []
        if self.system_prompt.strip():
            parts.append(self.system_prompt)
        for msg in self.history:
            if msg["role"] in ("user", "assistant"):
                parts.append(f"{msg['role']}: {msg['content']}")
        parts.append(user_input)
        text = "\n".join(parts)
        n = self.model.count_tokens(text)
        return n if n is not None else len(text.split())

    # ── Streaming generation ─────────────────────────────────────────────

    def stream_response(self, user_input, gen_params):
        """Yield incremental text deltas for *user_input*.

        On completion (normal, stopped or errored) the user+assistant turns are
        written to history + the database and ``self.last_stats`` is populated.
        """
        self.last_stats = {}

        call_kwargs = {k: gen_params[k] for k in _GEN_KEYS if k in gen_params}
        # A seed of -1 means "random"; let llama_cpp handle that itself.

        full_text = ""
        finish_reason = None
        error = None
        first_token_time = None
        start = time.time()

        # Choose chat completion (preferred) or fall back to a raw prompt.
        stream = None
        used_chat = True
        try:
            stream = self.model.create_chat_completion(
                self._build_messages(user_input), stream=True, **call_kwargs
            )
        except Exception:
            used_chat = False

        try:
            if stream is None:
                prompt = self._build_raw_prompt(user_input)
                stream = self.model.create_completion(prompt, stream=True, **call_kwargs)

            for chunk in stream:
                if self._stop.is_set():
                    finish_reason = "stopped"
                    break

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]

                if used_chat:
                    delta = (choice.get("delta") or {}).get("content") or ""
                else:
                    delta = choice.get("text") or ""

                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                if delta:
                    if first_token_time is None:
                        first_token_time = time.time()
                    full_text += delta
                    yield delta

        except GeneratorExit:
            # Consumer closed us (e.g. worker stopping) — finalise quietly.
            finish_reason = finish_reason or "stopped"
            raise
        except Exception as exc:  # surface as a visible error
            error = str(exc)
            finish_reason = "error"
        finally:
            elapsed = time.time() - (first_token_time or start)
            tokens = self.model.count_tokens(full_text)
            if tokens is None:
                tokens = len(full_text.split())  # rough fallback
            tps = (tokens / elapsed) if elapsed > 0 else 0.0
            input_tokens = self._count_prompt_tokens(user_input)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            self.history.append({
                "role": "user", "content": user_input, "timestamp": now,
                "tokens": None, "tokens_per_sec": None, "finish_reason": None,
            })
            self.history.append({
                "role": "assistant", "content": full_text, "timestamp": now,
                "tokens": tokens, "tokens_per_sec": round(tps, 1),
                "finish_reason": finish_reason or "stop",
            })
            self.last_stats = {
                "text": full_text,
                "tokens": tokens,
                "input_tokens": input_tokens,
                "tps": round(tps, 1),
                "finish_reason": finish_reason or "stop",
                "error": error,
            }

            self._persist_exchange(user_input, full_text, input_tokens, tokens,
                                   round(tps, 1), finish_reason or "stop")

    def _persist_exchange(self, user_input, full_text, input_tokens,
                          output_tokens, tps, finish_reason):
        """Write the user+assistant pair to the database, tree-aware.

        Saves even when the conversation wasn't pre-created (safety net), and
        records the new message ids in ``last_stats`` so the UI can refresh and
        focus the active branch.
        """
        if self.chat_db is None:
            return
        try:
            if self.current_conversation_id is None:
                title = " ".join(user_input.split()[:6]).strip() or "New chat"
                self.current_conversation_id = self.chat_db.create_conversation(title)
                self._needs_title = True

            user_msg_id = self.chat_db.add_message(
                conversation_id=self.current_conversation_id,
                role="user", content=user_input,
                parent_message_id=self.current_parent_message_id,
            )
            assistant_msg_id = self.chat_db.add_message(
                conversation_id=self.current_conversation_id,
                role="assistant", content=full_text,
                parent_message_id=user_msg_id,
            )
            self.chat_db.add_message_stats(
                assistant_msg_id,
                input_tokens=input_tokens, output_tokens=output_tokens,
                tps=tps, finish_reason=finish_reason,
            )
            self.current_parent_message_id = assistant_msg_id

            self.last_stats["conversation_id"] = self.current_conversation_id
            self.last_stats["user_msg_id"] = user_msg_id
            self.last_stats["assistant_msg_id"] = assistant_msg_id
        except Exception as exc:  # never let a DB hiccup crash generation
            self.last_stats["db_error"] = str(exc)

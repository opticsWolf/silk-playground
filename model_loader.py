# model_loader.py
"""Thin wrapper around llama_cpp.Llama plus GGUF header inspection.

Nothing here touches Qt; the workers in workers.py drive the slow calls
(``read_gguf_metadata``, ``summarize_metadata`` and ``load``) on background
threads so the UI never blocks.
"""
import os
import inspect

from config import LOADER_DEFAULTS, GGUF_FILE_TYPES

# llama_cpp is required only to actually run a model. Import lazily/optionally so
# the app (and the test-suite) can start and inspect GGUF headers without it.
try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
    LLAMA_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on environment
    Llama = None
    LLAMA_AVAILABLE = False
    LLAMA_IMPORT_ERROR = str(exc)

try:
    from gguf import GGUFReader
    GGUF_AVAILABLE = True
except Exception:
    GGUFReader = None
    GGUF_AVAILABLE = False


def _coerce(value):
    """Turn numpy scalars / bytes / arrays from gguf into plain Python types."""
    # 0-d numpy scalar
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        try:
            value = value.item()
        except Exception:
            pass
    if isinstance(value, bytes):
        return value.decode("utf-8", "ignore")
    if isinstance(value, (list, tuple)):
        return [_coerce(v) for v in value]
    # numpy array -> list
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            return value.tolist()
        except Exception:
            pass
    return value


def _filter_kwargs_for(func, kwargs):
    """Keep only kwargs that ``func`` actually accepts (version-proofing)."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(kwargs)
    params = sig.parameters.values()
    if any(p.kind == p.VAR_KEYWORD for p in params):
        return dict(kwargs)
    allowed = {p.name for p in params}
    return {k: v for k, v in kwargs.items() if k in allowed}


class LlamaModel:
    def __init__(self):
        self.llm = None
        self.metadata = {}      # raw GGUF metadata of the loaded model
        self.summary = {}       # structured summary of the loaded model
        self.path = ""

    # ── GGUF header inspection (no tensors loaded) ───────────────────────

    @staticmethod
    def read_gguf_metadata(model_path):
        """Read GGUF header metadata without loading tensors.

        Returns a dict of metadata keys -> plain Python values (empty on failure).
        """
        if not GGUF_AVAILABLE or not model_path or not os.path.isfile(model_path):
            return {}
        try:
            reader = GGUFReader(model_path)
        except Exception:
            return {}
        metadata = {}
        for field in reader.fields.values():
            try:
                metadata[field.name] = _coerce(field.contents())
            except Exception:
                continue
        return metadata

    @staticmethod
    def summarize_metadata(metadata):
        """Condense raw GGUF metadata into the handful of fields the UI cares about."""
        if not metadata:
            return {}

        arch = str(metadata.get("general.architecture", "") or "").strip()

        def find(suffix):
            """Look up ``{arch}.{suffix}`` first, then any ``*.suffix``."""
            if arch:
                key = f"{arch}.{suffix}"
                if key in metadata:
                    return metadata[key]
            for k, v in metadata.items():
                if k.endswith("." + suffix) and not k.startswith("tokenizer."):
                    return v
            return None

        def as_int(v):
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        file_type = as_int(metadata.get("general.file_type"))
        quant = GGUF_FILE_TYPES.get(file_type, f"ftype {file_type}" if file_type is not None else None)

        param_count = metadata.get("general.parameter_count")
        size_label = metadata.get("general.size_label")
        if not size_label and isinstance(param_count, (int, float)) and param_count > 0:
            size_label = _humanize_params(param_count)

        return {
            "arch": arch or None,
            "name": (str(metadata.get("general.name")) if metadata.get("general.name") else None),
            "context_length": as_int(find("context_length")),
            "n_layers": as_int(find("block_count")),
            "embedding_length": as_int(find("embedding_length")),
            "n_heads": as_int(find("attention.head_count")),
            "quant": quant,
            "size_label": size_label,
            "has_chat_template": "tokenizer.chat_template" in metadata,
        }

    # ── Loading / unloading ──────────────────────────────────────────────

    def load(self, model_path, **kwargs):
        """Load a GGUF model. Returns a status string. Raises on failure.

        Runs synchronously and may take several seconds; call it from a worker
        thread (see workers.ModelLoadWorker).
        """
        if not LLAMA_AVAILABLE:
            raise RuntimeError(
                "llama_cpp is not installed. Install it with:\n"
                "    pip install llama-cpp-python\n"
                f"(import error: {LLAMA_IMPORT_ERROR})"
            )
        if not model_path or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        params = LOADER_DEFAULTS.copy()
        params.update(kwargs)

        # Cache the raw header for tokenizer/context queries and the info panel.
        self.metadata = self.read_gguf_metadata(model_path)
        self.summary = self.summarize_metadata(self.metadata)

        # Only pass kwargs this llama_cpp build understands (seed, flash_attn,
        # etc. come and go between releases).
        candidate = {
            "model_path": model_path,
            "n_ctx": params["n_ctx"],
            "n_batch": params["n_batch"],
            "n_threads": params["n_threads"],
            "n_gpu_layers": params["n_gpu_layers"],
            "use_mlock": params["use_mlock"],
            "use_mmap": params["use_mmap"],
            "seed": params["seed"],
            "verbose": False,
        }
        safe = _filter_kwargs_for(Llama.__init__, candidate)
        safe["model_path"] = model_path  # always required

        # Unload any previous model first to free memory.
        self.llm = None
        self.llm = Llama(**safe)
        self.path = model_path
        return f"Model loaded: {os.path.basename(model_path)}"

    def unload(self):
        self.llm = None
        self.metadata = {}
        self.summary = {}
        self.path = ""
        return "Model unloaded"

    def is_loaded(self):
        return self.llm is not None

    # ── Introspection of the *loaded* model ──────────────────────────────

    def n_ctx(self):
        """Active context window of the loaded model."""
        if not self.llm:
            return None
        try:
            return int(self.llm.n_ctx())
        except Exception:
            return None

    def n_ctx_train(self):
        """Context length the model was trained with (the hard maximum)."""
        if not self.llm:
            return None
        for getter in (
            lambda: self.llm.n_ctx_train(),
            lambda: self.llm._model.n_ctx_train(),
            lambda: self.llm.model.n_ctx_train(),
        ):
            try:
                v = getter()
                if v:
                    return int(v)
            except Exception:
                continue
        ctx = (self.summary or {}).get("context_length")
        return int(ctx) if ctx else None

    def describe(self):
        """Snapshot of the loaded model for the status bar / info panel."""
        name = (self.summary or {}).get("name")
        if not name and self.path:
            name = os.path.basename(self.path)
        return {
            "name": name,
            "path": self.path,
            "n_ctx": self.n_ctx(),
            "n_ctx_train": self.n_ctx_train(),
            "quant": (self.summary or {}).get("quant"),
            "arch": (self.summary or {}).get("arch"),
        }

    def count_tokens(self, text):
        """Accurate completion-token count using the model's own tokenizer."""
        if not self.llm or not text:
            return None
        try:
            toks = self.llm.tokenize(text.encode("utf-8", "ignore"),
                                     add_bos=False, special=False)
            return len(toks)
        except Exception:
            return None

    # ── Generation primitives (called by ChatEngine) ─────────────────────

    def create_chat_completion(self, messages, **kwargs):
        if not self.is_loaded():
            raise RuntimeError("No model loaded")
        return self.llm.create_chat_completion(messages=messages, **kwargs)

    def create_completion(self, prompt, **kwargs):
        if not self.is_loaded():
            raise RuntimeError("No model loaded")
        return self.llm.create_completion(prompt=prompt, **kwargs)


def _humanize_params(n):
    n = float(n)
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f}{unit}".replace(".0", "")
    return str(int(n))

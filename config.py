# config.py
"""Central configuration: paths, default parameters and small lookup tables."""
import os

APP_NAME = "Llama Playground"
APP_ORG = "LlamaPlayground"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_MODEL_PATH = ""
SETTINGS_FILE = os.path.join(BASE_DIR, "settings.json")
SYSTEM_PROMPT_CACHE_FILE = os.path.join(BASE_DIR, "system_prompt_cache.txt")

# A reasonable default thread count: half the logical cores, at least 1.
_DEFAULT_THREADS = max(1, (os.cpu_count() or 4) // 2)

LOADER_DEFAULTS = {
    "n_ctx": 4096,
    "n_batch": 512,
    "n_threads": _DEFAULT_THREADS,
    "n_gpu_layers": 0,
    "use_mlock": False,
    "use_mmap": True,
    "seed": -1,          # -1 => random each run
}

GENERATION_DEFAULTS = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.1,
    "max_tokens": 512,
    "stop": [],
    "seed": -1,
}

# Slider ceilings used before a model is known (a model can raise these).
CTX_SLIDER_CEIL = 32768
MAXTOK_SLIDER_CEIL = 8192

# llama.cpp LLAMA_FTYPE enum -> human label (common subset).
GGUF_FILE_TYPES = {
    0: "F32", 1: "F16",
    2: "Q4_0", 3: "Q4_1",
    7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
    19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M",
    30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
    33: "Q4_0_4_4", 34: "Q4_0_4_8", 35: "Q4_0_8_8",
    36: "TQ1_0", 37: "TQ2_0",
}

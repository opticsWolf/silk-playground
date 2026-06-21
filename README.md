# Silk Llama Playground

A small desktop playground for running local **GGUF** models through
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python), built with
PySide6.

## Run

```bash
pip install PySide6 llama-cpp-python gguf
python main.py
```

`gguf` is optional but recommended — it powers the "read the model header before
loading" feature. Without `llama-cpp-python` you can still inspect headers; you
just can't load a model.

## What's here

```
main.py            entry point (Fusion style + light stylesheet)
main_window.py     window, live transcript, streaming, stop/regenerate/clear
settings_dock.py   model path, loader/generation params, threaded header detection
history_dock.py    safe (escaped) session log with per-turn token stats
chat_engine.py     conversation state + streaming generation (chat template)
model_loader.py    llama_cpp wrapper + GGUF header reader/summariser
workers.py         QThread workers: metadata read, model load, generation
generation_worker.py  back-compat shim re-exporting the workers
config.py          paths, defaults, slider ceilings, ftype table
```

## Fixes & improvements over the original

**Reliable "generation finished" detection (the headline bug).**
The old code decided a stream was finished by checking whether a yielded tuple
had a non-zero token count — but `llama-cpp` doesn't include usage stats in
streaming chunks, so that sentinel was almost always zero. The finish callback
never fired, leaving Send disabled forever. Generation now finalises in a
`finally` block tied to the generator's lifetime, and the worker emits a single
`finished_ok`/`failed` signal that always fires — on normal completion, on
**Stop**, and on errors.

**Header auto-detection before loading.**
Typing or browsing to a `.gguf` path reads its header on a background thread
(debounced) and shows architecture, quantisation, trained context length, layer
count and whether it ships a chat template. Detected limits bound the Context /
Max-tokens / GPU-layers sliders automatically.

**Proper threading.**
Header reading *and* model loading run on `QThread` workers, so the UI never
freezes. Workers communicate with plain Qt signals instead of
`QMetaObject.invokeMethod` string dispatch.

**Uses the model's chat template.**
Generation goes through `create_chat_completion`, so the GGUF's own template
(ChatML / Llama-3 / Gemma / …) is applied instead of a hand-rolled
`user:/assistant:` prompt — markedly better output. Falls back to a generic
template if needed.

**Stop / Regenerate / Clear / Export**, live token + tok/s readout in the status
bar, a full conversation transcript in the centre pane (HTML-escaped), Enter to
send / Shift+Enter for a newline, menus and shortcuts.

**Robustness.** Loader only passes kwargs the installed `llama-cpp` build
accepts (so `seed` etc. coming and going between releases won't crash it),
random-seed toggle, accurate token counts via the model tokenizer, graceful
handling when `llama_cpp`/`gguf` aren't installed, and history is HTML-escaped.

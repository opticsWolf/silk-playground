# generation_worker.py
"""Backward-compatible shim. The real workers now live in workers.py."""
from workers import GenerationWorker, ModelLoadWorker, MetadataWorker  # noqa: F401

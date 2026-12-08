"""Shared HuggingFace model loading for CPU inference.

- float32: transformers 5 keeps a checkpoint's saved dtype, and float16 weights run
  about 10x slower on CPU (measured on this project's NLI model).
- Thread cap: on hybrid Intel CPUs, using every logical core was 2.5-3x slower than
  4 threads (measured). Override with TORCH_THREADS.
- Local cache first: avoids network round-trips (and stalls on flaky connections)
  when the model is already downloaded.
"""
from __future__ import annotations

import os
import threading

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)

_setup_lock = threading.Lock()
_setup_done = False


def prepare_torch() -> None:
    global _setup_done
    with _setup_lock:
        if _setup_done:
            return
        import torch
        from transformers.utils import logging as hf_logging

        from .config import _env_int

        threads = _env_int("TORCH_THREADS", 0, minimum=0) or min(4, os.cpu_count() or 4)
        torch.set_num_threads(threads)
        hf_logging.set_verbosity_error()
        _setup_done = True


def _dtype_kwargs() -> dict:
    import torch
    import transformers

    major = int(transformers.__version__.split(".")[0])
    return {"dtype": torch.float32} if major >= 5 else {"torch_dtype": torch.float32}


def load_model(loader, name: str, **kwargs):
    """loader is e.g. AutoModelForSeq2SeqLM; returns the model in float32, eval mode."""
    prepare_torch()
    kwargs = {**_dtype_kwargs(), **kwargs}
    try:
        model = loader.from_pretrained(name, local_files_only=True, **kwargs)
    except OSError:
        model = loader.from_pretrained(name, **kwargs)
    model.eval()
    return model


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    prepare_torch()
    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(name)

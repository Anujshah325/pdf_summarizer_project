"""Translate non-English text to English before summarization (MarianMT opus-mt-mul-en)."""
from __future__ import annotations

import threading

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from .chunking import chunk_text
from .errors import ModelLoadError

MAX_INPUT_TOKENS = 400  # Marian models accept 512; keep a margin


class Translator:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        try:
            from transformers import AutoModelForSeq2SeqLM

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModelForSeq2SeqLM, model_name).to(device)
        except Exception as exc:
            raise ModelLoadError(f"Could not load translation model '{model_name}': {exc}") from exc

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def translate(self, text: str) -> str:
        import torch

        parts = []
        for chunk in chunk_text(text, self.count_tokens, MAX_INPUT_TOKENS):
            inputs = self.tokenizer(chunk, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with self._lock, torch.inference_mode():
                output_ids = self.model.generate(**inputs, num_beams=4, max_new_tokens=512)
            parts.append(self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip())
        return " ".join(p for p in parts if p)

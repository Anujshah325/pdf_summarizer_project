"""Abstractive summarization with a seq2seq model, using map-reduce for long documents.

Works on transformers 4.x and 5.x: it calls the model directly instead of
pipeline("summarization"), a task that transformers 5 removed.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from .chunking import chunk_text
from .errors import ModelLoadError
from .textclean import tidy_summary

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LengthPreset:
    min_tokens: int
    max_tokens: int


LENGTH_PRESETS: dict[str, LengthPreset] = {
    "short": LengthPreset(30, 90),
    "medium": LengthPreset(60, 160),
    "detailed": LengthPreset(120, 300),
}
DEFAULT_LENGTH = "medium"

# Per-chunk summary size during the "map" step of a long document.
MAP_PRESET = LengthPreset(40, 130)
MAX_REDUCE_ROUNDS = 4


@dataclass
class SummaryOutput:
    text: str
    was_summarized: bool  # False when the input was already shorter than the target
    chunks: int
    rounds: int


class Summarizer:
    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._lock = threading.Lock()
        try:
            from transformers import AutoModelForSeq2SeqLM

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModelForSeq2SeqLM, model_name).to(device)
        except Exception as exc:  # network errors, missing files, bad model name
            raise ModelLoadError(f"Could not load summarization model '{model_name}': {exc}") from exc
        model_max = getattr(self.model.config, "max_position_embeddings", 1024) or 1024
        # Leave room for special tokens.
        self.max_input_tokens = min(int(model_max), 1024) - 24

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _generate(self, text: str, preset: LengthPreset) -> str:
        import torch

        input_tokens = self.count_tokens(text)
        # Never ask for more output than makes sense for the input: forcing a long
        # summary of a short passage is a known cause of invented content.
        max_new = max(16, min(preset.max_tokens, int(input_tokens * 0.8)))
        min_new = max(5, min(preset.min_tokens, max_new // 2, input_tokens // 3))
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=self.max_input_tokens
        ).to(self.device)
        with self._lock, torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                num_beams=4,
                min_length=0,  # override the model's built-in min_length=56
                min_new_tokens=min_new,
                max_new_tokens=max_new,
                no_repeat_ngram_size=3,
                length_penalty=2.0,  # the value this model was tuned with; measured best in evals
                early_stopping=True,
            )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    def summarize(self, text: str, length: str = DEFAULT_LENGTH) -> SummaryOutput:
        preset = LENGTH_PRESETS.get(length)
        if preset is None:
            raise ValueError(f"length must be one of {sorted(LENGTH_PRESETS)}")
        text = text.strip()
        if not text:
            raise ValueError("Cannot summarize empty text")

        total_tokens = self.count_tokens(text)
        if total_tokens <= preset.min_tokens:
            # Already shorter than the summary we would produce: return it unchanged.
            return SummaryOutput(tidy_summary(text), was_summarized=False, chunks=1, rounds=0)

        current = text
        chunks_first_round = 1
        rounds = 0
        # Map-reduce: summarize chunks, join, repeat until the text fits one window.
        while self.count_tokens(current) > self.max_input_tokens and rounds < MAX_REDUCE_ROUNDS:
            chunks = chunk_text(current, self.count_tokens, self.max_input_tokens)
            if rounds == 0:
                chunks_first_round = len(chunks)
            log.info("Summarizing %d chunks (round %d)", len(chunks), rounds + 1)
            current = "\n\n".join(self._generate(chunk, MAP_PRESET) for chunk in chunks)
            rounds += 1

        final = self._generate(current, preset)
        return SummaryOutput(tidy_summary(final), True, chunks_first_round, rounds + 1)

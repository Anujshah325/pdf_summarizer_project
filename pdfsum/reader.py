"""Extractive question answering with a learned "no answer" option.

The reader is a SQuAD 2.0 model (default deepset/tinyroberta-squad2). SQuAD 2.0 includes
unanswerable questions, so besides the best answer span the model scores a null answer
(the [CLS] position). The margin  best span score - null score  is the answerability
signal: a passage that does not contain the answer gets a negative margin.

Why not the reranker's score: a reranker measures *relevance*. Measured on the Q&A eval,
a sentence-level reranker answered "Who is the chief executive?" with a page title and
abstained on "How many students took part?" although the answer sentence was there.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from . import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from .errors import ModelLoadError


@dataclass
class Span:
    context: int  # index of the context it came from
    text: str
    start: int  # character offsets within that context
    end: int
    margin: float  # span score minus null score; > 0 means "the answer is here"


class Reader:
    def __init__(self, model_name: str, max_length: int = 384, stride: int = 128, max_answer_tokens: int = 40):
        try:
            from transformers import AutoModelForQuestionAnswering

            from .hf import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(model_name)
            self.model = load_model(AutoModelForQuestionAnswering, model_name)
        except Exception as exc:
            raise ModelLoadError(f"Could not load reader model '{model_name}': {exc}") from exc
        if not getattr(self.tokenizer, "is_fast", False):
            raise ModelLoadError(f"'{model_name}' needs a fast tokenizer (for character offsets)")
        self.max_length, self.stride, self.max_answer_tokens = max_length, stride, max_answer_tokens
        self._lock = threading.Lock()

    def read(self, question: str, contexts: list[str], top: int = 20) -> list[Span]:
        """The best span of every context (one per context), best margin first."""
        import torch

        if not contexts:
            return []
        encoded = self.tokenizer(
            [question] * len(contexts), contexts, truncation="only_second", max_length=self.max_length,
            stride=self.stride, return_overflowing_tokens=True, return_offsets_mapping=True, padding=True,
            return_tensors="pt",
        )
        owners = encoded.pop("overflow_to_sample_mapping").tolist()
        offsets = encoded.pop("offset_mapping").tolist()
        with self._lock, torch.inference_mode():
            output = self.model(**{k: v for k, v in encoded.items() if k in ("input_ids", "attention_mask")})
        starts, ends = output.start_logits.tolist(), output.end_logits.tolist()

        best: dict[int, Span] = {}
        for row, owner in enumerate(owners):
            sequence_ids = encoded.sequence_ids(row)
            in_context = [i for i, s in enumerate(sequence_ids) if s == 1]
            if not in_context:
                continue
            null = starts[row][0] + ends[row][0]
            start_order = sorted(in_context, key=lambda i: starts[row][i], reverse=True)[:top]
            end_order = sorted(in_context, key=lambda i: ends[row][i], reverse=True)[:top]
            for s in start_order:
                for e in end_order:
                    if e < s or e - s + 1 > self.max_answer_tokens:
                        continue
                    margin = starts[row][s] + ends[row][e] - null
                    if owner not in best or margin > best[owner].margin:
                        char_start, char_end = offsets[row][s][0], offsets[row][e][1]
                        best[owner] = Span(owner, contexts[owner][char_start:char_end].strip(), char_start,
                                           char_end, margin)
        return sorted(best.values(), key=lambda span: span.margin, reverse=True)


_lock = threading.Lock()
_reader: Reader | None = None


def get_reader() -> Reader:
    global _reader
    with _lock:
        if _reader is None:
            _reader = Reader(config.get_settings().reader_model)
        return _reader

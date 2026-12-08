"""Hallucination-detection benchmark: can the checkers tell a true sentence from a corrupted one?

    python -m evals.hallucination_bench

Real sentences from the 4-page digest are corrupted in controlled ways (FactCC-style
synthetic errors), each cited to the page it came from:

  number     a figure is changed              "410,000 trips" -> "820,001 trips"
  entity     a name is replaced               "Harbor Credit Union" -> "Meridian Savings Bank"
  negation   the claim is negated or un-negated   "will continue" -> "will not continue"
  direction  a comparison is reversed         "higher" -> "lower", "rose" -> "fell"
  addition   an unsupported clause is added   "..., funded by a national lottery grant."
  original   the sentence unchanged (control: should be accepted)

Checkers:
  pipeline verifier   the full verify.py stack (DeBERTa-base NLI + exact-match + decomposition)
  independent NLI     the eval metric (DeBERTa-small, sentence-level premises)
  exact-match only    names/numbers/URLs missing from the cited page (entities.py alone)

Reports, per error type, the share each checker catches (recall), and on the originals the
share wrongly rejected (false-alarm rate), with 95% bootstrap intervals.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

from pdfsum.chunking import split_sentences
from pdfsum.entities import entity_mentions, unsupported_mentions

from .compare import _cell, bootstrap_mean
from .qa_cases import digest_document
from .run import ROOT

FAKE_NAMES = ["Meridian Savings Bank", "Alan Porter", "Westbrook Council", "Lakeside Transit Authority"]
NEGATIONS = [(" will not ", " will "), (" will ", " will not "), (" cannot ", " can "), (" can ", " cannot "),
             (" must never ", " must "), (" must ", " must not "), (" were ", " were not "), (" is ", " is not "),
             (" are ", " are not "), (" was ", " was not ")]
DIRECTIONS = [("higher", "lower"), ("lower", "higher"), ("rose", "fell"), ("fell", "rose"), ("more", "fewer"),
              ("less", "more"), ("grew", "shrank"), ("double", "half"), ("reduce", "increase"), ("longer", "shorter")]
ADDITIONS = [", funded by a national lottery grant", ", according to a 2019 government audit",
             ", following complaints from the regional ombudsman"]
TYPES = ["number", "entity", "negation", "direction", "addition"]


def perturb(sentence: str, kind: str, page_text: str, rng: random.Random) -> str | None:
    if kind == "number":
        numbers = [m for m in re.finditer(r"\d[\d,.]*\d|\d", sentence)]
        if not numbers:
            return None
        m = rng.choice(numbers)
        value = float(m.group(0).replace(",", "").rstrip("."))
        new = int(value * 2 + 1) if value < 1900 or value > 2100 else int(value) + 3  # years stay plausible
        replacement = f"{new:,}" if "," in m.group(0) else str(new)
        return sentence[: m.start()] + replacement + sentence[m.end():]
    if kind == "entity":
        names = [e for e in entity_mentions(sentence) if not re.fullmatch(r"[\d,.]+", e) and " " in e]
        if not names:
            return None
        return sentence.replace(names[0], rng.choice([n for n in FAKE_NAMES if n not in page_text]), 1)
    if kind == "negation":
        for old, new in NEGATIONS:
            if old in f" {sentence} ":
                result = f" {sentence} ".replace(old, new, 1).strip()
                if "not not" not in result and "never not" not in result:
                    return result
        return None
    if kind == "direction":
        for old, new in DIRECTIONS:
            if re.search(rf"\b{old}\b", sentence):
                return re.sub(rf"\b{old}\b", new, sentence, count=1)
        return None
    if kind == "addition":
        return sentence.rstrip(".") + rng.choice(ADDITIONS) + "."
    raise ValueError(kind)


def build_cases(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    document = digest_document()
    cases = []
    for page in document.pages:
        sentences = [s for s in split_sentences(page.text) if len(s.split()) >= 8 and s.endswith(".")]
        for sentence in sentences:
            cases.append({"page": page.number, "type": "original", "text": sentence, "label": 1})
            for kind in TYPES:
                corrupted = perturb(sentence, kind, page.text, rng)
                if corrupted and corrupted != sentence:
                    cases.append({"page": page.number, "type": kind, "text": corrupted, "source": sentence, "label": 0})
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    from pdfsum.pipeline import get_verifier
    from pdfsum.verify import UNSUPPORTED, DraftSentence

    from .faithfulness import THRESHOLD, score_sentences

    document = digest_document()
    cases = build_cases()
    print(f"{len(cases)} sentences ({sum(c['label'] == 0 for c in cases)} corrupted). Verifying ...", flush=True)
    verdicts = get_verifier().verify([DraftSentence(c["text"], [c["page"]]) for c in cases], document)
    independent = score_sentences([{"text": c["text"], "pages": [c["page"]]} for c in cases], document,
                                  pages_known=True)["details"]
    for case, verdict, detail in zip(cases, verdicts, independent):
        case["verifier_accepts"] = verdict.verdict != UNSUPPORTED
        case["verifier_verdict"] = verdict.verdict
        case["nli_accepts"] = detail["support"] >= THRESHOLD
        case["nli_support"] = detail["support"]
        case["exact_accepts"] = not unsupported_mentions(case["text"], document.page(case["page"]).text)

    checkers = {"pipeline verifier": "verifier_accepts", "independent NLI": "nli_accepts",
                "exact-match only": "exact_accepts"}
    lines = [f"# Hallucination-detection benchmark ({datetime.now():%Y-%m-%d %H:%M})", "",
             "Sentences from the 4-page digest, corrupted in controlled ways and cited to their true page. "
             "Cells: share caught (corrupted rows) or share wrongly rejected (original rows), "
             "mean [95% bootstrap interval].", "",
             "| Error type | n | " + " | ".join(checkers) + " |", "|---|---|" + "---|" * len(checkers)]
    for kind in TYPES + ["original"]:
        rows = [c for c in cases if c["type"] == kind]
        if not rows:
            continue
        if kind == "original":
            cells = [_cell(bootstrap_mean([float(not c[key]) for c in rows])) for key in checkers.values()]
            label = "original: false alarms ↓"
        else:
            cells = [_cell(bootstrap_mean([float(not c[key]) for c in rows])) for key in checkers.values()]
            label = f"{kind}: caught ↑"
        lines.append(f"| {label} | {len(rows)} | " + " | ".join(cells) + " |")
    corrupted = [c for c in cases if c["label"] == 0]
    lines.append(f"| **all corrupted: caught ↑** | {len(corrupted)} | " + " | ".join(
        _cell(bootstrap_mean([float(not c[key]) for c in corrupted])) for key in checkers.values()) + " |")
    lines += ["", "## Missed corruptions (pipeline verifier)", ""]
    for c in corrupted:
        if c["verifier_accepts"]:
            lines.append(f"- *{c['type']}*: {c['text']}  \n  source: {c['source']}")
    lines += ["", "## Originals rejected (pipeline verifier)", ""]
    lines += [f"- {c['text']}" for c in cases if c["type"] == "original" and not c["verifier_accepts"]] or ["- none"]

    out_dir = args.out or ROOT / "results" / f"hallucination-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

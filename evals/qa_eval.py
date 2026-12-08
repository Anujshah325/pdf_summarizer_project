"""Evaluate document Q&A: retrieval ablation, answers, citations and abstention.

    python -m evals.qa_eval                 # local answers (+ Gemini answers when GEMINI_API_KEY is set)
    python -m evals.qa_eval --retrieval-only

Retrieval (answerable questions; the gold page is known):
  recall@k   the gold page is among the top-k passages
  MRR        1 / rank of the first passage from the gold page
Answers:
  accuracy           answered, and the answer contains a gold answer string
  citation accuracy  answered, and a citation points at the gold page
  answered rate      share of answerable questions that got an answer
  abstention rate    share of UNanswerable questions correctly declined
The local answerer abstains below a reranker-score threshold; a sweep shows the trade-off
between answering more and declining correctly.

Writes report.md and qa.json to evals/results/qa-<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from pdfsum.config import get_settings
from pdfsum.qa import ABSTAIN_SCORE, MODES, Retriever, answer_question, get_embedder, get_reranker

from .compare import _cell, bootstrap_mean
from .qa_cases import ANSWERABLE, UNANSWERABLE, digest_document
from .run import ROOT

KS = (1, 3, 5)


def contains_answer(answer: str, golds: list[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(g)}(?!\w)", answer, re.I) for g in golds)


def retrieval_ablation(document) -> dict:
    embedder, reranker = get_embedder(), get_reranker()
    results = {}
    for mode in MODES:
        retriever = Retriever(document, mode=mode, embedder=embedder, reranker=reranker)
        rows = []
        for question, page, _, paraphrase in ANSWERABLE:
            pages = [h.passage.page for h in retriever.search(question, k=max(KS))]
            rank = next((i for i, p in enumerate(pages, start=1) if p == page), None)
            rows.append({"question": question, "paraphrase": paraphrase, "pages": pages,
                         **{f"recall@{k}": float(page in pages[:k]) for k in KS},
                         "mrr": 1.0 / rank if rank else 0.0})
        results[mode] = rows
    return results


def answer_all(document, backend: str, threshold: float) -> list[dict]:
    retriever = Retriever(document)
    rows = []
    for question, page, golds, paraphrase in ANSWERABLE:
        a = answer_question(question, retriever=retriever, backend=backend, threshold=threshold)
        rows.append({"question": question, "answerable": True, "paraphrase": paraphrase, "gold_page": page,
                     "answered": a.answerable, "answer": a.answer, "pages": [c["page"] for c in a.citations],
                     "confidence": a.confidence, "correct": a.answerable and contains_answer(a.answer, golds),
                     "cited_ok": a.answerable and page in [c["page"] for c in a.citations],
                     "reason": a.reason, "usage": a.usage, "seconds": a.seconds})
    for question in UNANSWERABLE:
        a = answer_question(question, retriever=retriever, backend=backend, threshold=threshold)
        rows.append({"question": question, "answerable": False, "answered": a.answerable, "answer": a.answer,
                     "confidence": a.confidence, "reason": a.reason, "usage": a.usage, "seconds": a.seconds})
    return rows


def answer_metrics(rows: list[dict]) -> dict:
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    return {
        "accuracy": bootstrap_mean([float(r["correct"]) for r in positive]),
        "citation_accuracy": bootstrap_mean([float(r["cited_ok"]) for r in positive]),
        "answered_rate": bootstrap_mean([float(r["answered"]) for r in positive]),
        "abstention_rate": bootstrap_mean([float(not r["answered"]) for r in negative]),
        "seconds": bootstrap_mean([r["seconds"] for r in rows]),
    }


def threshold_sweep(rows: list[dict], thresholds=(-6, -4, -2, 0, 2, 4, 6, 8)) -> list[dict]:
    """Re-decide the local answers offline at other thresholds (scores were recorded at -inf)."""
    sweep = []
    for t in thresholds:
        answered = [r for r in rows if r["confidence"] is not None and r["confidence"] >= t]
        positive = [r for r in rows if r["answerable"]]
        negative = [r for r in rows if not r["answerable"]]
        sweep.append({
            "threshold": t,
            "accuracy": sum(1 for r in positive if r in answered and r["correct"]) / len(positive),
            "abstention_rate": sum(1 for r in negative if r not in answered) / len(negative),
        })
    return sweep


def write_report(out_dir: Path, ablation, answers, sweep, skipped_gemini: bool) -> Path:
    n_para = sum(1 for q in ANSWERABLE if q[3])
    lines = [
        f"# Q&A evaluation ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"Document: 4-page digest. {len(ANSWERABLE)} answerable questions ({n_para} paraphrased), "
        f"{len(UNANSWERABLE)} unanswerable. Cells: mean [95% bootstrap interval].",
        "",
        "## Retrieval ablation",
        "",
        "| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR | Recall@1 (paraphrased only) |",
        "|---|---|---|---|---|---|",
    ]
    for mode, rows in ablation.items():
        para = [r["recall@1"] for r in rows if r["paraphrase"]]
        lines.append(f"| {mode} | " + " | ".join(_cell(bootstrap_mean([r[m] for r in rows]))
                                                for m in ("recall@1", "recall@3", "recall@5", "mrr"))
                     + f" | {_cell(bootstrap_mean(para))} |")
    if answers:
        lines += ["", "## Answers", "", "| Answerer | Accuracy | Citation accuracy | Answered | Abstained when unanswerable | Seconds |",
                  "|---|---|---|---|---|---|"]
        for name, rows in answers.items():
            m = answer_metrics(rows)
            lines.append(f"| {name} | " + " | ".join(_cell(m[k]) for k in
                                                    ("accuracy", "citation_accuracy", "answered_rate", "abstention_rate", "seconds")) + " |")
        if skipped_gemini:
            lines.append("\nGemini answers not run: GEMINI_API_KEY is not set.")
    if sweep:
        lines += ["", f"## Local abstention threshold (reader margin = best span - no-answer score; default {ABSTAIN_SCORE})", "",
                  "| Threshold | Accuracy on answerable | Abstention on unanswerable |", "|---|---|---|"]
        lines += [f"| {s['threshold']} | {s['accuracy']:.2f} | {s['abstention_rate']:.2f} |" for s in sweep]
    for name, rows in answers.items():
        lines += ["", f"## {name}: every question", "", "| Question | Answer | Pages | OK |", "|---|---|---|---|"]
        for r in rows:
            ok = ("✔" if r["correct"] else "✘") if r["answerable"] else ("✔" if not r["answered"] else "✘ (should abstain)")
            answer = r["answer"].replace("|", "/")[:140]
            lines.append(f"| {r['question']} | {answer} | {','.join(map(str, r.get('pages', [])))} | {ok} |")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    document = digest_document()
    print("Retrieval ablation ...", flush=True)
    ablation = retrieval_ablation(document)
    answers, sweep = {}, []
    has_key = bool(get_settings().gemini_api_key)
    if not args.retrieval_only:
        print("Local answers ...", flush=True)
        raw = answer_all(document, "local", threshold=float("-inf"))  # record every score, decide below
        sweep = threshold_sweep(raw)
        decided = []
        for r in raw:
            keep = r["confidence"] is not None and r["confidence"] >= ABSTAIN_SCORE
            decided.append({**r, "answered": keep, "answer": r["answer"] if keep else "(abstained)",
                            "correct": bool(r.get("correct")) and keep, "cited_ok": bool(r.get("cited_ok")) and keep})
        answers["local (SQuAD 2.0 reader)"] = decided
        if has_key:
            print("Gemini answers ...", flush=True)
            answers["gemini + verify"] = answer_all(document, "gemini", ABSTAIN_SCORE)

    out_dir = args.out or ROOT / "results" / f"qa-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qa.json").write_text(json.dumps({"ablation": ablation, "answers": answers, "sweep": sweep},
                                                indent=2, ensure_ascii=False), encoding="utf-8")
    report = write_report(out_dir, ablation, answers, sweep, skipped_gemini=not has_key and not args.retrieval_only)
    print(report.read_text(encoding="utf-8"))
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

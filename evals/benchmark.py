"""Public-benchmark run: GovReport (US Government Accountability Office reports with
expert-written summaries), turned into real PDFs and run end to end.

    python -m evals.benchmark --fetch                  # download the test-split sample once
    python -m evals.benchmark                          # local systems (+ Gemini ones with a key)
    python -m evals.benchmark --systems local,local+verify --max-words 7000

Sample: the first 20 rows of the GovReport test split (ccdv/govreport-summarization,
via the Hugging Face datasets-server API), keeping reports of at most --max-words words
so CPU-only runs finish in reasonable time. This selection favours shorter reports;
it is stated in the report.

Metrics: ROUGE-1/2/L F1 against the reference summary (overlap with what an expert
wrote), plus the reference-free faithfulness metrics from evals.faithfulness. ROUGE
rewards copying the expert's wording; faithfulness rewards saying only true things.
Writes leaderboard.md and benchmark.json to evals/results/benchmark-<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

from pdfsum import PDFSummarizerError, summarize_pdf
from pdfsum.config import get_settings

from . import metrics
from . import pdf_factory as pf
from .compare import leaderboard
from .run import ROOT, SYSTEMS

PUBLIC = ROOT / "dataset" / "public"
RAW = PUBLIC / "govreport_rows_raw.json"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=ccdv/govreport-summarization"
            "&config=document&split=test&offset=0&length=20")

BENCH_METRICS = {
    "rouge1": ("ROUGE-1 F1", True),
    "rouge2": ("ROUGE-2 F1", True),
    "rougeL": ("ROUGE-L F1", True),
    "nli_support_rate": ("NLI support (independent)", True),
    "citation_precision": ("Citation precision", True),
    "unsupported_entity_rate": ("Unsupported entities", False),
    "summary_words": ("Words", None),
    "seconds": ("Seconds / summary", False),
    "llm_tokens": ("LLM tokens / summary", False),
}


def fetch() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    response = requests.get(ROWS_URL, timeout=120)
    response.raise_for_status()
    RAW.write_bytes(response.content)
    print(f"Saved {len(response.json()['rows'])} rows to {RAW}")


def load_sample(max_words: int, limit: int) -> list[dict]:
    rows = json.loads(RAW.read_text(encoding="utf-8"))["rows"]
    sample = []
    for row in rows:
        report, summary = str(row["row"]["report"]), str(row["row"]["summary"])
        if len(report.split()) <= max_words:
            sample.append({"id": f"govreport_{row['row_idx']}", "report": report, "reference": summary})
    return sample[:limit]


def make_pdf(case: dict) -> Path:
    path = PUBLIC / "pdf" / f"{case['id']}.pdf"
    if not path.is_file():
        # Paragraph breaks every ~5 sentences keep the layout readable; the text is unchanged.
        sentences = case["report"].replace("\n", " ").split(". ")
        paragraphs = [". ".join(sentences[i : i + 5]) for i in range(0, len(sentences), 5)]
        pf.make_text_pdf(path, f"GovReport {case['id'].split('_')[1]}", "\n\n".join(paragraphs))
    return path


def run_case(case: dict, system: str, length: str, nli: bool) -> dict:
    from .faithfulness import document_from_result, score_sentences

    record = {"id": case["id"], "kind": "quality", "file": str(make_pdf(case))}
    started = time.perf_counter()
    try:
        result = summarize_pdf(record["file"], length=length, **SYSTEMS[system])
    except PDFSummarizerError as exc:
        return {**record, "status": "error", "error": str(exc), "seconds": round(time.perf_counter() - started, 2)}
    record["seconds"] = round(time.perf_counter() - started, 2)
    sentences = [{k: s.get(k) for k in ("text", "pages", "verdict", "action")} for s in result.sentences]
    rate, unsupported = metrics.unsupported_entities(result.summary, result.extracted_text)
    record.update(status="ok", summary=result.summary, sentences=sentences, pages=result.page_count,
                  verification=result.verification, usage=result.usage,
                  summary_words=metrics.word_count(result.summary), unsupported_entity_rate=round(rate, 3),
                  unsupported_entities=unsupported, **metrics.rouge(result.summary, case["reference"]))
    if nli:
        document, pages_known = document_from_result(result)
        scored = score_sentences(sentences, document, pages_known)
        record.update({k: v for k, v in scored.items() if k != "details"}, nli_details=scored["details"])
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download the sample first")
    parser.add_argument("--systems", help="comma-separated; first is the baseline")
    parser.add_argument("--length", default="detailed", choices=["short", "medium", "detailed"])
    parser.add_argument("--max-words", type=int, default=7000)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--no-nli", dest="nli", action="store_false")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.fetch or not RAW.is_file():
        fetch()
    sample = load_sample(args.max_words, args.limit)
    has_key = bool(get_settings().gemini_api_key)
    wanted = args.systems.split(",") if args.systems else list(SYSTEMS)
    skipped = [s for s in wanted if SYSTEMS[s]["backend"] == "gemini" and not has_key]
    systems = [s for s in wanted if s not in skipped]
    print(f"{len(sample)} GovReport documents; systems: {', '.join(systems)}"
          + (f" (skipped without GEMINI_API_KEY: {', '.join(skipped)})" if skipped else ""))

    results: dict[str, list[dict]] = {}
    for system in systems:
        print(f"\n== {system} ==")
        results[system] = []
        for case in sample:
            print(f"- {case['id']} ...", end=" ", flush=True)
            record = run_case(case, system, args.length, args.nli)
            results[system].append(record)
            print(record["status"], f"{record['seconds']}s")

    out_dir = args.out or ROOT / "results" / f"benchmark-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps({"systems": systems, "skipped": skipped, "cases": results},
                                                       indent=2, ensure_ascii=False), encoding="utf-8")
    board = leaderboard(results, args, BENCH_METRICS, title="GovReport benchmark")
    board += (f"\nSample: {len(sample)} reports of at most {args.max_words} words from the first 20 rows of the "
              "GovReport test split; summary length preset: " + args.length + ".\n")
    if skipped:
        board += f"Not run (no GEMINI_API_KEY): {', '.join(skipped)}.\n"
    (out_dir / "leaderboard.md").write_text(board, encoding="utf-8")
    print("\n" + board)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

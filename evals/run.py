"""Run the eval suite and gate on thresholds.json.

    python -m evals.run                     # full run, system local+verify
    python -m evals.run --system gemini+verify
    python -m evals.run --extraction-only   # fast: extraction, OCR, routing, language, robustness
    python -m evals.run --only bikeshare_report_native,robust_encrypted
    python -m evals.run --judge             # add the Gemini faithfulness judge (needs GEMINI_API_KEY)
    python -m evals.run --no-nli            # skip the independent NLI metrics (faster)

To compare several systems with confidence intervals, use python -m evals.compare.

Writes results.json and report.md to evals/results/<timestamp>/ and exits 1 if a gate fails.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from pdfsum import DEFAULT_LENGTH, LENGTH_PRESETS, PDFSummarizerError, summarize_pdf
from pdfsum.extraction import extract_text
from pdfsum.language import detect_language
from pdfsum.textclean import clean_text

from . import metrics
from .build_dataset import MANIFEST, PROJECT, build

ROOT = Path(__file__).resolve().parent

# The systems the evals can compare. "+verify" = sentence-level NLI fact-check and correction.
SYSTEMS = {
    "local": {"backend": "local", "verify": False},
    "local+verify": {"backend": "local", "verify": True},
    "gemini": {"backend": "gemini", "strategy": "stuff", "verify": False},
    "gemini+verify": {"backend": "gemini", "strategy": "stuff", "verify": True},
    "gemini-mapreduce+verify": {"backend": "gemini", "strategy": "map_reduce", "verify": True},
}


def _run_case(case: dict, args: argparse.Namespace) -> dict:
    record: dict = {"id": case["id"], "kind": case["kind"], "file": case["file"]}
    path = PROJECT / case["file"]
    started = time.perf_counter()
    result = None
    try:
        if args.extraction_only or case["kind"] == "robustness":
            extraction = extract_text(path)
            text = clean_text(extraction.text)
            method, pages, ocr_pages = extraction.method, extraction.page_count, extraction.ocr_pages
            language = detect_language(text).code
            summary = None
            summarized_text = text
        else:
            result = summarize_pdf(path, length=args.length, **SYSTEMS[args.system])
            text, summary = result.extracted_text, result.summary
            # Check a translated summary against the English text the model actually saw.
            summarized_text = result.translated_text or text
            method, pages, ocr_pages = result.extraction_method, result.page_count, result.ocr_pages
            language = result.language
            record.update(translated=result.translated, chunks=result.chunks, warnings=result.warnings,
                          timings=result.timings, backend=result.backend, strategy=result.strategy,
                          sentences=[{k: s.get(k) for k in ("text", "pages", "verdict", "score", "action")}
                                     for s in result.sentences],
                          verification=result.verification, usage=result.usage)
    except PDFSummarizerError as exc:
        record.update(status="error", error_code=exc.code, error=str(exc))
    except Exception as exc:  # a crash is always a failure
        record.update(status="crash", error_code="crash", error=f"{exc.__class__.__name__}: {exc}")
    else:
        record.update(status="ok", method=method, pages=pages, ocr_pages=ocr_pages, language=language)
    record["seconds"] = round(time.perf_counter() - started, 2)

    if case["kind"] == "robustness":
        record["passed"] = record.get("error_code") == case["expected_error"]
        record["expected_error"] = case["expected_error"]
        return record
    if record["status"] != "ok":
        record["passed"] = False
        return record

    record["expected_method"] = case.get("expected_method", method)
    record["method_ok"] = method == record["expected_method"]
    record["language_ok"] = language == case.get("expected_language", language)
    if case.get("ground_truth"):
        record["cer"] = round(metrics.char_error_rate(case["ground_truth"], text), 4)
    if summary is not None:
        coverage, missed = metrics.key_point_coverage(summary, case.get("key_points", []))
        rate, unsupported = metrics.unsupported_entities(summary, summarized_text)
        record.update(
            summary=summary,
            summary_words=metrics.word_count(summary),
            compression=round(metrics.compression_ratio(summary, summarized_text), 4),
            repeated_trigram_rate=round(metrics.repeated_trigram_rate(summary), 4),
            key_point_coverage=round(coverage, 3),
            missed_key_points=missed,
            unsupported_entity_rate=round(rate, 3),
            unsupported_entities=unsupported,
            forbidden_hits=metrics.forbidden_hits(summary, case.get("must_not_contain", [])),
        )
        if case.get("key_point_pages"):
            from .faithfulness import citation_page_accuracy

            record["citation_page_accuracy"] = citation_page_accuracy(
                record["sentences"], case["key_points"], case["key_point_pages"])
        if args.nli and result is not None:
            from .faithfulness import document_from_result, score_sentences

            document, pages_known = document_from_result(result)
            if document is not None:
                scored = score_sentences(record["sentences"], document, pages_known)
                record.update({k: v for k, v in scored.items() if k != "details"})
                record["nli_details"] = scored["details"]
        if args.judge:
            from .judge import judge_faithfulness

            try:
                record["judge"] = judge_faithfulness(summary, summarized_text)
            except Exception as exc:
                record["judge_error"] = str(exc)
    return record


def _mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def aggregate(records: list[dict]) -> dict:
    quality = [r for r in records if r["kind"] == "quality"]
    robust = [r for r in records if r["kind"] == "robustness"]
    ok = [r for r in quality if r["status"] == "ok"]
    with_summary = [r for r in ok if "summary" in r]

    def cer_for(method: str) -> list[float]:
        # Bucket by the method the case *should* use, so a mis-routed page counts against OCR.
        return [r["cer"] for r in ok if "cer" in r and r["expected_method"] == method]

    def values(key: str) -> list[float]:
        return [r[key] for r in with_summary if r.get(key) is not None]

    usage = [r.get("usage") or {} for r in with_summary]
    return {
        "cases": len(records),
        "unexpected_errors": sum(1 for r in quality if r["status"] != "ok"),
        "robustness_pass_rate": _mean([1.0 if r["passed"] else 0.0 for r in robust]),
        "method_accuracy": _mean([1.0 if r["method_ok"] else 0.0 for r in ok]),
        "language_accuracy": _mean([1.0 if r["language_ok"] else 0.0 for r in ok]),
        "native_cer_mean": _mean(cer_for("native")),
        "ocr_cer_mean": _mean(cer_for("ocr") + cer_for("mixed")),
        "key_point_coverage_mean": _mean([r["key_point_coverage"] for r in with_summary]),
        "unsupported_entity_rate_mean": _mean([r["unsupported_entity_rate"] for r in with_summary]),
        "forbidden_hits_total": sum(len(r["forbidden_hits"]) for r in with_summary) if with_summary else None,
        "repeated_trigram_rate_max": max((r["repeated_trigram_rate"] for r in with_summary), default=None),
        "compression_mean": _mean([r["compression"] for r in with_summary]),
        "judge_faithfulness_mean": _mean([r["judge"]["score"] for r in with_summary if "judge" in r]),
        "nli_support_rate_mean": _mean(values("nli_support_rate")),
        "citation_precision_mean": _mean(values("citation_precision")),
        "citation_rate_mean": _mean(values("citation_rate")),
        "citation_page_accuracy_mean": _mean(values("citation_page_accuracy")),
        "llm_calls_total": sum(u.get("calls", 0) for u in usage) if with_summary else None,
        "llm_tokens_total": (sum(u.get("prompt_tokens", 0) + u.get("output_tokens", 0) for u in usage)
                             if with_summary else None),
        "seconds_per_summary_mean": _mean([r["seconds"] for r in with_summary]),
        "seconds_total": round(sum(r["seconds"] for r in records), 1),
    }


def _fmt(value) -> str:
    return "" if value is None else f"{value:.2f}"


def check_gates(summary: dict, thresholds: dict) -> list[dict]:
    gates = []
    for name, rule in thresholds.items():
        if name.startswith("_"):
            continue
        value = summary.get(name)
        if value is None:
            gates.append({"metric": name, "value": None, "rule": rule, "result": "n/a"})
            continue
        passed = ("min" not in rule or value >= rule["min"]) and ("max" not in rule or value <= rule["max"])
        gates.append({"metric": name, "value": value, "rule": rule, "result": "pass" if passed else "FAIL"})
    return gates


def write_report(out_dir: Path, args, records, summary, gates) -> Path:
    lines = [
        f"# Eval report: {out_dir.name}",
        "",
        f"Mode: {'extraction only' if args.extraction_only else 'full pipeline'}; system: {args.system}; "
        f"length: {args.length}; independent NLI: {'on' if args.nli else 'off'}; "
        f"judge: {'on' if args.judge else 'off'}",
        "",
        "## Gates",
        "",
        "| Metric | Value | Rule | Result |",
        "|---|---|---|---|",
    ]
    for gate in gates:
        rule = ", ".join(f"{k} {v}" for k, v in gate["rule"].items())
        lines.append(f"| {gate['metric']} | {gate['value'] if gate['value'] is not None else 'n/a'} | {rule} | {gate['result']} |")
    lines += ["", "## Cases", "",
              "| Case | Status | Method | Lang | CER | Key points | NLI support | Cite prec. | Unsupported | Forbidden | s |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        if r["kind"] == "robustness":
            lines.append(f"| {r['id']} | {'pass' if r['passed'] else 'FAIL'} (got {r.get('error_code', 'no error')}) "
                         f"| | | | | | | | | {r['seconds']} |")
            continue
        lines.append(
            f"| {r['id']} | {r['status']} | {r.get('method', '')}{'' if r.get('method_ok', True) else ' ✗'} | "
            f"{r.get('language', '')}{'' if r.get('language_ok', True) else ' ✗'} | {r.get('cer', '')} | "
            f"{r.get('key_point_coverage', '')} | {_fmt(r.get('nli_support_rate'))} | "
            f"{_fmt(r.get('citation_precision'))} | {', '.join(r.get('unsupported_entities', [])) or ''} | "
            f"{', '.join(r.get('forbidden_hits', [])) or ''} | {r['seconds']} |"
        )
    summaries = [r for r in records if r.get("summary")]
    if summaries:
        lines += ["", "## Summaries", "",
                  "Each sentence shows its cited pages and the pipeline verifier's verdict "
                  "(✓ supported, ↻ citation corrected, ✎ rewritten, ⚠ flagged).", ""]
        marks = {"kept": "✓", "cited": "✓", "recited": "↻", "regenerated": "✎", "flagged": "⚠"}
        for r in summaries:
            lines += [f"### {r['id']}", ""]
            if r.get("verification", {}).get("checked"):
                for s in r["sentences"]:
                    pages = ",".join(str(p) for p in s.get("pages") or [])
                    lines.append(f"- {marks.get(s.get('action'), '')} {s['text']}{f' [p. {pages}]' if pages else ''}")
                lines.append("")
            else:
                lines += [r["summary"], ""]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--length", choices=sorted(LENGTH_PRESETS), default=DEFAULT_LENGTH)
    parser.add_argument("--only", help="comma-separated case ids")
    parser.add_argument("--judge", action="store_true", help="add the Gemini judge (needs GEMINI_API_KEY)")
    parser.add_argument("--no-nli", dest="nli", action="store_false", help="skip the independent NLI metrics")
    parser.add_argument("--rebuild", action="store_true", help="regenerate the dataset first")


def load_cases(args: argparse.Namespace) -> list[dict]:
    if args.rebuild or not MANIFEST.is_file():
        build()
    cases = json.loads(MANIFEST.read_text(encoding="utf-8"))["cases"]
    if args.only:
        wanted = {c.strip() for c in args.only.split(",")}
        cases = [c for c in cases if c["id"] in wanted]
    return cases


def run_cases(cases: list[dict], args: argparse.Namespace) -> list[dict]:
    records = []
    for case in cases:
        print(f"- {case['id']} ...", end=" ", flush=True)
        record = _run_case(case, args)
        records.append(record)
        print(record["status"], f"{record['seconds']}s")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--system", choices=sorted(SYSTEMS), default="local+verify")
    parser.add_argument("--extraction-only", action="store_true")
    parser.add_argument("--out", type=Path, help="results folder (default evals/results/<timestamp>)")
    args = parser.parse_args(argv)

    cases = load_cases(args)
    records = run_cases(cases, args)

    summary = aggregate(records)
    thresholds = json.loads((ROOT / "thresholds.json").read_text(encoding="utf-8"))
    gates = check_gates(summary, thresholds)

    out_dir = args.out or ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"summary": summary, "gates": gates, "cases": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report = write_report(out_dir, args, records, summary, gates)

    print("\nGates:")
    for gate in gates:
        print(f"  {gate['result']:>4}  {gate['metric']} = {gate['value']}")
    print(f"\nReport: {report}")
    return 1 if any(g["result"] == "FAIL" for g in gates) else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

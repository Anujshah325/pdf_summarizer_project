"""Validate the automatic faithfulness checks against human labels.

An automatic metric is only worth reporting if it agrees with people. This tool:

    python -m evals.labeling export evals/results/compare-phase1/compare.json
        -> evals/labels/sentences.csv : one row per summary sentence, with the source page
           text to read. Fill the "human" column with 1 (the page supports the sentence)
           or 0 (it does not). Leave it blank to skip a row.

    python -m evals.labeling score evals/labels/sentences.csv
        -> agreement of each automatic checker with the human labels: accuracy, Cohen's
           kappa, and precision/recall for catching unsupported sentences.

Checkers compared: the pipeline verifier (verdict), the independent eval NLI model
(nli_support >= 0.5) and, when present, the Gemini judge.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .build_dataset import PROJECT
from .run import ROOT

LABELS_DIR = ROOT / "labels"
FIELDS = ["row", "system", "case", "sentence", "cited_pages", "verifier", "nli_support", "page_text", "human", "notes"]


def export(compare_json: Path, out: Path) -> int:
    from pdfsum.extraction import extract_text
    from pdfsum.textclean import clean_text

    data = json.loads(compare_json.read_text(encoding="utf-8"))
    rows, seen, page_cache = [], set(), {}
    for system, records in data["cases"].items():
        for record in records:
            if "private" in Path(record["file"]).parts:  # personal documents never leave the machine
                continue
            nli = {d["text"]: d["support"] for d in record.get("nli_details", [])}
            for sentence in record.get("sentences", []):
                key = (record["id"], sentence["text"])
                if key in seen:  # the same sentence from two systems is labelled once
                    continue
                seen.add(key)
                if record["file"] not in page_cache:
                    extraction = extract_text(PROJECT / record["file"])
                    page_cache[record["file"]] = {p.number: clean_text(p.text) for p in extraction.pages}
                pages = sentence.get("pages") or list(page_cache[record["file"]])
                text = "\n\n".join(f"[Page {n}] {page_cache[record['file']].get(n, '')}" for n in pages)
                rows.append({"row": len(rows) + 1, "system": system, "case": record["id"], "sentence": sentence["text"],
                             "cited_pages": ",".join(map(str, sentence.get("pages") or [])),
                             "verifier": sentence.get("verdict") or "", "nli_support": nli.get(sentence["text"], ""),
                             "page_text": text[:4000], "human": "", "notes": ""})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:  # utf-8-sig: opens cleanly in Excel
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} sentences to {out}. Fill the 'human' column with 1 or 0.")
    return 0


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    n = len(a)
    if not n:
        return None
    observed = sum(x == y for x, y in zip(a, b)) / n
    p_a, p_b = sum(a) / n, sum(b) / n
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def agreement(human: list[int], predicted: list[int]) -> dict:
    n = len(human)
    caught = sum(1 for h, p in zip(human, predicted) if h == 0 and p == 0)
    flagged = sum(1 for p in predicted if p == 0)
    unsupported = sum(1 for h in human if h == 0)
    return {
        "n": n,
        "accuracy": round(sum(h == p for h, p in zip(human, predicted)) / n, 3) if n else None,
        "kappa": None if not n else round(cohen_kappa(human, predicted), 3),
        "unsupported_precision": round(caught / flagged, 3) if flagged else None,
        "unsupported_recall": round(caught / unsupported, 3) if unsupported else None,
    }


def score(labels_csv: Path) -> int:
    with labels_csv.open(encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("human", "").strip() in ("0", "1")]
    if not rows:
        print("No labelled rows yet: put 1 or 0 in the 'human' column.")
        return 1
    human = [int(r["human"]) for r in rows]
    checkers = {
        "pipeline verifier": [(r, 0 if r["verifier"] == "unsupported" else 1) for r in rows if r["verifier"]],
        "independent NLI": [(r, int(float(r["nli_support"]) >= 0.5)) for r in rows if r["nli_support"] != ""],
    }
    print(f"{len(rows)} labelled sentences; {human.count(0)} unsupported according to the labeller.\n")
    print(f"{'checker':<20} {'n':>4} {'accuracy':>9} {'kappa':>7} {'unsup. P':>9} {'unsup. R':>9}")
    for name, pairs in checkers.items():
        stats = agreement([int(r["human"]) for r, _ in pairs], [p for _, p in pairs])
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{name:<20} {stats['n']:>4} {fmt(stats['accuracy']):>9} {fmt(stats['kappa']):>7} "
              f"{fmt(stats['unsupported_precision']):>9} {fmt(stats['unsupported_recall']):>9}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("compare_json", type=Path)
    e.add_argument("--out", type=Path, default=LABELS_DIR / "sentences.csv")
    s = sub.add_parser("score")
    s.add_argument("labels_csv", type=Path)
    args = parser.parse_args(argv)
    return export(args.compare_json, args.out) if args.command == "export" else score(args.labels_csv)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

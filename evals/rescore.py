"""Recompute the independent faithfulness metrics of a finished comparison, without
regenerating any summary (used when the evaluator, not the system, changes).

    python -m evals.rescore evals/results/compare-phase1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from pdfsum.document import Document, Page
from pdfsum.extraction import extract_text
from pdfsum.language import detect_language
from pdfsum.textclean import clean_text

from .build_dataset import PROJECT
from .compare import leaderboard
from .faithfulness import document_from_result, score_sentences


def source_for(record: dict, cache: dict) -> SimpleNamespace:
    """The document as the pipeline saw it: cleaned pages, and an English translation if needed."""
    if record["file"] in cache:
        return cache[record["file"]]
    extraction = extract_text(PROJECT / record["file"])
    document = Document.from_extraction(Path(record["file"]).name, extraction)
    language = detect_language(document.text)
    translated = ""
    if record.get("translated"):
        from pdfsum.pipeline import get_translator

        translator = get_translator()
        translated = Document(document.name, [Page(p.number, translator.translate(p.text) if p.text else "",
                                                   p.method) for p in document.pages]).text
    cache[record["file"]] = SimpleNamespace(
        source_name=document.name, language=language.code, translated_text=translated,
        pages=[{"number": p.number, "text": p.text, "method": p.method} for p in document.pages])
    return cache[record["file"]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="a compare-* results folder")
    args = parser.parse_args(argv)
    path = args.folder / "compare.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    cache: dict = {}
    for system, records in data["cases"].items():
        print(f"== {system}")
        for record in records:
            if not record.get("summary"):
                continue
            result = source_for(record, cache)
            document, pages_known = document_from_result(result)
            if document is None:
                continue
            scored = score_sentences(record["sentences"], document, pages_known)
            record.update({k: v for k, v in scored.items() if k != "details"}, nli_details=scored["details"])
            print(f"  {record['id']}: support {scored['nli_support_rate']}, citation precision {scored['citation_precision']}")
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    first = next(iter(data["cases"].values()))
    board = leaderboard(data["cases"], SimpleNamespace(length=first[0].get("length", "medium") if first else "medium"))
    (args.folder / "leaderboard.md").write_text(board, encoding="utf-8")
    print("\n" + board)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

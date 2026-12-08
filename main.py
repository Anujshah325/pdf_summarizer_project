"""Command-line PDF summarizer.

Examples:
    python main.py report.pdf
    python main.py a.pdf b.pdf --length short --out summaries/
    python main.py            (interactive mode)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pdfsum import DEFAULT_LENGTH, LENGTH_PRESETS, PDFSummarizerError, summarize_pdf


def _summarize_one(pdf: Path, args: argparse.Namespace) -> str | None:
    print(f"\n=== {pdf.name} ===")
    try:
        result = summarize_pdf(
            pdf,
            length=args.length,
            translate=not args.no_translate,
            progress=lambda message: print(f"  ... {message}"),
        )
    except PDFSummarizerError as exc:
        print(f"  Error: {exc}")
        return None
    ocr = f", OCR on pages {result.ocr_pages}" if result.ocr_pages else ""
    print(
        f"  {result.page_count} page(s){ocr}; language={result.language}"
        f"{' (translated)' if result.translated else ''}; {result.timings['total_s']}s"
    )
    for warning in result.warnings:
        print(f"  Warning: {warning}")
    print("\n" + result.summary + "\n")
    return result.summary


def _save(summary: str, pdf: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{pdf.stem}_summary.txt"
    target.write_text(summary, encoding="utf-8")
    print(f"  Saved to {target}")


def _interactive(args: argparse.Namespace) -> int:
    print("PDF Summarizer: enter a PDF path, or 'exit' to quit.")
    while True:
        try:
            raw = input("\nPDF path: ").strip().strip('"')
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if raw.lower() in {"exit", "quit", "q"}:
            return 0
        if not raw:
            continue
        pdf = Path(raw)
        summary = _summarize_one(pdf, args)
        if summary and input("Save this summary? (y/n): ").strip().lower() in {"y", "yes"}:
            _save(summary, pdf, args.out or pdf.parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize PDF documents (native or scanned).")
    parser.add_argument("pdfs", nargs="*", type=Path, help="PDF files to summarize")
    parser.add_argument("--length", choices=sorted(LENGTH_PRESETS), default=DEFAULT_LENGTH)
    parser.add_argument("--out", type=Path, help="folder to save <name>_summary.txt files in")
    parser.add_argument("--no-translate", action="store_true", help="do not translate non-English text")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if not args.pdfs:
        return _interactive(args)
    failures = 0
    for pdf in args.pdfs:
        summary = _summarize_one(pdf, args)
        if summary is None:
            failures += 1
        elif args.out:
            _save(summary, pdf, args.out)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

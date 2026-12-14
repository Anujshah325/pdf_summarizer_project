"""Does structure-aware chunking help Q&A on tables and sections?

    python -m evals.structure_eval            # real local models (embedder, reranker, reader)

A generated 3-page operations report with numbered sections and three ruled tables.
Every question's answer is one table cell, or a sentence in a section. The same PDF is
indexed twice:
  flat        the page text only (tables become loose lines of numbers, no headings)
  structured  headings as section context; each table kept whole, one labelled line per row
Metrics: top-1 / top-3 passage contains the answer, and local (extractive) answer accuracy.
Writes report.md and results.json to evals/results/structure-<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from pdfsum.document import Document, Page
from pdfsum.extraction import extract_text
from pdfsum.qa import Retriever, answer_question, get_embedder, get_reranker

from .compare import bootstrap_mean
from .qa_eval import contains_answer
from .run import ROOT

SECTIONS = [
    ("1. Ridership", "Ridership grew in every quarter of 2024, helped by the new student plan and a mild winter.",
     "Trips by Quarter", [("Quarter", "Trips", "Average ride"), ("Q1", "52,000", "14 min"),
                          ("Q2", "118,000", "19 min"), ("Q3", "131,000", "21 min"), ("Q4", "109,000", "16 min")]),
    ("2. Finances", "Fares remained the largest source of income, while maintenance was the largest cost.",
     "Income and Costs (dollars)", [("Category", "2023", "2024"), ("Fares", "1,450,000", "2,610,000"),
                                    ("Sponsorship", "400,000", "650,000"), ("City grant", "300,000", "250,000"),
                                    ("Maintenance", "1,100,000", "1,480,000")]),
    ("3. Stations", "Most new docks were added in the East district, where demand was highest.",
     "Stations by District", [("District", "Stations", "Docks"), ("North", "28", "410"),
                              ("South", "31", "455"), ("East", "39", "620"), ("West", "22", "300")]),
]

# (question, gold page, any-of answers)
QUESTIONS = [
    ("How many trips were taken in Q3?", 1, ["131,000"]),
    ("What was the average ride length in the second quarter?", 1, ["19 min"]),
    ("How many trips were made in Q4?", 1, ["109,000"]),
    ("How much sponsorship income was there in 2024?", 2, ["650,000"]),
    ("What did maintenance cost in 2023?", 2, ["1,100,000"]),
    ("How large was the city grant in 2024?", 2, ["250,000"]),
    ("How many docks does the East district have?", 3, ["620"]),
    ("How many stations are in the South district?", 3, ["31"]),
    ("How many docks are in the West district?", 3, ["300"]),
    ("Which district received most of the new docks?", 3, ["East"]),
    ("What was the largest cost?", 2, ["maintenance", "Maintenance"]),
    ("What helped ridership grow?", 1, ["student plan"]),
]


def make_pdf(path: Path) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    for heading, paragraph, caption, rows in SECTIONS:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, paragraph)
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, caption, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        with pdf.table() as table:
            for values in rows:
                row = table.row()
                for value in values:
                    row.cell(value)
    pdf.output(str(path))
    return path


def run(document: Document, embedder, reranker) -> dict:
    retriever = Retriever(document, embedder=embedder, reranker=reranker)
    rows = []
    for question, page, golds in QUESTIONS:
        hits = retriever.search(question, k=3)
        answer = answer_question(question, retriever=retriever, backend="local")
        rows.append({
            "question": question,
            "top1": float(bool(hits) and contains_answer(hits[0].passage.text, golds)),
            "top3": float(any(contains_answer(h.passage.text, golds) for h in hits)),
            "answer": answer.answer, "correct": float(answer.answerable and contains_answer(answer.answer, golds)),
            "cited_page": float(answer.answerable and page in [c["page"] for c in answer.citations]),
        })
    metrics = {key: bootstrap_mean([r[key] for r in rows]) for key in ("top1", "top3", "correct", "cited_page")}
    return {"metrics": metrics, "rows": rows, "passages": len(retriever.passages)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out_dir = args.out or ROOT / "results" / f"structure-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    extraction = extract_text(make_pdf(out_dir / "operations_report.pdf"))
    structured = Document.from_extraction("operations_report.pdf", extraction)
    flat = Document("operations_report.pdf", [Page(p.number, p.text, p.method) for p in structured.pages])
    embedder, reranker = get_embedder(), get_reranker()
    results = {"flat": run(flat, embedder, reranker), "structured": run(structured, embedder, reranker)}

    lines = ["# Structure-aware chunking", "",
             f"{len(QUESTIONS)} questions on a generated 3-page report with 3 ruled tables; local models "
             f"(embedder `{getattr(embedder, 'key', '?')}`). 95% bootstrap intervals.", "",
             "| Chunking | passages | answer in top-1 | answer in top-3 | answer correct | cited page |",
             "|---|---|---|---|---|---|"]
    for name, result in results.items():
        m = result["metrics"]
        cells = " | ".join(f"{m[k][0]:.2f} [{m[k][1]:.2f}, {m[k][2]:.2f}]" for k in ("top1", "top3", "correct", "cited_page"))
        lines.append(f"| {name} | {result['passages']} | {cells} |")
    lines += ["", "| Question | flat answer | structured answer |", "|---|---|---|"]
    for f_row, s_row in zip(results["flat"]["rows"], results["structured"]["rows"]):
        mark = lambda r: ("✅ " if r["correct"] else "❌ ") + r["answer"][:60]  # noqa: E731
        lines.append(f"| {f_row['question']} | {mark(f_row)} | {mark(s_row)} |")
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())

"""Multi-part questions: does splitting a question into sub-questions help?

    python -m evals.multipart_eval                  # local models
    python -m evals.multipart_eval --backend gemini # needs GEMINI_API_KEY

A generated 9-page "book" about two people, Anuj and Priya. Each fact sits on its own page
(phone number p.2, home p.5, quotes p.7 and p.8 ...), so a question asking for several of them
needs evidence from several pages. Both people have numbers, homes and quotes, so an answer
that mixes them up is caught.

    multi-part questions   each expected part scored on its own:
                           fact parts: right answer (and the right page cited);
                           list parts (quotes): share of the expected items found;
                           parts the book does not answer: "not found" for that part
    single questions       must NOT be split ("terms and conditions", "pros and cons") and
                           must still be answered correctly

Compared: "whole" (the question answered as one, as before) vs "split" (decomposition).
For "whole" a part counts as answered when its answer appears anywhere in the single answer.
Writes report.md and results.json to evals/results/multipart-<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from pdfsum.document import Document
from pdfsum.extraction import extract_text
from pdfsum.qa import Retriever, answer_question, get_embedder, get_reranker

from .compare import bootstrap_mean
from .qa_eval import contains_answer
from .run import ROOT

PAGES = [
    ("Chapter 1: Arrival", "The story begins in the monsoon of 2019, when two old friends meet again at a railway "
     "station. Neither of them expected the meeting to change the next five years of their lives."),
    ("Chapter 2: Anuj", "Anuj Mehta is a civil engineer who designs small bridges for village roads. "
     "Anyone who needed help could reach him: Anuj's phone number is 98765 43210, and he answered every call."),
    ("Chapter 3: Priya", "Priya Nair works as a librarian at the old city library. "
     "Priya's phone number is 91234 56780. She runs the reading club every Saturday."),
    ("Chapter 4: The Library", "The library card terms and conditions are simple: books are lent for 21 days, "
     "and a late fee of 5 rupees is charged per day. Living near the river has its pros and cons: the views "
     "are beautiful, but the roads flood every July."),
    ("Chapter 5: Homes", "Anuj lives in Pune, in a small flat near the Shaniwar Wada fort. He moved to Pune in 2016. "
     "The flat is on the third floor and has a balcony full of plants."),
    ("Chapter 6: Across the Sea", "Priya lives in Kochi, in a house by the backwaters that belonged to her grandmother. "
     "The house is painted blue."),
    ("Chapter 7: Anuj Speaks", 'At the bridge opening, Anuj said: "A bridge is a promise that both banks will meet." '
     "The villagers wrote his words on the railing."),
    ("Chapter 8: More of Anuj", 'Years later Anuj told his students: "Measure twice, because rivers never forgive." '
     "It became the motto of the engineering school."),
    ("Chapter 9: Priya's Club", 'Priya told the reading club: "Every book is a door left open for you." '
     "The club still meets on Saturdays."),
]

ANUJ_QUOTES = ["both banks will meet", "rivers never forgive"]

# (question, expected parts); a part is (kind, any-of answers or None when the book has no answer, page)
MULTI = [
    ("Can you find out the number of Anuj and where he lives and what are his special quotes written in the book",
     [("single", ["98765 43210"], 2), ("single", ["Pune"], 5), ("list", ANUJ_QUOTES, 7)]),
    ("What is Anuj's phone number and where does Priya live?",
     [("single", ["98765 43210"], 2), ("single", ["Kochi"], 6)]),
    ("Where does Anuj live and what is his email address?",
     [("single", ["Pune"], 5), ("single", None, None)]),
    ("What is Priya's phone number, where does she live and what did she tell the reading club?",
     [("single", ["91234 56780"], 3), ("single", ["Kochi"], 6), ("single", ["door left open"], 9)]),
    ("When did Anuj move to Pune? Where does Priya work?",
     [("single", ["2016"], 5), ("single", ["library"], 3)]),
    ("What is Anuj's job and what is his phone number",
     [("single", ["civil engineer", "engineer"], 2), ("single", ["98765 43210"], 2)]),
    ("Where does Priya live and how long are library books lent for?",
     [("single", ["Kochi"], 6), ("single", ["21 days"], 4)]),
    ("What is Priya's phone number and what is her date of birth?",
     [("single", ["91234 56780"], 3), ("single", None, None)]),
]

# (question, any-of answers, page): one thing each; must stay one part.
SINGLE = [
    ("What is Anuj's phone number?", ["98765 43210"], 2),
    ("Can you find me out number of Anuj", ["98765 43210"], 2),
    ("Where does Priya live?", ["Kochi"], 6),
    ("What are the library card terms and conditions?", ["21 days", "5 rupees"], 4),
    ("What are the pros and cons of living near the river?", ["views", "flood"], 4),
    ("What colour is the house of Priya and her grandmother?", ["blue"], 6),
    ("In which year did the two friends meet again?", ["2019"], 1),
    ("What did Anuj say at the bridge opening?", ["both banks will meet"], 7),
]


def make_pdf(path: Path) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    for heading, text in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, text)
    pdf.output(str(path))
    return path


def _cited(answer_like: dict, page: int | None) -> float:
    return float(page is not None and page in [c["page"] for c in answer_like.get("citations", [])])


def score_split(answer, expected) -> list[dict]:
    """Score each expected part against the split answer's parts (matched by position)."""
    parts = answer.parts or [{"answer": answer.answer, "answerable": answer.answerable,
                              "citations": answer.citations, "items": []}]
    rows = []
    for i, (kind, golds, page) in enumerate(expected):
        got = parts[i] if i < len(parts) else {"answer": "", "answerable": False, "citations": [], "items": []}
        rows.append(_score_part(kind, golds, page, got))
    return rows


def score_whole(answer, expected) -> list[dict]:
    got = {"answer": answer.answer, "answerable": answer.answerable, "citations": answer.citations}
    return [_score_part(kind, golds, page, got) for kind, golds, page in expected]


def _score_part(kind, golds, page, got) -> dict:
    if golds is None:  # the book does not answer this part
        return {"kind": "absent", "correct": float(not got["answerable"] or "not found" in got["answer"].lower()),
                "cited": None}
    text = got["answer"] if got["answerable"] else ""
    if kind == "list":
        found = sum(contains_answer(text, [g]) for g in golds) / len(golds)
        return {"kind": "list", "correct": found, "cited": _cited(got, page) if got["answerable"] else 0.0}
    return {"kind": "single", "correct": float(contains_answer(text, golds)),
            "cited": _cited(got, page) if got["answerable"] else 0.0}


def run(document: Document, backend: str) -> dict:
    retriever = Retriever(document, embedder=get_embedder(), reranker=get_reranker())
    multi, single = [], []
    for question, expected in MULTI:
        row = {"question": question}
        for mode in ("whole", "split"):
            started = time.perf_counter()
            answer = answer_question(question, retriever=retriever, backend=backend, decompose=mode == "split")
            row[mode] = {"answer": answer.answer, "seconds": time.perf_counter() - started,
                         "parts": [p["question"] for p in answer.parts],
                         "scores": (score_split if mode == "split" else score_whole)(answer, expected)}
        row["split"]["parts_ok"] = float(len(row["split"]["parts"]) == len(expected))
        multi.append(row)
    for question, golds, page in SINGLE:
        answer = answer_question(question, retriever=retriever, backend=backend)
        single.append({"question": question, "answer": answer.answer, "split": len(answer.parts) > 1,
                       "correct": float(answer.answerable and contains_answer(answer.answer, golds)),
                       "cited": float(answer.answerable and page in [c["page"] for c in answer.citations])})

    def mean(mode, key, kinds):
        values = [s[key] for r in multi for s in r[mode]["scores"] if s["kind"] in kinds and s[key] is not None]
        return bootstrap_mean(values)

    metrics = {mode: {"fact_correct": mean(mode, "correct", ("single",)),
                      "fact_cited": mean(mode, "cited", ("single",)),
                      "list_recall": mean(mode, "correct", ("list",)),
                      "absent_declined": mean(mode, "correct", ("absent",)),
                      "seconds": bootstrap_mean([r[mode]["seconds"] for r in multi])}
               for mode in ("whole", "split")}
    metrics["split"]["split_right"] = bootstrap_mean([r["split"]["parts_ok"] for r in multi])
    metrics["single"] = {"wrongly_split": bootstrap_mean([float(r["split"]) for r in single]),
                         "correct": bootstrap_mean([r["correct"] for r in single]),
                         "cited": bootstrap_mean([r["cited"] for r in single])}
    return {"metrics": metrics, "multi": multi, "single": single}


def _fmt(value) -> str:
    return f"{value[0]:.2f} [{value[1]:.2f}, {value[2]:.2f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="local", choices=["local", "gemini"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out_dir = args.out or ROOT / "results" / f"multipart-{args.backend}-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    document = Document.from_extraction("book.pdf", extract_text(make_pdf(out_dir / "book.pdf")))
    result = run(document, args.backend)
    m = result["metrics"]
    lines = ["# Multi-part questions", "",
             f"{len(MULTI)} multi-part questions ({sum(len(e) for _, e in MULTI)} parts) and {len(SINGLE)} single "
             f"questions on a generated 9-page book; backend `{args.backend}`. 95% bootstrap intervals.", "",
             "| Mode | fact parts correct | fact page cited | quote recall | absent part declined | seconds |",
             "|---|---|---|---|---|---|"]
    for mode in ("whole", "split"):
        lines.append(f"| {mode} | {_fmt(m[mode]['fact_correct'])} | {_fmt(m[mode]['fact_cited'])} | "
                     f"{_fmt(m[mode]['list_recall'])} | {_fmt(m[mode]['absent_declined'])} | "
                     f"{m[mode]['seconds'][0]:.2f} |")
    lines += ["", f"Split into the expected number of parts: {_fmt(m['split']['split_right'])}", "",
              f"Single questions: wrongly split {_fmt(m['single']['wrongly_split'])}, "
              f"correct {_fmt(m['single']['correct'])}, page cited {_fmt(m['single']['cited'])}", "",
              "| Question | sub-questions | split answer |", "|---|---|---|"]
    for row in result["multi"]:
        marks = " ".join("✅" if s["correct"] >= 1 else ("🟡" if s["correct"] > 0 else "❌") for s in row["split"]["scores"])
        lines.append(f"| {row['question']} | {' / '.join(row['split']['parts'])} | {marks} "
                     f"{row['split']['answer'][:160].replace(chr(10), ' · ')} |")
    lines += ["", "| Single question | split? | answer |", "|---|---|---|"]
    for row in result["single"]:
        lines.append(f"| {row['question']} | {'yes ❌' if row['split'] else 'no'} | "
                     f"{'✅' if row['correct'] else '❌'} {row['answer'][:80]} |")
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())

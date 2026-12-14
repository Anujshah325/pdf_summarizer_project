"""Answer sheet: every question, the answer the PDF holds, and what each model answered.

    python -m evals.answer_sheet                     # offline models, plus Gemini when the key works
    python -m evals.answer_sheet --backends local    # offline only
    python -m evals.answer_sheet --backends gemini   # Gemini only

Four generated documents, each written to a real PDF (except the digest, which is plain text)
and read back through the app's own extraction, so a wrong answer can come from any stage:

    housing_report   NEW: a 6-page housing-society annual report: headings, a ruled finance table
                     with Indian number format (92,16,000), rules, AGM minutes with a vote count
                     and a quotation, contacts. Facts, table cells, dates, paraphrases,
                     multi-part questions, unanswerable and false-premise questions.
    city_digest      the 4-page digest of the Q&A eval (32 questions)
    operations_pdf   the 3-page report with 3 ruled tables of the structure eval (12 questions)
    two_friends_pdf  the 9-page book of the multi-part eval (16 questions)

For each question the sheet records: the expected answer and its page (from the PDF), and per
model: the answer, the pages it cited, right or wrong, the time, and which models produced it
(reader / embedder / reranker, or the Gemini model). Scoring is deterministic: an answer is right
when it contains one of the expected strings; an unanswerable question is right when declined;
a multi-part question is scored part by part.

Writes answer_sheet.html (open in a browser), report.md, answer_sheet.csv and results.json to
evals/results/answer-sheet-<timestamp>/.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pdfsum import qa
from pdfsum.config import get_settings
from pdfsum.document import Document
from pdfsum.extraction import extract_text
from pdfsum.llm import LLMError

from . import multipart_eval, structure_eval
from .compare import bootstrap_mean
from .qa_cases import ANSWERABLE, UNANSWERABLE, digest_document
from .qa_eval import contains_answer
from .run import ROOT

# --- the new document ------------------------------------------------------------------------

HOUSING_PAGES = [
    ("Green Valley Co-operative Housing Society, Pune - Annual Report 2025-26",
     "1. Overview",
     "Green Valley Co-operative Housing Society was registered in 1998 in Baner, Pune. The society has 240 flats "
     "in six wings, A to F. The managing committee for 2025-26 is led by chairperson Meera Kulkarni, with Rohan "
     "Desai as secretary. This report covers the year from April 2025 to March 2026.", None),
    ("2. Finances", "Income and expenses (rupees)",
     "Maintenance collections rose because of the 6% increase approved at the last general meeting. Repairs cost "
     "far more than the year before because the water tanks of wings B and E were rebuilt.",
     [("Head", "2024-25", "2025-26"), ("Maintenance collected", "86,40,000", "92,16,000"),
      ("Security salaries", "18,00,000", "19,80,000"), ("Repairs", "12,50,000", "21,75,000"),
      ("Electricity (common areas)", "9,60,000", "10,20,000")]),
    ("3. Projects", None,
     "Rooftop solar panels with a capacity of 120 kW were installed on wings A, B and C in March 2026. They are "
     "expected to cut the electricity bill for common areas by about 35 percent. The replacement of the lift in "
     "wing D has been postponed to 2027 because the vendor could not deliver the parts on time.", None),
    ("4. Rules for residents", None,
     "Monthly maintenance is Rs 3,200 per flat and is due by the 10th of every month. A late fee of Rs 50 per day "
     "is charged after the due date. Pets are allowed only after they are registered with the society office. "
     "Visitors may park for at most two hours. Quiet hours are from 10 pm to 6 am.", None),
    ("5. Annual general meeting", None,
     "The annual general meeting was held on 14 September 2025 in the clubhouse, and 168 members attended. "
     "The resolution to raise maintenance by 6% passed with 131 votes in favour, 29 against and 8 abstentions. "
     'Closing the meeting, chairperson Meera Kulkarni said: "A society is only as strong as its least heard member."',
     None),
    ("6. Contacts", None,
     "The society office is open Monday to Saturday from 9 am to 1 pm. For maintenance emergencies, call the "
     "estate manager Suresh Patil on 98220 11234. Complaints can also be written in the register at the main gate.",
     None),
]

# (type, question, expected answer as a person would write it, any-of strings, page)
# type: fact | number | date | table | paraphrase | quote | unanswerable | false-premise | multi-part
# multi-part: any-of strings is a list of parts (kind, any-of strings or None, page)
HOUSING_QUESTIONS = [
    ("fact", "Who is the chairperson of the society?", "Meera Kulkarni", ["Meera Kulkarni"], 1),
    ("number", "How many flats does the society have?", "240 flats", ["240"], 1),
    ("date", "In which year was the society registered?", "1998", ["1998"], 1),
    ("table", "How much maintenance was collected in 2025-26?", "Rs 92,16,000", ["92,16,000"], 2),
    ("table", "What did repairs cost in 2024-25?", "Rs 12,50,000", ["12,50,000"], 2),
    ("table", "How much were security salaries in 2025-26?", "Rs 19,80,000", ["19,80,000"], 2),
    ("paraphrase", "Why did spending on repairs go up so much?", "The water tanks of wings B and E were rebuilt",
     ["water tank", "water tanks"], 2),
    ("number", "What is the capacity of the solar panels?", "120 kW", ["120 kW"], 3),
    ("paraphrase", "By how much should the new panels reduce the power bill for shared spaces?", "About 35 percent",
     ["35 percent", "35%"], 3),
    ("fact", "Why was the lift replacement in wing D delayed?", "The vendor could not deliver the parts on time",
     ["vendor", "parts"], 3),
    ("number", "How much is the monthly maintenance per flat?", "Rs 3,200", ["3,200"], 4),
    ("number", "What is the late fee for maintenance?", "Rs 50 per day", ["50"], 4),
    ("paraphrase", "Can I keep a dog in my flat?", "Yes, after registering it with the society office",
     ["register", "registered", "registration"], 4),
    ("number", "How many members attended the annual general meeting?", "168", ["168"], 5),
    ("number", "How many members voted against the maintenance increase?", "29", ["29"], 5),
    ("quote", "What did the chairperson say when closing the meeting?",
     '"A society is only as strong as its least heard member."', ["least heard member"], 5),
    ("fact", "What is the phone number for maintenance emergencies?", "98220 11234 (Suresh Patil)", ["98220 11234"], 6),
    ("multi-part", "What is the monthly maintenance, when is it due and what is the late fee?",
     "Rs 3,200; by the 10th of the month; Rs 50 per day",
     [("single", ["3,200"], 4), ("single", ["10th"], 4), ("single", ["50"], 4)], 4),
    ("multi-part", "Who is the chairperson and what did she say at the AGM?",
     'Meera Kulkarni; "A society is only as strong as its least heard member."',
     [("single", ["Meera Kulkarni"], 1), ("single", ["least heard member"], 5)], 1),
    ("multi-part", "When was the AGM held and who is the estate manager?", "14 September 2025; Suresh Patil",
     [("single", ["14 September 2025", "September 14"], 5), ("single", ["Suresh Patil"], 6)], 5),
    ("unanswerable", "Who is the treasurer of the society?", "Not in the document", None, None),
    ("unanswerable", "Does the society have a swimming pool?", "Not in the document", None, None),
    ("unanswerable", "How much were repairs in 2023-24?", "Not in the document (only 2024-25 and 2025-26)",
     None, None),
    ("false-premise", "Why was the solar project cancelled?", "Not in the document: it was not cancelled",
     None, None),
]


def make_housing_pdf(path: Path) -> Path:
    from fpdf import FPDF

    pdf = FPDF()
    for title, heading, text, table in HOUSING_PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
        if heading:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        if table:
            pdf.ln(3)
            with pdf.table() as grid:
                for values in table:
                    row = grid.row()
                    for value in values:
                        row.cell(value)
    pdf.output(str(path))
    return path


# --- the question set ------------------------------------------------------------------------

@dataclass
class Case:
    document: str
    kind: str
    question: str
    expected: str
    golds: list | None  # any-of strings; for multi-part, a list of (kind, golds, page)
    page: int | None
    results: dict = field(default_factory=dict)  # backend -> result row


def build_cases(out_dir: Path) -> tuple[dict[str, Document], list[Case]]:
    documents = {
        "housing_report": Document.from_extraction(
            "housing_report.pdf", extract_text(make_housing_pdf(out_dir / "housing_report.pdf"))),
        "city_digest": digest_document(),
        "operations_pdf": Document.from_extraction(
            "operations_report.pdf", extract_text(structure_eval.make_pdf(out_dir / "operations_report.pdf"))),
        "two_friends_pdf": Document.from_extraction(
            "book.pdf", extract_text(multipart_eval.make_pdf(out_dir / "two_friends.pdf"))),
    }
    cases = [Case("housing_report", kind, q, expected, golds, page)
             for kind, q, expected, golds, page in HOUSING_QUESTIONS]
    cases += [Case("city_digest", "paraphrase" if para else "fact", q, " / ".join(golds), golds, page)
              for q, page, golds, para in ANSWERABLE]
    cases += [Case("city_digest", "unanswerable", q, "Not in the document", None, None) for q in UNANSWERABLE]
    cases += [Case("operations_pdf", "table", q, " / ".join(golds), golds, page)
              for q, page, golds in structure_eval.QUESTIONS]
    for q, parts in multipart_eval.MULTI:
        expected = "; ".join(" / ".join(g) if g else "not in the document" for _, g, _ in parts)
        cases.append(Case("two_friends_pdf", "multi-part", q, expected, parts, parts[0][2]))
    cases += [Case("two_friends_pdf", "single (must not split)", q, " / ".join(golds), golds, page)
              for q, golds, page in multipart_eval.SINGLE]
    return documents, cases


# --- running -----------------------------------------------------------------------------------

def model_label(backend: str, embedder_key: str) -> str:
    s = get_settings()
    retrieval = f"embedder {embedder_key.split(':', 1)[1]}, reranker {s.reranker_model.split('/')[-1]}"
    if backend == "local":
        return f"reader {s.reader_model.split('/')[-1]}; {retrieval}"
    return f"{s.gemini_model} (answers), NLI {s.verifier_model.split('/')[-1]} (fact-check); {retrieval}"


def make_retriever(document: Document, backend: str):
    passages = document.passages()
    texts = [p.contextual_text for p in passages]
    if backend == "local":
        embedder = qa.embedder_for_key(qa.local_embedder_key())
        vectors = qa.encode_passages(embedder, texts)
    else:
        embedder, vectors = qa.embed_passages(texts)  # Gemini embeddings; local if they fail
    return qa.Retriever(document, dense_index=qa.DenseIndex(embedder, vectors)), embedder.key


def score(case: Case, answer) -> dict:
    cited = sorted({c["page"] for c in answer.citations})
    if case.kind == "multi-part":
        rows = multipart_eval.score_split(answer, case.golds)
        correct = sum(r["correct"] for r in rows) / len(rows)
        page_ok = None
    elif case.golds is None:
        correct, page_ok = float(not answer.answerable), None
    else:
        correct = float(answer.answerable and contains_answer(answer.answer, case.golds))
        page_ok = float(answer.answerable and case.page in cited)
    return {"correct": correct, "page_ok": page_ok, "cited": cited}


def run_backend(backend: str, documents: dict, cases: list[Case]) -> dict:
    info = {"backend": backend, "error": None, "models": {}}
    retrievers = {}
    for name, document in documents.items():
        try:
            retrievers[name], key = make_retriever(document, backend)
        except LLMError as exc:
            info["error"] = str(exc)
            return info
        info["models"][name] = model_label(backend, key)
    for n, case in enumerate(cases, start=1):
        started = time.perf_counter()
        try:
            answer = qa.answer_question(case.question, retriever=retrievers[case.document], backend=backend)
        except LLMError as exc:
            info["error"] = f"stopped at question {n}: {exc}"
            break
        row = {"answer": answer.answer, "answerable": answer.answerable, "reason": answer.reason,
               "parts": answer.parts, "seconds": round(time.perf_counter() - started, 2),
               "llm_models": answer.usage.get("models", []), "model": info["models"][case.document],
               **score(case, answer)}
        case.results[backend] = row
        print(f"  [{backend}] {n}/{len(cases)} {'OK ' if row['correct'] >= 1 else 'BAD'} {case.question[:70]}",
              flush=True)
    return info


def gemini_ready() -> str | None:
    """None when Gemini answers; otherwise why not (no key, billing, network)."""
    if not get_settings().gemini_api_key:
        return "GEMINI_API_KEY is not set"
    from pdfsum.llm import get_client

    try:
        get_client().generate("Reply with the word OK.")
    except LLMError as exc:
        return str(exc)
    return None


# --- reports ---------------------------------------------------------------------------------

def summarize(cases: list[Case], backends: list[str]) -> dict:
    out = {}
    for backend in backends:
        done = [c for c in cases if backend in c.results]
        if not done:
            continue
        groups = {}
        for c in done:
            groups.setdefault(c.kind, []).append(c.results[backend]["correct"])
        pages = [c.results[backend]["page_ok"] for c in done if c.results[backend]["page_ok"] is not None]
        out[backend] = {
            "questions": len(done),
            "correct": bootstrap_mean([c.results[backend]["correct"] for c in done]),
            "page_ok": bootstrap_mean(pages),
            "by_type": {k: (sum(v) / len(v), len(v)) for k, v in sorted(groups.items())},
            "seconds": sum(c.results[backend]["seconds"] for c in done) / len(done),
        }
    return out


def _mark(value: float) -> str:
    return "✅" if value >= 1 else ("🟡" if value > 0 else "❌")


def _answer_text(row: dict) -> str:
    if row["parts"]:
        return " · ".join(f"{p['question']} → {p['answer']}" for p in row["parts"])
    return row["answer"]


def write_markdown(path: Path, cases, backends, summary, infos) -> None:
    lines = ["# Answer sheet", "", f"{len(cases)} questions on 4 generated documents. "
             "Right = the answer contains the expected text; unanswerable = declined; multi-part = share of parts "
             "right. 95% bootstrap intervals.", ""]
    for backend in backends:
        info = infos.get(backend, {})
        if info.get("error"):
            lines.append(f"**{backend}**: {info['error']}")
        for doc, label in info.get("models", {}).items():
            lines.append(f"- {backend} / {doc}: {label}")
    lines += ["", "| Backend | questions | right | right page cited | seconds per question |", "|---|---|---|---|---|"]
    for backend, s in summary.items():
        lines.append(f"| {backend} | {s['questions']} | {s['correct'][0]:.2f} [{s['correct'][1]:.2f}, "
                     f"{s['correct'][2]:.2f}] | {s['page_ok'][0]:.2f} | {s['seconds']:.2f} |")
    kinds = sorted({c.kind for c in cases})
    lines += ["", "| Question type | n | " + " | ".join(summary) + " |", "|---|---|" + "---|" * len(summary)]
    for kind in kinds:
        n = sum(1 for c in cases if c.kind == kind)
        cells = [f"{summary[b]['by_type'][kind][0]:.2f}" if kind in summary[b]["by_type"] else "–" for b in summary]
        lines.append(f"| {kind} | {n} | " + " | ".join(cells) + " |")
    header = "| # | Document | Type | Question | Expected (page) | " + " | ".join(
        f"{b} answer (pages)" for b in backends) + " |"
    lines += ["", header, "|---|---|---|---|---|" + "---|" * len(backends)]
    for i, c in enumerate(cases, start=1):
        cells = []
        for b in backends:
            r = c.results.get(b)
            cells.append("–" if r is None else
                         f"{_mark(r['correct'])} {_answer_text(r)[:220]} ({', '.join(map(str, r['cited'])) or '–'})"
                         .replace("|", "/").replace("\n", " "))
        page = f" (p.{c.page})" if c.page and c.golds is not None else ""
        lines.append(f"| {i} | {c.document} | {c.kind} | {c.question} | {c.expected}{page} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_html(path: Path, cases, backends, summary, infos) -> None:
    e = html.escape
    style = """body{font:14px/1.45 system-ui,Segoe UI,sans-serif;margin:24px;color:#1d2433;background:#fafbfc}
h1{font-size:22px;margin:0 0 4px}p.sub{color:#5b6475;margin:0 0 18px}
table{border-collapse:collapse;width:100%;background:#fff;margin:0 0 22px}
th,td{border:1px solid #e3e6eb;padding:7px 9px;vertical-align:top;text-align:left}
th{background:#f2f4f7;font-weight:600;position:sticky;top:0}
td.ok{background:#eefaf1}td.bad{background:#fdf0f0}td.part{background:#fff8e6}
.model{color:#5b6475;font-size:12px}.pages{color:#5b6475;font-size:12px;white-space:nowrap}
.kind{font-size:12px;color:#3b4a66;white-space:nowrap}.err{color:#a3261c;font-weight:600}
input{padding:7px 10px;width:320px;border:1px solid #cfd5de;border-radius:6px;margin:0 0 12px}"""
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Answer sheet</title><style>{style}</style></head><body>",
           "<h1>Answer sheet</h1>",
           f"<p class='sub'>{len(cases)} questions on 4 generated documents, {datetime.now():%Y-%m-%d %H:%M}. "
           "Green = right, red = wrong, yellow = some parts of a multi-part question right.</p>"]
    for backend in backends:
        info = infos.get(backend, {})
        if info.get("error"):
            out.append(f"<p class='err'>{e(backend)}: {e(info['error'])}</p>")
    out.append("<table><tr><th>Backend</th><th>Models</th><th>Questions</th><th>Right</th><th>Right page cited</th>"
               "<th>Seconds / question</th></tr>")
    for backend, s in summary.items():
        models = sorted(set(infos[backend]["models"].values()))
        out.append(f"<tr><td>{e(backend)}</td><td class='model'>{'<br>'.join(e(m) for m in models)}</td>"
                   f"<td>{s['questions']}</td><td><b>{s['correct'][0]:.2f}</b> [{s['correct'][1]:.2f}, {s['correct'][2]:.2f}]</td>"
                   f"<td>{s['page_ok'][0]:.2f}</td><td>{s['seconds']:.2f}</td></tr>")
    out.append("</table><table><tr><th>Question type</th><th>n</th>" + "".join(f"<th>{e(b)}</th>" for b in summary) + "</tr>")
    for kind in sorted({c.kind for c in cases}):
        n = sum(1 for c in cases if c.kind == kind)
        out.append(f"<tr><td>{e(kind)}</td><td>{n}</td>" + "".join(
            f"<td>{summary[b]['by_type'][kind][0]:.2f}</td>" if kind in summary[b]["by_type"] else "<td>–</td>"
            for b in summary) + "</tr>")
    out.append("</table><input id='q' placeholder='Filter questions…' oninput=\"for(const r of document.querySelectorAll"
               "('#sheet tr.row'))r.style.display=r.textContent.toLowerCase().includes(this.value.toLowerCase())?'':'none'\">")
    out.append("<table id='sheet'><tr><th>#</th><th>Document</th><th>Type</th><th>Question</th><th>Expected answer (page in the PDF)</th>"
               + "".join(f"<th>{e(b)} answer</th>" for b in backends) + "</tr>")
    for i, c in enumerate(cases, start=1):
        page = f" <span class='pages'>(p.{c.page})</span>" if c.page and c.golds is not None else ""
        cells = []
        for b in backends:
            r = c.results.get(b)
            if r is None:
                cells.append("<td>–</td>")
                continue
            cls = "ok" if r["correct"] >= 1 else ("part" if r["correct"] > 0 else "bad")
            if r["parts"]:
                body = "<br>".join(f"<b>{e(p['question'])}</b> {e(p['answer'])}"
                                   f" <span class='pages'>{e(', '.join('p.' + str(x['page']) for x in p['citations']))}</span>"
                                   for p in r["parts"])
            else:
                body = e(r["answer"])
            pages = ", ".join(f"p.{p}" for p in r["cited"]) or "no citation"
            used = ", ".join(r["llm_models"]) or r["model"].split(";")[0]
            cells.append(f"<td class='{cls}'>{body}<div class='pages'>cited: {e(pages)} · {r['seconds']:.1f} s</div>"
                         f"<div class='model'>{e(used)}</div></td>")
        out.append(f"<tr class='row'><td>{i}</td><td>{e(c.document)}</td><td class='kind'>{e(c.kind)}</td>"
                   f"<td>{e(c.question)}</td><td>{e(c.expected)}{page}</td>{''.join(cells)}</tr>")
    out.append("</table></body></html>")
    path.write_text("\n".join(out), encoding="utf-8")


def write_csv(path: Path, cases, backends) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:  # BOM: Excel opens it as UTF-8
        writer = csv.writer(handle)
        writer.writerow(["#", "document", "type", "question", "expected", "expected page"]
                        + [f"{b} {col}" for b in backends for col in ("answer", "cited pages", "right", "model", "seconds")])
        for i, c in enumerate(cases, start=1):
            row = [i, c.document, c.kind, c.question, c.expected, c.page if c.golds is not None else ""]
            for b in backends:
                r = c.results.get(b)
                row += (["", "", "", "", ""] if r is None else
                        [_answer_text(r), " ".join(map(str, r["cited"])), round(r["correct"], 2),
                         ", ".join(r["llm_models"]) or r["model"], r["seconds"]])
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backends", default="local,gemini", help="comma-separated: local, gemini")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    out_dir = args.out or ROOT / "results" / f"answer-sheet-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    documents, cases = build_cases(out_dir)
    infos = {}
    for backend in backends:
        if backend == "gemini" and (why := gemini_ready()):
            infos[backend] = {"backend": backend, "error": f"Gemini not run: {why}", "models": {}}
            print(infos[backend]["error"])
            continue
        print(f"Answering {len(cases)} questions with {backend} ...", flush=True)
        infos[backend] = run_backend(backend, documents, cases)
    summary = summarize(cases, backends)
    write_markdown(out_dir / "report.md", cases, backends, summary, infos)
    write_html(out_dir / "answer_sheet.html", cases, backends, summary, infos)
    write_csv(out_dir / "answer_sheet.csv", cases, backends)
    (out_dir / "results.json").write_text(json.dumps(
        {"summary": summary, "infos": infos,
         "cases": [{k: v for k, v in c.__dict__.items()} for c in cases]}, indent=2, default=str), encoding="utf-8")
    for backend, s in summary.items():
        print(f"{backend}: {s['correct'][0]:.2f} right, {s['page_ok'][0]:.2f} right page, {s['questions']} questions")
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())

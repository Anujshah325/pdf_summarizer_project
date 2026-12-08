"""Tests with the real HuggingFace models. Run with:  pytest -m slow"""
import pytest

from evals.corpus import DOCUMENTS
from evals.metrics import key_point_coverage, unsupported_entities
from pdfsum import summarize_pdf

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def summarizer():
    from pdfsum.pipeline import get_summarizer

    return get_summarizer()


def test_summary_is_short_and_grounded(summarizer):
    doc = DOCUMENTS["bikeshare_report"]
    output = summarizer.summarize(doc["body"], length="medium")
    assert output.was_summarized
    assert len(output.text.split()) < len(doc["body"].split()) / 2
    coverage, _ = key_point_coverage(output.text, doc["key_points"])
    assert coverage >= 0.5
    rate, unsupported = unsupported_entities(output.text, doc["body"])
    assert rate <= 0.2, unsupported


def test_length_presets_change_length(summarizer):
    body = DOCUMENTS["sleep_study"]["body"]
    short = summarizer.summarize(body, length="short").text
    detailed = summarizer.summarize(body, length="detailed").text
    assert len(short.split()) < len(detailed.split())


def test_tiny_input_is_returned_not_invented(summarizer):
    output = summarizer.summarize("The meeting is on Friday at noon.", length="medium")
    assert output.was_summarized is False
    assert output.text == "The meeting is on Friday at noon."


def test_long_input_uses_map_reduce(summarizer):
    long_text = "\n\n".join(doc["body"] for key, doc in DOCUMENTS.items() if doc["language"] == "en") * 2
    output = summarizer.summarize(long_text, length="medium")
    assert output.chunks > 1
    assert len(output.text.split()) <= 200


def test_real_translation(pdfs):
    result = summarize_pdf(pdfs["french"])
    assert result.language == "fr"
    assert result.translated is True
    assert "librar" in result.summary.lower()


# Hand-labelled verifier cases: each is (sentence, cited pages, expected verdict).
VERIFIER_CASES = [
    ("Riders made 410,000 trips in 2024.", [1], "supported"),
    ("Riders made 410,000 trips in 2024.", [3], "misattributed"),
    ("The network grew to 120 stations with 1,500 bicycles, and riders made 410,000 trips in 2024.", [1], "supported"),
    ("Riders made 41,000 trips in 2024.", [1], "unsupported"),
    ("The clinic is located in New Delhi.", [2], "unsupported"),
    ("The clinic will close permanently next year.", [2], "unsupported"),
    ("Students who slept less scored higher on exams.", [3], "unsupported"),
    ("Online booking starts on 1 September.", [], "supported"),
    ("The study followed 312 undergraduate students for eight weeks.", [3], "supported"),
    ("Patients can book appointments online at any time of day.", [2], "supported"),
    ("Electric bikes made up 35 percent of trips.", [1], "supported"),
    ("Staff must attend a training session in August.", [2], "supported"),
    ("The study proves that sleep causes better grades.", [3], "unsupported"),
    ("Bike share revenue covered 78 percent of costs and the clinic aims for a 10-day wait.", [1, 2], "supported"),
    ("Bike share revenue covered 78 percent of costs and the clinic aims for a 3-day wait.", [1, 2], "unsupported"),
    ("The U.S. SDC Council funded the bike share.", [1], "unsupported"),
]


def test_verifier_on_labelled_cases():
    from pdfsum.document import Document
    from pdfsum.verify import DraftSentence, get_verifier

    doc = Document.from_texts("digest", [DOCUMENTS[k]["body"] for k in ("bikeshare_report", "clinic_memo", "sleep_study")])
    verdicts = get_verifier().verify([DraftSentence(t, p) for t, p, _ in VERIFIER_CASES], doc)
    wrong = [(t, e, v.verdict) for (t, _, e), v in zip(VERIFIER_CASES, verdicts) if v.verdict != e]
    assert wrong == []


@pytest.mark.slow
def test_reader_answers_and_abstains():
    from evals.qa_cases import digest_document
    from pdfsum.qa import Retriever, answer_question

    retriever = Retriever(digest_document())
    found = answer_question("How many students took part in the study?", retriever=retriever, backend="local")
    assert found.answerable and "312" in found.answer and found.citations[0]["page"] == 3
    missing = answer_question("Who is the chief executive of Riverton Bike Share?", retriever=retriever, backend="local")
    assert not missing.answerable

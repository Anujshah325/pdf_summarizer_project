"""Multi-part questions: splitting (rules and Gemini) and answering each part on its own."""
import re
from unittest import mock

import pytest

from pdfsum.chunking import split_sentences
from pdfsum.decompose import LIST, MAX_PARTS, SINGLE, decompose, find_subject, might_have_parts, split_rules
from pdfsum.document import Document
from pdfsum.llm import LLMError
from pdfsum.qa import NOT_FOUND, PART_NOT_FOUND, Retriever, answer_question

from .conftest import FakeEmbedder, FakeVerifier
from .test_qa import FakeReranker

Q2 = "Can you find Out the number of ANUJ and WHere he lives and what are his special quotes written in the book"


# --- splitting -------------------------------------------------------------------------------

def test_the_three_part_question_splits_and_resolves_pronouns():
    parts = decompose(Q2)
    assert [p.text for p in parts] == ["What is ANUJ's number?", "WHere ANUJ lives?",
                                       "What are ANUJ's special quotes written in the book?"]
    assert [p.kind for p in parts] == [SINGLE, SINGLE, LIST]
    assert parts[2].wants_quotes and parts[0].subject == "ANUJ"


@pytest.mark.parametrize("question", [
    "Can you find me out number of Anuj",
    "What are the terms and conditions?",
    "What is Tom and Jerry's address?",
    "What are the pros and cons of the plan?",
    "What colour is the house of Priya and her grandmother?",
    "What is the difference between rice and wheat?",
    "Compare sales between 2010 and 2020",
    "Anuj and his wife live where?",
])
def test_single_questions_are_not_split(question):
    assert len(decompose(question)) == 1


@pytest.mark.parametrize("question, expected", [
    ("Who founded Acme? When was it founded?", ["Who founded Acme?", "When was it founded?"]),
    ("What is Anuj's number, his address and his email",
     ["What is Anuj's number?", "What is Anuj's address?", "What is Anuj's email?"]),
    ("Is the bridge open and are buses running?", ["Is the bridge open?", "Are buses running?"]),
    ("How many trips were taken in Q3 and how long was the average ride?",
     ["How many trips were taken in Q3?", "How long was the average ride?"]),
])
def test_rule_splits(question, expected):
    assert [p.text for p in split_rules(question)] == expected


def test_parts_are_capped():
    question = "What is A's age, where does she live, what is her job, who is her boss and when did she start?"
    assert len(split_rules(question)) == MAX_PARTS


def test_subject_skips_common_words_typed_in_capitals():
    assert find_subject("Can you find Out the number of ANUJ") == "ANUJ"
    assert find_subject("where does he live") is None


class SplitClient:
    def __init__(self, parts=None, fail=False):
        self.parts, self.fail, self.prompts = parts or [], fail, []

    def generate(self, prompt, *, schema=None, usage=None, **_):
        self.prompts.append(prompt)
        if self.fail:
            raise LLMError("quota")
        return mock.Mock(data={"parts": self.parts})


def test_gemini_writes_the_sub_questions():
    client = SplitClient([{"question": "What is Anuj's phone number?", "kind": "single"},
                          {"question": "Where does Anuj live?", "kind": "single"},
                          {"question": "What quotes of Anuj appear in the book?", "kind": "list"}])
    parts = decompose(Q2, client)
    assert [p.kind for p in parts] == [SINGLE, SINGLE, LIST] and parts[1].text == "Where does Anuj live?"
    assert Q2 in client.prompts[0]


def test_gemini_one_part_means_ask_as_is_and_failure_falls_back_to_rules():
    question = "What is the population and where is it?"
    assert [p.text for p in decompose(question, SplitClient([{"question": "x y z", "kind": "single"}]))] == [question]
    assert len(decompose(Q2, SplitClient(fail=True))) == 3


def test_ordinary_questions_never_reach_the_model():
    client = SplitClient(fail=True)
    assert not might_have_parts("How many trips did riders make in 2024?")
    decompose("How many trips did riders make in 2024?", client)
    assert client.prompts == []


def test_closing_quotes_stay_with_their_sentence():
    text = 'Anuj said: "A bridge is a promise." The villagers wrote it. (See above.) Dr. Smith came.'
    assert split_sentences(text) == ['Anuj said: "A bridge is a promise."', "The villagers wrote it.",
                                     "(See above.)", "Dr. Smith came."]


# --- answering ----------------------------------------------------------------------------

BOOK = [
    "Anuj Mehta is an engineer. Anuj's phone number is 98765 43210.",
    "Anuj lives in Pune, near the old fort.",
    'At the bridge opening, Anuj said: "A bridge is a promise that both banks will meet."',
    'Years later Anuj told his students: "Measure twice, because rivers never forgive."',
    'Priya told the club: "Every book is a door left open for you."',
]


class KeywordReader:
    """A stand-in SQuAD reader: phone numbers for 'number', city names for 'live', else no answer."""

    def read(self, question, contexts):
        from pdfsum.reader import Span

        pattern = r"\d{5} \d{5}" if "number" in question.lower() else (r"Pune|Kochi" if "live" in question.lower() else None)
        spans = []
        for i, context in enumerate(contexts):
            m = re.search(pattern, context) if pattern else None
            spans.append(Span(i, m.group(0), m.start(), m.end(), 5.0) if m else Span(i, "", 0, 0, -5.0))
        return sorted(spans, key=lambda s: s.margin, reverse=True)


@pytest.fixture
def book(env_settings, monkeypatch):
    env_settings(GEMINI_API_KEY=None)
    monkeypatch.setattr("pdfsum.reader.get_reader", lambda: KeywordReader())
    return Retriever(Document.from_texts("book", BOOK), embedder=FakeEmbedder(), reranker=FakeReranker())


def test_each_part_is_answered_with_its_own_page(book):
    answer = answer_question(Q2, retriever=book)
    number, home, quotes = answer.parts
    assert answer.answerable and answer.question == Q2
    assert number["answer"] == "98765 43210" and number["citations"][0]["page"] == 1
    assert home["answer"] == "Pune" and home["citations"][0]["page"] == 2
    assert quotes["kind"] == LIST and {i["page"] for i in quotes["items"]} == {3, 4}
    assert all("Every book" not in i["text"] for i in quotes["items"])  # Priya's quote is not Anuj's
    assert "98765 43210" in answer.answer and "Pune" in answer.answer
    assert {c["page"] for c in answer.citations} == {1, 2, 3, 4}


def test_a_missing_part_says_not_found_without_hiding_the_others(book):
    answer = answer_question("Where does Anuj live and what is his email address?", retriever=book)
    home, email = answer.parts
    assert home["answerable"] and not email["answerable"] and email["answer"] == PART_NOT_FOUND
    assert answer.answerable and "email" in answer.reason


def test_nothing_found_in_any_part(book):
    answer = answer_question("What is Anuj's email and what is his blood group?", retriever=book)
    assert not answer.answerable and answer.answer == NOT_FOUND and len(answer.parts) == 2


def test_decompose_off_and_single_questions_have_no_parts(book):
    assert answer_question(Q2, retriever=book, decompose=False).parts == []
    single = answer_question("What is Anuj's phone number?", retriever=book)
    assert single.parts == [] and single.answer == "98765 43210"


class RoutingLLM:
    """Gemini stand-in that answers by prompt type: split, single answer, or list."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, schema=None, usage=None, **_):
        self.prompts.append(prompt)
        if "Split the user's question" in prompt:
            data = {"parts": [{"question": "What is Anuj's phone number?", "kind": "single"},
                              {"question": "What quotes does Anuj say?", "kind": "list"}]}
        elif "List every item" in prompt:
            data = {"answerable": True, "items": [
                {"text": "A bridge is a promise that both banks will meet.", "citations": [1],
                 "claim": "Anuj said a bridge is a promise that both banks will meet."},
                {"text": "An INVENTED quote.", "citations": [1], "claim": "Anuj said an INVENTED quote."}]}
        else:
            data = {"answerable": True, "answer": "98765 43210", "citations": [1],
                    "claim": "Anuj's phone number is 98765 43210."}
        return mock.Mock(data=data)


def test_gemini_parts_are_verified_item_by_item(env_settings):
    env_settings(GEMINI_API_KEY="test-key")
    retriever = Retriever(Document.from_texts("book", BOOK), embedder=FakeEmbedder(), reranker=FakeReranker())
    llm = RoutingLLM()
    answer = answer_question("What is Anuj's number and what are his quotes?", retriever=retriever,
                             backend="gemini", llm_client=llm, verifier=FakeVerifier())
    number, quotes = answer.parts
    assert number["answer"] == "98765 43210"
    assert [i["text"] for i in quotes["items"]] == ["A bridge is a promise that both banks will meet."]  # invented one dropped
    assert len(llm.prompts) == 3  # split + one call per part

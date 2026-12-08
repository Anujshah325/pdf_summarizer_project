"""LLM client, Gemini backend, verification/correction policies and their helpers."""
import json
from unittest import mock

import pytest

from evals.corpus import DOCUMENTS
from pdfsum import summarize_pdf
from pdfsum.backends import GeminiBackend, group_pages
from pdfsum.document import Document
from pdfsum.entities import unsupported_mentions
from pdfsum.llm import GeminiClient, LLMError, LLMUsage, validate
from pdfsum.retrieval import BM25
from pdfsum.verify import DraftSentence

from .conftest import FakeVerifier


def gemini_reply(payload, status=200, prompt_tokens=100, output_tokens=20):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    response = mock.Mock(status_code=status, headers={})
    response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": output_tokens},
    }
    return response


def error_reply(status, message="boom"):
    response = mock.Mock(status_code=status, headers={})
    response.json.return_value = {"error": {"message": message}}
    return response


SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


@pytest.fixture
def client(tmp_path):
    return GeminiClient("key", "gemini-test", cache_dir=tmp_path / "llm", max_retries=2)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("pdfsum.llm.time.sleep", lambda s: None)


class TestLLMClient:
    def test_json_reply_is_parsed_validated_and_counted(self, client):
        usage = LLMUsage()
        with mock.patch("pdfsum.llm.requests.post", return_value=gemini_reply({"x": 3})) as post:
            reply = client.generate("hi", schema=SCHEMA, usage=usage)
        assert reply.data == {"x": 3}
        body = post.call_args.kwargs["json"]
        assert body["generationConfig"] == {"responseMimeType": "application/json"}
        assert "temperature" not in json.dumps(body)
        assert post.call_args.kwargs["headers"]["x-goog-api-key"] == "key"
        assert usage.calls == 1 and usage.prompt_tokens == 100 and usage.output_tokens == 20

    def test_cache_makes_repeat_calls_free(self, client):
        usage = LLMUsage()
        with mock.patch("pdfsum.llm.requests.post", return_value=gemini_reply({"x": 1})) as post:
            client.generate("same", schema=SCHEMA, usage=usage)
            again = client.generate("same", schema=SCHEMA, usage=usage)
        assert post.call_count == 1
        assert again.cached and again.data == {"x": 1}
        assert usage.calls == 1 and usage.cached_calls == 1

    def test_retries_rate_limits_then_succeeds(self, client):
        replies = [error_reply(429), error_reply(503), gemini_reply({"x": 2})]
        with mock.patch("pdfsum.llm.requests.post", side_effect=replies) as post:
            assert client.generate("r", schema=SCHEMA).data == {"x": 2}
        assert post.call_count == 3

    def test_falls_back_when_json_mode_is_rejected(self, client):
        replies = [error_reply(400, "Unknown name responseMimeType"), gemini_reply({"x": 5})]
        with mock.patch("pdfsum.llm.requests.post", side_effect=replies) as post:
            assert client.generate("f", schema=SCHEMA).data == {"x": 5}
        assert "generationConfig" not in post.call_args.kwargs["json"]

    def test_reasks_once_on_invalid_json(self, client):
        replies = [gemini_reply("not json at all"), gemini_reply("```json\n{\"x\": 9}\n```")]
        with mock.patch("pdfsum.llm.requests.post", side_effect=replies):
            assert client.generate("j", schema=SCHEMA).data == {"x": 9}

    def test_gives_up_on_persistent_invalid_json(self, client):
        with mock.patch("pdfsum.llm.requests.post", return_value=gemini_reply({"y": "wrong"})):
            with pytest.raises(LLMError, match="valid JSON"):
                client.generate("bad", schema=SCHEMA)

    @pytest.mark.parametrize("status,message", [(403, "API key"), (404, "model not found"), (500, "HTTP 500")])
    def test_errors_have_user_safe_messages(self, client, status, message):
        with mock.patch("pdfsum.llm.requests.post", return_value=error_reply(status, "secret detail")):
            with pytest.raises(LLMError, match=message) as info:
                client.generate("e")
        assert "secret detail" not in str(info.value)

    def test_validate(self):
        validate({"a": [1, 2]}, {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}}}})
        with pytest.raises(ValueError):
            validate({"a": ["x"]}, {"type": "object", "properties": {"a": {"type": "array", "items": {"type": "integer"}}}})


def three_page_document():
    return Document.from_texts("digest", [DOCUMENTS[k]["body"] for k in ("bikeshare_report", "clinic_memo", "sleep_study")])


class FakeClient:
    """Answers map/reduce/stuff prompts with page-cited sentences."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, schema=None, system=None, model=None, usage=None):
        self.prompts.append(prompt)
        if "SENTENCE:" in prompt:
            data = {"text": "Riders made 410,000 trips in 2024.", "pages": [1, 99]}
        elif "(part " in prompt:
            pages = [int(p) for p in __import__("re").findall(r"\[Page (\d+)\]", prompt)]
            data = {"sentences": [{"text": f"Note from page {pages[0]}.", "pages": [pages[0]]}]}
        else:
            data = {"sentences": [
                {"text": "Riders made 410,000 trips in 2024.", "pages": [1]},
                {"text": "Online booking starts on 1 September.", "pages": [2, 42]},
            ]}
        if usage:
            usage.calls += 1
        return mock.Mock(data=data)


class TestGeminiBackend:
    def test_stuff_strategy_cites_valid_pages_only(self):
        client = FakeClient()
        draft = GeminiBackend(client, strategy="stuff").draft(three_page_document(), "medium", LLMUsage())
        assert draft.strategy == "stuff"
        assert [s.pages for s in draft.sentences] == [[1], [2]]  # page 42 does not exist
        assert "[Page 3]" in client.prompts[0] and "5 to 7 sentences" in client.prompts[0]

    def test_map_reduce_strategy(self):
        client = FakeClient()
        backend = GeminiBackend(client, strategy="map_reduce", map_chars=1500)
        draft = backend.draft(three_page_document(), "short", LLMUsage())
        assert draft.chunks == 3 and len(client.prompts) == 4
        assert [n.pages for n in draft.notes] == [[1], [2], [3]]
        assert "Note from page 2. [pages 2]" in client.prompts[-1]

    def test_rewrite_keeps_only_allowed_pages(self):
        rewritten = GeminiBackend(FakeClient()).rewrite("x", three_page_document(), [1], LLMUsage())
        assert rewritten.pages == [1]

    def test_group_pages(self):
        pages = three_page_document().pages
        assert [len(g) for g in group_pages(pages, 10**6)] == [3]
        assert [len(g) for g in group_pages(pages, 10)] == [1, 1, 1]


class InventingBackend:
    name = "gemini"

    def __init__(self, rewrite_text="Riders made 410,000 trips in 2024."):
        self.rewrite_text = rewrite_text
        self.rewrites = 0

    def draft(self, document, length, usage):
        from pdfsum.backends import Draft

        return Draft([DraftSentence("Riders made 410,000 trips.", [1]), DraftSentence("An INVENTED fact.", [1])],
                     "gemini", "stuff")

    def rewrite(self, sentence, document, pages, usage):
        self.rewrites += 1
        return DraftSentence(self.rewrite_text, pages) if self.rewrite_text else None


@pytest.fixture
def inventing(monkeypatch, fake_models):
    backend = InventingBackend()
    monkeypatch.setattr("pdfsum.pipeline.make_backend", lambda name, strategy="auto", client=None: backend)
    monkeypatch.setattr("pdfsum.pipeline.resolve_backend", lambda name: "gemini")
    return backend


class TestCorrectionPolicies:
    def test_drop_removes_unsupported(self, pdfs, inventing):
        result = summarize_pdf(pdfs["native"], correction="drop")
        assert result.summary == "Riders made 410,000 trips."
        assert result.verification["unsupported"] == 1 and result.verification["dropped"] == 1

    def test_flag_keeps_and_marks(self, pdfs, inventing):
        result = summarize_pdf(pdfs["native"], correction="flag")
        assert [s["action"] for s in result.sentences] == ["kept", "flagged"]

    def test_regenerate_rewrites_then_reverifies(self, pdfs, inventing):
        result = summarize_pdf(pdfs["native"])  # auto -> regenerate for gemini
        assert inventing.rewrites == 1
        assert result.verification["policy"] == "regenerate" and result.verification["regenerated"] == 1
        assert result.sentences[1]["action"] == "regenerated"
        assert "INVENTED" not in result.summary

    def test_regenerate_drops_when_rewrite_fails(self, pdfs, inventing):
        inventing.rewrite_text = "Still INVENTED."
        result = summarize_pdf(pdfs["native"])
        assert result.verification["dropped"] == 1 and len(result.sentences) == 1

    def test_verification_can_be_turned_off(self, pdfs, inventing):
        result = summarize_pdf(pdfs["native"], verify=False)
        assert result.verification == {"checked": 0, "policy": "off"}
        assert "INVENTED" in result.summary

    def test_result_has_pages_for_citations(self, pdfs, inventing):
        result = summarize_pdf(pdfs["native"])
        assert result.pages[0]["number"] == 1 and "Riverton" in result.pages[0]["text"]


def test_local_backend_gets_citations_from_verifier(pdfs, fake_models):
    result = summarize_pdf(pdfs["native"], backend="local")
    assert result.backend == "local"
    assert result.sentences[0]["pages"] == [1] and result.sentences[0]["action"] == "cited"


def test_auto_backend_without_key_uses_local(pdfs, fake_models):
    assert summarize_pdf(pdfs["native"]).backend == "local"


def test_explicit_gemini_without_key_is_an_error(pdfs, fake_models):
    from pdfsum.llm import LLMNotConfigured

    with pytest.raises(LLMNotConfigured):
        summarize_pdf(pdfs["native"], backend="gemini")


class TestHelpers:
    def test_unsupported_mentions(self):
        evidence = "Riders made 410,000 trips. Seven hours of sleep. Visit bluefern.com today. IIT Delhi."
        assert unsupported_mentions("They made 410000 trips in Riverton.", evidence) == ["Riverton"]
        assert unsupported_mentions("Students slept 7 hours.", evidence) == []
        assert unsupported_mentions("It is in New Delhi.", evidence) == ["New Delhi"]
        assert unsupported_mentions("It studied at IIT Delhi.", evidence) == []
        assert unsupported_mentions("The U.S. SDC Council met.", evidence) == ["U.S. SDC Council"]
        assert unsupported_mentions("See bluefern.com or acme.org.", evidence) == ["acme.org"]

    def test_bm25_ranks_relevant_passage_first(self):
        texts = ["The clinic opens online booking.", "Riders made 410,000 trips.", "Students slept seven hours."]
        assert BM25(texts).top("how many trips did riders make", 1) == [1]

    def test_passages_stay_within_pages(self):
        passages = three_page_document().passages()
        assert {p.page for p in passages} == {1, 2, 3}
        assert all(p.text for p in passages)
        assert [p.index for p in passages] == list(range(len(passages)))


def test_fake_verifier_is_consistent():
    verdicts = FakeVerifier().verify([DraftSentence("ok", [2]), DraftSentence("INVENTED", [])], None)
    assert [v.verdict for v in verdicts] == ["supported", "unsupported"]


class RuleScorer:
    """Entails when the hypothesis words all occur in the premise; contradicts when the premise
    states the hypothesis with 'not' removed (or added)."""

    def probabilities(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            p, h = premise.lower(), hypothesis.lower().rstrip(".")
            flipped = h.replace(" not ", " ") if " not " in h else None
            contradiction = 1.0 if flipped and flipped in p else 0.0
            entail = 1.0 if all(w in p for w in h.split()) else 0.0
            out.append((entail, contradiction))
        return out

    def entailment(self, pairs):
        return [e for e, _ in self.probabilities(pairs)]


def test_contradicted_sentence_is_unsupported_even_if_another_passage_entails_it():
    from pdfsum.verify import UNSUPPORTED, Verifier

    document = Document.from_texts("d", [
        "Patients will still be able to book by phone. The clinic will not still be able to book by phone patients."
        " Booking moves online in September."])
    verdict = Verifier(RuleScorer()).verify([DraftSentence("patients will not still be able to book by phone", [1])],
                                            document)[0]
    assert verdict.verdict == UNSUPPORTED and verdict.conflict.startswith("contradicted by page 1")


def test_uncontradicted_sentence_is_still_supported():
    from pdfsum.verify import SUPPORTED, Verifier

    document = Document.from_texts("d", ["Patients will still be able to book by phone. Booking moves online."])
    verdict = Verifier(RuleScorer()).verify([DraftSentence("Booking moves online.", [1])], document)[0]
    assert verdict.verdict == SUPPORTED and verdict.conflict == ""


class WindowedFakeSummarizer:
    """Has the real Summarizer's token interface: 1 token per word, a 60-token window;
    'summarizes' by keeping the first sentence."""

    max_input_tokens = 60

    def __init__(self):
        self.calls = []

    def count_tokens(self, text):
        return len(text.split())

    def _generate(self, text, preset):
        self.calls.append((text, preset))
        return text.replace("\n", " ").split(". ")[0].strip().rstrip(".") + "."

    def summarize(self, text, length="medium"):
        raise AssertionError("multi-page documents must not be summarized in one pass")


def test_local_backend_gives_every_page_a_share_of_the_summary():
    from pdfsum.backends import LocalBackend

    topics = ["Bike share riders made many trips this year in the city", "The clinic opens online booking in September for patients",
              "Students who slept seven hours scored higher on exams", "Refunds take five business days after the return"]
    document = Document.from_texts("d", [f"{t}. More detail about this topic follows here. Even more detail." for t in topics])
    fake = WindowedFakeSummarizer()
    draft = LocalBackend(fake).draft(document, "medium", LLMUsage())
    assert draft.strategy == "sectioned" and draft.chunks == 4
    assert [s.pages for s in draft.sentences] == [[1], [2], [3], [4]]  # one part per page, cited
    assert all(t.split()[0] in " ".join(s.text for s in draft.sentences) for t in topics)


def test_local_backend_condenses_long_documents_then_regroups():
    from pdfsum.backends import LocalBackend

    pages = [f"Topic {i} sentence one is here and it is long enough to matter for the window size. "
             f"Second sentence of topic {i} adds more words to fill the page further." for i in range(12)]
    fake = WindowedFakeSummarizer()
    draft = LocalBackend(fake).draft(Document.from_texts("d", pages), "short", LLMUsage())
    assert draft.strategy == "map_reduce"
    assert len(draft.sentences) <= 2  # short: 90 tokens / 40 per part
    assert sorted({p for s in draft.sentences for p in s.pages}) == list(range(1, 13))  # every page covered


def test_balanced_groups():
    from pdfsum.backends import _balanced_groups

    assert _balanced_groups(list("abcd"), [10, 10, 10, 10], 2, 100) == [["a", "b"], ["c", "d"]]
    assert _balanced_groups(list("abc"), [50, 50, 50], 1, 60) == [["a"], ["b"], ["c"]]  # window wins
    assert _balanced_groups(list("ab"), [500, 5], 2, 100) == [["a"], ["b"]]  # oversized item alone


def test_local_backend_drops_cut_off_sentences():
    from pdfsum.backends import LocalBackend

    class CutOff(WindowedFakeSummarizer):
        def _generate(self, text, preset):
            return "A complete first sentence here. And then it stops in the"

    pages = ["Page one has some words in it. " * 8, "Page two also has words in it. " * 8]
    draft = LocalBackend(CutOff()).draft(Document.from_texts("d", pages), "medium", LLMUsage())
    assert [s.text for s in draft.sentences] == ["A complete first sentence here."] * 2


def test_supported_sentence_cites_only_its_evidence_pages():
    from pdfsum.verify import Verifier

    document = Document.from_texts("d", ["Cover.", "Riders made many trips this year.", "Staff get training soon."])
    verdict = Verifier(RuleScorer()).verify([DraftSentence("riders made many trips", [1, 2, 3])], document)[0]
    assert verdict.verdict == "supported" and verdict.pages == [2] and verdict.cited_pages == [1, 2, 3]

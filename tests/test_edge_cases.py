"""Edge cases found by probing inputs the happy path never sees."""
import pypdfium2 as pdfium
import pytest

from evals import pdf_factory as pf
from pdfsum.backends import LocalBackend, _sentences
from pdfsum.chunking import split_sentences
from pdfsum.document import Document
from pdfsum.entities import unsupported_mentions
from pdfsum.extraction import MAX_RENDER_PIXELS, extract_text, render_scale
from pdfsum.llm import LLMUsage
from pdfsum.textclean import clean_text

from .test_grounding import WindowedFakeSummarizer


# --- text cleaning and sentence splitting ---------------------------------------------

def test_invisible_and_control_characters_are_removed():
    text = clean_text("Hello\x0cworld and soft­hyphen ‏RTL.\x00 Tab\there. Next")
    assert "\x0c" not in text and "­" not in text and "‏" not in text and "\x00" not in text
    # A form feed is a paragraph break; tabs and single line breaks become spaces, as elsewhere.
    assert text == "Hello\n\nworld and softhyphen RTL. Tab here. Next"


@pytest.mark.parametrize("text, expected", [
    ("Dr. Smith met Mr. Jones at 5 p.m. in the U.S. Army base. They left.",
     ["Dr. Smith met Mr. Jones at 5 p.m. in the U.S. Army base.", "They left."]),
    ("See Fig. 3 for details. The answer is no. Next steps follow.",
     ["See Fig. 3 for details.", "The answer is no.", "Next steps follow."]),
    ("Order No. 55 shipped. J. R. Tolkien wrote it.", ["Order No. 55 shipped.", "J. R. Tolkien wrote it."]),
])
def test_abbreviations_do_not_end_sentences(text, expected):
    assert split_sentences(text) == expected


# --- exact-match check on numbers ------------------------------------------------------

EVIDENCE = "Revenue reached 2.1 million dollars and growth was 1.50 percent. Costs: $2,000. In 2023 there were 23 sites."


@pytest.mark.parametrize("sentence", [
    "Revenue was $2,100,000.", "Growth was 1.5 percent.", "Revenue reached 2.1 million.",
    "Costs were 2 thousand dollars.", "Revenue was 2.1m.",
])
def test_equivalent_number_formats_are_supported(sentence):
    assert unsupported_mentions(sentence, EVIDENCE) == []


@pytest.mark.parametrize("sentence, missing", [
    ("There were 3 sites.", "3"), ("Revenue was 21 million.", "21"), ("Costs were 2,001 dollars.", "2,001"),
])
def test_different_numbers_are_still_caught(sentence, missing):
    assert missing in unsupported_mentions(sentence, EVIDENCE)


# --- model output parsing --------------------------------------------------------------

def test_malformed_page_citations_from_a_model_do_not_crash():
    data = {"sentences": [{"text": "A.", "pages": ["p. 2", 3.0, None, True, "x", 9, 2.5]},
                          "Bare string.", 5, {"text": None}, {"text": "B.", "pages": 1}]}
    parsed = _sentences(data, {1, 2, 3})
    assert [(s.text, s.pages) for s in parsed] == [("A.", [2, 3]), ("Bare string.", []), ("B.", [1])]
    assert _sentences({"sentences": None}, {1}) == [] and _sentences([], {1}) == []


# --- NLI input length ------------------------------------------------------------------

def test_nli_truncates_whichever_side_is_longer():
    import inspect

    from pdfsum.verify import NLIScorer

    # "only_first" crashes when the hypothesis alone exceeds the window.
    assert 'truncation="longest_first"' in inspect.getsource(NLIScorer.probabilities)


# --- extraction ------------------------------------------------------------------------

def test_one_unreadable_page_does_not_lose_the_others(tmp_path, monkeypatch):
    path = pf.make_sections_pdf(tmp_path / "two.pdf", [("One", "First page text. " * 10), ("Two", "Second page text. " * 10)])
    real = pdfium.PdfPage.get_textpage
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise pdfium.PdfiumError("damaged page")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pdfium.PdfPage, "get_textpage", flaky)
    result = extract_text(path, ocr=False)
    assert result.page_count == 2 and result.pages[0].text == ""
    assert "Second page" in result.pages[1].text
    assert any("Page 1" in w for w in result.warnings)


def test_ocr_render_size_is_capped():
    assert render_scale(612, 792, 300) == pytest.approx(300 / 72)  # a letter page keeps its DPI
    poster = render_scale(5000, 7000, 300)
    assert 7000 * poster <= MAX_RENDER_PIXELS + 1
    assert render_scale(0, 0, 300) > 0


# --- configuration ---------------------------------------------------------------------

def test_bad_numeric_settings_fall_back_to_defaults(env_settings):
    from pdfsum.config import get_settings

    env_settings(ENTAIL_THRESHOLD="abc", CONTRADICTION_THRESHOLD="7", OCR_DPI="-3", MAX_PAGES="12.0")
    settings = get_settings()
    assert settings.entail_threshold == 0.5 and settings.contradiction_threshold == 0.9
    assert settings.ocr_dpi == 300 and settings.max_pages == 12


# --- local backend ---------------------------------------------------------------------

def test_a_page_longer_than_the_model_window_is_split_not_truncated():
    summarizer = WindowedFakeSummarizer()  # 60-token window
    long_page = " ".join(f"Fact number {i} about the second page is recorded here." for i in range(30))
    document = Document.from_texts("d", ["The first page is short but real. It has two sentences.", long_page])
    draft = LocalBackend(summarizer).draft(document, "medium", LLMUsage())
    assert all(summarizer.count_tokens(text) <= summarizer.max_input_tokens for text, _ in summarizer.calls)
    covered = " ".join(text for text, _ in summarizer.calls)
    assert "Fact number 29" in covered  # the end of the long page reached the model
    assert {n for s in draft.sentences for n in s.pages} <= {1, 2}


# --- pipeline --------------------------------------------------------------------------

def test_translated_pages_keep_their_english_text_for_qa(pdfs, fake_models):
    from pdfsum import summarize_pdf

    result = summarize_pdf(pdfs["french"])
    assert result.translated
    assert all("english" in page for page in result.pages)
    assert result.pages[0]["english"].startswith("The Valmont municipal library")


def test_english_pages_have_no_translation_field(pdfs, fake_models):
    from pdfsum import summarize_pdf

    assert all("english" not in page for page in summarize_pdf(pdfs["native"]).pages)


def test_empty_draft_is_reported(pdfs, fake_models, monkeypatch):
    from pdfsum import summarize_pdf
    from pdfsum.backends import Draft

    monkeypatch.setattr(LocalBackend, "draft", lambda self, *a, **k: Draft([], "local", "single"))
    result = summarize_pdf(pdfs["native"])
    assert result.summary == "" and any("no text" in w for w in result.warnings)

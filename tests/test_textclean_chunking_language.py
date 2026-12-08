from pdfsum.chunking import chunk_text, split_sentences
from pdfsum.language import detect_language
from pdfsum.textclean import clean_text, tidy_summary


def words(text: str) -> int:
    return len(text.split())


class TestCleanText:
    def test_joins_letter_spaced_words(self):
        assert clean_text("p r e s e n t s\nPlanetSpark") == "presents PlanetSpark"

    def test_rejoins_words_hyphenated_at_line_end(self):
        assert clean_text("an organi-\nzation") == "an organization"

    def test_fixes_space_before_hyphen(self):
        assert clean_text("a resp e -commerce site") == "a resp e-commerce site"

    def test_drops_page_number_lines_and_bullets(self):
        assert clean_text("First line\n12\n• Second point\nPage 3 of 9") == "First line Second point"

    def test_keeps_paragraph_breaks(self):
        assert clean_text("One.\nstill one.\n\nTwo.") == "One. still one.\n\nTwo."

    def test_empty(self):
        assert clean_text("") == ""


class TestTidySummary:
    def test_fixes_spacing_before_punctuation(self):
        assert tidy_summary("He lives in India . It is big , really .") == "He lives in India. It is big, really."

    def test_removes_repeated_sentences(self):
        assert tidy_summary("A fact. Another. A fact.") == "A fact. Another."


class TestChunking:
    def test_split_sentences(self):
        assert split_sentences("One here. Two there!\n\nThree?") == ["One here.", "Two there!", "Three?"]

    def test_chunks_respect_limit_and_keep_all_words(self):
        text = " ".join(f"Sentence number {i} has some words in it." for i in range(200))
        chunks = chunk_text(text, words, max_tokens=50)
        assert len(chunks) > 1
        assert all(words(c) <= 50 for c in chunks)
        assert sum(words(c) for c in chunks) == words(text)

    def test_overlong_sentence_is_split(self):
        text = "word " * 130
        chunks = chunk_text(text, words, max_tokens=50)
        assert [words(c) for c in chunks] == [50, 50, 30]


class TestLanguage:
    def test_detects_languages(self):
        assert detect_language("The quick brown fox jumps over the lazy dog near the river bank.").code == "en"
        assert detect_language("La bibliotheque municipale rouvrira ses portes apres dix-huit mois de travaux.").code == "fr"
        assert detect_language("Die Wasserversorgung in der Altstadt wird am Dienstag unterbrochen.").code == "de"

    def test_short_text_is_unknown(self):
        assert detect_language("Hi").code == "unknown"
        assert detect_language("12345 678 90 12345 678 90").code == "unknown"

    def test_is_deterministic(self):
        text = "Ciao bella, come stai oggi?"
        assert len({detect_language(text).code for _ in range(20)}) == 1

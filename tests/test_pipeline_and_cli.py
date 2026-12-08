import pytest

import main
from pdfsum import summarize_pdf
from pdfsum.errors import EncryptedPDFError


def test_pipeline_english(pdfs, fake_models):
    summarizer, translator = fake_models
    result = summarize_pdf(pdfs["native"], length="short")
    assert result.summary.startswith("SUMMARY: Riverton Bike Share")
    assert result.language == "en"
    assert result.translated is False
    assert result.extraction_method == "native"
    assert result.page_count == 1
    assert summarizer.calls[0][1] == "short"
    assert translator.calls == []
    assert set(result.timings) >= {"extract_s", "draft_s", "verify_s", "total_s"}
    assert result.backend == "local" and result.verification["checked"] == 1


def test_pipeline_translates_non_english(pdfs, fake_models):
    summarizer, translator = fake_models
    result = summarize_pdf(pdfs["french"])
    assert result.language == "fr"
    assert result.translated is True
    assert len(translator.calls) == 1
    assert summarizer.calls[0][0].startswith("The Valmont municipal library")


def test_pipeline_warns_when_translation_off(pdfs, fake_models):
    summarizer, translator = fake_models
    result = summarize_pdf(pdfs["french"], translate=False)
    assert result.translated is False
    assert translator.calls == []
    assert any("translation is off" in w for w in result.warnings)


def test_pipeline_rejects_bad_length(pdfs, fake_models):
    with pytest.raises(ValueError):
        summarize_pdf(pdfs["native"], length="huge")


def test_pipeline_raises_typed_errors(pdfs, fake_models):
    with pytest.raises(EncryptedPDFError):
        summarize_pdf(pdfs["encrypted"])


def test_cli_saves_summary(pdfs, fake_models, tmp_path, capsys):
    exit_code = main.main([str(pdfs["native"]), "--out", str(tmp_path), "--length", "short"])
    assert exit_code == 0
    saved = (tmp_path / "native_summary.txt").read_text(encoding="utf-8")
    assert saved.startswith("SUMMARY:")
    assert "1 page(s)" in capsys.readouterr().out


def test_cli_reports_failures_with_exit_code(pdfs, fake_models, capsys):
    exit_code = main.main([str(pdfs["native"]), str(pdfs["encrypted"])])
    assert exit_code == 1
    assert "password-protected" in capsys.readouterr().out

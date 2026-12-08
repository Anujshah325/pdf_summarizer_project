"""The eval tooling itself: independent faithfulness metrics, bootstrap statistics, leaderboard."""
import argparse

import pytest

from evals import compare
from evals.faithfulness import citation_page_accuracy, score_sentences
from evals.run import SYSTEMS, aggregate
from pdfsum.document import Document


class KeywordScorer:
    """Entails a hypothesis when every word of it appears in the premise."""

    def entailment(self, pairs):
        return [1.0 if all(w in premise.lower() for w in hypothesis.lower().rstrip(".").split()) else 0.0
                for premise, hypothesis in pairs]


DOC = Document.from_texts("d", ["Riders made many trips. The city added stations.",
                                "The clinic opens booking online. Staff get training."])


def test_score_sentences_support_and_citation_precision():
    sentences = [
        {"text": "riders made many trips", "pages": [1]},       # supported, right page
        {"text": "staff get training", "pages": [1]},           # supported, wrong page
        {"text": "the moon is cheese", "pages": []},            # unsupported, uncited
    ]
    scored = score_sentences(sentences, DOC, pages_known=True, scorer=KeywordScorer())
    assert scored["nli_support_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert scored["citation_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert scored["citation_precision"] == 0.5
    assert scored["details"][1]["support"] == 1.0 and scored["details"][1]["cited_support"] == 0.0


def test_score_sentences_without_page_numbers():
    scored = score_sentences([{"text": "riders made many trips", "pages": [1]}], DOC, pages_known=False,
                             scorer=KeywordScorer())
    assert scored["nli_support_rate"] == 1.0
    assert scored["citation_rate"] is None and scored["citation_precision"] is None


def test_citation_page_accuracy_uses_ground_truth_pages():
    sentences = [{"text": "Riders made 410,000 trips.", "pages": [1]},
                 {"text": "Booking moves online.", "pages": [3]}]
    points, pages = [["410,000"], ["online"], ["caffeine"]], [1, 2, 3]
    # 410,000 cited on the right page, online on the wrong one, caffeine never stated.
    assert citation_page_accuracy(sentences, points, pages) == 0.5
    assert citation_page_accuracy(sentences, [["caffeine"]], [3]) is None


def test_bootstrap_interval_contains_mean_and_is_deterministic():
    values = [0.2, 0.4, 0.6, 0.8, 1.0]
    mean, low, high = compare.bootstrap_mean(values)
    assert mean == pytest.approx(0.6) and low <= mean <= high
    assert compare.bootstrap_mean(values) == (mean, low, high)
    assert compare.bootstrap_mean([]) is None


def test_paired_difference_only_uses_shared_cases():
    a = {"x": 0.5, "y": 0.5, "z": 0.1}
    b = {"x": 0.7, "y": 0.9}
    mean, low, high = compare.paired_difference(a, b)
    assert mean == pytest.approx(0.3) and low > 0


def _record(case_id, coverage, support, checked=0):
    return {"id": case_id, "kind": "quality", "status": "ok", "summary": "s", "method": "native",
            "expected_method": "native", "method_ok": True, "language_ok": True, "seconds": 1.0,
            "key_point_coverage": coverage, "nli_support_rate": support, "unsupported_entity_rate": 0.0,
            "forbidden_hits": [], "repeated_trigram_rate": 0.0, "compression": 0.1,
            "verification": {"checked": checked, "supported": checked}, "usage": {}}


def test_leaderboard_reports_systems_and_deltas():
    results = {
        "local": [_record("a", 0.5, 0.6), _record("b", 0.5, 0.6)],
        "local+verify": [_record("a", 0.5, 1.0, 3), _record("b", 0.5, 1.0, 2)],
    }
    board = compare.leaderboard(results, argparse.Namespace(length="medium"))
    assert "| Metric | local | local+verify |" in board
    assert "NLI support (independent) ↑ | 0.60 [0.60, 0.60] | 1.00 [1.00, 1.00] |" in board
    assert "+0.40 [+0.40, +0.40] ✔" in board
    assert "| local+verify | 5 | 5 |" in board
    assert aggregate(results["local+verify"])["nli_support_rate_mean"] == 1.0


def test_every_system_is_a_valid_pipeline_configuration():
    from pdfsum.pipeline import BACKENDS, STRATEGIES

    for config in SYSTEMS.values():
        assert config["backend"] in BACKENDS and config.get("strategy", "auto") in STRATEGIES


def test_run_case_records_citations_with_fake_models(pdfs, fake_models):
    from evals.run import _run_case

    case = {"id": "t", "kind": "quality", "file": str(pdfs["native"]), "expected_method": "native",
            "expected_language": "en", "key_points": [["riverton"]], "key_point_pages": [1]}
    args = argparse.Namespace(extraction_only=False, length="short", system="local+verify", nli=False, judge=False)
    record = _run_case(case, args)
    assert record["status"] == "ok" and record["backend"] == "local"
    assert record["sentences"][0]["pages"] == [1]
    assert record["citation_page_accuracy"] == 1.0


def test_agreement_and_kappa():
    from evals.labeling import agreement, cohen_kappa

    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0  # chance-level agreement
    stats = agreement(human=[1, 1, 0, 0], predicted=[1, 0, 0, 1])
    assert stats["accuracy"] == 0.5 and stats["unsupported_precision"] == 0.5 and stats["unsupported_recall"] == 0.5


def test_rouge_matches_hand_computed_values():
    from evals.metrics import rouge

    scores = rouge("the cat sat on the mat", "the cat lay on the mat")
    assert scores == {"rouge1": 0.8333, "rouge2": 0.6, "rougeL": 0.8333}
    assert rouge("", "anything") == {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def test_hallucination_perturbations():
    import random

    from evals.hallucination_bench import build_cases, perturb

    rng = random.Random(0)
    page = "Riders made 410,000 trips. Harbor Credit Union pays."
    assert perturb("Riders made 410,000 trips in 2024.", "number", page, rng) != "Riders made 410,000 trips in 2024."
    assert "Harbor Credit Union" not in perturb("It is sponsored by Harbor Credit Union today.", "entity", page, rng)
    assert perturb("The line will stay open.", "negation", page, rng) == "The line will not stay open."
    assert perturb("Scores were higher overall.", "direction", page, rng) == "Scores were lower overall."
    assert perturb("No verbs to flip here", "direction", page, rng) is None
    cases = build_cases()
    assert {c["type"] for c in cases} >= {"original", "number", "entity", "negation", "direction", "addition"}
    assert not any("not not" in c["text"] for c in cases)
    assert build_cases() == cases  # deterministic

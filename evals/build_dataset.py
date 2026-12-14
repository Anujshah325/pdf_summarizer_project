"""Generate the eval PDFs and manifest.json.

    python -m evals.build_dataset

Synthetic documents come from evals/corpus.py, so their ground-truth text is known.
Real samples from sample_documents/ are added with regression checks for the
hallucinations seen in the original project's saved summaries. Extra private cases
(for example a personal resume) can be listed in evals/dataset/private/cases.json,
which git ignores.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import pdf_factory as pf
from .corpus import DOCUMENTS

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATASET = ROOT / "dataset"
GENERATED = DATASET / "generated"
MANIFEST = DATASET / "manifest.json"
PRIVATE_CASES = DATASET / "private" / "cases.json"


def ground_truth(doc_id: str) -> str:
    doc = DOCUMENTS[doc_id]
    return pf._latin1(doc["title"] + "\n\n" + doc["body"])


def build() -> list[dict]:
    GENERATED.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []

    native_paths = {}
    for doc_id, doc in DOCUMENTS.items():
        path = pf.make_text_pdf(GENERATED / f"{doc_id}.pdf", doc["title"], doc["body"])
        native_paths[doc_id] = path
        cases.append({
            "id": f"{doc_id}_native",
            "file": str(path.relative_to(PROJECT)),
            "kind": "quality",
            "expected_method": "native",
            "expected_language": doc["language"],
            "ground_truth": ground_truth(doc_id),
            "key_points": doc["key_points"],
        })

    for doc_id in ("bikeshare_report", "sleep_study"):
        path = pf.make_scanned_pdf(native_paths[doc_id], GENERATED / f"{doc_id}_scanned.pdf")
        cases.append({
            "id": f"{doc_id}_scanned",
            "file": str(path.relative_to(PROJECT)),
            "kind": "quality",
            "expected_method": "ocr",
            "expected_language": "en",
            "ground_truth": ground_truth(doc_id),
            "key_points": DOCUMENTS[doc_id]["key_points"],
        })

    refund_scan = pf.make_scanned_pdf(native_paths["refund_policy"], GENERATED / "_refund_scan.pdf")
    mixed = pf.make_mixed_pdf(native_paths["clinic_memo"], refund_scan, GENERATED / "mixed_memo_and_scan.pdf")
    refund_scan.unlink()
    cases.append({
        "id": "mixed_native_and_scanned",
        "file": str(mixed.relative_to(PROJECT)),
        "kind": "quality",
        "expected_method": "mixed",
        "expected_language": "en",
        "ground_truth": ground_truth("clinic_memo") + "\n\n" + ground_truth("refund_policy"),
        "key_points": [["online"], ["refund"]],
    })

    # A multi-page digest: one topic per page, so the right citation for every key
    # point is known and citation accuracy can be measured.
    digest_ids = ["bikeshare_report", "clinic_memo", "sleep_study", "refund_policy"]
    digest = pf.make_sections_pdf(GENERATED / "city_digest.pdf",
                                  [(DOCUMENTS[d]["title"], DOCUMENTS[d]["body"]) for d in digest_ids])
    digest_points, digest_pages = [], []
    for page, doc_id in enumerate(digest_ids, start=1):
        for point in DOCUMENTS[doc_id]["key_points"][:2]:
            digest_points.append(point)
            digest_pages.append(page)
    cases.append({
        "id": "multipage_digest",
        "file": str(digest.relative_to(PROJECT)),
        "kind": "quality",
        "expected_method": "native",
        "expected_language": "en",
        "ground_truth": "\n\n".join(ground_truth(d) for d in digest_ids),
        "key_points": digest_points,
        "key_point_pages": digest_pages,
    })

    robustness = [
        ("encrypted", pf.make_encrypted_pdf(native_paths["refund_policy"], GENERATED / "encrypted.pdf")),
        ("corrupted", pf.make_corrupted_pdf(GENERATED / "corrupted.pdf")),
        ("not_a_pdf", pf.make_not_a_pdf(GENERATED / "not_a_pdf.pdf")),
        ("no_text", pf.make_blank_pdf(GENERATED / "blank.pdf")),
    ]
    for code, path in robustness:
        cases.append({
            "id": f"robust_{code}",
            "file": str(path.relative_to(PROJECT)),
            "kind": "robustness",
            "expected_error": code,
        })

    samples = PROJECT / "sample_documents"
    cases.append({
        "id": "real_planetspark_brochure",
        "file": str((samples / "sample_native.pdf").relative_to(PROJECT)),
        "kind": "quality",
        # Pages 1 and 18 are pictures with almost no text layer, so they are OCR'd.
        "expected_method": "mixed",
        "expected_language": "en",
        "key_points": [["planetspark"], ["teach"]],
        # Invented by the original pipeline; must never come back.
        "must_not_contain": ["New Delhi", "PlanetSpark.com", "The CEP is"],
    })
    cases.append({
        "id": "real_ocr_screenshot",
        "file": str((samples / "ocr_screenshot.pdf").relative_to(PROJECT)),
        "kind": "quality",
        "expected_method": "ocr",
        "expected_language": "en",
        "key_points": [["procedure"]],
    })

    if PRIVATE_CASES.is_file():
        cases.extend(json.loads(PRIVATE_CASES.read_text(encoding="utf-8")))

    MANIFEST.write_text(json.dumps({"cases": cases}, indent=2, ensure_ascii=False), encoding="utf-8")
    return cases


if __name__ == "__main__":
    built = build()
    print(f"Wrote {len(built)} cases to {MANIFEST}")

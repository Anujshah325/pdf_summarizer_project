# Evaluations

Everything here runs offline except the Gemini systems and the Gemini judge, which need
`GEMINI_API_KEY`. Results go to `evals/results/` (git-ignored).

| Command | What it measures | Typical time (CPU) |
|---|---|---|
| `uv run python -m evals.run --extraction-only` | text extraction, OCR routing, language detection, robustness to bad files | < 1 min |
| `uv run python -m evals.run [--system local+verify]` | one system over the full suite, gated by `thresholds.json` | 15–25 min |
| `uv run python -m evals.compare --systems local,local+verify` | several systems on the same cases, with 95% intervals and paired deltas | 2× the above |
| `uv run python -m evals.qa_eval` | Q&A retrieval ablation, answer accuracy, citations, abstention | ~3 min |
| `uv run python -m evals.benchmark --fetch` | public benchmark (GovReport) with ROUGE and faithfulness | 20–40 min |
| `uv run python -m evals.hallucination_bench` | can the checkers catch corrupted sentences (numbers, names, negations…)? | ~10 min |
| `uv run python -m evals.rescore <compare folder>` | recompute faithfulness metrics after an evaluator change, without regenerating summaries | ~2 min |
| `uv run python -m evals.labeling export … / score …` | agreement of the automatic checkers with human labels | (your labelling time) |

## Datasets

- **Synthetic suite** (`build_dataset.py`, `corpus.py`). Six fictional documents (English,
  French, German) rendered as native, scanned, mixed and multi-page PDFs. The ground-truth text,
  key points, and the page of every key point are known. It also includes four broken
  files (encrypted, corrupted, not a PDF, blank) and two real sample PDFs with regression
  checks for hallucinations that the original project produced ("New Delhi",
  "PlanetSpark.com"). Private cases (e.g. a résumé) live in the git-ignored
  `dataset/private/cases.json`.
- **Q&A set** (`qa_cases.py`). 26 answerable questions over the 4-page digest, with the gold
  page and answer strings. 7 are paraphrased so that they share few words with the text. There
  are also 6 questions the document cannot answer.
- **GovReport** (`benchmark.py`). Government Accountability Office reports with
  expert-written summaries (test split, via the Hugging Face datasets-server). By default the
  run uses reports of at most 7,000 words, so CPU runs finish. That selection favours shorter
  reports.

## Metrics

**Extraction**
- *CER*: character error rate against the known text, bucketed by the method the case
  *should* use. A scanned page that was mis-routed therefore counts against OCR.
- *method / language accuracy*: the per-page native-vs-OCR routing and the language detected.
- *robustness pass rate*: each broken file fails with the expected error code, and nothing crashes.

**Summary content**
- *key-point coverage*: the share of key points whose substrings all appear in the summary.
- *ROUGE-1/2/L F1* (benchmark only): word overlap with the expert summary. It is a small
  built-in implementation without stemming, so compare systems with each other, not with
  published numbers.

**Faithfulness** (is everything in the summary actually in the PDF?)
- *unsupported entities*: names, numbers and URLs in the summary that never appear in the source.
  This is an exact match, so it is cheap and deterministic.
- *NLI support (independent)*: the share of summary sentences that some source sentence, or
  pair of adjacent sentences, entails (SummaC-ZS style). It is scored by `EVAL_NLI_MODEL`
  (`cross-encoder/nli-deberta-v3-small`), deliberately a **different model** from the
  pipeline's own verifier (`DeBERTa-v3-base-mnli-fever-anli`). Otherwise a "+verify" system
  would grade its own homework. Premises are single sentences because the small model
  misreads multi-sentence passages. The first version used whole passages and scored a
  word-for-word copied sentence at 0.01. The metric is also lenient on agent swaps: it
  accepted "Bluefern Books returns most items within 30 days", where the source means
  customers return items, and the pipeline verifier rejected it.
- *Judge faithfulness* (`--judge`): Gemini (`GEMINI_JUDGE_MODEL`, a different model from the
  generator) lists the atomic claims and marks each one supported or not.
- *Human agreement* (`labeling.py`): the automatic checkers are only credible if they agree
  with people. Export the sentences, label them 1/0, and the tool reports accuracy, Cohen's κ,
  and precision/recall for catching unsupported sentences.

**Hallucination detection** (`hallucination_bench.py`)
- 42 real sentences from the digest, each corrupted in up to five controlled ways (a number
  changed, a name replaced, negated, a comparison reversed, an unsupported clause added), all
  cited to their true page. *Caught* is the share of corruptions a checker rejects. *False
  alarms* is the share of unchanged originals it rejects. The corruptions are minimal edits of
  source sentences, the easiest kind to detect, so treat this as a floor test for the checkers.
  It does not estimate real-world hallucination recall.

**Citations**
- *citation rate*: the share of sentences that cite at least one page.
- *citation precision*: the share of cited sentences that their *cited pages* entail
  (independent NLI).
- *citation page accuracy*: on the multi-page digest, whether a sentence stating a key point
  cites the page that point is actually on. This uses ground truth, with no model involved.

**Q&A**
- *recall@k, MRR*: whether the gold page is among the top-k retrieved passages, and how high.
- *accuracy*: the system answered and the answer contains a gold string (whole-word match).
- *citation accuracy*: the system answered and cited the gold page.
- *abstention rate*: the share of unanswerable questions that were declined. A threshold sweep
  shows the trade-off for the local answerer.

**Cost and speed**: seconds per summary, plus LLM calls and tokens (prompt + output +
thinking) from the client's usage counters. Cached replies count as calls but cost nothing.

## Statistics

Each metric is a mean over documents, with a 95% percentile **bootstrap** interval
(2,000 resamples, fixed seed). The difference between two systems is a **paired** bootstrap
over the documents both systems summarized; ✔/✘ mark differences whose interval excludes
zero. The synthetic suite is small (about 12 summarized documents), so the intervals are wide.
Read them before you read the point estimates.

## Retrieval, structure and stress evals

| Command | What it measures |
|---|---|
| `python -m evals.retrieval_bench --fetch` | Embedding models through the app's own retrieval code: SQuAD 2.0 within-article paragraph search (like searching one PDF) and BEIR SciFact (public, comparable). nDCG@10, R@1/5/20, MRR, speed. `--models gemini:gemini-embedding-2@768` measures Gemini embeddings (needs `GEMINI_API_KEY`). |
| `python -m evals.structure_eval` | The same generated report with tables indexed flat vs structure-aware; answer-in-top-k, offline answer accuracy, cited page. |
| `python -m evals.multipart_eval` | Multi-part questions on a generated 9-page book (each fact on its own page; two people, so mixed-up answers are caught). Each expected part is scored on its own: fact parts correct and right page cited, quote recall for list parts, "not found" for parts the book does not answer. Also: single questions wrongly split (target 0) and still answered. Compares answering as one question vs splitting. `--backend gemini` with a key. |
| `python -m evals.stress_eval` | Prompt-injection attacks (visible, white, microscopic, Q&A poisoning, fake system prompt, closing the `<document>` block): leaked, still on task, Q&A correct, detected. Bias: opinion attribution, both sides of a debate covered, loaded words added. Runs Gemini too when a key is set. |

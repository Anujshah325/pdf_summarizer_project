# PDF Summarizer: grounded, self-checking summaries and Q&A for any PDF

Upload a PDF, whether native, scanned, mixed or non-English. You get a summary in which
**every sentence cites the pages it comes from** and has been **fact-checked against the
document** by a natural-language-inference model. Sentences the PDF does not support are
rewritten, removed or flagged. You can then **ask questions** and get answers quoted from
the PDF, with page citations, or an honest *"the document does not say"*.

It runs fully offline on a CPU with local models. With a Gemini API key it uses Gemini as
the writer, and the same verifier checks Gemini's output.

<!-- RESULTS -->

## How it works

```
PDF ─► extract per page ─► clean ─► detect language ─► translate (if needed)
        pdfium text layer, or                                │
        Tesseract OCR for image-only pages                   ▼
                                                    draft a summary
                                    local: distilBART, page-aware: each region of the
                                           document gets its share of the length budget
                                    Gemini: one call ("stuff") or map-reduce, each
                                            sentence returned with [page] citations
                                                             │
                                                             ▼
                          verify every sentence  (DeBERTa-v3 NLI, CPU)
              evidence = passages on the cited pages + best BM25 matches anywhere
              stage 1: cited passages only (early exit for most sentences)
              stage 2: wider search, two-passage premises, claim decomposition
              + exact-match check on names, numbers and URLs (NLI is weak on these)
              + aligned contradiction: the source sentence it restates must not contradict it
                                                             │
                     supported ─► keep         cited elsewhere ─► fix the citation
                     unsupported ─► Gemini: rewrite from the evidence and re-verify
                                    local: drop  (or flag, if nothing would be left)
```

**Q&A**: hybrid retrieval. BM25 and `bge-small` dense embeddings are merged with
reciprocal rank fusion and reranked by a cross-encoder. Then either Gemini answers from
numbered passages and the claim is NLI-verified (unverified answers are withheld), or a
local SQuAD 2.0 reader (`tinyroberta-squad2`) extracts the answer span and says "no answer"
when its no-answer score wins.

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt       # or requirements-dev.txt for tests/evals
copy .env.example .env                # then edit .env
python manage.py migrate
```

- **Tesseract** is needed only for scanned pages. Install the
  [UB Mannheim build](https://github.com/UB-Mannheim/tesseract/releases) and set
  `TESSERACT_CMD` in `.env` if it is not on PATH.
- **Models** download on first use into `var/cache/huggingface`. They are the summarizer
  (1.2 GB), the translator (300 MB), the verifier (740 MB), and the embedder plus reranker
  (220 MB), and the Q&A reader (330 MB).
- **Gemini (optional)**: put `GEMINI_API_KEY` in `.env` (never in code), then run
  `python scripts/check_gemini.py`. It confirms the configured models exist for your key and
  that structured (JSON) replies work.

## Use it

```powershell
python manage.py runserver            # web app: http://127.0.0.1:8000
python main.py report.pdf             # command line
python main.py a.pdf b.pdf --length short --out summaries
```

In the web app, click a page chip (`p.3`) next to any sentence. The page opens with the
evidence highlighted. Below the summary, **Ask the document** answers questions with
citations. Each browser session sees only its own summaries.

Docker (demo):
`docker build -t pdf-summarizer . && docker run -p 8000:8000 -e DJANGO_SECRET_KEY=change-me pdf-summarizer`.
The image includes Tesseract and the models.

## Configuration

All settings live in `.env` (see `.env.example`).

| Variable | Purpose |
|---|---|
| `SUMMARY_BACKEND` | `auto` (Gemini if a key is set, else local), `local` or `gemini` |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_JUDGE_MODEL` | Gemini writer and the separate eval judge |
| `VERIFIER_MODEL`, `ENTAIL_THRESHOLD` | Fact-checking model and its entailment threshold |
| `EMBEDDING_MODEL`, `RERANKER_MODEL`, `READER_MODEL` | Q&A retrieval and offline answer extraction |
| `CONTRADICTION_THRESHOLD` | A sentence that its closest source sentence contradicts at this probability is unsupported |
| `LLM_CACHE` | Cache LLM replies on disk, so reruns are free and reproducible |
| `TESSERACT_CMD`, `OCR_LANGS` | OCR |
| `TORCH_THREADS` | CPU threads (default `min(4, cores)`, which was fastest on hybrid CPUs) |
| `DJANGO_DEBUG`, `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`, `MAX_UPLOAD_MB`, `MAX_PAGES` | App basics and limits |

## Tests

```powershell
pytest                       # fast suite with fake models (~15 s)
pytest -m slow               # real models, including a 16-case labelled verifier test
python scripts/e2e_test.py   # real server + headless Chrome; report and screenshots in ..\snapshots\
```

CI (`.github/workflows/ci.yml`) runs the fast suite and the extraction evals on every push.

## Evals

The evals measure quality, not only whether the code runs. Details and metric definitions
are in [evals/README.md](evals/README.md).

```powershell
python -m evals.compare --systems local,local+verify    # systems side by side, 95% CIs
python -m evals.qa_eval                                 # retrieval ablation + Q&A
python -m evals.benchmark --fetch                       # public benchmark (GovReport)
python -m evals.hallucination_bench                     # can the fact-checker catch planted errors?
python -m evals.run --extraction-only                   # OCR / extraction / robustness gates
```

### Can the fact-checker catch errors? (hallucination-detection benchmark)

42 real sentences from a 4-page document. Each was corrupted in up to five ways and cited to
its true page. Cells show the share caught, with 95% bootstrap intervals.

| Error planted | n | Pipeline verifier | Independent NLI (eval) | Exact-match only |
|---|---|---|---|---|
| number changed ("410,000" → "820,001") | 22 | **1.00** [1.00, 1.00] | 1.00 | 0.95 |
| name replaced | 6 | **1.00** | 1.00 | 1.00 |
| negated ("will" → "will not") | 21 | **1.00** [1.00, 1.00] | 1.00 | 0.00 |
| comparison reversed ("higher" → "lower") | 8 | **1.00** | 1.00 | 0.00 |
| unsupported clause added | 42 | **1.00** [1.00, 1.00] | 1.00 | 0.36 |
| *unchanged originals wrongly rejected* ↓ | 42 | **0.00** | 0.00 | 0.00 |

Two things this benchmark found and fixed:
- Negation recall went from **0.81 to 1.00**. One passage read alone ("the clinic will replace
  its telephone-only booking") seemed to support "patients will *not* still be able to book by
  phone", even though another passage says the opposite. The fix tests the closest source
  sentence for contradiction.
- Contradiction is **not** tested against whole passages. Measured: the NLI model gives 0.99
  "contradiction" for unrelated passages on the same topic, which wrongly rejected 3 of the 16
  labelled true sentences.

These corruptions are minimal edits of source sentences, the easiest kind to catch. Treat
the table as a floor test that every checker must pass, not as real-world hallucination
recall. That is what the human-label agreement check (`evals/labeling.py`) is for.

<!-- EVAL-RESULTS -->

## Edge cases handled

Each case below was found by probing the pipeline with unusual input. Each has a test in
`tests/test_edge_cases.py`.

| Input | Before | Now |
|---|---|---|
| Form feeds, zero-width or bidi marks, soft hyphens, NUL bytes in the text layer | Kept, so they broke matching and quotes | Removed; page and line separators become paragraph breaks |
| "Dr. Smith", "5 p.m.", "U.S. Army", "Fig. 3", "No. 55" | Split into sentence fragments | Kept whole, while "The answer is no." still ends a sentence |
| A sentence writes "$2,100,000" or "1.5" where the source says "2.1 million" or "1.50" | Wrongly flagged as an unsupported number | Matched; "21 million" or "2,001" are still caught |
| A model cites pages as `"p. 2"`, `3.0`, `null`, or gives a bare string | Crash | Parsed, and invalid pages are dropped |
| A summary sentence longer than the NLI window | Tokenizer crash | Both sides are truncated |
| One damaged page in a PDF | The whole PDF failed | That page is skipped with a warning |
| A poster-sized page that needs OCR | Gigabyte-sized render | Capped at 5000 px on the longest side |
| One page longer than the model's input window | End of the page silently cut off | Split into pieces that keep the page number |
| Q&A on a translated document | English questions searched the original-language text | Searched through the English pages; the viewer shows the translation |
| `ENTAIL_THRESHOLD=abc`, `TORCH_THREADS=x`, `OCR_DPI=-3` | Crash at startup | Default used, with a logged warning |
| The writer returns no text | Empty summary, no explanation | A warning says so |

Known tradeoff: "Plan A. Plan B starts." is kept as one sentence, because "A." looks like an
initial. A very short question such as "How many trips?" may get *"the document does not
say"* where "How many trips did riders make?" is answered. The offline reader abstains below
a confidence margin tuned for zero wrong answers on unanswerable questions.

## Project layout

```
pdfsum/
  extraction.py  textclean.py  language.py  translator.py     reading the PDF
  document.py    retrieval.py                                 pages, passages, BM25
  summarizer.py  backends.py   llm.py                         local model, Gemini client, prompts
  verify.py      entities.py                                  NLI fact-checking, exact-match checks
  qa.py                                                       hybrid retrieval and cited answers
  pipeline.py                                                 the one pipeline used everywhere
summarizer_app/   Django app: upload, background jobs, citations UI, Q&A endpoint
evals/            datasets, metrics, runners, comparison, benchmark, human labelling
tests/            pytest suite      scripts/   e2e test, Gemini check
```

## Limitations

- The local summarizer (distilBART) was trained on news articles, and it favours the start
  of whatever it reads. Page-aware budgeting fixes this at the document level: on the 4-page
  digest, coverage went from page 1 only to all four pages. Within a part, it still misses
  key points more often than an LLM would. Verification removes what it invents but cannot
  add what it missed.
- The verifier is an English NLI model. Non-English documents are checked through their
  machine translation.
- The automatic faithfulness metrics are models too. `evals/labeling.py` measures how well
  they agree with human labels.
- Background jobs use a thread, which suits one server process. For several workers, use a
  task queue.

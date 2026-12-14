"""Compare embedding models (and rerankers) on public retrieval data, through this project's
own retrieval code (Embedder, BM25, reciprocal rank fusion, Reranker).

    python -m evals.retrieval_bench --fetch                       # download the data once
    python -m evals.retrieval_bench                               # default candidate list
    python -m evals.retrieval_bench --models BAAI/bge-base-en-v1.5 --rerankers BAAI/bge-reranker-base

Tasks
  squad-doc  Within-document passage search, like asking a question about one PDF:
             SQuAD 2.0 dev answerable questions, retrieve among the paragraphs of the SAME article
             (about 40-50 candidates each). One relevant paragraph per question.
  scifact    BEIR SciFact (test): scientific claims against 5,183 abstracts. A standard
             retrieval benchmark, so numbers are comparable with published ones (nDCG@10).

Per model: dense-only quality, quality inside the app's hybrid pipeline (BM25 + dense, RRF,
top-20 pool, cross-encoder rerank), and encoding speed on this machine's CPU.
Writes report.md and results.json to evals/results/retrieval-<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import requests

from pdfsum.qa import RRF_K, Embedder, Reranker, reciprocal_rank_fusion
from pdfsum.retrieval import BM25

from .compare import _cell, bootstrap_mean
from .run import ROOT

DATA = ROOT / "dataset" / "public" / "retrieval"
SOURCES = {
    "squad": ("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json", "squad-dev-v2.0.json"),
    "scifact": ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip", "scifact.zip"),
}
DEFAULT_MODELS = [
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-base-en-v1.5",
    "Snowflake/snowflake-arctic-embed-m-v1.5",
    "BAAI/bge-large-en-v1.5",
    "mixedbread-ai/mxbai-embed-large-v1",
]
POOL = 20  # the app reranks the top 20 fused passages


# --- data --------------------------------------------------------------------------------

def fetch() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for url, name in SOURCES.values():
        target = DATA / name
        if target.exists():
            print(f"have {target}")
            continue
        print(f"downloading {url}", flush=True)
        response = requests.get(url, timeout=120)  # certifi CA bundle; TLS stays verified
        response.raise_for_status()
        target.write_bytes(response.content)
    with zipfile.ZipFile(DATA / "scifact.zip") as archive:
        for member in archive.namelist():
            if member.endswith((".jsonl", ".tsv")):
                archive.extract(member, DATA)


def squad_task(limit: int, seed: int = 13) -> dict:
    """[{query, candidates: [paragraph], relevant: {index}}], candidates = one article's paragraphs."""
    data = json.loads((DATA / SOURCES["squad"][1]).read_text(encoding="utf-8"))["data"]
    items = []
    for article in data:
        paragraphs = [p["context"] for p in article["paragraphs"]]
        for index, paragraph in enumerate(article["paragraphs"]):
            for qa in paragraph["qas"]:
                if not qa.get("is_impossible"):
                    items.append({"query": qa["question"], "group": article["title"], "relevant": {index}})
        for item in items:
            if item["group"] == article["title"]:
                item.setdefault("candidates", paragraphs)
    random.Random(seed).shuffle(items)
    return {"name": "squad-doc", "queries": items[:limit]}


def scifact_task() -> dict:
    root = DATA / "scifact"
    corpus = [json.loads(line) for line in (root / "corpus.jsonl").open(encoding="utf-8")]
    ids = {doc["_id"]: i for i, doc in enumerate(corpus)}
    texts = [f"{doc.get('title', '')}. {doc['text']}".strip() for doc in corpus]
    queries = {q["_id"]: q["text"] for q in map(json.loads, (root / "queries.jsonl").open(encoding="utf-8"))}
    relevant: dict[str, set[int]] = {}
    for line in (root / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        qid, doc_id, score = line.split("\t")
        if int(score) > 0 and doc_id in ids:
            relevant.setdefault(qid, set()).add(ids[doc_id])
    items = [{"query": queries[qid], "relevant": rel, "group": "corpus", "candidates": texts}
             for qid, rel in relevant.items()]
    return {"name": "scifact", "queries": items}


# --- metrics -----------------------------------------------------------------------------

def scores_for(ranking: list[int], relevant: set[int]) -> dict:
    first = next((r for r, i in enumerate(ranking, start=1) if i in relevant), None)
    dcg = sum(1 / math.log2(r + 1) for r, i in enumerate(ranking[:10], start=1) if i in relevant)
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), 10) + 1))
    return {
        "recall@1": float(bool(set(ranking[:1]) & relevant)),
        "recall@5": len(set(ranking[:5]) & relevant) / len(relevant),
        f"recall@{POOL}": len(set(ranking[:POOL]) & relevant) / len(relevant),
        "mrr@10": 1 / first if first and first <= 10 else 0.0,
        "ndcg@10": dcg / ideal,
    }


def mean_scores(rows: list[dict]) -> dict:
    return {k: bootstrap_mean([r[k] for r in rows]) for k in rows[0]}


# --- runs --------------------------------------------------------------------------------

def run_model(task: dict, embedder: Embedder, reranker: Reranker | None) -> dict:
    groups: dict[str, list[str]] = {}
    for item in task["queries"]:
        groups.setdefault(item["group"], item["candidates"])
    started = time.perf_counter()
    n_passages = sum(len(c) for c in groups.values())
    vectors = {g: embedder.encode_passages(c) for g, c in groups.items()}
    passage_seconds = time.perf_counter() - started
    bm25 = {g: BM25(c) for g, c in groups.items()}

    queries = [item["query"] for item in task["queries"]]
    started = time.perf_counter()
    query_vectors = embedder.encode_queries(queries)
    query_seconds = time.perf_counter() - started

    dense_rows, hybrid_rows, rerank_rows = [], [], []
    for item, qv in zip(task["queries"], query_vectors):
        group = item["group"]
        similarity = (vectors[group] @ qv).tolist()
        dense = sorted(range(len(similarity)), key=lambda i: similarity[i], reverse=True)
        lexical = bm25[group].top(item["query"], len(similarity))
        fused = [i for i, _ in reciprocal_rank_fusion([lexical, dense], k=RRF_K)]
        dense_rows.append(scores_for(dense, item["relevant"]))
        hybrid_rows.append(scores_for(fused, item["relevant"]))
        if reranker is not None:
            pool = fused[:POOL]
            rerank_scores = reranker.score(item["query"], [item["candidates"][i] for i in pool])
            reranked = [i for _, i in sorted(zip(rerank_scores, pool), key=lambda p: p[0], reverse=True)]
            rerank_rows.append(scores_for(reranked + fused[POOL:], item["relevant"]))
    return {
        "dense": mean_scores(dense_rows),
        "hybrid": mean_scores(hybrid_rows),
        "hybrid+rerank": mean_scores(rerank_rows) if rerank_rows else None,
        "passages_per_second": round(n_passages / passage_seconds, 1),
        "ms_per_query": round(1000 * query_seconds / len(queries), 1),
        "n_queries": len(queries),
        "n_passages": n_passages,
    }


def bm25_only(task: dict) -> dict:
    rows, indexes = [], {}
    for item in task["queries"]:
        if item["group"] not in indexes:
            indexes[item["group"]] = BM25(item["candidates"])
        index = indexes[item["group"]]
        rows.append(scores_for(index.top(item["query"], len(item["candidates"])), item["relevant"]))
    return mean_scores(rows)


def make_embedder(name: str):
    """A local model id, or "gemini:<model>@<dims>" (e.g. gemini:gemini-embedding-2@768,
    needs GEMINI_API_KEY)."""
    if name.startswith("gemini:"):
        from pdfsum.qa import embedder_for_key

        return embedder_for_key(name)
    return Embedder(name)


def parameter_count(embedder) -> str:
    if not hasattr(embedder, "model"):
        return "API"
    n = sum(p.numel() for p in embedder.model.parameters())
    return f"{n / 1e6:.0f}M"


# --- report ------------------------------------------------------------------------------

def write_report(out_dir: Path, results: dict, tasks: dict, reranker_name: str) -> Path:
    lines = [f"# Embedding model comparison ({datetime.now():%Y-%m-%d %H:%M})", "",
             "Same code path as the app (pdfsum.qa). Cells: mean [95% bootstrap interval]. "
             f"Reranker for the hybrid+rerank column: `{reranker_name}`.", ""]
    for task_name, task in tasks.items():
        lines += [f"## {task_name} ({len(task['queries'])} queries)", ""]
        lines += ["| Model | Params | Dense nDCG@10 | Dense R@1 | Dense R@5 | Hybrid R@20 (rerank pool) | "
                  "Hybrid+rerank R@1 | Hybrid+rerank MRR@10 | Passages/s | ms/query |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        bm = results[task_name]["_bm25"]
        lines.append(f"| BM25 only | – | {_cell(bm['ndcg@10'])} | {_cell(bm['recall@1'])} | {_cell(bm['recall@5'])} | "
                     f"{_cell(bm[f'recall@{POOL}'])} | – | – | – | – |")
        for model, r in results[task_name].items():
            if model.startswith("_"):
                continue
            d, h, rr = r["dense"], r["hybrid"], r["hybrid+rerank"]
            lines.append(
                f"| `{model}` | {r['params']} | {_cell(d['ndcg@10'])} | {_cell(d['recall@1'])} | {_cell(d['recall@5'])} | "
                f"{_cell(h[f'recall@{POOL}'])} | {_cell(rr['recall@1']) if rr else '–'} | "
                f"{_cell(rr['mrr@10']) if rr else '–'} | {r['passages_per_second']} | {r['ms_per_query']} |")
        lines.append("")
    path = out_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download the datasets and exit")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--rerankers", nargs="+", default=["cross-encoder/ms-marco-MiniLM-L6-v2"],
                        help="the first is used for every model; others are compared with the first model")
    parser.add_argument("--tasks", nargs="+", default=["squad-doc", "scifact"])
    parser.add_argument("--squad-queries", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.fetch:
        fetch()
        return 0
    if not (DATA / SOURCES["squad"][1]).exists():
        print("Data missing: run  python -m evals.retrieval_bench --fetch  first.")
        return 2

    tasks = {}
    if "squad-doc" in args.tasks:
        tasks["squad-doc"] = squad_task(args.squad_queries)
    if "scifact" in args.tasks:
        tasks["scifact"] = scifact_task()
    out_dir = args.out or ROOT / "results" / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reranker = Reranker(args.rerankers[0])
    results: dict = {name: {"_bm25": bm25_only(task)} for name, task in tasks.items()}
    for model in args.models:
        print(f"== {model}", flush=True)
        embedder = make_embedder(model)
        for name, task in tasks.items():
            r = run_model(task, embedder, reranker)
            r["params"] = parameter_count(embedder)
            results[name][model] = r
            print(f"   {name}: dense nDCG@10 {r['dense']['ndcg@10'][0]:.3f}  "
                  f"rerank R@1 {r['hybrid+rerank']['recall@1'][0]:.3f}  {r['passages_per_second']} passages/s",
                  flush=True)
        del embedder
        (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        write_report(out_dir, results, tasks, args.rerankers[0])

    for extra in args.rerankers[1:]:
        print(f"== reranker {extra} (with {args.models[0]})", flush=True)
        embedder, other = make_embedder(args.models[0]), Reranker(extra)
        for name, task in tasks.items():
            r = run_model(task, embedder, other)
            r["params"] = parameter_count(embedder)
            results[name][f"{args.models[0]} + rerank {extra}"] = r
        write_report(out_dir, results, tasks, args.rerankers[0])
        (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    print((out_dir / "report.md").read_text(encoding="utf-8"))
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())

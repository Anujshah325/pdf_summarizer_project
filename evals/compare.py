"""Compare summarization systems on the same eval cases, with bootstrap confidence intervals.

    python -m evals.compare                                   # every system that can run here
    python -m evals.compare --systems local,local+verify --no-nli
    python -m evals.compare --systems gemini,gemini+verify --judge

Gemini systems are skipped when GEMINI_API_KEY is not set. Writes leaderboard.md and
compare.json to evals/results/compare-<timestamp>/.

Statistics: every metric is a mean over cases; its 95% interval is a percentile
bootstrap over cases (2,000 resamples, fixed seed). "Δ vs baseline" is a *paired*
bootstrap of the per-case difference against the first system, which is the right
test when all systems summarize the same documents. With a small synthetic set the
intervals are wide: read them before reading the point estimates.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from pdfsum.config import get_settings

from .run import ROOT, SYSTEMS, add_common_arguments, aggregate, load_cases, run_cases

# metric -> (label, higher is better)
METRICS = {
    "key_point_coverage": ("Key-point coverage", True),
    "nli_support_rate": ("NLI support (independent)", True),
    "citation_precision": ("Citation precision", True),
    "citation_page_accuracy": ("Citation page accuracy", True),
    "unsupported_entity_rate": ("Unsupported entities", False),
    "judge_score": ("Judge faithfulness", True),
    "summary_words": ("Words", None),
    "seconds": ("Seconds / summary", False),
    "llm_tokens": ("LLM tokens / summary", False),
}
RESAMPLES = 2000


def warm_up(systems: list[str], nli: bool) -> None:
    """Load every model before the timed runs, so no system pays for model loading."""
    from pdfsum.pipeline import get_summarizer, get_translator, get_verifier

    if any(SYSTEMS[s]["backend"] == "local" for s in systems):
        get_summarizer()
    get_translator()
    if any(SYSTEMS[s]["verify"] for s in systems):
        get_verifier()
    if nli:
        from .faithfulness import _scorer

        _scorer()


def per_case(record: dict, metrics: dict = METRICS) -> dict:
    usage = record.get("usage") or {}
    return {
        **{k: record.get(k) for k in metrics if k in record},
        "judge_score": (record.get("judge") or {}).get("score"),
        "llm_tokens": usage.get("prompt_tokens", 0) + usage.get("output_tokens", 0) if usage else None,
    }


def bootstrap_mean(values: list[float], seed: int = 0) -> tuple[float, float, float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(RESAMPLES))
    return sum(values) / n, means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def paired_difference(a: dict[str, float], b: dict[str, float], seed: int = 0):
    """Mean of b - a over cases both systems scored, with a bootstrap 95% interval."""
    shared = sorted(set(a) & set(b))
    return bootstrap_mean([b[k] - a[k] for k in shared], seed) if shared else None


def _cell(stat) -> str:
    if stat is None:
        return "n/a"
    mean, low, high = stat
    if abs(mean) >= 100:
        return f"{mean:.0f} [{low:.0f}, {high:.0f}]"
    return f"{mean:.2f} [{low:.2f}, {high:.2f}]"


def _delta(stat, better_high) -> str:
    if stat is None:
        return ""
    mean, low, high = stat
    significant = low > 0 or high < 0
    good = better_high is not None and ((mean > 0) == better_high)
    mark = (" ✔" if good else " ✘") if significant and better_high is not None and mean != 0 else ""
    return f"{mean:+.2f} [{low:+.2f}, {high:+.2f}]{mark}"


def leaderboard(results: dict[str, list[dict]], args, metrics: dict = METRICS,
                title: str = "System comparison") -> str:
    systems = list(results)
    scores = {s: {r["id"]: per_case(r, metrics) for r in results[s] if r.get("summary")} for s in systems}
    baseline = systems[0]
    total = max(len(v) for v in scores.values())
    lines = [
        f"# {title} ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"Cases: {total} summarized documents; length: {args.length}. "
        "Each cell is the mean over cases with a 95% bootstrap interval. "
        f"Δ rows are paired differences against **{baseline}**; ✔/✘ marks a difference whose "
        "interval excludes zero (better/worse).",
        "",
        "| Metric | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    for key, (label, better_high) in metrics.items():
        columns = {s: {cid: v[key] for cid, v in scores[s].items() if v.get(key) is not None} for s in systems}
        if not any(columns.values()):
            continue
        arrow = "" if better_high is None else (" ↑" if better_high else " ↓")
        n = max(len(c) for c in columns.values())
        if n < total:
            arrow += f" (n={n})"
        lines.append(f"| {label}{arrow} | " + " | ".join(_cell(bootstrap_mean(list(columns[s].values())))
                                                       for s in systems) + " |")
        if len(systems) > 1:
            lines.append(f"| &nbsp;&nbsp;Δ vs {baseline} | | " + " | ".join(
                _delta(paired_difference(columns[baseline], columns[s]), better_high) for s in systems[1:]) + " |")
    lines += ["", "## Verifier activity", "", "| System | Checked | Supported | Citation fixed | Rewritten | Dropped | Flagged |",
              "|---|---|---|---|---|---|---|"]
    for s in systems:
        totals = {k: 0 for k in ("checked", "supported", "misattributed", "regenerated", "dropped", "flagged")}
        for r in results[s]:
            for k in totals:
                totals[k] += (r.get("verification") or {}).get(k, 0) or 0
        lines.append(f"| {s} | " + " | ".join(str(totals[k]) for k in totals) + " |")
    lines += ["", "Metric definitions: see evals/README.md.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--systems", help=f"comma-separated, first is the baseline (from {', '.join(SYSTEMS)})")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    args.extraction_only = False

    has_key = bool(get_settings().gemini_api_key)
    wanted = [s.strip() for s in args.systems.split(",")] if args.systems else list(SYSTEMS)
    unknown = [s for s in wanted if s not in SYSTEMS]
    if unknown:
        parser.error(f"unknown systems: {unknown}")
    skipped = [s for s in wanted if SYSTEMS[s]["backend"] == "gemini" and not has_key]
    systems = [s for s in wanted if s not in skipped]
    if skipped:
        print(f"Skipping {', '.join(skipped)}: GEMINI_API_KEY is not set.")
    if not systems:
        return 1

    cases = [c for c in load_cases(args) if c["kind"] == "quality"]
    print("Loading models ...", flush=True)
    warm_up(systems, args.nli)
    results: dict[str, list[dict]] = {}
    for system in systems:
        print(f"\n== {system} ==")
        args.system = system
        results[system] = run_cases(cases, args)

    out_dir = args.out or ROOT / "results" / f"compare-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(json.dumps(
        {"systems": systems, "skipped": skipped,
         "aggregate": {s: aggregate(r) for s, r in results.items()}, "cases": results},
        indent=2, ensure_ascii=False), encoding="utf-8")
    board = leaderboard(results, args)
    if skipped:
        board += f"\nNot run (no GEMINI_API_KEY): {', '.join(skipped)}.\n"
    (out_dir / "leaderboard.md").write_text(board, encoding="utf-8")
    print("\n" + board)
    print(f"Saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # reports use ✔ Δ ↑
    sys.exit(main())

"""One command that regenerates every reported number, table, figure, and website data file.

Sources Used:
- Python csv / json / dataclasses docs: https://docs.python.org/3/library/csv.html ,
  https://docs.python.org/3/library/json.html , https://docs.python.org/3/library/dataclasses.html
- GitHub Markdown tables and HTML comments (used as section markers):
  https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/organizing-information-with-tables

Local Function:
- Phase 1 extracts tracked results files from a run log (when the log is present locally).
- Phase 2 loads them, phase 3 computes statistics, phase 4 draws figures, phase 5 rewrites the
  generated README sections between `<!-- BEGIN:name -->` / `<!-- END:name -->` markers, and
  phase 6 writes `docs/data/results.json` for the interactive GitHub Pages site.

Global Role:
- Enforces "no hand-typed numbers": README, figures, poster, and website all read `results/`.
  Run with `uv run --group analysis physics-steering-assets` (CPU only).
"""

import csv  # Source: Python csv docs. Local: tracked per-item table. Global: raw results in a diff-friendly format.
import json  # Source: Python json docs. Local: metadata, examples, site data. Global: machine-readable results.
import re  # Local: marker replacement and prompt splitting. Global: README section regeneration.
from dataclasses import asdict, dataclass, field, fields  # Local: config and record serialization.
from pathlib import Path  # Local: filesystem paths. Global: repository artifact layout.
from typing import Any  # Local: JSON-like values.

from physics_steering_vectors import figures  # Local: plotting functions. Global: visual outputs.
from physics_steering_vectors.analysis import (  # Local: parsing and statistics. Global: single source of numbers.
    BASELINE_LABEL,
    ConditionSummary,
    ItemRecord,
    parse_evaluation_records,
    parse_run_metadata,
    parse_text_blocks,
    summarize_conditions,
)
from physics_steering_vectors.config import ExperimentConfig, make_run_timestamp  # Local: reuse timestamp helpers.
from physics_steering_vectors.logging_utils import configure_logging, get_logger  # Local: timestamped terminal+file logs.
from physics_steering_vectors.reporting import build_result_frame  # Local: reuse the experiment's own table format.
from physics_steering_vectors.schemas import EvaluationResult  # Local: adapter for build_result_frame.

logger = get_logger(__name__)

LIMITATIONS = [  # Local: poster limitation bullets (README has the full list). Global: stated next to the results.
    "Smoke-test scale: {test_rows_evaluated} test questions, so confidence intervals span most of [0, 1]",
    "MMLU-Pro has only {validation_rows} physics validation questions, so the vector comes from {training_pairs} response pairs",
    "Pairs mix different questions, and the last-token read includes the final answer letter (confounds)",
    "No random-vector or shuffled-label control has been run yet",
]
NEXT_STEPS = [  # Local: poster roadmap bullets (templates filled from run metadata); README to-do has the full list.
    "Evaluate all {test_rows_available:,} physics test questions",
    "Add random-direction and shuffled-label controls",
    "Matched-prompt (CAA-style) pairs; norm-scaled α",
    "More seeds, layers, and models",
]


@dataclass(frozen=True)
class AssetConfig:
    """Paths and settings for regenerating tracked results and documentation assets."""

    source_log: str = "artifacts/logs/latest_2.log"  # Local: the one completed run (2026-06-01). Global: raw evidence.
    rerun_log: str = "artifacts/logs/run_20260613_005245_566351.log"  # Local: partial rerun. Global: determinism check.
    results_dir: str = "results/smoke_20260601"  # Local: tracked derived results. Global: README/website data source.
    figures_dir: str = "docs/figures"  # Local: PNG/GIF outputs. Global: README and website images.
    site_data_path: str = "docs/data/results.json"  # Local: website data. Global: GitHub Pages interactive charts.
    readme_path: str = "README.md"  # Local: file with generated sections.
    source_commit: str = "40a84d3"  # Local: code version that produced source_log (merge of PR #15, 2026-06-01 00:46).
    example_rows: tuple[int, ...] = (0, 3)  # Local: pre-declared rule: row 0 and the first baseline-correct row (3).
    excerpt_chars: int = 600  # Local: head/tail characters kept per example completion.
    run_timestamp: str = field(default_factory=make_run_timestamp)
    log_level: str = "INFO"
    log_full_text: bool = False
    log_file_path: str | None = "artifacts/logs/assets_{run_timestamp}.log"

    format_run_artifact = ExperimentConfig.format_run_artifact  # Local: reuse the experiment's placeholder logic.


# ---------- Phase 1: extract tracked results from the run log ----------


def write_records(records: list[ItemRecord], path: Path) -> None:
    """Write per-item records to CSV (None → empty cell)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        # lineterminator="\n": the csv default is "\r\n" (https://docs.python.org/3/library/csv.html#csv.Dialect.lineterminator),
        # which Git reports as trailing whitespace and which makes diffs of tracked results noisy.
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(ItemRecord)], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: ("" if v is None else v) for k, v in asdict(r).items()} for r in records)


def load_records(path: Path) -> list[ItemRecord]:
    """Read per-item records written by write_records, restoring types."""

    def optional(value: str, cast: Any) -> Any:
        return None if value == "" else cast(value)

    with path.open(encoding="utf-8") as handle:
        return [
            ItemRecord(
                condition=row["condition"],
                layer=optional(row["layer"], int),
                multiplier=optional(row["multiplier"], float),
                row_index=int(row["row_index"]),
                question_id=row["question_id"],
                gold=row["gold"],
                prediction=optional(row["prediction"], str),
                is_correct=row["is_correct"] == "True",
                generated_tokens=optional(row["generated_tokens"], int),
                duration_seconds=optional(row["duration_seconds"], float),
                hit_token_cap=row["hit_token_cap"] == "True",
            )
            for row in csv.DictReader(handle)
        ]


def compare_runs(records: list[ItemRecord], rerun: list[ItemRecord]) -> dict[str, Any]:
    """Count items present in both runs and how many have identical predictions."""

    first = {(r.condition, r.row_index): r.prediction for r in records}
    shared = [(r.condition, r.row_index, r.prediction) for r in rerun if (r.condition, r.row_index) in first]
    return {
        "items_compared": len(shared),
        "identical_predictions": sum(first[(c, i)] == p for c, i, p in shared),
        "conditions_compared": len({c for c, _, _ in shared}),
    }


def phase_extract(config: AssetConfig) -> None:
    """Parse the source log (if present) into results_dir; otherwise keep the committed results."""

    source = Path(config.source_log)
    if not source.exists():
        logger.info("Source log %s not found; using committed results in %s", source, config.results_dir)
        return
    text = source.read_text(encoding="utf-8")
    metadata = parse_run_metadata(text)
    records = parse_evaluation_records(text, int(metadata["max_new_tokens"]))
    out = Path(config.results_dir)
    write_records(records, out / "per_item.csv")
    rerun = Path(config.rerun_log)
    if rerun.exists():
        rerun_text = rerun.read_text(encoding="utf-8")
        rerun_records = parse_evaluation_records(rerun_text, int(parse_run_metadata(rerun_text)["max_new_tokens"]))
        metadata["replication"] = {"log": rerun.name, **compare_runs(records, rerun_records)}
    metadata.update({"source_log": source.name, "source_commit": config.source_commit})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    prompts, completions = parse_text_blocks(text, "LLM_PROMPT"), parse_text_blocks(text, "LLM_COMPLETION")
    examples = []
    for row in config.example_rows:  # Local: every condition for each pre-declared row. Global: no cherry-picking.
        items = [r for r in records if r.row_index == row]
        examples.append({
            "row_index": row,
            "question_id": items[0].question_id,
            "gold": items[0].gold,
            "prompt": prompts[(BASELINE_LABEL, row)],
            "outputs": [
                {
                    "condition": r.condition,
                    "prediction": r.prediction,
                    "is_correct": r.is_correct,
                    "generated_tokens": r.generated_tokens,
                    "completion_chars": len(completions[(r.condition, row)]),
                    "head": completions[(r.condition, row)][: config.excerpt_chars],
                    "tail": completions[(r.condition, row)][-config.excerpt_chars :],
                }
                for r in items
            ],
        })
    (out / "examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    snippets = {f"{c}|{i}": {"head": t[:300], "tail": t[-300:], "chars": len(t)} for (c, i), t in completions.items()}
    (out / "completion_snippets.json").write_text(json.dumps(snippets, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Extracted %d records and %d examples from %s into %s", len(records), len(examples), source, out)


# ---------- Phases 2-3: load and summarize ----------


def phase_load(config: AssetConfig) -> tuple[list[ItemRecord], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Load tracked results files."""

    out = Path(config.results_dir)
    records = load_records(out / "per_item.csv")
    metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
    examples = json.loads((out / "examples.json").read_text(encoding="utf-8"))
    snippets = json.loads((out / "completion_snippets.json").read_text(encoding="utf-8"))
    logger.info("Loaded %d records, %d examples from %s", len(records), len(examples), out)
    return records, metadata, examples, snippets


def write_conditions(summaries: list[ConditionSummary], path: Path) -> None:
    """Write per-condition summaries (accuracy, Wilson CI, McNemar, Holm, failure counts) to CSV."""

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(ConditionSummary)], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: ("" if v is None else (round(v, 6) if isinstance(v, float) else v)) for k, v in asdict(s).items()}
                         for s in summaries)


# ---------- Text builders (all numbers computed) ----------


def _pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def _pp(value: float) -> str:
    return "±0 pp" if abs(value) < 1e-12 else f"{100 * value:+.0f} pp".replace("-", "−")


def _label(s: ConditionSummary | ItemRecord) -> str:
    return figures.short_label(s.condition, s.layer, s.multiplier)


def build_findings(summaries: list[ConditionSummary], records: list[ItemRecord], metadata: dict[str, Any]) -> list[str]:
    """Headline findings, each sentence filled from computed results."""

    baseline = next(s for s in summaries if s.condition == BASELINE_LABEL)
    steered = [s for s in summaries if s.condition != BASELINE_LABEL]
    better = [s for s in steered if s.accuracy > baseline.accuracy]
    worse = [s for s in steered if s.accuracy < baseline.accuracy]
    tied = [s for s in steered if s.accuracy == baseline.accuracy]
    capped = [s for s in steered if s.cap_hits == s.total]
    cap_items = sum(s.cap_hits for s in capped)
    n = baseline.total
    findings = [
        f"**No steered condition beat the unsteered baseline.** Baseline: {baseline.correct}/{n} correct "
        f"({_pct(baseline.accuracy)}, Wilson 95% CI {_pct(baseline.ci_low)}–{_pct(baseline.ci_high)}). "
        f"{len(better)} of {len(steered)} steered conditions scored higher, {len(tied)} tied "
        f"({', '.join(_label(s) for s in tied) or 'none'}), {len(worse)} scored lower.",
    ]
    if capped:
        findings.append(
            f"**Strong steering broke generation.** In {' and '.join(_label(s) for s in capped)}, "
            f"{cap_items}/{cap_items} generations ran to the {int(metadata.get('max_new_tokens', 0)):,}-token cap "
            f"(baseline: {baseline.cap_hits}/{n}); across all steered conditions "
            f"{sum(s.no_answer for s in steered)}/{sum(s.total for s in steered)} outputs had no extractable answer "
            f"(baseline: {baseline.no_answer}/{n})."
        )
    min_p = min(s.p_mcnemar for s in steered)
    findings.append(
        f"**Nothing is statistically significant, in either direction.** Smallest exact McNemar p = {min_p:.2f} "
        f"(Holm-adjusted {min(s.p_holm for s in steered):.2f}). With {n} paired questions the smallest achievable "
        f"two-sided p is {2 * 0.5 ** n:.4f}, and with a baseline of {baseline.correct}/{n} a steered condition can lose "
        f"at most {baseline.correct} questions, so this run cannot show harm or benefit at α = 0.05."
    )
    replication = metadata.get("replication")
    if replication:
        findings.append(
            f"**Generation is deterministic.** A partial rerun ({replication['log']}) reproduced "
            f"{replication['identical_predictions']}/{replication['items_compared']} item-level predictions "
            f"across {replication['conditions_compared']} shared conditions."
        )
    if "training_pairs" in metadata:
        findings.append(
            f"**The vector rests on very little data.** Mining {metadata.get('validation_rows')} validation questions × "
            f"{metadata.get('train_generations_per_question')} samples gave {metadata.get('mined_positives')} correct and "
            f"{metadata.get('mined_negatives')} incorrect responses (correct ones from only "
            f"{len(metadata.get('positive_question_ids', []))} questions) → {metadata.get('training_pairs')} training pairs."
        )
    return findings


def build_short_findings(summaries: list[ConditionSummary], metadata: dict[str, Any]) -> list[str]:
    """One-line computed findings for images (X/Twitter summary, poster)."""

    baseline = next(s for s in summaries if s.condition == BASELINE_LABEL)
    steered = [s for s in summaries if s.condition != BASELINE_LABEL]
    best = max(steered, key=lambda s: s.accuracy)
    capped = [s for s in steered if s.cap_hits == s.total]
    n = baseline.total
    lines = [f"No steered setting beat the baseline: best {best.correct}/{n} vs. baseline {baseline.correct}/{n}"]
    if capped:
        items = sum(s.cap_hits for s in capped)
        lines.append(f"Strong steering ({' and '.join(_label(s) for s in capped)}) broke generation: "
                     f"{items}/{items} outputs ran to the {int(metadata.get('max_new_tokens', 0)):,}-token cap with no answer")
    lines.append(f"n = {n}, so nothing is significant (smallest exact McNemar p = {min(s.p_mcnemar for s in steered):.2f}): "
                 "a pipeline smoke test, not a verdict")
    if metadata.get("replication"):
        rep = metadata["replication"]
        lines.append(f"Deterministic: a rerun reproduced {rep['identical_predictions']}/{rep['items_compared']} predictions")
    return lines


def render_results_table(summaries: list[ConditionSummary]) -> str:
    """Markdown table: one row per condition with uncertainty, paired tests, and failure counts."""

    header = ("| Condition | Layer | α | Correct / n | Accuracy | Wilson 95% CI | Δ vs baseline | Lost / gained vs baseline "
              "| Exact McNemar p (Holm) | No answer | Hit token cap | Median tokens |")
    lines = [header, "|" + "---|" * 12]
    for s in summaries:
        p = "—" if s.p_mcnemar is None else f"{s.p_mcnemar:.2f} ({s.p_holm:.2f})"
        lost_gained = "—" if s.condition == BASELINE_LABEL else f"{s.lost_vs_baseline} / {s.gained_vs_baseline}"
        lines.append(
            f"| {_label(s)} | {s.layer if s.layer is not None else '—'} | {f'{s.multiplier:g}' if s.multiplier else '—'} "
            f"| {s.correct}/{s.total} | {_pct(s.accuracy)} | {_pct(s.ci_low)}–{_pct(s.ci_high)} | {_pp(s.delta_vs_baseline)} "
            f"| {lost_gained} | {p} | {s.no_answer}/{s.total} | {s.cap_hits}/{s.total} | {s.median_tokens:,.0f} |"
        )
    return "\n".join(lines)


def render_item_table(records: list[ItemRecord]) -> str:
    """Markdown grid: conditions × questions with predicted letter and outcome vs gold."""

    questions = sorted({(r.row_index, r.question_id, r.gold) for r in records})
    by_key = {(r.condition, r.row_index): r for r in records}
    glyph = lambda r: "∅ none" if r.prediction is None else (f"✓ {r.prediction}" if r.is_correct else f"✗ {r.prediction}")  # noqa: E731
    lines = ["| Condition | " + " | ".join(f"Q{qid} (gold **{gold}**)" for _, qid, gold in questions) + " |",
             "|---|" + "---|" * len(questions)]
    for condition in dict.fromkeys(r.condition for r in records):
        first = by_key[(condition, questions[0][0])]
        lines.append(f"| {_label(first)} | " + " | ".join(glyph(by_key[(condition, row)]) for row, _, _ in questions) + " |")
    return "\n".join(lines)


def split_question(prompt: str) -> tuple[str, list[str]]:
    """Return (question text, option lines) from an MMLU-Pro style prompt."""

    question = prompt.split("Question:\n", 1)[-1].split("\nOptions:\n", 1)[0].strip()
    options_block = prompt.split("\nOptions:\n", 1)[-1].split("\nAnswer:", 1)[0]
    return question, [line for line in options_block.splitlines() if line.strip()]


def _excerpt(text: str, limit: int, from_end: bool = False) -> str:
    """Whitespace-collapsed, table-safe excerpt of at most `limit` characters."""

    flat = re.sub(r"\s+", " ", text).strip().replace("|", "\\|")
    if len(flat) <= limit:
        return flat
    return "…" + flat[-limit:] if from_end else flat[:limit] + "…"


def render_examples(examples: list[dict[str, Any]], records: list[ItemRecord]) -> str:
    """Side-by-side model outputs for the pre-declared example questions under every condition."""

    labels = {r.condition: _label(r) for r in records}
    blocks = []
    for example in examples:
        question, options = split_question(example["prompt"])
        blocks.append(f"#### Test question {example['question_id']} (row {example['row_index']}) — gold answer **{example['gold']}**\n")
        # A trailing backslash is a GFM hard line break (https://github.github.com/gfm/#hard-line-breaks); unlike two
        # trailing spaces it survives editors and `git diff --check`. The last option needs none.
        blocks.append("> " + question + "\n>\n> " + "\\\n> ".join(options) + "\n")
        blocks.append("| Condition | Predicted | Outcome | Generated tokens | Start of output | End of output |")
        blocks.append("|---|---|---|---|---|---|")
        for output in example["outputs"]:
            outcome = "∅ no answer" if output["prediction"] is None else ("✓ correct" if output["is_correct"] else "✗ wrong")
            blocks.append(
                f"| {labels[output['condition']]} | {output['prediction'] or '—'} | {outcome} | {output['generated_tokens']:,} "
                f"| {_excerpt(output['head'], 110)} | {_excerpt(output['tail'], 110, from_end=True)} |"
            )
        blocks.append("")
    return "\n".join(blocks).rstrip()


def _timing_summary(records: list[ItemRecord]) -> str:
    """Baseline vs. fastest/slowest steered condition by summed generation seconds."""

    totals: dict[str, float] = {}
    for r in records:
        totals[r.condition] = totals.get(r.condition, 0.0) + (r.duration_seconds or 0.0)
    labels = {r.condition: _label(r) for r in records}
    steered = {c: t for c, t in totals.items() if c != BASELINE_LABEL}
    slow, fast = max(steered, key=steered.get), min(steered, key=steered.get)
    return (f"baseline {totals.get(BASELINE_LABEL, 0) / 60:.1f} min; steered {steered[fast] / 60:.1f} min ({labels[fast]}) "
            f"to {steered[slow] / 60:.1f} min ({labels[slow]})")


def render_run_facts(metadata: dict[str, Any], summaries: list[ConditionSummary], records: list[ItemRecord]) -> str:
    """Markdown table of protocol settings and data sizes, read from the run log."""

    layers = sorted({s.layer for s in summaries if s.layer is not None})
    multipliers = sorted({s.multiplier for s in summaries if s.multiplier is not None})
    replication = metadata.get("replication", {})
    rows = [
        ("Model", f"`{metadata.get('model_id')}`"),
        ("Benchmark / subject", f"`{metadata.get('dataset_id')}` / `{metadata.get('subject')}`"),
        ("Validation questions (vector construction)", metadata.get("validation_rows")),
        ("Test questions available / evaluated", f"{metadata.get('test_rows_available'):,} / {metadata.get('test_rows_evaluated')} "
                                                 f"(`max_test_examples={metadata.get('max_test_examples')}`)"),
        ("Prompting", f"zero-shot CoT (`fewshot_k={metadata.get('fewshot_k')}`), Qwen chat template, official MMLU-Pro instruction"),
        ("Mining samples per validation question", f"{metadata.get('train_generations_per_question')} "
                                                   f"(T = {metadata.get('train_temperature')}, top-p = {metadata.get('train_top_p')})"),
        ("Mined correct / incorrect / unparsable", f"{metadata.get('mined_positives')} / {metadata.get('mined_negatives')} / "
                                                   f"{metadata.get('mined_unparsable')}"),
        ("Questions that yielded ≥1 correct sample", ", ".join(metadata.get("positive_question_ids", [])) or "—"),
        ("Training pairs", metadata.get("training_pairs")),
        ("Layers × multipliers", f"{{{', '.join(map(str, layers))}}} × {{{', '.join(f'{m:g}' for m in multipliers)}}}"),
        ("Evaluation decoding", f"greedy (`do_sample={metadata.get('do_sample')}`), `max_new_tokens={metadata.get('max_new_tokens'):,}`"),
        ("Seed", metadata.get("seed")),
        ("Generation time per condition (sum over test questions)", _timing_summary(records)),
        ("Run start → end", f"{metadata.get('started_at')} → {metadata.get('finished_at')}"),
        ("Code version / raw log", f"`{metadata.get('source_commit')}` / `{metadata.get('source_log')}` (git-ignored)"),
        ("Determinism check", f"{replication.get('identical_predictions')}/{replication.get('items_compared')} identical predictions "
                              f"in `{replication.get('log')}`" if replication else "—"),
    ]
    return "\n".join(["| Setting | Value |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows)])


def render_expected_output(summaries: list[ConditionSummary]) -> str:
    """The exact final table the experiment prints (reporting.build_result_frame), from tracked results."""

    results = [EvaluationResult(s.condition, s.correct, s.total, s.accuracy, []) for s in summaries]
    return "```text\n" + build_result_frame(results).to_string(index=False) + "\n```"


def render_results_readme(metadata: dict[str, Any], summaries: list[ConditionSummary]) -> str:
    """Provenance note for results_dir: source run, code version, files, determinism check, regeneration command."""

    replication = metadata.get("replication")  # Local: optional rerun comparison. Global: reproducibility evidence.
    rerun = (f"A partial rerun (`{replication['log']}`, identical protocol settings; only artifact file names differ) reproduced {replication['identical_predictions']}/"
             f"{replication['items_compared']} item-level predictions across {replication['conditions_compared']} shared conditions."
             if replication else "No rerun has been compared yet.")
    files = [  # Local: one line per tracked file. Global: tells readers which file answers which question.
        ("per_item.csv", "one row per (condition, test question): gold letter, prediction, correctness, generated tokens, seconds, token-cap hit"),
        ("conditions.csv", "one row per condition: accuracy, Wilson 95% CI, Δ vs baseline, exact McNemar p (raw and Holm), no-answer and cap-hit counts"),
        ("run_metadata.json", "the run's config, split sizes, mining counts, timestamps, source log, code commit, and the rerun comparison"),
        ("examples.json", "full prompts and the first/last characters of every condition's output for the pre-declared example questions"),
        ("completion_snippets.json", "start and end excerpts of every output, used by the website's hover text"),
    ]
    return "\n".join([
        f"# Results: {str(metadata['started_at'])[:10]} smoke run",
        "",
        "Generated by `physics-steering-assets` (`src/physics_steering_vectors/assets.py`). Do not edit by hand.",
        "",
        f"- **Source run:** `{metadata['source_log']}` (git-ignored raw log), {metadata['started_at']} → {metadata['finished_at']}.",
        f"- **Code version:** `{metadata['source_commit']}`. **Model:** `{metadata['model_id']}`.",
        f"- **Scope:** {len(summaries)} conditions (baseline plus layer × multiplier sweep) on "
        f"{metadata['test_rows_evaluated']} of {int(metadata['test_rows_available']):,} MMLU-Pro physics test questions.",
        f"- **Determinism check:** {rerun}",
        "",
        "## Files",
        "",
        *(f"- `{name}`: {description}." for name, description in files),
        "",
        "## Regenerate",
        "",
        "```bash",
        'CUDA_VISIBLE_DEVICES="" uv run --group analysis physics-steering-assets',
        "```",
        "",
        "If the source log is present under `artifacts/logs/`, the command re-extracts these files from it; otherwise it",
        "reuses them. Either way it rewrites the README tables, figures, and website data from these files.",
        "",
    ])


def replace_marked_section(text: str, name: str, content: str) -> str:
    """Replace the content between `<!-- BEGIN:name -->` and `<!-- END:name -->` (idempotent)."""

    pattern = re.compile(rf"(<!-- BEGIN:{re.escape(name)} -->\n)(.*?)(<!-- END:{re.escape(name)} -->)", re.DOTALL)
    if not pattern.search(text):
        raise KeyError(f"Markers for section '{name}' not found")
    return pattern.sub(lambda m: m.group(1) + content + "\n" + m.group(3), text, count=1)  # Local: works for empty sections too.


# ---------- Phases 4-6: figures, README, website data ----------


def phase_figures(config: AssetConfig, summaries, records, metadata, findings) -> None:
    """Draw all PNG figures and the GIF into figures_dir."""

    out = Path(config.figures_dir)
    figures.apply_style()
    cap = int(metadata["max_new_tokens"])
    written = [
        figures.save_accuracy(summaries, out / "accuracy_by_condition.png"),
        figures.save_item_grid(records, out / "per_item_grid.png"),
        figures.save_lengths(records, cap, out / "generation_length.png"),
        figures.save_architecture(metadata, summaries, out / "architecture.png"),
        figures.save_twitter_summary(summaries, records, metadata, findings, out / "twitter_summary.png"),
        figures.save_poster(summaries, records, metadata, findings, [line.format(**metadata) for line in LIMITATIONS],
                            [line.format(**metadata) for line in NEXT_STEPS], out / "neurips_poster.png"),
        figures.save_sweep_gif(summaries, records, out / "steering_sweep.gif"),
    ]
    logger.info("Wrote figures: %s", ", ".join(str(path) for path in written))


def phase_readme(config: AssetConfig, summaries, records, metadata, examples, findings) -> None:
    """Regenerate every marked README section."""

    path = Path(config.readme_path)
    text = path.read_text(encoding="utf-8")
    sections = {
        "key-findings": "\n".join(f"- {line}" for line in findings),
        "results-table": render_results_table(summaries),
        "item-table": render_item_table(records),
        "examples": render_examples(examples, records),
        "run-facts": render_run_facts(metadata, summaries, records),
        "expected-output": render_expected_output(summaries),
    }
    for name, content in sections.items():
        text = replace_marked_section(text, name, content)
    path.write_text(text, encoding="utf-8")
    logger.info("Updated README sections: %s", ", ".join(sections))


def phase_site_data(config: AssetConfig, summaries, records, metadata, examples, snippets, findings) -> None:
    """Write the JSON consumed by docs/index.html."""

    payload = {
        "metadata": {k: v for k, v in metadata.items() if k != "config"},
        "findings": [line.replace("**", "") for line in findings],
        "summaries": [asdict(s) for s in summaries],
        "records": [{**asdict(r), "label": _label(r), **snippets.get(f"{r.condition}|{r.row_index}", {})} for r in records],
        "examples": [{k: v for k, v in e.items() if k != "outputs"} for e in examples],
    }
    path = Path(config.site_data_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf-8")
    logger.info("Wrote site data %s", path)


def main() -> None:
    """Regenerate results files, figures, README sections, and website data (CPU only)."""

    config = AssetConfig()
    configure_logging(config)
    logger.info("Starting asset generation config=%s", config)
    phase_extract(config)
    records, metadata, examples, snippets = phase_load(config)
    summaries = summarize_conditions(records)
    write_conditions(summaries, Path(config.results_dir) / "conditions.csv")
    (Path(config.results_dir) / "README.md").write_text(render_results_readme(metadata, summaries), encoding="utf-8")  # Local: provenance note. Global: results/ is self-describing.
    findings = build_findings(summaries, records, metadata)
    phase_figures(config, summaries, records, metadata, build_short_findings(summaries, metadata))
    phase_readme(config, summaries, records, metadata, examples, findings)
    phase_site_data(config, summaries, records, metadata, examples, snippets, findings)
    logger.info("Finished asset generation")


if __name__ == "__main__":
    main()

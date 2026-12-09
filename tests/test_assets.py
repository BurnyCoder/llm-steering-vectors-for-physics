"""Tests for the README/website asset pipeline in assets.py (no GPU, no model, no network)."""

import pytest

from physics_steering_vectors.analysis import ItemRecord, summarize_conditions
from physics_steering_vectors.assets import (
    build_findings,
    load_records,
    render_item_table,
    render_results_readme,
    render_results_table,
    replace_marked_section,
    split_question,
    write_records,
)


def record(condition: str, row: int, gold: str, prediction: str | None, tokens: int = 100) -> ItemRecord:
    layer, multiplier = (None, None) if condition == "baseline" else (6, 2.0)
    return ItemRecord(
        condition=condition,
        layer=layer,
        multiplier=multiplier,
        row_index=row,
        question_id=str(9000 + row),
        gold=gold,
        prediction=prediction,
        is_correct=prediction == gold,
        generated_tokens=tokens,
        duration_seconds=1.5,
        hit_token_cap=tokens >= 1000,
    )


RECORDS = [
    record("baseline", 0, "A", "A"),
    record("baseline", 1, "B", "C"),
    record("layer_6_mult_2.0", 0, "A", None, tokens=1000),
    record("layer_6_mult_2.0", 1, "B", None, tokens=1000),
]


def test_replace_marked_section_is_idempotent_and_requires_markers() -> None:
    text = "intro\n<!-- BEGIN:table -->\nold\n<!-- END:table -->\noutro\n"
    once = replace_marked_section(text, "table", "new | row")
    assert once == "intro\n<!-- BEGIN:table -->\nnew | row\n<!-- END:table -->\noutro\n"
    assert replace_marked_section(once, "table", "new | row") == once
    with pytest.raises(KeyError):
        replace_marked_section(text, "missing", "x")
    empty = "<!-- BEGIN:table -->\n<!-- END:table -->"
    assert replace_marked_section(empty, "table", "filled") == "<!-- BEGIN:table -->\nfilled\n<!-- END:table -->"


def test_records_round_trip_through_csv(tmp_path) -> None:
    path = tmp_path / "per_item.csv"
    write_records(RECORDS, path)
    assert load_records(path) == RECORDS


def test_render_results_table_lists_every_condition_with_intervals() -> None:
    table = render_results_table(summarize_conditions(RECORDS))
    lines = table.splitlines()
    assert lines[0].startswith("| Condition |")
    assert any(line.startswith("| baseline |") and "1/2" in line for line in lines)
    assert any(line.startswith("| L6 ×2 |") and "0/2" in line and "2/2" in line for line in lines)  # 2/2 cap hits.


def test_render_item_table_shows_gold_and_predictions() -> None:
    table = render_item_table(RECORDS)
    assert "Q9000 (gold **A**)" in table
    assert "✓ A" in table and "✗ C" in table and "∅ none" in table


def test_build_findings_reports_baseline_and_cap_hits() -> None:
    metadata = {"max_new_tokens": 1000, "test_rows_evaluated": 2}
    findings = build_findings(summarize_conditions(RECORDS), RECORDS, metadata)
    joined = "\n".join(findings)
    assert "1/2" in joined  # Baseline accuracy.
    assert "2/2" in joined  # All strongly steered generations hit the cap.


def test_split_question_extracts_question_and_options() -> None:
    prompt = 'Instruction.\n\nQuestion:\nWhat is g?\nOptions:\nA. 9.8\nB. 3.7\nAnswer: Let\'s think step by step.'
    question, options = split_question(prompt)
    assert question == "What is g?"
    assert options == ["A. 9.8", "B. 3.7"]


def test_render_results_readme_states_provenance_and_replication() -> None:
    metadata = {
        "source_log": "latest_2.log",
        "source_commit": "40a84d3",
        "started_at": "2026-06-01 00:47:42",
        "finished_at": "2026-06-01 03:50:11",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "test_rows_evaluated": 2,
        "test_rows_available": 1299,
        "replication": {"log": "rerun.log", "items_compared": 4, "identical_predictions": 4, "conditions_compared": 2},
    }
    text = render_results_readme(metadata, summarize_conditions(RECORDS))
    assert text.startswith("# ")
    assert "`latest_2.log`" in text and "`40a84d3`" in text  # Source run and code version.
    assert "2026-06-01 00:47:42" in text and "Qwen/Qwen2.5-0.5B-Instruct" in text
    assert "2 conditions" in text and "2 of 1,299" in text  # Counts come from metadata/summaries.
    assert "4/4" in text and "`rerun.log`" in text  # Determinism check.
    for name in ("per_item.csv", "conditions.csv", "run_metadata.json", "examples.json", "completion_snippets.json"):
        assert f"`{name}`" in text
    assert "physics-steering-assets" in text  # How to regenerate.

"""Tests for run-log parsing and small-sample statistics in analysis.py."""

import math

import pytest

from physics_steering_vectors.analysis import (
    exact_mcnemar,
    holm_adjust,
    parse_condition_label,
    parse_evaluation_records,
    parse_run_metadata,
    parse_text_blocks,
    summarize_conditions,
    wilson_interval,
)


# A tiny synthetic log in the exact line format written by evaluation.py, generation.py,
# activation_collection.py, data.py, and logging_utils.log_text_block.
SYNTHETIC_LOG = """\
2026-06-01 00:47:42,644 DEBUG physics_steering_vectors.main: Experiment config: ExperimentConfig(model_id='Qwen/Qwen2.5-0.5B-Instruct', max_new_tokens=100, seed=0)
2026-06-01 00:47:48,302 INFO physics_steering_vectors.data: Filtered subject rows validation=5 test=1299
2026-06-01 00:47:48,302 INFO physics_steering_vectors.data: Applied max_test_examples=2 resulting_test_rows=2
2026-06-01 00:48:14,144 DEBUG physics_steering_vectors.activation_collection: Classified mining response row_index=0 question_id=10 generation_index=0 gold=E prediction=E classification=positive text_chars=2848
2026-06-01 00:48:15,144 DEBUG physics_steering_vectors.activation_collection: Classified mining response row_index=1 question_id=11 generation_index=0 gold=A prediction=B classification=negative text_chars=2848
2026-06-01 00:54:00,876 INFO physics_steering_vectors.activation_collection: Mined training responses: positives=5 negatives=15 unparsable=0 pairs=5
2026-06-01 00:54:00,877 DEBUG physics_steering_vectors.evaluation: ----- BEGIN evaluation label=baseline row_index=0 question_id=9044 LLM_PROMPT char_count=9 -----
Question?
----- END evaluation label=baseline row_index=0 question_id=9044 LLM_PROMPT -----
2026-06-01 00:54:16,994 DEBUG physics_steering_vectors.generation: Completed model generation context=evaluation label=baseline row_index=0 question_id=9044 output_tokens=664 generated_tokens=40 completion_chars=19 duration_seconds=16.113
2026-06-01 00:54:16,994 DEBUG physics_steering_vectors.evaluation: ----- BEGIN evaluation label=baseline row_index=0 question_id=9044 LLM_COMPLETION char_count=28 -----
Reasoning.
the answer is (I)
----- END evaluation label=baseline row_index=0 question_id=9044 LLM_COMPLETION -----
2026-06-01 00:54:16,995 DEBUG physics_steering_vectors.evaluation: Scored evaluation row label=baseline row_index=0 question_id=9044 gold=I prediction=I is_correct=True running_correct=1 running_total=1
2026-06-01 00:54:20,000 DEBUG physics_steering_vectors.generation: Completed model generation context=evaluation label=baseline row_index=1 question_id=9045 output_tokens=300 generated_tokens=50 completion_chars=10 duration_seconds=4.0
2026-06-01 00:54:20,001 DEBUG physics_steering_vectors.evaluation: Scored evaluation row label=baseline row_index=1 question_id=9045 gold=D prediction=A is_correct=False running_correct=1 running_total=2
2026-06-01 00:55:00,000 DEBUG physics_steering_vectors.generation: Completed model generation context=evaluation label=layer_6_mult_2.0 row_index=0 question_id=9044 output_tokens=400 generated_tokens=100 completion_chars=10 duration_seconds=9.5
2026-06-01 00:55:00,001 DEBUG physics_steering_vectors.evaluation: Scored evaluation row label=layer_6_mult_2.0 row_index=0 question_id=9044 gold=I prediction=None is_correct=False running_correct=0 running_total=1
2026-06-01 00:55:10,000 DEBUG physics_steering_vectors.generation: Completed model generation context=evaluation label=layer_6_mult_2.0 row_index=1 question_id=9045 output_tokens=300 generated_tokens=60 completion_chars=10 duration_seconds=5.0
2026-06-01 00:55:10,001 DEBUG physics_steering_vectors.evaluation: Scored evaluation row label=layer_6_mult_2.0 row_index=1 question_id=9045 gold=D prediction=D is_correct=True running_correct=1 running_total=2
2026-06-01 03:50:11,595 INFO physics_steering_vectors.main: Finished physics steering experiment
"""


def test_parse_condition_label_handles_baseline_and_sweep_labels() -> None:
    assert parse_condition_label("baseline") == (None, None)
    assert parse_condition_label("layer_6_mult_0.5") == (6, 0.5)
    assert parse_condition_label("layer_18_mult_2.0") == (18, 2.0)
    with pytest.raises(ValueError):
        parse_condition_label("random_control")


def test_parse_evaluation_records_joins_scores_with_generation_lengths() -> None:
    records = parse_evaluation_records(SYNTHETIC_LOG, token_cap=100)

    assert [(r.condition, r.row_index) for r in records] == [
        ("baseline", 0),
        ("baseline", 1),
        ("layer_6_mult_2.0", 0),
        ("layer_6_mult_2.0", 1),
    ]
    first, _, capped, _ = records
    assert first.gold == "I" and first.prediction == "I" and first.is_correct is True
    assert first.generated_tokens == 40 and math.isclose(first.duration_seconds, 16.113)
    assert first.hit_token_cap is False
    assert capped.prediction is None and capped.layer == 6 and capped.multiplier == 2.0
    assert capped.hit_token_cap is True


def test_parse_text_blocks_returns_full_multiline_completion() -> None:
    blocks = parse_text_blocks(SYNTHETIC_LOG, kind="LLM_COMPLETION")

    assert blocks[("baseline", 0)] == "Reasoning.\nthe answer is (I)"
    prompts = parse_text_blocks(SYNTHETIC_LOG, kind="LLM_PROMPT")
    assert prompts[("baseline", 0)] == "Question?"


def test_parse_run_metadata_reads_config_split_sizes_and_mining_counts() -> None:
    metadata = parse_run_metadata(SYNTHETIC_LOG)

    assert metadata["max_new_tokens"] == 100
    assert metadata["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert metadata["validation_rows"] == 5
    assert metadata["test_rows_available"] == 1299
    assert metadata["test_rows_evaluated"] == 2
    assert metadata["mined_positives"] == 5
    assert metadata["mined_negatives"] == 15
    assert metadata["mined_unparsable"] == 0
    assert metadata["training_pairs"] == 5
    assert metadata["positive_question_ids"] == ["10"]
    assert metadata["started_at"] == "2026-06-01 00:47:42"
    assert metadata["finished_at"] == "2026-06-01 03:50:11"


def test_wilson_interval_matches_reference_values() -> None:
    # Reference: Wilson (1927) score interval; 2/5 at 95% is approximately [0.1176, 0.7693].
    low, high = wilson_interval(2, 5)
    assert math.isclose(low, 0.1176, abs_tol=1e-3)
    assert math.isclose(high, 0.7693, abs_tol=1e-3)
    low0, high0 = wilson_interval(0, 5)
    assert math.isclose(low0, 0.0, abs_tol=1e-12) and math.isclose(high0, 0.4345, abs_tol=1e-3)


def test_exact_mcnemar_counts_discordant_pairs_and_uses_binomial_test() -> None:
    baseline = [False, False, False, True, True]
    steered = [False, False, False, False, False]
    lost, gained, p_value = exact_mcnemar(baseline, steered)
    assert (lost, gained) == (2, 0)
    assert math.isclose(p_value, 0.5)  # Two-sided exact binomial with n=2 discordant pairs: 2 * 0.5**2.
    assert exact_mcnemar(baseline, baseline) == (0, 0, 1.0)
    with pytest.raises(ValueError):
        exact_mcnemar([True], [True, False])


def test_holm_adjust_is_monotone_and_capped_at_one() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.5])
    # Holm (1979): sorted p = 0.01, 0.03, 0.04, 0.5 -> 0.04, 0.09, 0.09 (monotone), 0.5.
    assert [round(value, 4) for value in adjusted] == [0.04, 0.09, 0.09, 0.5]
    assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    assert holm_adjust([]) == []


def test_summarize_conditions_reports_counts_intervals_and_paired_tests() -> None:
    records = parse_evaluation_records(SYNTHETIC_LOG, token_cap=100)
    summaries = summarize_conditions(records)

    assert [s.condition for s in summaries] == ["baseline", "layer_6_mult_2.0"]
    baseline, steered = summaries
    assert (baseline.correct, baseline.total, baseline.delta_vs_baseline) == (1, 2, 0.0)
    assert baseline.p_mcnemar is None and baseline.p_holm is None
    assert (steered.correct, steered.no_answer, steered.cap_hits) == (1, 1, 1)
    assert (steered.lost_vs_baseline, steered.gained_vs_baseline) == (1, 1)
    assert math.isclose(steered.p_mcnemar, 1.0) and math.isclose(steered.p_holm, 1.0)
    assert steered.ci_low < steered.accuracy < steered.ci_high

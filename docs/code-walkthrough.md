# Code Walkthrough

This document is the file-by-file reference for the repository. It was moved out of `README.md` to keep the README focused on the research question, results, and usage; see the [README](../README.md) for the overview, results, and setup.

## File-by-File Context

### `pyproject.toml`

Local function:
- Declares project metadata, Python version constraints, dependencies, the `analysis` dependency
  group, pytest configuration, build backend, and the `physics-steering` and
  `physics-steering-assets` console scripts.

Global role:
- Defines the reproducible Python environment needed to run the experiment with `uv`.

Key dependencies:
- `torch`: model inference and activation computation.
- `transformers`: Qwen2.5 text model and tokenizer loading.
- `datasets`: MMLU-Pro loading from the Hugging Face Hub.
- `steering-vectors`: activation recording, vector training, and steering application.
- `pandas`: result table formatting.
- `requests`: fetch the official MMLU-Pro prompt template.
- `tqdm`: progress bars.
- `accelerate`: model device placement through `device_map="auto"` (passed only when CUDA is available).
- `pytest`: unit test runner for deterministic logic.
- `matplotlib`, `scipy` (`analysis` group only): figures, Wilson intervals, and exact binomial tests
  for the results pipeline. They are not needed to run the experiment itself.

### `.python-version` and `uv.lock`

Local function:
- Pin the local Python interpreter target and exact dependency resolution.

Global role:
- Keep development, tests, and experiment runs aligned across machines that use `uv`.

### `tests/`

Local function:
- Contains unit tests for answer extraction, data formatting, generation helpers, layer inference,
  logging configuration, model loading adapters, activation-pair assembly, evaluation, reporting,
  reproducibility, steering-library integration, top-level phase orchestration, run-log parsing and
  statistics (`test_analysis.py`), and README/website asset generation (`test_assets.py`).

Global role:
- Protects deterministic project logic without requiring model downloads, GPU access, or full
  experiment execution.

### `paper/` and `paper.pdf`

Local function:
- Store the LaTeX source and rendered PDF for the steering formulation write-up.

Global role:
- Keep the research rationale and formulation alongside the executable experiment.

### `src/physics_steering_vectors/config.py`

Local function:
- Stores the experiment constants in `ExperimentConfig`.

Global role:
- Makes the experimental protocol auditable from one place.

Important fields:
- `model_id`: selected Qwen checkpoint.
- `dataset_id`: selected benchmark dataset.
- `subject`: MMLU-Pro category filter.
- `initial_prompt_url`: URL of the official MMLU-Pro CoT instruction (`cot_prompt_lib/initial_prompt.txt`).
- `seed`: Python/Torch RNG seed and pair-shuffle seed, `0` by default.
- `fewshot_k`: number of validation examples in the evaluation prompt, `0` (zero-shot) by default.
- `max_new_tokens`: generation cap for both mining and evaluation, `16384` by default.
- `layer_sweep`: decoder layers where vectors are trained.
- `multipliers`: steering strengths tested at generation time.
- `max_test_examples`: optional cap on evaluated test rows; the committed default is `5` (smoke
  scale). Set it to `None` to evaluate the full physics test split.
- `train_generations_per_question`: sampled unsteered completions to mine per validation row.
- `train_temperature`: sampling temperature used only while mining training responses.
- `train_top_p`: nucleus sampling value used only while mining training responses.
- `run_timestamp`: timestamp used in default generated log and report filenames.
- `train_batch_size`: activation-training batch size passed to `train_steering_vector()`.
- `steering_vector_dir`: directory for generated `.pt` steering-vector artifacts.
- `report_dir`: directory for generated Markdown and CSV result reports.
- `report_stem`: filename stem for generated reports, `results_{run_timestamp}` by default.
- `log_level`: terminal logging level, `DEBUG` by default.
- `log_full_text`: whether full prompts, completions, and steering-vector library inputs are printed.
- `log_file_path`: path for the generated full run log, `artifacts/logs/run_{run_timestamp}.log` by default.
- `do_sample`: evaluation decoding mode, deterministic by default.

### `src/physics_steering_vectors/schemas.py`

Local function:
- Defines dataclasses passed between phases.

Global role:
- Keeps each phase's inputs and outputs explicit.

Main dataclasses:
- `ModelBundle`: model, processor, tokenizer, and steering hook config.
- `BenchmarkSplits`: validation rows, test rows, and few-shot prompt prefix.
- `EvaluationRecord`: one scored benchmark item.
- `EvaluationResult`: aggregate result for one baseline or steered condition.

### `src/physics_steering_vectors/reproducibility.py`

Local function:
- Sets Python and Torch random seeds.

Global role:
- Reduces avoidable randomness so baseline and steered comparisons are easier to interpret.

### `src/physics_steering_vectors/logging_utils.py`

Local function:
- Configures package logging, optional run-log files, and delimited full-text prompt/completion blocks.

Global role:
- Makes long experiment runs auditable while keeping terminal and file logging behavior centralized.

### `src/physics_steering_vectors/layers.py`

Local function:
- Inspects the loaded Qwen module names and infers a decoder block path template.

Global role:
- Bridges the Qwen model structure to the `steering-vectors` hook API.

Why this exists:
- Steering libraries need to know which internal module corresponds to "layer 6" or "layer 12".
- Qwen models may expose decoder blocks under different wrapper paths, so the code discovers the path from the
  actual loaded model instead of assuming one fixed module name.

### `src/physics_steering_vectors/modeling.py`

Local function:
- Loads the configured Qwen text checkpoint, configures tokenizer padding, and builds the layer hook
  config.

Global role:
- Produces the model runtime shared by vector training and benchmark evaluation.

### `src/physics_steering_vectors/generation.py`

Local function:
- Tokenizes prompts, runs model generation, optionally applies steering hooks, and decodes only newly generated tokens.
- Formats prompts with the Qwen chat template: the question goes in the user turn, and
  `Answer: Let's think step by step.` is pre-filled as the start of the assistant turn
  (`continue_final_message=True`).
- Stops on the model's EOS ids (`<|im_end|>`, `<|endoftext|>`), on the stop strings `\nQuestion:`,
  `\nHuman:`, `\nHumanity:`, `\nAssistant:`, or at `max_new_tokens`. Decoding uses
  `skip_special_tokens=True`.
- Applies steering through `SteeringVector.apply(model, multiplier=..., min_token_index=0)`, so the
  vector is added at every token position, prompt tokens included.
- Inherits every decoding setting it does not pass to `generate()` from the checkpoint's
  [`generation_config.json`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/generation_config.json),
  which sets `repetition_penalty=1.1` (applied in both evaluation and mining) and `top_k=20`
  (applied when mining samples with `do_sample=True`).

Global role:
- Provides the single completion path used by both activation collection and benchmark evaluation.

### `src/physics_steering_vectors/activation_collection.py`

Local function:
- Mines sampled unsteered validation responses, classifies them by extracted answer correctness,
  and pairs correct/incorrect generated responses for vector training.

Global role:
- Owns the activation-training contrast data while reusing prompt formatting from `data.py` and
  model completion from `generation.py`.

Positive examples:
- Unsteered model-generated validation responses whose extracted answer matches the gold answer.

Negative examples:
- Unsteered model-generated validation responses whose extracted answer differs from the gold answer.

Unparsable responses:
- Generated responses with no extractable answer are skipped and are not used for vector training.

Pairing:
- The text given to the steering library is the raw training prompt concatenated with the generated
  response, with no chat template. Evaluation uses the chat template, so the formats differ.
- The positive and negative pools are shuffled separately (seeded) and zipped up to
  `min(|positives|, |negatives|)` pairs. A pair can therefore combine responses to **different**
  questions. This differs from CAA, which pairs two completions of the same prompt.

### `src/physics_steering_vectors/data.py`

Local function:
- Loads MMLU-Pro, filters Physics rows, formats prompts, and fetches the official prompt template.

Global role:
- Defines benchmark rows and prompt text shared by activation collection and held-out evaluation.

### `src/physics_steering_vectors/answer_extraction.py`

Local function:
- Extracts a final answer letter from generated text using regex fallbacks, tried in order:
  `answer is \(?([A-J])\)?`, `[Aa]nswer:\s*([A-J])`, and a last-standalone-letter fallback
  `\b([A-J])\b(?!.*\b[A-J]\b)` (all with `re.DOTALL`). These are adapted from the MMLU-Pro evaluation scripts.
  The first and third patterns match the official ones. The official second pattern is `.*[aA]nswer:\s*([A-J])`,
  which returns the last match, whereas this one returns the first.

Global role:
- Converts free-form generations into benchmark predictions that can be scored.

If no answer letter is found, the prediction is `None` and the row is counted as incorrect. The
official MMLU-Pro scripts substitute a random option instead, so this choice is a documented
deviation.

### `src/physics_steering_vectors/steering.py`

Local function:
- Wraps one call to `train_steering_vector()` and persists trained vector state.

Global role:
- Produces the activation intervention that is later applied during benchmark generation and saved for reuse.

The current implementation trains one vector per selected layer, using the final-token activation
(`read_token_index=-1`) of each positive and negative prompt+response text at the output of the
decoder block (`layer_type="decoder_block"`). The library's default aggregator averages the
positive-minus-negative differences. Saved vector artifacts live under
`artifacts/steering_vectors/` by default.

### `src/physics_steering_vectors/evaluation.py`

Local function:
- Builds evaluation prompts, calls the shared generation helper with or without steering, extracts answer letters, and scores each row.

Global role:
- Measures whether the steering intervention improves held-out MMLU-Pro Physics accuracy.

Baseline condition:
- Calls generation without any steering vector.

Steered condition:
- Enters `SteeringVector.apply(...)` as a context manager around the same generation call.

### `src/physics_steering_vectors/reporting.py`

Local function:
- Converts `EvaluationResult` objects into a sorted `pandas` table.

Global role:
- Shows the final result: accuracy and delta versus baseline for every layer/multiplier condition.

### `src/physics_steering_vectors/phases.py`

Local function:
- Groups lower-level helper calls into named research phases.

Global role:
- Makes the experiment readable as a protocol:

```text
phase_1_model_setup
phase_2_benchmark_setup
phase_3_contrast_pair_setup
phase_4_baseline_evaluation
phase_5_steering_sweep
phase_6_report
```

### `src/physics_steering_vectors/main.py`

Local function:
- Calls a few phase functions in order.

Global role:
- Acts as the top-level experiment script.

The main flow is intentionally small:

```python
config = ExperimentConfig()

model_bundle = phase_1_model_setup(config)
benchmark_splits = phase_2_benchmark_setup(config)
training_pairs = phase_3_contrast_pair_setup(config, model_bundle, benchmark_splits)

baseline = phase_4_baseline_evaluation(config, model_bundle, benchmark_splits)
steered_results = phase_5_steering_sweep(
    config,
    model_bundle,
    benchmark_splits,
    training_pairs,
)

phase_6_report(config, [baseline, *steered_results])
```

### `src/physics_steering_vectors/analysis.py`

Local function:
- Parses a run log into per-item records: the `Scored evaluation row` lines joined with
  `Completed model generation` lengths and durations. It also extracts full prompt and completion
  blocks (sliced by their logged `char_count`) and run metadata (config, split sizes, mining counts,
  timestamps).
- Computes Wilson 95% intervals (`scipy.stats.binomtest(...).proportion_ci(method="wilson")`),
  exact two-sided McNemar tests against the baseline (a binomial test on discordant items), and
  Holm-adjusted p-values across all steered conditions.

Global role:
- Provides the single source of every reported number.

### `src/physics_steering_vectors/figures.py`

Local function:
- `draw_*` functions render panels onto a given Matplotlib axis: accuracy with confidence
  intervals, the per-question grid against the gold answer, output length, and the architecture
  diagram. `save_*` functions write stand-alone PNGs, the X/Twitter summary, the poster, and the
  sweep GIF (`PillowWriter`).

Global role:
- Draws figures only from parsed results, using the headless Agg backend, so it needs no display
  and no GPU.

### `src/physics_steering_vectors/assets.py`

Local function:
- `main()` (console script `physics-steering-assets`) runs six phases:
  1. Extract `results/` from the run log, if the log is present.
  2. Load `results/`.
  3. Summarize, then write `conditions.csv` and the provenance note `results/<run>/README.md`.
  4. Draw figures into `docs/figures/`.
  5. Rewrite the README sections between `<!-- BEGIN:name -->` / `<!-- END:name -->` markers.
  6. Write `docs/data/results.json` for the GitHub Pages site.

Global role:
- One command regenerates every table, figure, and website number. Rerunning it is idempotent.

## Development Notes

Keep the experiment modular:

- Put protocol constants in `config.py`.
- Put data and prompt formatting in `data.py`.
- Put generated-response mining and positive/negative pair assembly in `activation_collection.py`.
- Put model loading in `modeling.py`.
- Put shared model completion logic in `generation.py`; do not duplicate generation code in activation collection or evaluation modules.
- Put logging setup and full-text logging helpers in `logging_utils.py`.
- Put intervention training in `steering.py`.
- Put benchmark scoring in `evaluation.py`.
- Keep `main.py` as simple phase orchestration.
- Put log parsing and statistics in `analysis.py`, plotting in `figures.py`, and README/website
  regeneration in `assets.py`. Never hand-edit text between `<!-- BEGIN:… -->` / `<!-- END:… -->`
  markers in `README.md`; rerun `uv run --group analysis physics-steering-assets` instead.

When changing the experiment, prefer adding a new config field or a new phase helper over hiding
logic inside `main.py`. The goal is for a reader to understand the full research protocol quickly
without digging through implementation details first.

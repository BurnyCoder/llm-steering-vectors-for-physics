"""Static figures, summary images, and the sweep GIF for README, website, and poster.

Sources Used:
- Matplotlib API (Agg backend, savefig): https://matplotlib.org/stable/api/
- Matplotlib PillowWriter (GIF): https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
- Matplotlib FancyBboxPatch / annotate arrows:
  https://matplotlib.org/stable/api/_as_gen/matplotlib.patches.FancyBboxPatch.html
- Colors: dataviz skill reference palette (series slots 1-3 validated all-pairs for CVD) and
  its fixed status palette (good / critical) with text glyphs so color never carries meaning alone.

Local Function:
- Draws each figure onto a supplied Axes (`draw_*`) and saves stand-alone files (`save_*`).

Global Role:
- Visualizes only the parsed `results/` data, so figures cannot drift from the reported numbers.
"""

import textwrap  # Source: Python textwrap docs. Local: wrap panel text. Global: no overlapping poster text.
from pathlib import Path  # Local: output paths. Global: docs/figures artifact layout.
from typing import Any  # Local: metadata dict values. Global: run facts passed from assets.py.

import matplotlib  # Source: Matplotlib docs. Local: select headless backend before pyplot import.

matplotlib.use("Agg")  # Local: render without a display or GPU. Global: CPU-only, CI-safe figure generation.
import matplotlib.pyplot as plt  # noqa: E402  Local: figure/axes creation.
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402  Source: Matplotlib animation docs.
from matplotlib.patches import FancyBboxPatch  # noqa: E402  Local: rounded diagram boxes.

from physics_steering_vectors.analysis import BASELINE_LABEL, ConditionSummary, ItemRecord  # noqa: E402

LAYER_COLORS = {6: "#257de0", 12: "#f47230", 18: "#00b894"}  # Source: dataviz palette slots 1-3 (validated, CVD-safe).
LAYER_MARKERS = {6: "o", 12: "s", 18: "^"}  # Local: secondary encoding. Global: identity is never color-alone.
BASELINE_COLOR = "#666666"  # Local: neutral gray for the control. Global: baseline is not a series hue.
STATUS = {"correct": "#0aac23", "wrong": "#dc3c3d", "none": "#9c9c9c"}  # Source: dataviz fixed status palette.
TEXT = "#191919"  # Local: primary text ink. Global: text never wears series color.
MUTED = "#666666"  # Local: secondary text ink.


def apply_style() -> None:
    """Set recessive axes, readable fonts, and deterministic PNG metadata."""

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbbbbb",
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def short_label(condition: str, layer: int | None, multiplier: float | None) -> str:
    """Compact human label, e.g. 'L6 ×0.5' or 'baseline'."""

    return condition if layer is None else f"L{layer} ×{multiplier:g}"


def draw_accuracy(ax: Any, summaries: list[ConditionSummary]) -> None:
    """Accuracy with Wilson 95% CIs per layer across multipliers, against the baseline band."""

    baseline = next(s for s in summaries if s.condition == BASELINE_LABEL)
    ax.axhspan(baseline.ci_low, baseline.ci_high, color=BASELINE_COLOR, alpha=0.12, lw=0)  # Local: baseline CI band.
    ax.axhline(baseline.accuracy, color=BASELINE_COLOR, ls="--", lw=2)
    multipliers = sorted({s.multiplier for s in summaries if s.multiplier is not None})
    layers = sorted({s.layer for s in summaries if s.layer is not None})
    for offset_index, layer in enumerate(layers):
        rows = sorted((s for s in summaries if s.layer == layer), key=lambda s: s.multiplier)
        offset = (offset_index - (len(layers) - 1) / 2) * 0.07  # Local: dodge overlapping points. Global: every CI visible.
        xs = [s.multiplier + offset for s in rows]
        ys = [s.accuracy for s in rows]
        errors = [[s.accuracy - s.ci_low for s in rows], [s.ci_high - s.accuracy for s in rows]]
        ax.errorbar(xs, ys, yerr=errors, color=LAYER_COLORS.get(layer, TEXT), marker=LAYER_MARKERS.get(layer, "o"),
                    ms=8, lw=2, capsize=4, label=f"layer {layer}")
    ax.text(multipliers[-1] + 0.25, baseline.accuracy + 0.02, f"baseline {baseline.correct}/{baseline.total}", color=MUTED,
            va="bottom", fontsize=10)
    ax.set_xlim(multipliers[0] - 0.3, multipliers[-1] + 0.65)
    ax.set_ylim(-0.03, 1.03)  # Local: full [0, 1] range. Global: no truncated-axis exaggeration.
    ax.set_xticks(multipliers)
    ax.set_xticklabels([f"×{m:g}" for m in multipliers])
    ax.set_xlabel("steering multiplier α (vector added at one decoder layer)")
    ax.set_ylabel(f"accuracy (n = {baseline.total} test questions)")
    ax.set_title("Accuracy with Wilson 95% CIs vs. unsteered baseline")
    ax.legend(loc="upper right", frameon=False, ncols=len(layers), fontsize=9)


def _cell_status(record: ItemRecord) -> str:
    """Map an item to correct / wrong / none (no extractable answer)."""

    return "none" if record.prediction is None else ("correct" if record.is_correct else "wrong")


def draw_item_grid(ax: Any, records: list[ItemRecord], conditions: list[str] | None = None) -> None:
    """Conditions × questions grid: predicted letter vs gold, colored by outcome with ✓/✗/∅ glyphs."""

    order = conditions or list(dict.fromkeys(r.condition for r in records))
    rows = {(r.condition, r.row_index): r for r in records}
    questions = sorted({(r.row_index, r.question_id, r.gold) for r in records})
    glyph = {"correct": "✓", "wrong": "✗", "none": "∅"}
    for y, condition in enumerate(order):
        for x, (row_index, _, _) in enumerate(questions):
            record = rows[(condition, row_index)]
            status = _cell_status(record)
            ax.add_patch(plt.Rectangle((x + 0.04, y + 0.06), 0.92, 0.88, color=STATUS[status], lw=0))
            letter = record.prediction or "none"
            ax.text(x + 0.5, y + 0.5, f"{glyph[status]} {letter}", ha="center", va="center", color="white",
                    fontsize=10, fontweight="bold")
    ax.set_xlim(0, len(questions))
    ax.set_ylim(len(order), 0)
    ax.set_xticks([i + 0.5 for i in range(len(questions))])
    ax.set_xticklabels([f"Q{qid}\ngold {gold}" for _, qid, gold in questions], fontsize=9)
    ax.xaxis.tick_top()
    labels = {r.condition: short_label(r.condition, r.layer, r.multiplier) for r in records}
    ax.set_yticks([i + 0.5 for i in range(len(order))])
    ax.set_yticklabels([labels[c] for c in order], fontsize=9)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Predicted letter vs. gold answer (✓ correct, ✗ wrong, ∅ no answer)", pad=34)


def draw_lengths(ax: Any, records: list[ItemRecord], token_cap: int) -> None:
    """Generated tokens per item and condition on a log axis, with the max_new_tokens cap marked."""

    order = list(dict.fromkeys(r.condition for r in records))
    for x, condition in enumerate(order):
        items = [r for r in records if r.condition == condition and r.generated_tokens is not None]
        layer = items[0].layer
        color = BASELINE_COLOR if layer is None else LAYER_COLORS.get(layer, TEXT)
        jitter = [(i - (len(items) - 1) / 2) * 0.09 for i in range(len(items))]  # Local: separate tied points.
        ax.scatter([x + j for j in jitter], [r.generated_tokens for r in items], s=46, color=color,
                   marker="D" if layer is None else LAYER_MARKERS.get(layer, "o"), edgecolor="white", lw=1, zorder=3)
    ax.axhline(token_cap, color=STATUS["wrong"], ls=":", lw=2)
    ax.text(-0.4, token_cap * 1.25, f"max_new_tokens cap = {token_cap:,}", ha="left", color=TEXT, fontsize=9)
    ax.set_yscale("log")  # Local: lengths span ~20 to 16k tokens. Global: log scale is labelled on the axis.
    ax.set_ylim(10, token_cap * 2.2)
    labels = {r.condition: short_label(r.condition, r.layer, r.multiplier) for r in records}
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[c] for c in order], rotation=55, ha="right", fontsize=9)
    ax.set_ylabel("generated tokens per question (log scale)")
    ax.set_title("Output length: strong steering produces run-on or truncated generations")


def _box(ax: Any, xy: tuple[float, float], text: str, color: str, width: float = 0.17, height: float = 0.2) -> None:
    """Draw one rounded diagram box centered at xy (axes-fraction coordinates)."""

    x, y = xy
    ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=color, ec="#444444", lw=1.2, transform=ax.transAxes))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, transform=ax.transAxes, wrap=True)


def _arrow(ax: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw a pipeline arrow between two axes-fraction points."""

    ax.annotate("", xy=end, xytext=start, xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#444444"))


def draw_architecture(ax: Any, metadata: dict[str, Any], summaries: list[ConditionSummary]) -> None:
    """Paper-style two-lane pipeline: offline vector construction, online steered evaluation."""

    layers = sorted({s.layer for s in summaries if s.layer is not None})
    multipliers = sorted({s.multiplier for s in summaries if s.multiplier is not None})
    ax.set_axis_off()
    ax.text(0.01, 0.97, "Offline: build a steering vector from the model's own answers (validation split)",
            transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.text(0.01, 0.45, "Online: evaluate with the vector added (test split)", transform=ax.transAxes, fontweight="bold", fontsize=10)
    top, bottom, blue, peach, mint = 0.72, 0.2, "#dbe9fb", "#fde3d6", "#d5f3ec"
    top_boxes = [
        (0.1, f"MMLU-Pro physics\nvalidation\n({metadata.get('validation_rows', '?')} questions)", blue),
        (0.3, f"{metadata.get('model_id', 'model').split('/')[-1]}\nsampled CoT ×{metadata.get('train_generations_per_question', '?')}\n"
              f"T={metadata.get('train_temperature', '?')}, top-p={metadata.get('train_top_p', '?')}", peach),
        (0.5, f"extract answer letter\n→ {metadata.get('mined_positives', '?')} correct /\n{metadata.get('mined_negatives', '?')} incorrect responses", blue),
        (0.7, f"shuffle + zip into\n{metadata.get('training_pairs', '?')} (correct, incorrect)\nprompt+response pairs", blue),
        (0.9, "last-token activation\nat layer ℓ:\nv_ℓ = mean(h⁺ − h⁻)", mint),
    ]
    for x, text, color in top_boxes:
        _box(ax, (x, top), text, color)
    for (x0, _, _), (x1, _, _) in zip(top_boxes, top_boxes[1:]):
        _arrow(ax, (x0 + 0.087, top), (x1 - 0.087, top))
    bottom_boxes = [
        (0.1, f"MMLU-Pro physics test\nfirst {metadata.get('test_rows_evaluated', '?')} of "
              f"{metadata.get('test_rows_available', '?'):,} questions" if isinstance(metadata.get('test_rows_available'), int)
              else "MMLU-Pro physics test", blue),
        (0.36, f"greedy CoT generation with hook\nh_ℓ ← h_ℓ + α·v_ℓ (all positions)\nℓ ∈ {{{', '.join(map(str, layers))}}}, "
               f"α ∈ {{{', '.join(f'{m:g}' for m in multipliers)}}}", mint),
        (0.62, "extract answer letter\n(no letter = wrong)", blue),
        (0.88, "accuracy vs. unsteered\nbaseline + Wilson CI\n+ exact McNemar", peach),
    ]
    for x, text, color in bottom_boxes:
        _box(ax, (x, bottom), text, color, width=0.21 if x == 0.36 else 0.17)
    for (x0, _, _), (x1, _, _) in zip(bottom_boxes, bottom_boxes[1:]):
        _arrow(ax, (x0 + (0.106 if x0 == 0.36 else 0.087), bottom), (x1 - (0.106 if x1 == 0.36 else 0.087), bottom))
    _arrow(ax, (0.9, top - 0.1), (0.42, bottom + 0.1))  # Local: vector feeds the steering hook.
    ax.text(0.74, 0.56, "saved .pt vector", fontsize=9, color=MUTED, transform=ax.transAxes)


def _save(fig: Any, path: Path) -> Path:
    """Save a figure as PNG with stable metadata, then close it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight", metadata={"Software": None})  # Local: no version stamp → reproducible bytes.
    plt.close(fig)
    return path


def save_accuracy(summaries: list[ConditionSummary], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    draw_accuracy(ax, summaries)
    return _save(fig, path)


def save_item_grid(records: list[ItemRecord], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    draw_item_grid(ax, records)
    return _save(fig, path)


def save_lengths(records: list[ItemRecord], token_cap: int, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    draw_lengths(ax, records, token_cap)
    return _save(fig, path)


def save_architecture(metadata: dict[str, Any], summaries: list[ConditionSummary], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    draw_architecture(ax, metadata, summaries)
    return _save(fig, path)


def _text_panel(ax: Any, title: str, lines: list[str], fontsize: int = 11, width: int = 48) -> None:
    """Draw a titled bullet panel, wrapping each bullet to `width` characters."""

    ax.set_axis_off()
    ax.text(0, 1, title, fontsize=fontsize + 3, fontweight="bold", va="top", transform=ax.transAxes)
    wrapped = [textwrap.fill(line, width, initial_indent="• ", subsequent_indent="   ") for line in lines]
    ax.text(0, 0.88, "\n".join(wrapped), fontsize=fontsize, va="top", transform=ax.transAxes, linespacing=1.5)


def save_twitter_summary(summaries: list[ConditionSummary], records: list[ItemRecord], metadata: dict[str, Any],
                         findings: list[str], path: Path) -> Path:
    """One 16:9 image explaining question, method, result, and caveat (for an X/Twitter post)."""

    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 3, height_ratios=[0.13, 1], width_ratios=[0.9, 1.45, 1.0], hspace=0.25, wspace=0.34)
    title_ax = fig.add_subplot(grid[0, :])
    title_ax.set_axis_off()
    title_ax.text(0, 0.6, "Can a steering vector make a small LLM better at physics?", fontsize=24, fontweight="bold")
    title_ax.text(0, 0.0, f"{metadata.get('model_id', '')} · MMLU-Pro physics · smoke test, "
                  f"n = {metadata.get('test_rows_evaluated', '?')} questions", fontsize=13, color=MUTED)
    _text_panel(fig.add_subplot(grid[1, 0]), "Method", [
        "Sample the model's own chain-of-thought answers on validation questions",
        "Split them into correct vs. incorrect",
        "Steering vector = mean activation difference (correct − incorrect) at one decoder layer",
        "Add α × vector during generation on held-out test questions",
        "Compare accuracy with the unsteered model",
    ], fontsize=13, width=30)
    draw_accuracy(fig.add_subplot(grid[1, 1]), summaries)
    _text_panel(fig.add_subplot(grid[1, 2]), "What we found", findings[:4], fontsize=13, width=36)
    fig.text(0.01, 0.01, "github.com/BurnyCoder/llm-steering-vectors-for-physics", fontsize=11, color=MUTED)
    return _save(fig, path)


def save_poster(summaries: list[ConditionSummary], records: list[ItemRecord], metadata: dict[str, Any],
                findings: list[str], limitations: list[str], next_steps: list[str], path: Path) -> Path:
    """Landscape conference-poster layout reusing every panel."""

    fig = plt.figure(figsize=(26, 17))
    grid = fig.add_gridspec(4, 3, height_ratios=[0.12, 0.62, 1.05, 0.48], hspace=0.35, wspace=0.22)
    title_ax = fig.add_subplot(grid[0, :])
    title_ax.set_axis_off()
    title_ax.text(0.5, 0.65, "LLM Steering Vectors for Physics: steering a small model with its own right-minus-wrong activations",
                  ha="center", fontsize=28, fontweight="bold")
    title_ax.text(0.5, 0.05, "Libor “Burny” Burian · Hypercurious Lab · github.com/BurnyCoder/llm-steering-vectors-for-physics",
                  ha="center", fontsize=16, color=MUTED)
    _text_panel(fig.add_subplot(grid[1, 0]), "Question & motivation", [
        "Steering vectors change behavior by adding a direction to hidden activations at inference time",
        "Can a direction built from the model's own correct vs. incorrect physics answers raise accuracy?",
        "Cheap if it works: no fine-tuning, one vector per layer",
    ], fontsize=14, width=50)
    draw_architecture(fig.add_subplot(grid[1, 1:]), metadata, summaries)
    draw_accuracy(fig.add_subplot(grid[2, 0]), summaries)
    draw_item_grid(fig.add_subplot(grid[2, 1]), records)
    draw_lengths(fig.add_subplot(grid[2, 2]), records, int(metadata.get("max_new_tokens", 1)))
    _text_panel(fig.add_subplot(grid[3, 0]), "Findings", findings[:4], fontsize=13, width=62)
    _text_panel(fig.add_subplot(grid[3, 1]), "Limitations", limitations[:4], fontsize=13, width=62)
    _text_panel(fig.add_subplot(grid[3, 2]), "Next steps", next_steps[:4], fontsize=13, width=62)
    return _save(fig, path)


def save_sweep_gif(summaries: list[ConditionSummary], records: list[ItemRecord], path: Path, fps: float = 1.0) -> Path:
    """Animated sweep: one frame per condition with per-question outcomes and accuracy so far."""

    order = [s.condition for s in summaries]
    by_condition = {s.condition: s for s in summaries}
    baseline = by_condition[BASELINE_LABEL]
    fig, (grid_ax, bar_ax) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})

    def frame(index: int) -> None:
        grid_ax.clear()
        bar_ax.clear()
        current = order[min(index, len(order) - 1)]
        draw_item_grid(grid_ax, [r for r in records if r.condition == current], [current])
        grid_ax.set_box_aspect(0.3)  # Local: one-row grid as a short strip. Global: readable GIF frames.
        summary = by_condition[current]
        grid_ax.set_title(f"{short_label(current, summary.layer, summary.multiplier)}: {summary.correct}/{summary.total} correct",
                          pad=34)
        shown = order[: min(index, len(order) - 1) + 1]
        colors = [BASELINE_COLOR if by_condition[c].layer is None else LAYER_COLORS.get(by_condition[c].layer, TEXT) for c in shown]
        bar_ax.bar(range(len(shown)), [by_condition[c].accuracy for c in shown], color=colors, width=0.8)
        for position, condition in enumerate(shown):  # Local: direct labels, so 0/5 bars are visible as evaluated.
            row = by_condition[condition]
            bar_ax.text(position, row.accuracy + 0.02, f"{row.correct}/{row.total}", ha="center", fontsize=8, color=TEXT)
        bar_ax.set_axisbelow(True)
        bar_ax.axhline(baseline.accuracy, color=BASELINE_COLOR, ls="--", lw=2)
        bar_ax.set_xlim(-0.6, len(order) - 0.4)
        bar_ax.set_ylim(0, 1)
        bar_ax.set_xticks(range(len(order)))
        bar_ax.set_xticklabels([short_label(c, by_condition[c].layer, by_condition[c].multiplier) for c in order],
                               rotation=55, ha="right", fontsize=8)
        bar_ax.set_ylabel("accuracy")
        bar_ax.set_title("Accuracy by condition (dashed = baseline)")
        fig.tight_layout()

    animation = FuncAnimation(fig, frame, frames=len(order) + 2, interval=1000 / fps)  # Local: +2 frames hold the end state.
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps))  # Source: Matplotlib PillowWriter docs.
    plt.close(fig)
    return path

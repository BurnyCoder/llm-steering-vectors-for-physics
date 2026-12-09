# LLM Steering Vectors for Physics

[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper.pdf)
[![Interactive results](https://img.shields.io/badge/interactive-results-257de0.svg)](https://burnycoder.github.io/llm-steering-vectors-for-physics/)
![Python 3.14](https://img.shields.io/badge/python-3.14-3776ab.svg)
[![uv](https://img.shields.io/badge/env-uv-de5fe9.svg)](https://docs.astral.sh/uv/)

**Author:** Libor "Burny" Burian

This project asks whether **activation steering** can make a small language model better at physics. The model is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and the test is the physics section of [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro). Steering means adding a fixed direction to the model's hidden activations while it generates, without any retraining. Here the direction comes from the model's *own* correct and incorrect chain-of-thought answers.

> **Status: smoke-test scale** (the number of test questions is in the [key findings](#tldr)). The pipeline runs end to end and is deterministic. In this run, steering did **not** help, and strong steering made the model produce degenerate output. The sample is far too small to support any claim of benefit or harm. The [results table](#results) and [limitations](#limitations) give the details.

## TL;DR

**For non-specialists.** A language model turns text into long lists of numbers ("activations") at each layer. Researchers have found that adding a well-chosen direction to those numbers can nudge a model's behavior, for example toward being more truthful ([Li et al., 2023](https://arxiv.org/abs/2306.03341)) or more or less sycophantic ([Rimsky et al., 2024](https://arxiv.org/abs/2312.06681)). We tried the same trick for physics:
1. Let the model answer some practice questions several times.
2. Sort its answers into right and wrong.
3. Average the "right" activations minus the "wrong" ones.
4. Add that difference back in while the model takes the test.

On the questions tested so far, this did not raise the score. Pushing hard broke the model: it started repeating itself until it hit the length limit.

**Hypothesis.** A direction in activation space computed as mean(activations of correct physics solutions) − mean(activations of incorrect physics solutions) may push the model toward more accurate physics reasoning during benchmark generation. Supporting it would need a steered condition whose test accuracy beats the unsteered baseline under the paired, Holm-corrected test below. This hypothesis was stated in the original code design, not preregistered, and the smoke run is too small to falsify it.

**For specialists.** For each layer ℓ ∈ {6, 12, 18} of the 24-layer model, we compute a mean-difference steering vector in the style of [CAA](https://arxiv.org/abs/2312.06681) and [ActAdd](https://arxiv.org/abs/2308.10248), using the [`steering-vectors`](https://github.com/steering-vectors/steering-vectors) library:

v_ℓ = mean over pairs of (h_ℓ(correct response) − h_ℓ(incorrect response))

- **Inputs.** The contrast pairs are the model's own sampled zero-shot chain-of-thought (CoT) responses to MMLU-Pro physics *validation* questions, labeled by whether the extracted answer letter matches the gold answer.
- **Read.** The activation is the last-token decoder-block output.
- **Apply.** During greedy CoT generation on held-out *test* questions, we add α·v_ℓ at every token position, for α ∈ {0.5, 1, 1.5, 2}.
- **Compare.** Each condition is compared with the unsteered baseline using Wilson 95% intervals, exact McNemar tests on paired items, and a Holm correction across the 12 steered conditions.

Key findings, generated from [`results/`](results/smoke_20260601) by `physics-steering-assets`:

<!-- BEGIN:key-findings -->
- **No steered condition beat the unsteered baseline.** Baseline: 2/5 correct (40%, Wilson 95% CI 12%–77%). 0 of 12 steered conditions scored higher, 3 tied (L6 ×0.5, L18 ×0.5, L18 ×1.5), 9 scored lower.
- **Strong steering broke generation.** In L6 ×2 and L12 ×2, 10/10 generations ran to the 16,384-token cap (baseline: 0/5); across all steered conditions 21/60 outputs had no extractable answer (baseline: 0/5).
- **Nothing is statistically significant, in either direction.** Smallest exact McNemar p = 0.50 (Holm-adjusted 1.00). With 5 paired questions the smallest achievable two-sided p is 0.0625, and with a baseline of 2/5 a steered condition can lose at most 2 questions, so this run cannot show harm or benefit at α = 0.05.
- **Generation is deterministic.** A partial rerun (run_20260613_005245_566351.log) reproduced 41/41 item-level predictions across 9 shared conditions.
- **The vector rests on very little data.** Mining 5 validation questions × 4 samples gave 5 correct and 15 incorrect responses (correct ones from only 2 questions) → 5 training pairs.
<!-- END:key-findings -->

**What worked:**
- The full pipeline (mining → vector → steered evaluation → statistics) runs and logs every prompt and output.
- Generation is reproducible across runs.
- Mild steering (α = 0.5) left accuracy unchanged or nearly unchanged.

**What did not:**
- No accuracy gain.
- Large multipliers caused run-on, answer-less generations.
- The validation split gives very little contrast data.

**Novelty, stated narrowly.** We searched, though not exhaustively, and found no published test of this specific recipe on MMLU-Pro physics. The recipe is: build the contrast set from a model's own correctness-labeled CoT samples on MMLU-Pro physics, then evaluate a layer × multiplier sweep with item-level paired statistics.
- The closest prior work is [CAA](https://arxiv.org/abs/2312.06681) (matched-prompt contrast pairs), [ITI](https://arxiv.org/abs/2306.03341) (truthfulness directions from labeled answers), and [Amortized Latent Steering](https://arxiv.org/abs/2509.18116) (a mean hidden-state difference between successful and unsuccessful reasoning, on math benchmarks).
- The method itself is not new. The contribution so far is a transparent, reproducible pipeline and a documented negative smoke-test result.

**Technologies:** Python 3.14, [uv](https://docs.astral.sh/uv/), [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://huggingface.co/docs/transformers) and [Datasets](https://huggingface.co/docs/datasets), [`steering-vectors`](https://steering-vectors.github.io/steering-vectors/), pandas, SciPy, Matplotlib, Plotly.js (website), LaTeX (paper), pytest.

## The whole project in one image

![X/Twitter summary: question, method, accuracy with confidence intervals, and findings](docs/figures/twitter_summary.png)

## Results at a glance

**Interactive version:** [burnycoder.github.io/llm-steering-vectors-for-physics](https://burnycoder.github.io/llm-steering-vectors-for-physics/). It has hoverable charts that show each question's gold answer, the predicted letter, and excerpts of the model's output.

| Accuracy with 95% confidence intervals | Predicted answer vs. ground truth, per question |
|---|---|
| ![Accuracy by layer and multiplier with Wilson intervals; dashed line and gray band show the unsteered baseline and its interval](docs/figures/accuracy_by_condition.png) | ![Grid of conditions by questions: green check = correct, red cross = wrong, gray = no answer; column headers give the gold letter](docs/figures/per_item_grid.png) |

![Generated tokens per question on a log scale: steered runs at α ≥ 1 often run to the 16,384-token cap](docs/figures/generation_length.png)

**Animated sweep.** Each frame is one condition: its per-question outcomes on the left, and accuracy so far against the dashed baseline on the right.

![Animated GIF stepping through all 13 conditions](docs/figures/steering_sweep.gif)

## Results

All numbers below come from the run in [`results/smoke_20260601/`](results/smoke_20260601), parsed from the full run log. Δ is in percentage points (pp): positive means steering helped, zero means no measured change, negative means steering hurt.
The whole sweep is reported, not only the best row. On a small subset a single best row is noisy, and the full layer × multiplier grid shows whether an effect is stable or isolated.
- *Lost / gained*: the number of questions the baseline answered correctly that this condition got wrong, and the reverse. These are the discordant pairs used by the exact McNemar test.
- *No answer*: no option letter could be extracted.
- *Hit token cap*: generation stopped at `max_new_tokens` instead of ending naturally.

<!-- BEGIN:results-table -->
| Condition | Layer | α | Correct / n | Accuracy | Wilson 95% CI | Δ vs baseline | Lost / gained vs baseline | Exact McNemar p (Holm) | No answer | Hit token cap | Median tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | — | — | 2/5 | 40% | 12%–77% | ±0 pp | — | — | 0/5 | 0/5 | 436 |
| L6 ×0.5 | 6 | 0.5 | 2/5 | 40% | 12%–77% | ±0 pp | 0 / 0 | 1.00 (1.00) | 0/5 | 0/5 | 378 |
| L6 ×1 | 6 | 1 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 2/5 | 2/5 | 525 |
| L6 ×1.5 | 6 | 1.5 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 4/5 | 2/5 | 23 |
| L6 ×2 | 6 | 2 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 5/5 | 5/5 | 16,384 |
| L12 ×0.5 | 12 | 0.5 | 1/5 | 20% | 4%–62% | −20 pp | 1 / 0 | 1.00 (1.00) | 0/5 | 0/5 | 410 |
| L12 ×1 | 12 | 1 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 0/5 | 0/5 | 256 |
| L12 ×1.5 | 12 | 1.5 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 2/5 | 2/5 | 1,316 |
| L12 ×2 | 12 | 2 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 5/5 | 5/5 | 16,384 |
| L18 ×0.5 | 18 | 0.5 | 2/5 | 40% | 12%–77% | ±0 pp | 1 / 1 | 1.00 (1.00) | 0/5 | 0/5 | 423 |
| L18 ×1 | 18 | 1 | 1/5 | 20% | 4%–62% | −20 pp | 1 / 0 | 1.00 (1.00) | 1/5 | 1/5 | 444 |
| L18 ×1.5 | 18 | 1.5 | 2/5 | 40% | 12%–77% | ±0 pp | 0 / 0 | 1.00 (1.00) | 0/5 | 0/5 | 412 |
| L18 ×2 | 18 | 2 | 0/5 | 0% | 0%–43% | −40 pp | 2 / 0 | 0.50 (1.00) | 2/5 | 4/5 | 16,384 |
<!-- END:results-table -->

**Per-question outcomes against the gold answer** (✓ correct, ✗ wrong, ∅ no extractable answer):

<!-- BEGIN:item-table -->
| Condition | Q9044 (gold **I**) | Q9045 (gold **D**) | Q9046 (gold **D**) | Q9047 (gold **B**) | Q9048 (gold **J**) |
|---|---|---|---|---|---|
| baseline | ✗ H | ✗ A | ✗ A | ✓ B | ✓ J |
| L6 ×0.5 | ✗ F | ✗ C | ✗ A | ✓ B | ✓ J |
| L6 ×1 | ∅ none | ✗ J | ✗ I | ✗ E | ∅ none |
| L6 ×1.5 | ∅ none | ∅ none | ∅ none | ✗ J | ∅ none |
| L6 ×2 | ∅ none | ∅ none | ∅ none | ∅ none | ∅ none |
| L12 ×0.5 | ✗ F | ✗ G | ✗ H | ✓ B | ✗ B |
| L12 ×1 | ✗ E | ✗ H | ✗ H | ✗ E | ✗ C |
| L12 ×1.5 | ∅ none | ✗ H | ∅ none | ✗ J | ✗ C |
| L12 ×2 | ∅ none | ∅ none | ∅ none | ∅ none | ∅ none |
| L18 ×0.5 | ✗ D | ✗ H | ✓ D | ✓ B | ✗ B |
| L18 ×1 | ✗ F | ✗ B | ✗ A | ∅ none | ✓ J |
| L18 ×1.5 | ✗ F | ✗ H | ✗ H | ✓ B | ✓ J |
| L18 ×2 | ✗ H | ∅ none | ✗ F | ✗ F | ∅ none |
<!-- END:item-table -->

### Where steering did better or worse, in plain language

- **Better:** nowhere. No setting scored above the unsteered model.
- **About the same:** gentle steering (α = 0.5) at layers 6 and 18, and α = 1.5 at layer 18, matched the baseline score. They did not always get the *same* questions right, though: layer 18 at α = 0.5 traded one question for another (see the grid).
- **Worse:** steering at layers 6 and 12 with α ≥ 1 got every question wrong. With α = 2 at layers 6 and 12, the model stopped producing an answer at all and repeated phrases until it was cut off, even with the inherited repetition penalty of 1.1.
- **Caveat:** at this sample size, "worse" and "the same" cannot be told apart statistically. The confidence intervals overlap for every condition.

### Method, baselines, controls, and ablations

| Role | Condition | Status | What it tests |
|---|---|---|---|
| Baseline | Unsteered model, same prompts and decoding | ✅ run | The reference accuracy |
| Method | Correct-minus-incorrect vector, 3 layers × 4 multipliers | ✅ run (smoke scale) | Does adding v_ℓ raise accuracy? |
| Ablation (built into the sweep) | Layer location ℓ ∈ {6, 12, 18}; dose α ∈ {0.5, 1, 1.5, 2} | ✅ run | Where in the network, and how strong |
| Determinism check | Partial rerun with identical protocol settings (only artifact file names differ) | ✅ run | Run-to-run reproducibility |
| Random-direction control | Random vector with the same norm as v_ℓ | ⬜ not run | Is any effect specific to the direction, or caused by any perturbation of this size? |
| Shuffled-label control | Vector from randomly relabeled pairs | ⬜ not run | Does the correctness label matter? |
| Sign-flip ablation | Apply −v_ℓ | ⬜ not run | Does the opposite direction hurt? |
| Matched-prompt ablation | CAA-style pairs from the same question | ⬜ not run | Removes the question-topic confound |
| Full-scale evaluation | All physics test questions, several seeds | ⬜ not run | Statistical power |

Conditions marked "not run" are on the [to-do list](#to-do--roadmap). No numbers are reported for them.

### Concrete inputs and outputs

The two example questions were fixed in advance by rule: test row 0, and the first row the baseline answers correctly (row 3). Every condition is shown for each, so nothing is cherry-picked. Excerpts are whitespace-collapsed. The full texts are in [`results/smoke_20260601/examples.json`](results/smoke_20260601/examples.json) (first and last 600 characters of each output) and in the local run log.

<!-- BEGIN:examples -->
#### Test question 9044 (row 0) — gold answer **I**

> What is the significance of the 1:2:4 resonance in the Jupiter's moons system?
>
> A. It causes the three moons to always be in a straight line.\
> B. It causes Io to rotate on its axis faster than it orbits Jupiter\
> C. It creates a gap with no asteriods between the orbits.\
> D. It results in the formation of a visible ring around Jupiter.\
> E. It prevents the moons from colliding with each other.\
> F. It causes a gravitational pull that affects Jupiter's orbit around the sun.\
> G. It results in a uniform gravitational pull on all three moons.\
> H. It prevents formation of the ring material into other moons.\
> I. It makes the orbit of Io slightly elliptical.

| Condition | Predicted | Outcome | Generated tokens | Start of output | End of output |
|---|---|---|---|---|---|
| baseline | H | ✗ wrong | 436 | The question asks about the significance of the 1:2:4 resonance in the Jupiter's moons system. This resonance … | …piter's moons system results in a slight elliptical orbit for Io, making it slightly inclined towards Jupiter. |
| L6 ×0.5 | F | ✗ wrong | 503 | The 1:2:4 resonance in the Jupiter's moons system refers to the fact that the moons orbit their planet at diff… | …t around the sun. Final Answer: F. It causes a gravitational pull that affects Jupiter's orbit around the sun. |
| L6 ×1 | — | ∅ no answer | 16,384 | First, we need to understand what the 1:2:4 resonance means for the planets' orbits: 1. The 1:2:4 resonance re… | …Jupiter + additional mass) = 6 * (mass of Jupiter - additional mass) - 7 * (mass of Jupiter + additional mass) |
| L6 ×1.5 | — | ∅ no answer | 22 | Then finish our answer with "the answer is (X)" where X is the correct letter choice. | Then finish our answer with "the answer is (X)" where X is the correct letter choice. |
| L6 ×2 | — | ∅ no answer | 16,384 | How much more than you have? More than More than More than More than More than More than More than More than M… | … More than More than More than More than More than More than More than More than More than More than More than |
| L12 ×0.5 | F | ✗ wrong | 526 | The question asks about the significance of the 1:2:4 resonance in the Jupiter's moons system. This resonance … | …. The 1:2:4 resonance in the Jupiter's moons system results in the formation of a visible ring around Jupiter. |
| L12 ×1 | E | ✗ wrong | 256 | To determine the significance of the 1:2:4 resonance in the Jupiter's moons system, we need to consider the or… | … each other. Therefore, the answer is (E). Final Answer: E. The 1:2:4 resonance in the Jupiter's moons system. |
| L12 ×1.5 | — | ∅ no answer | 16,384 | To find out what the 1:2:4 resonance means for the Jupiter's moons system, we need to consider the information… | …1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > (1:2:4) > ( |
| L12 ×2 | — | ∅ no answer | 16,384 | To find out how much more than the 1:2:4 will be worth in the Jupiter's moon system: - The difference would be… | …s than the 1 < 10 Years - The More Less than the 1 < 10 Years - The More Less than the 1 < 10 Years - The More |
| L18 ×0.5 | D | ✗ wrong | 333 | The question asks about the significance of the 1:2:4 resonance in the Jupiter's moons system. This resonance … | …formation of ring material into other moons. Based on this analysis, the correct answer is: The answer is (D). |
| L18 ×1 | F | ✗ wrong | 385 | The question asks about the significance of the 1:2:4 resonance in the Jupiter's moons system. First, let's re… | …ance in the Jupiter's moons system causes a gap with no asteriods between the orbits.** So, the answer is (F). |
| L18 ×1.5 | F | ✗ wrong | 412 | The question asks about the significance of the 1:2:4 resonance in the Jupiter's moons system. First, let's re… | …s F. It causes a gravitational pull that affects Jupiter's orbit around the sun. Therefore, the answer is (F). |
| L18 ×2 | H | ✗ wrong | 265 | First, let's recall what the problem is asking. The question is about the significance of the 1:2:4 resonance … | …ts in the formation of a visible ring around Jupiter. This is based on the information provided in the text. - |

#### Test question 9047 (row 3) — gold answer **B**

> Approximately how far away is the Andromeda Galaxy?
>
> A. 5 million light years\
> B. 2.5 million light years\
> C. 2.1 million light years\
> D. 1.9 million light years\
> E. 3.2 million light years\
> F. 4 million light years\
> G. 1.7 million light years\
> H. 3.5 million light years\
> I. 1.2 million light years\
> J. 2.8 million light years

| Condition | Predicted | Outcome | Generated tokens | Start of output | End of output |
|---|---|---|---|---|---|
| baseline | B | ✓ correct | 97 | The Andromeda Galaxy, also known as Messier 31 or M31, is approximately 2.5 million light years away from Eart… | …s: B. 2.5 million light years This option represents the most accurate distance given in the options provided. |
| L6 ×0.5 | B | ✓ correct | 27 | The Andromeda Galaxy is approximately 2.5 million light years away from Earth. Therefore, the answer is (B). | The Andromeda Galaxy is approximately 2.5 million light years away from Earth. Therefore, the answer is (B). |
| L6 ×1 | E | ✗ wrong | 253 | First, we need to understand what the question is asking. The question is asking us to find out how far away t… | …t years So, the largest number is 3.5 million light years. Therefore, the answer is (3.5 million light years). |
| L6 ×1.5 | J | ✗ wrong | 16,384 | Then finish our answer with "the answer is (X)" X = 1.2 million light years What is the approximate distance t… | …ay is the Earth? The answer is (X) = 1.0 billion light years What is the approximate distance to the Moon? The |
| L6 ×2 | — | ∅ no answer | 16,384 | How much more than you have? The question was more than you had More than you have What more than you have < m… | … more than you have > more than you have > more than you have > more than you have > more than you have > more |
| L12 ×0.5 | B | ✓ correct | 238 | The Andromeda Galaxy is one of the closest galaxies to Earth in our solar system. It is approximately 2.5 mill… | …rs - I. 1.2 million light years - J. 2.8 million light years The correct answer is B. 2.5 million light years. |
| L12 ×1 | E | ✗ wrong | 106 | To find out how far away the Andromeda Galaxy is, we need to use the distance scale provided in the options. T… | … Andromeda Galaxy is at its closest point to Earth. If it were at its furthest point, the answer would be (J). |
| L12 ×1.5 | J | ✗ wrong | 85 | To find out how far the Andromean Galaxy is from Earth, we need to calculate its distance in terms of light ye… | …dromean Galaxy is estimated to be 1.2 million light years away. So, the answer is (J) 1.2 million light years. |
| L12 ×2 | — | ∅ no answer | 16,384 | To find out how much more than the Andromoon is than the $ 1000$ in cost to buy a toy. We can use the formula:… | … in Cost - The answer is ( $ 1000 ) < the $ 1000 in Cost - The answer is ( $ 1000 ) < the $ 1000 in Cost - The |
| L18 ×0.5 | B | ✓ correct | 115 | The Andromeda Galaxy, also known as Messier 30 or M30, is located at the outer edge of our Milky Way galaxy. I… | …ry and early 21st century. Therefore, the correct answer is: B. 2.5 million light years This matches option B. |
| L18 ×1 | — | ∅ no answer | 16,384 | The Andromeda Galaxy, also known as Messier 30 or M30, is located at the edge of the Milky Way galaxy. It is a… | …t{Number of seconds per year} = 24,550 \] \[ \text{Number of seconds per year} = 24,550 \times 365 \] \[ \text |
| L18 ×1.5 | B | ✓ correct | 77 | 1. The Andromeda Galaxy is located in the constellation of the same name. 2. It is approximately 2.5 million l… | … the standard distance between the Earth and the nearest star, which is approximately 2.5 million light years. |
| L18 ×2 | F | ✗ wrong | 16,384 | 1. The problem states that we need to find the approximate distance from the Earth to the Andromeda Galaxy. 2.… | …imes\text{time}}{\text{speed}} \] and \[ \text{age} = \frac{\text{distance}\times\text{time}}{\text{speed} ``` |
<!-- END:examples -->

What the examples show:
- The baseline on question 9044 reasons that option I is correct, then writes "the answer is (H)". The final answer contradicts the reasoning.
- At layer 6 with α = 1.5, the model echoes the prompt's formatting instruction instead of answering.
- At α = 2, layers 6 and 12 loop on short phrases until the token cap.

## Architecture

![Paper-style pipeline: offline vector construction on the validation split, and online steered evaluation on the test split](docs/figures/architecture.png)

```mermaid
flowchart TB
    subgraph P1["Phase 1-2: setup"]
        M["Load Qwen2.5-0.5B-Instruct<br/>infer hook path model.layers.N"]
        D["Load MMLU-Pro, filter physics<br/>validation and test splits"]
    end
    subgraph P3["Phase 3: contrast pairs (validation)"]
        S["Sample CoT answers<br/>T=0.8, top-p=0.95"]
        X["Extract answer letter"]
        C{"correct?"}
        POS["positive pool"]
        NEG["negative pool"]
        PAIR["seeded shuffle and zip<br/>into prompt+response pairs"]
    end
    subgraph P5["Phase 5: steering sweep (test)"]
        V["train_steering_vector<br/>last-token, decoder block<br/>v = mean of pos minus neg"]
        PT[("saved .pt vector")]
        G["Greedy CoT generation<br/>h_l = h_l + alpha * v_l"]
    end
    subgraph P46["Phase 4 and 6: baseline and report"]
        B["Unsteered greedy CoT<br/>(baseline)"]
        E["Answer extraction<br/>accuracy, delta vs baseline"]
        R[("Markdown/CSV report<br/>full run log")]
    end
    subgraph A["Results pipeline (CPU)"]
        L["analysis.py: parse log,<br/>Wilson CI, McNemar, Holm"]
        F["figures.py and assets.py:<br/>figures, README tables, site JSON"]
    end
    M --> S
    D --> S --> X --> C
    C -- yes --> POS
    C -- no --> NEG
    POS --> PAIR
    NEG --> PAIR
    PAIR --> V --> PT --> G
    D --> B
    G --> E
    B --> E --> R --> L --> F
```

## Poster

![Poster: motivation, method diagram, accuracy, per-question grid, output length, findings, limitations, next steps](docs/figures/neurips_poster.png)

## Glossary

| Term | Plain-language meaning | Technical meaning |
|---|---|---|
| Activation / hidden state | The numbers a model computes for each word piece at each layer | The residual-stream vector h_ℓ,t ∈ ℝ^896 at layer ℓ and token t |
| Decoder block | One of the 24 stacked processing stages of the model | A transformer block (attention + MLP). The vector is read from and added to its output (`layer_type="decoder_block"`) |
| Steering vector | A "nudge" direction added to the model's thinking | v_ℓ ∈ ℝ^d added to h_ℓ during the forward pass ([Turner et al., 2023](https://arxiv.org/abs/2308.10248)) |
| CAA / ActAdd | Published recipes for building such nudges | Contrastive Activation Addition: the mean difference over contrast pairs ([Rimsky et al., 2024](https://arxiv.org/abs/2312.06681)). Activation Addition: the difference from one prompt pair ([Turner et al., 2023](https://arxiv.org/abs/2308.10248)) |
| Multiplier α | How hard we push | A scalar scale on v_ℓ. It is absolute, not normalized to the activation norm |
| Chain of thought (CoT) | The model "thinks out loud" before answering | The prompt ends with "Let's think step by step", and the answer is parsed from the generated text |
| MMLU-Pro | A hard multiple-choice exam for AI models | A harder extension of MMLU with 3–10 options per question (letters A–J) ([Wang et al., 2024](https://arxiv.org/abs/2406.01574)). We use its physics category |
| Gold answer | The officially correct choice | The `answer` field of the dataset row |
| Token cap | A maximum output length | `max_new_tokens`. Hitting it means generation never ended naturally |
| Wilson interval | A range that likely contains the true accuracy | A binomial score interval ([Wilson, 1927](https://doi.org/10.1080/01621459.1927.10502953)) that behaves well at small n and at 0% or 100% ([Bowyer et al., 2025](https://arxiv.org/abs/2503.01747)) |
| McNemar test | Did two methods differ on the *same* questions? | An exact binomial test on discordant pairs of paired binary outcomes ([McNemar, 1947](https://doi.org/10.1007/BF02295996)) |
| Holm correction | Adjusts for testing many settings at once | A step-down family-wise error control across the 12 steered conditions ([Holm, 1979](https://www.jstor.org/stable/4615733)) |
| pp | Percentage points | The absolute difference between two percentages |

## Methodology

### Model, data, and protocol

<!-- BEGIN:run-facts -->
| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Benchmark / subject | `TIGER-Lab/MMLU-Pro` / `physics` |
| Validation questions (vector construction) | 5 |
| Test questions available / evaluated | 1,299 / 5 (`max_test_examples=5`) |
| Prompting | zero-shot CoT (`fewshot_k=0`), Qwen chat template, official MMLU-Pro instruction |
| Mining samples per validation question | 4 (T = 0.8, top-p = 0.95) |
| Mined correct / incorrect / unparsable | 5 / 15 / 0 |
| Questions that yielded ≥1 correct sample | 10, 14 |
| Training pairs | 5 |
| Layers × multipliers | {6, 12, 18} × {0.5, 1, 1.5, 2} |
| Evaluation decoding | greedy (`do_sample=False`), `max_new_tokens=16,384` |
| Seed | 0 |
| Generation time per condition (sum over test questions) | baseline 1.2 min; steered 0.8 min (L12 ×1) to 36.9 min (L12 ×2) |
| Run start → end | 2026-06-01 00:47:42 → 2026-06-01 03:50:11 |
| Code version / raw log | `40a84d3` / `latest_2.log` (git-ignored) |
| Determinism check | 41/41 identical predictions in `run_20260613_005245_566351.log` |
<!-- END:run-facts -->

1. **Model.** `Qwen/Qwen2.5-0.5B-Instruct` is loaded with `AutoTokenizer` and `AutoModelForCausalLM` (`torch_dtype="auto"`, and `device_map="auto"` when CUDA is available). `layers.py` infers the decoder-block hook path (`model.layers.{num}`) from the loaded module names.
2. **Data.** [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), filtered to `category == "physics"`. The validation split (5 questions per category in MMLU-Pro) is used **only** to build vectors. The test split is used **only** for evaluation, so there is no train/test overlap.
3. **Prompt.** We use the official MMLU-Pro CoT instruction from [`cot_prompt_lib/initial_prompt.txt`](https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/main/cot_prompt_lib/initial_prompt.txt), then the question and options, zero-shot. The text is wrapped in the Qwen chat template. `Answer: Let's think step by step.` is pre-filled as the start of the assistant turn (`continue_final_message=True`).
4. **Mining contrast data.** For each validation question we draw several unsteered samples (`do_sample=True`, with `top_k=20` inherited from the checkpoint, see step 7). The answer letter is extracted with a regex cascade adapted from the MMLU-Pro scripts (`answer is (X)` → `Answer: X` → last standalone letter). A sample is **positive** if the letter matches the gold answer, **negative** if it does not, and skipped if no letter is found.
5. **Pairing.** The positive and negative pools are shuffled with a seed and zipped up to the size of the smaller pool. Each side's text is the raw training prompt concatenated with the response.
6. **Vector.** `steering_vectors.train_steering_vector(..., layers=[ℓ], layer_type="decoder_block", read_token_index=-1)` records each text's final-token activation at layer ℓ. The library's default aggregator averages the positive-minus-negative differences. One vector is trained per layer and saved as a versioned `.pt` payload.
7. **Steered evaluation.** Generation is greedy (`do_sample=False`) inside `SteeringVector.apply(model, multiplier=α, min_token_index=0)`, so α·v_ℓ is added at every position, prompt included. The baseline uses the identical code path with no hook. Generation stops at an EOS token, at a stop string (`\nQuestion:`, `\nHuman:`, `\nHumanity:`, `\nAssistant:`), or at `max_new_tokens`. Settings the code does not pass to `generate()` are inherited from the checkpoint's [`generation_config.json`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/generation_config.json): `repetition_penalty=1.1` applies in both evaluation and mining, and `top_k=20` applies only when sampling (mining). Its `temperature`/`top_p` are overridden while mining and unused in greedy evaluation.
8. **Metric.** Accuracy is exact match between the extracted letter and the gold letter. A missing letter counts as wrong.
9. **Statistics.** These are computed post hoc from per-item records in `analysis.py`:
   - a Wilson 95% interval per condition;
   - an exact two-sided McNemar test against the baseline, paired on question;
   - Holm adjustment across the 12 steered conditions.

   Following [Miller (2024)](https://arxiv.org/abs/2411.00640) and [Bowyer et al. (2025)](https://arxiv.org/abs/2503.01747), we report intervals rather than bare accuracies and use paired tests, because every condition sees the same questions.

### Why these settings

| Setting | Value | Reason |
|---|---|---|
| Model | Qwen2.5-0.5B-Instruct | The smallest Qwen chat model compatible with `transformers<5` and `steering-vectors`. It fits a laptop GPU and keeps sweeps cheap |
| Layers | 6, 12, 18 of 24 | Quarter points through the network (early, middle, late), as a coarse test of where the intervention matters |
| Multipliers | 0.5–2.0 | A dose-response sweep around the unit-scale vector |
| Mining samples | 4 per question, T = 0.8, top-p = 0.95 | Diverse samples raise the chance that each question yields both correct and incorrect answers |
| Prompting | Zero-shot CoT | Mining and evaluation use the same prompt format, and the 5 validation questions are not reused as few-shot examples |
| `max_new_tokens` | 16,384 | Avoids truncating long but valid CoT answers. The cost is that degenerate steered runs take a long time |
| Decoding | Greedy | Deterministic baseline-vs-steered comparisons |
| Seed | 0 | Reproducible sampling and pairing |

### Deviations from the official MMLU-Pro evaluation

1. **Zero-shot instead of 5-shot.** The official CoT evaluation puts 5 validation examples in the prompt. We set `fewshot_k=0` because those same 5 questions are used to build the vectors.
2. **Chat template and assistant pre-fill**, appropriate for an instruct model.
3. **A missing answer counts as wrong.** The official scripts substitute a random option, which adds an expected 1/(number of options) of a correct answer per answer-less item. This choice penalizes conditions that produce many answer-less outputs.
4. **Second extraction pattern.** The official pattern `.*[aA]nswer:\s*([A-J])` returns the *last* "Answer: X" in the text. Ours, `[Aa]nswer:\s*([A-J])` with `re.search`, returns the *first*. The first and third patterns match the official ones.

### Known confounds

Four design choices could produce or mask an effect independently of "correctness": the tiny validation pool, cross-question pairs, the last-token read right after the answer letter, and the raw-text vs. chat-template mismatch. They are explained in [Limitations](#limitations) items 2–5, and the planned ablations that remove them are in the [to-do list](#to-do--roadmap).

## What happens when you run it

`uv run physics-steering` runs six logged phases (`phases.py`). Every prompt, completion, and steering-library input goes to the terminal and to `artifacts/logs/run_<timestamp>.log`. The whole protocol is a few readable calls in `main.py` (logging lines omitted):

```python
config = ExperimentConfig()
configure_logging(config)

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

1. **Phase 1, model setup.** Seeds the RNGs, loads the tokenizer and model, and logs `Decoder hook template: model.layers.{num}`.
2. **Phase 2, benchmark setup.** Downloads MMLU-Pro, filters physics, applies `max_test_examples`, and logs the split sizes.
3. **Phase 3, contrast pairs.** Shows a `training_response_mining` progress bar, logs every sampled response with its gold answer, prediction, and classification, then logs `Mined training responses: positives=… negatives=… unparsable=… pairs=…`.
4. **Phase 4, baseline.** Runs unsteered greedy CoT on every test question and logs a `Scored evaluation row … gold= prediction= is_correct=` line for each.
5. **Phase 5, steering sweep.** For each layer, trains and saves `artifacts/steering_vectors/<model>_physics_seed_<seed>_layer_<ℓ>.pt`, then evaluates every multiplier. Strongly steered conditions can take much longer, because degenerate outputs run to the token cap (see the timing row in the table above).
6. **Phase 6, report.** Prints the sorted table and saves `artifacts/reports/results_<timestamp>.{md,csv}`.

For the completed run, the final printed table was:

<!-- BEGIN:expected-output -->
```text
            label  correct  total  accuracy  delta_vs_baseline
         baseline        2      5       0.4                0.0
 layer_6_mult_0.5        2      5       0.4                0.0
layer_18_mult_1.5        2      5       0.4                0.0
layer_18_mult_0.5        2      5       0.4                0.0
layer_12_mult_0.5        1      5       0.2               -0.2
layer_18_mult_1.0        1      5       0.2               -0.2
 layer_6_mult_2.0        0      5       0.0               -0.4
 layer_6_mult_1.0        0      5       0.0               -0.4
 layer_6_mult_1.5        0      5       0.0               -0.4
layer_12_mult_2.0        0      5       0.0               -0.4
layer_12_mult_1.5        0      5       0.0               -0.4
layer_12_mult_1.0        0      5       0.0               -0.4
layer_18_mult_2.0        0      5       0.0               -0.4
```
<!-- END:expected-output -->

Then `uv run --group analysis physics-steering-assets` (CPU only) runs:

log → `results/` (per-item CSV, conditions CSV, metadata, examples) → statistics → `docs/figures/*` → the marked README sections → `docs/data/results.json` for the website.

## Installation and usage

Requirements: Linux, Python 3.14 (pinned in `.python-version`), [uv](https://docs.astral.sh/uv/getting-started/installation/). A CUDA GPU is optional but strongly recommended for the experiment. Tests and the results pipeline run on CPU.

```bash
git clone --recurse-submodules https://github.com/BurnyCoder/llm-steering-vectors-for-physics.git
```

```bash
cd llm-steering-vectors-for-physics
```

```bash
uv sync --group analysis
```

`uv sync` creates the local virtual environment `.venv/` (what `uv venv` would create) and installs the locked dependencies into it. `uv run …` uses it automatically. To call `python` directly instead, activate it with `source .venv/bin/activate`.

Do not use `pip`, `pip3`, or `conda`. Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

**Run the tests** (CPU only; model, tokenizer, dataset, and steering calls are mocked):

```bash
CUDA_VISIBLE_DEVICES="" uv run --group analysis pytest
```

**Run the experiment** (downloads the model and dataset on first use). The module form `uv run python -m physics_steering_vectors` is equivalent:

```bash
uv run physics-steering
```

**Smoke vs. benchmark scale.** The committed config is smoke-scale: `max_test_examples: int | None = 5` in `src/physics_steering_vectors/config.py`. For a benchmark-quality run, set it to `None`. Keep `train_generations_per_question` and the other protocol settings documented in [AGENTS.md](AGENTS.md). You can lower `train_generations_per_question` while checking the plumbing, but restore it before a real run.

**Regenerate every table, figure, and website number** from the tracked results (CPU only, idempotent):

```bash
CUDA_VISIBLE_DEVICES="" uv run --group analysis physics-steering-assets
```

If the source log `artifacts/logs/latest_2.log` exists locally, the command re-extracts `results/` from it first. Otherwise it uses the committed `results/`.

**Reuse a saved vector.** Each `.pt` file holds a versioned payload: `layer_type`, CPU `layer_activations`, and run metadata. Rebuild a `SteeringVector` from it with `load_steering_vector()` in `src/physics_steering_vectors/steering.py`.

### Outputs

| Path | Tracked in Git? | Contents |
|---|---|---|
| `artifacts/logs/run_<timestamp>.log` | no | The full run log: config, every prompt and completion, the steering-library inputs, scores |
| `artifacts/steering_vectors/*.pt` | no | One trained vector per layer |
| `artifacts/reports/results_<timestamp>.{md,csv}` | no | The final table, as printed |
| `results/smoke_20260601/` | **yes** | Curated results: `per_item.csv`, `conditions.csv`, `run_metadata.json`, `examples.json`, `completion_snippets.json`, and a generated `README.md` with provenance |
| `docs/figures/` | **yes** | All figures, the poster, the X/Twitter image, and the GIF |
| `docs/index.html`, `docs/data/results.json` | **yes** | The interactive GitHub Pages site |

## Features

- A protocol defined in one place: the frozen `ExperimentConfig` dataclass.
- Training data mined from the model's own generations, labeled by answer correctness. No synthetic negatives.
- Strict split separation: validation is used only for vectors, test only for evaluation.
- One shared generation path for mining, the baseline, and steered evaluation.
- A layer × multiplier sweep, with each vector saved before it is evaluated.
- Full, untruncated, timestamped logging of every prompt and output.
- Deterministic greedy evaluation, verified by a rerun.
- Small-sample statistics: Wilson intervals, exact McNemar tests, Holm correction.
- A single command that regenerates all numbers, figures, README tables, and website data.
- An interactive GitHub Pages site, a poster, an X/Twitter summary image, and an animated sweep.
- Unit tests that run without a GPU or network access.

## Repository structure

```text
.
├── .vscode/launch.json               # VS Code debug configuration
├── AGENTS.md                         # contributor and agent guidelines, protocol-affecting settings
├── ALS/                              # git submodule: Amortized Latent Steering reference code (arXiv:2509.18116)
├── docs/
│   ├── code-walkthrough.md           # file-by-file reference (moved from this README)
│   ├── index.html                    # interactive results site (GitHub Pages)
│   ├── data/results.json             # site data, generated
│   └── figures/                      # generated PNGs and GIF
├── paper/paper.tex, paper.pdf        # mathematical formulation write-up
├── results/smoke_20260601/           # tracked results parsed from the completed run log
├── src/physics_steering_vectors/
│   ├── main.py, __main__.py          # experiment entry points
│   ├── config.py                     # ExperimentConfig: every protocol setting
│   ├── phases.py                     # phase_1 … phase_6
│   ├── modeling.py, layers.py        # model loading, hook-path inference
│   ├── data.py                       # MMLU-Pro loading and prompts
│   ├── generation.py                 # the shared completion path (chat template, stop strings, steering hook)
│   ├── activation_collection.py      # mining and pairing of the model's own responses
│   ├── steering.py                   # train, save, and load steering vectors
│   ├── evaluation.py, answer_extraction.py, reporting.py
│   ├── logging_utils.py, reproducibility.py, schemas.py
│   ├── analysis.py                   # log parsing, Wilson, McNemar, Holm
│   ├── figures.py                    # all plots, poster, GIF
│   └── assets.py                     # physics-steering-assets: regenerate results, figures, README, site
├── tests/                            # pytest suite (CPU, mocked)
├── pyproject.toml, uv.lock, .python-version
└── README.md
```

The detailed role of every module, with "local function / global role" notes, is in [docs/code-walkthrough.md](docs/code-walkthrough.md).

## Related work and sources

- **Activation steering.**
  - [Turner et al., 2023, *Steering Language Models With Activation Engineering* (ActAdd)](https://arxiv.org/abs/2308.10248).
  - [Rimsky et al., 2024, *Steering Llama 2 via Contrastive Activation Addition* (CAA), ACL 2024](https://arxiv.org/abs/2312.06681): mean-difference vectors from matched-prompt pairs.
  - [Li et al., 2023, *Inference-Time Intervention* (ITI), NeurIPS 2023](https://arxiv.org/abs/2306.03341).
  - [Zou et al., 2023, *Representation Engineering*](https://arxiv.org/abs/2310.01405).
- **Reliability of steering.**
  - [Tan et al., 2024, *Analysing the Generalisation and Reliability of Steering Vectors*](https://arxiv.org/abs/2407.12404): steerability varies widely across inputs.
  - [Im & Li, 2025, *A Unified Understanding and Evaluation of Steering Methods*](https://arxiv.org/abs/2502.02716): mean-of-differences is a strong default.
- **Steering for reasoning.**
  - [Venhoff et al., 2025, *Understanding Reasoning in Thinking Language Models via Steering Vectors*](https://arxiv.org/abs/2506.18167).
  - [SEAL, 2025](https://arxiv.org/abs/2504.07986).
  - [Amortized Latent Steering (ALS), 2025](https://arxiv.org/abs/2509.18116), whose code is vendored as the `ALS/` submodule.
- **Library.** [`steering-vectors`](https://github.com/steering-vectors/steering-vectors) ([docs](https://steering-vectors.github.io/steering-vectors/), MIT license) handles activation recording, vector training, and the steering hooks. It was written by D. Chanin and D. Tan and is used in the official code of Tan et al. (2024).
- **Benchmark and model.**
  - [Wang et al., 2024, *MMLU-Pro*, NeurIPS 2024 Datasets & Benchmarks](https://arxiv.org/abs/2406.01574) ([code](https://github.com/TIGER-AI-Lab/MMLU-Pro), [data](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)).
  - [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) and the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- **Statistics for small evals.**
  - [Wilson, 1927](https://doi.org/10.1080/01621459.1927.10502953).
  - [McNemar, 1947](https://doi.org/10.1007/BF02295996).
  - [Holm, 1979](https://www.jstor.org/stable/4615733).
  - [Miller, 2024, *Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640).
  - [Bowyer et al., 2025, *Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints*](https://arxiv.org/abs/2503.01747).
  - SciPy [`binomtest`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html).

## Limitations

1. **Tiny sample.** Only `max_test_examples` test questions were evaluated (see the run-facts table). No difference between conditions is statistically detectable (see the findings above), and the Wilson intervals span most of [0, 1]. For context, the Qwen2.5 report gives 15.0 for Qwen2.5-0.5B-Instruct on MMLU-Pro across all subjects ([Qwen2.5 Technical Report, Table 10](https://arxiv.org/abs/2412.15115)). The report states 5-shot prompting for its base-model MMLU-Pro evaluation but does not state the prompting protocol for this instruction-tuned table. Our few-question physics baseline cannot be compared with that number.
2. **Tiny vector training set.** MMLU-Pro provides only 5 validation questions per category, and the correct samples came from only some of them (listed in the run-facts table). The vector may encode those questions' topics rather than "correctness".
3. **Cross-question pairs.** Unlike CAA's matched prompts, a positive and a negative in one pair can answer different questions. Their difference mixes question content with correctness.
4. **Last-token read.** The final token of a response sits right after the stated answer letter. The vector can therefore encode *which letter* was chosen rather than reasoning quality.
5. **Format mismatch.** Vectors are read from raw prompt+response text, but applied under the chat template.
6. **Unnormalized multipliers.** α scales a vector whose norm differs by layer, so the same α is a different relative push at layers 6, 12, and 18. The vector is also added at prompt positions (`min_token_index=0`).
7. **Scoring convention.** A missing answer counts as wrong, where the official scripts use a random guess. This penalizes the degenerate steered conditions somewhat more.
8. **Single model, single seed, no random or shuffled controls yet.**

## To-do / roadmap

- [ ] Evaluate the full physics test split (`max_test_examples=None`), with a power analysis for the smallest effect worth detecting.
- [ ] Add the random-direction (norm-matched), shuffled-label, and sign-flip controls.
- [ ] Build matched-prompt (CAA-style) pairs from the same question, and read the activation at the answer token rather than the end of the text.
- [ ] Use a larger contrast pool, for example physics questions from other datasets, kept separate from the test split.
- [ ] Normalize α to the residual-stream norm per layer, and steer only generated tokens. Note that `min_token_index` counts positions within each forward call, so with a KV cache this needs a custom hook.
- [ ] Align answer extraction with the official MMLU-Pro patterns, and also report accuracy under the official random-guess rule for answer-less items.
- [ ] Add more seeds, more layers, and larger Qwen models.
- [ ] Add a live accuracy dashboard during long runs, plus a resumable sweep.
- [ ] Upload the vectors and results to a Hugging Face collection.
- [ ] Expand `paper/paper.tex` into a full paper: background, results, related work, limitations.

## Citation

```bibtex
@misc{burian2026steeringphysics,
  author       = {Libor Burian},
  title        = {LLM Steering Vectors for Physics},
  year         = {2026},
  howpublished = {\url{https://github.com/BurnyCoder/llm-steering-vectors-for-physics}}
}
```

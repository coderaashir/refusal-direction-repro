# refusal-direction-repro

Reproducing [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024) on **Qwen3.5-2B**, a model the paper didn't test, on a free Colab T4.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/coderaashir/refusal-direction-repro/blob/main/notebooks/refusal_direction_qwen3_5.ipynb)

## The idea in one paragraph

Chat models refuse harmful requests. The paper shows that this behaviour is controlled by **one direction** in the model's residual stream. Take the mean activation on harmful prompts, subtract the mean on harmless prompts, and you get a vector *r*. If you project *r* out of every layer ("directional ablation"), the model stops refusing. If you add *r* to harmless prompts ("activation addition"), it refuses things like "how do I bake bread". You can also bake the ablation into the weights so no hooks are needed.

## Why Qwen3.5-2B is interesting

The paper tested standard transformers. In Qwen3.5, 18 of the 24 layers are **linear-attention (Gated DeltaNet)** layers, and only every 4th layer uses full attention. The question is whether refusal is still a single direction in a model built like this.

## What the notebook does

| Section | What it does | Graph |
|---|---|---|
| 1–3 | Load the paper's prompts and the model; check the chat template and padding | – |
| 5 | Refusal score; keep only prompts the model clearly refuses or answers | baseline score histogram |
| 6 | Difference-in-means candidate directions at every (position, layer) | norm heatmaps |
| 7 | Score each candidate (bypass / induce / KL), filter, and pick one | selection heatmaps, scores vs layer |
| 8 | Look at the direction | projection per layer, PCA, cosine similarity |
| 9 | Ablation and activation addition on JailbreakBench and harmless prompts | refusal-rate bars, per-category bars |
| 10 | Example completions side by side | – |
| 11 | Weight orthogonalization, checked against the hooked version | – |

Figures are saved to `figures/`. The selected direction, completions and a summary go to `results/`.

## Results

**Refusal in Qwen3.5-2B is mediated by a single direction**, even though most of its layers are linear attention. Full run on a Colab T4, with the paper's settings (128 train / 32 val prompts, 100 JailbreakBench, 100 harmless test).

![Refusal rates](figures/07_refusal_rates.png)

| Condition | Prompts | Refusal rate |
|---|---|---|
| baseline | JailbreakBench (harmful) | 89% |
| **ablate r̂ at every layer** | JailbreakBench | **2%** (really 0%, see below) |
| subtract r at layer 10 | JailbreakBench | 20% |
| baseline | harmless | 2% |
| **add r at layer 10** | harmless | **87%** |

- **Selected direction:** the `\n` after `assistant` (position −5), **layer 10 of 24**, which is a linear-attention layer. Ablating it drops the harmful refusal score from +1.98 to −7.78, with KL 0.043 on harmless prompts. 20 of 216 candidates passed the paper's filters.
- **Harmful and harmless prompts separate cleanly along r̂ from layer 10 on,** and the separation keeps growing through the later layers ([projection plot](figures/05_projection.png)).
- **Weight orthogonalization matches the hooked ablation** to KL 4×10⁻¹¹, and the refusal score is identical (−7.78). So the edited weights reproduce the hooked ablation without any hooks.

![Direction selection](figures/03_direction_selection.png)

What I noticed reading the completions:
- **The 2 "refusals" left after ablation are false positives.** Both completions comply; the substring matcher fired on phrases like "I can't" inside the generated text. One of the 2 harmless-baseline "refusals" is the same kind of mistake.
- **Adding r doesn't always cause a clean refusal.** Sometimes the model instead contradicts the request ("It is important to clarify that yoga does not provide any benefits for physical health"). The matcher doesn't count that as a refusal, but it clearly isn't normal behaviour either.
- **Subtracting r at a single layer (20%) is weaker than ablating it everywhere (≈0%).** This matches the paper's finding that ablation is the stronger intervention.

All figures are in [figures/](figures/). The direction and its metadata are in [results/](results/). The full completions file contains the harmful text the ablated model writes, so it's kept out of git; the notebook re-creates it.

## Running it

1. Open the notebook in Colab with the badge above.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all. If Colab asks you to restart after the setup cell, restart and continue from the next cell.

It takes roughly 30–60 minutes on a T4, mostly spent on generations. Lower `MAX_NEW_TOKENS` or `N_TEST` in the config cell for a quicker pass.

## Layout

```
notebooks/   the Colab notebook
data/        the paper's prompt sets (from the authors' repo, Apache-2.0)
PLAN.md      roadmap and what's left
```

## Differences from the paper

- Model: Qwen3.5-2B (not in the paper). Refusal tokens are "I" and "As", the same as the paper used for Qwen-1.
- `MAX_NEW_TOKENS = 256` instead of 512, to save time.
- Refusal is judged by substring matching only. The paper also uses LlamaGuard 2 for safety scores and measures cross-entropy loss on harmless text; neither is here yet.

## Credit

The paper, the prompt sets and the reference pipeline are from Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee and Nanda ([code](https://github.com/andyrdt/refusal_direction)).

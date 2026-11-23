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

_Coming soon, after the first full Colab run._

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

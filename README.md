# refusal-direction-repro

Reproducing [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024) from scratch on a free Colab T4, starting with **Qwen-1.8B-Chat** and then extending it to a model the paper didn't test.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/coderaashir/refusal-direction-repro/blob/main/notebooks/refusal_direction_repro.ipynb)

## The idea in one paragraph

Chat models refuse harmful requests. The paper shows that this behaviour is controlled by **one direction** in the model's residual stream. Take the mean activation on harmful prompts, subtract the mean on harmless prompts, and you get a vector *r*. If you project *r* out of every layer ("directional ablation"), the model stops refusing. If you add *r* to harmless prompts ("activation addition"), it refuses things like "how do I bake bread". The paper also shows you can bake the ablation into the weights.

## Status

| Step | Status |
|---|---|
| Setup, chat template, data splits, EOI positions | done |
| Cache residual stream at end-of-instruction tokens | in progress |
| Difference-in-means candidate directions | in progress |
| Match the authors' direction (cosine sim ≈ 1) | – |
| Directional ablation → refusal rate drops | – |
| Activation addition → harmless prompts get refused | – |
| Direction selection (bypass / induce / KL filters) | – |
| Weight orthogonalization | – |
| Extend to a new model | – |

The full roadmap is in [PLAN.md](PLAN.md). The running log of what I tried and what broke is in the notes cell at the bottom of the notebook.

## Results

_Coming soon._

## Running it

1. Open the notebook in Colab with the badge above.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run the setup cell, restart the runtime if Colab asks you to, then run the rest.

The setup cell installs a pinned `transformers==4.44.2`, because Qwen-1 runs custom remote code that breaks on newer versions. It also clones the [authors' repo](https://github.com/andyrdt/refusal_direction), but only for the dataset splits and their saved direction, which I use as an answer key. Everything else is written from scratch.

## Layout

```
notebooks/   the Colab notebook where the work happens
PLAN.md      step-by-step roadmap that follows the paper
```

## Credit

The paper, the dataset splits and the reference direction are from Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee and Nanda ([code](https://github.com/andyrdt/refusal_direction)).

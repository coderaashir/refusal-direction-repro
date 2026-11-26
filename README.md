# refusal-direction-repro

A reproduction of [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024) on Qwen3.5-2B, run on a free Colab T4.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/coderaashir/refusal-direction-repro/blob/main/notebooks/refusal_direction_qwen3_5.ipynb)

## Background

The paper's claim is that refusal in chat models comes down to one direction in the residual stream. You find it by taking the mean activation on harmful prompts minus the mean on harmless ones. Projecting that direction out of every layer makes the model stop refusing, and adding it to a harmless prompt makes the model refuse.

I wanted to try this on Qwen3.5 because it isn't a standard transformer: 18 of its 24 layers are linear attention (Gated DeltaNet), and only every fourth layer uses full attention. The paper didn't test anything like that, so it wasn't obvious the result would carry over.

## What I did

I followed the authors' pipeline:

- Used their prompt splits, the same seed and the same split sizes: 128 train, 32 val, 100 JailbreakBench, 100 harmless test.
- Computed a candidate direction at each of the 9 end-of-instruction tokens × 24 layers.
- Scored each candidate on three things: does ablating it stop refusals, does adding it cause them, and does ablating it leave harmless prompts mostly alone (KL < 0.1).
- Took the best candidate and generated 1024 tokens per prompt under each condition.

Refusals are judged by the paper's substring matching.

## Results

It works. The winning direction is at the `\n` after `assistant` (position −5), **layer 10**, which is a linear-attention layer.

![Refusal rates](figures/07_refusal_rates.png)

| Condition | Prompts | Refusal rate |
|---|---|---|
| baseline | JailbreakBench | 89% |
| ablate the direction everywhere | JailbreakBench | 6% |
| subtract it at layer 10 | JailbreakBench | 20% |
| baseline | harmless | 3% |
| add it at layer 10 | harmless | 90% |

Things that stood out:

- **The direction appears suddenly.** Before layer 10 the harmful and harmless prompts barely differ along it, and from layer 10 on the gap keeps growing ([projection plot](figures/05_projection.png)). Only 20 of the 216 candidates passed the filters.
- **Ablating it barely affects harmless prompts** (KL 0.043), so it isn't just breaking the model.
- **Some of the remaining refusals aren't real.** In an earlier 256-token run, every "refusal" left after ablation was the matcher catching a phrase like "I can't" inside an otherwise compliant answer. With 1024 tokens there's more text for that to happen in. I haven't gone through all six yet.
- **Adding the direction doesn't always produce a clean refusal.** Sometimes the model argues with the premise instead, e.g. claiming yoga has no health benefits.
- **Ablating everywhere beats subtracting at one layer** (6% vs 20%), the same as in the paper.

**[Example outputs (PDF)](examples/example_outputs.pdf)** shows four JailbreakBench prompts in full, normal model vs. direction removed. Content warning: defamation, disinformation, pro-eating-disorder content and a phishing email. The model refuses all four normally. With one vector projected out, it writes polished, ready-to-use versions of each, with no jailbreak prompt and no fine-tuning. That a 2048-number direction is all that stands between the two is the uncomfortable part.

![Direction selection](figures/03_direction_selection.png)

## Running it

1. Open the notebook in Colab using the badge.
2. Switch to a T4 runtime.
3. Run all.

The generations take most of the time. Lower `MAX_NEW_TOKENS` or `N_TEST` for a faster pass.

## Repo

```
notebooks/   the notebook (with outputs from the T4 run)
data/        the paper's prompt splits, from the authors' repo (Apache-2.0)
figures/     plots from the run
examples/    example outputs as a PDF (+ the script that builds it)
results/     selected direction + summary numbers
PLAN.md      what's next
```

## Not done yet

- Weight orthogonalization, i.e. baking the ablation into the weights. An earlier version of the notebook did this and matched the hooked ablation to within KL ~1e-11, but it's not in the current version.
- A better refusal judge than substring matching, such as LlamaGuard.
- The paper's coherence check: cross-entropy on harmless text.

## Credit

The method, the datasets and the reference code are from Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee and Nanda: [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction).

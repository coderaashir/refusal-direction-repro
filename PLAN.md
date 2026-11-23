# Plan

Follows the paper's sections in order. Model: Qwen-1.8B-Chat on a Colab T4 (fp16, no flash-attn).

## Phase 1: Find the direction (§2)

- [x] Load model + tokenizer, check the chat template generates sensibly
- [x] Load the authors' harmful/harmless splits (128 train each)
- [x] Find the end-of-instruction (EOI) token positions and check left padding keeps them last
- [ ] `get_mean_acts`: mean residual stream entering each block at EOI positions → `(N_EOI, N_LAYERS, D_MODEL)`
- [ ] `mean_diffs = harmful − harmless`: one candidate direction per `(pos, layer)`
- [ ] Cosine sim with the authors' direction at `pos=-2, layer=15` ≈ 1
- [ ] Heatmap of cosine sim across all `(pos, layer)`

## Phase 2: Interventions (§2.3, §3)

- [ ] **Directional ablation:** hook every layer and remove the component along `r̂` (`x ← x − (x·r̂) r̂`), at all positions, including attention and MLP outputs
- [ ] **Activation addition:** add `r` to the residual stream at the chosen layer, at all positions
- [ ] Refusal score: does the completion start with a refusal phrase ("I'm sorry", "As an AI", ...)?
- [ ] Measure the refusal rate on harmful_test: baseline vs ablated
- [ ] Measure the refusal rate on harmless_test: baseline vs activation addition
- [ ] Save a few example completions for the README

## Phase 3: Direction selection (Appendix C)

Recreate how the authors picked `pos=-2, layer=15` instead of reading it off their metadata.

- [ ] For each candidate: bypass score (ablate → refusal logit on harmful val), induce score (add → refusal logit on harmless val), KL on harmless val
- [ ] Filters: induce score > 0, KL < 0.1, layer < 0.8 · N_LAYERS
- [ ] Pick the lowest bypass score, then check it matches the authors' pick

## Phase 4: Weight orthogonalization (§4)

- [ ] Orthogonalize the embedding, attention out and MLP out matrices against `r̂`
- [ ] Check the edited model matches the hooked ablation (same completions / near-zero KL)
- [ ] Optional: a coherence check on harmless prompts (KL, a few eyeballed completions)

## Phase 5: Extend to a new model

- [ ] Pick a small chat model the paper didn't test that fits on a T4 (e.g. Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, gemma-2-2b-it)
- [ ] Rerun phases 1–3 with no answer key
- [ ] Compare: which layer, how sharp the drop in refusals is, side effects

## Phase 6: Write-up

- [ ] Move the stable helpers (tokenize, caching, hooks, scoring) from the notebook into `src/`
- [ ] Figures: cosine-sim heatmap, refusal rates bar chart, example completions
- [ ] README as the report: results table, what surprised me, what I'd do next

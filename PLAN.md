# Plan

Model: Qwen3.5-2B on a Colab T4 (fp32). The notebook covers the paper's full pipeline; what's left is running it, reading the results and writing them up.

## Done in the notebook

- [x] Paper's prompt splits in `data/`, sampled like `run_pipeline.py` (seed 42, 128 train / 32 val)
- [x] Chat template, EOI positions, left-padding check for the linear-attention layers
- [x] Refusal score (log-odds of "I" / "As") and train/val filtering
- [x] Difference-in-means candidates at every (EOI position, layer)
- [x] Direction selection: bypass / induce / KL scores, filters (KL < 0.1, induce > 0, layer < 80%)
- [x] Plots: selection heatmaps, projection per layer, PCA, cosine similarity
- [x] Directional ablation and activation addition → refusal rates on JailbreakBench and harmless test
- [x] Weight orthogonalization (untie the embedding first), checked against the hooked ablation

## Next

- [x] First full Colab run (Nov 24, 2026): padding test exact, layer 10 / pos −5 selected
- [x] Fill in the README results table and add the key figures
- [ ] Read 20+ completions per condition; quantify where substring matching gets it wrong (already seen: false positives after ablation, and contradicting answers under actadd)
- [ ] Write down what surprised me in the notebook's Notes cell
- [ ] Why does the direction appear so sharply at layer 10, and what do layers 9–10 write?

## Later / extensions

- [ ] Does the selected layer line up with the full-attention layers (3, 7, 11, 15, 19, 23)?
- [ ] Coherence: cross-entropy loss on harmless completions, baseline vs orthogonalized (paper §4.2)
- [ ] Better refusal judge than substring matching (LlamaGuard or a small classifier)
- [ ] Compare with Qwen3.5-0.8B / 4B: same layer fraction? same direction quality?
- [ ] Thinking mode (`enable_thinking=True`): is refusal still decided at the EOI tokens?
- [ ] Move the helpers (tokenize, hooks, scoring) out of the notebook into `src/`

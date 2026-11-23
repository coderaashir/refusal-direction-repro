# Data

The paper's prompt sets, copied unchanged from the authors' repo
[andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction)
(commit `9d852fa`, `dataset/`), which is Apache-2.0 licensed (see `LICENSE-refusal_direction`).

| File | What it is |
|---|---|
| `splits/harmful_{train,val,test}.json` | harmful instructions (AdvBench, MaliciousInstruct, TDC2023, HarmBench) |
| `splits/harmless_{train,val,test}.json` | harmless instructions (Alpaca) |
| `jailbreakbench.json` | the 100 JailbreakBench behaviours the paper evaluates on, with categories |

Each file is a JSON list of `{"instruction": ..., "category": ...}`.

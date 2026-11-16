# LoRA (v5.x) experiments — results and verdict

All numbers: 129 public dev tasks, local harness (subprocess sandbox, llama.cpp
server on an RTX 4070, 20-minute per-task cap). "Train" = the 21 tasks whose
trajectories were in the SFT set; "held-out" = the other 108.

| Run | Model / serving | Resolved | Train (21) | Held-out (108) | Harness errors | Median tool calls | Wall time |
|---|---|---|---|---|---|---|---|
| v3 (thinking on) | base, Q4_0 | 13 | 13 | 0 | 23 | 14 | 4.5 h |
| v3, thinking off | base, Q4_0 | 11 | 11 | 0 | 23 | 20 | 2.9 h |
| v3, thinking off | base, Q8_0 | 14 | 12 | 2 | 12 | 16 | 2.9 h |
| v3 shipped (thinking on) | Kaggle W4A16 QAT, dequantized, Q8_0 | **15** | | | 19 | 15 | 5.0 h |
| v5.1 adapter | merged, Q8_0 | 10 | 9 | 1* | 93 | 48 | 10.8 h |
| v5.2 adapter | merged, Q8_0 | 10 | 7 | 3** | 65 | 21 | 5.5 h |

\* fastapi_14077 passes with an empty patch (free task).
\*\* fastapi_14077 (free), rich_3894 (also solved by the Q8 base), rich_2725 (new).

## What the adapters were

Rejection-sampling SFT: every resolved trajectory from the v1–v3 dev runs plus two
temperature-0.8 passes (58 examples / 21 tasks; 42 fit the 10,240-token cap), rendered
with the model's own chat template, loss on model-generated spans only, QLoRA rank 16
on a 12 GB GPU (per-layer embedding table offloaded to CPU, chunked vocab projection).

- **v5**: trained with assistant commentary in the history. Gemma 4's template closes the
  turn after text that follows a tool response, a pattern never seen in training, so the
  adapter emitted end-of-text after the first tool result (0/129).
- **v5.1**: commentary stripped from tool-calling turns (prompt = exact prefix of the
  training rendering). Fixed the turn bug; but with no reasoning channel and no
  error-recovery examples, it repeats a failing command verbatim when stuck.
- **v5.2**: same recipe on the dequantized Kaggle W4A16 QAT weights. Fewer loops, faster,
  still below the base.

## Serving lessons (local evaluation)

- Never evaluate a merged adapter at Q4_0: block-wise 4-bit rounding is the size of the
  LoRA delta and erased it (v5.1 looped 302× on one command at Q4, answered correctly at Q8
  and natively). Q8_0 reproduces the native adapter's choices.
- Q8 vs Q4 matters for the plain model too (+3 tasks, half the harness errors).
- llama.cpp runtime `--lora` on a Q4_0 base corrupted tool arguments; merge instead.
- Adapter model clients use `MODEL_PROXY_URL`, not `models.yaml`.

## Verdict

Do not ship an adapter from this recipe. The shipped agent stays the v3 prompt; the
leaderboard lever is the base model (31B variant in `variants/agent_31b`). If adapters are
revisited: add error-recovery trajectories, keep thinking on at inference, cap tasks at
5 minutes, and collect far more than 42 trajectories.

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

## Kaggle-faithful runs (Nov 16–17)

`training/run_kaggle_eval.sh`: Kaggle's history compaction (threshold 14,336 tokens) and the
submission's 5-minute cap, served from the Kaggle W4A16 weights (dequantized, Q8_0).

| Agent | Thinking | Resolved | Errors | Library modules overwritten by write_file | Kaggle public |
|---|---|---|---|---|---|
| v3 thinking-off zip | off | 7 | | 73 tasks (49 truncated patches) | 0.03 |
| no-write_file (`variants/agent_e4b_nowf`) | off | **13** (repeat: 16) | 6 | 0 | 0.05 |
| no-write_file (`variants/agent_e4b_nowf_think`) | on (2048) | **15** | 26 | 0 | **0.08** |
| no-write_file + line-number edit fallback (`variants/agent_e4b_lines`) | off | 8 | 6 | 3 truncated (Python heredoc) | not submitted |
| no-write_file + py_compile check (`variants/agent_e4b_compile`) | off | **17** | 3 | 0 | |
| safe-edit skill script replaces edit_file (`variants/agent_e4b_skill`) | on (2048) | 12 | | 0 | not submitted (~1,100 malformed skill calls) |
| public 0.22 config on E4B, no write_file (`variants/agent_e4b_pub`) | on (4096) | smoke 6/10 | | 0 | 0.05 |
| 31B port of nowf_think, 5-min cap (`variants/agent_31b_nowf`) | on (2048) | not run (31B does not fit the lab GPU) | | | **0.10** (old 31B: 0.06) |
| no-write_file + py_compile check (`variants/agent_e4b_compile_think`) | on (2048) | 15 | | 0 | 0.05 |
| verify-first: assert repro + revise loop, 5-min cap (`variants/agent_e4b_verify`) | on (2048) | 13 | | 0 | not submitted |

- Compaction is not the cause of the Kaggle gap: the 14 tasks the thinking-off agent solved
  locally give 7/14 with compaction on and 7/14 with it off; the plain runner also gives 7/14
  (a different 7). The drop is run-to-run noise plus the earlier baseline's different weights.
- The dominant failure was write_file: after edit_file mismatches the agent wrote the snippet
  over the whole module (e.g. fastapi/applications.py, 4,600 lines -> 3), and the prompt's
  fallback ("rewrite it whole with write_file") encouraged it. 72% of edit_file calls failed
  with "old_string not found" in the thinking-off run.
- Failure mix of the no-write_file runs: ~80 wrong fixes (tests run and fail), 14–22 test-collection
  crashes (about half SyntaxError/IndentationError from the agent's own edits), 4–8 empty patches.
  The py_compile prompt rule was followed in only 41/125 edited tasks and the final gate never;
  the scorer's CallbackRegistry is empty, so the check cannot be enforced by a hook.
- Verify-first prompt changed behaviour but not score: the repro was run in 70/129 tasks (vs 41),
  failed-in-under-2-min fell 50 -> 44, yet 13/129 resolved (noise band 13–17). Roughly the same
  ~10 tasks are solved in every run; the rest are wrong fixes the model does not catch.
- Same-config noise: no-write_file thinking-off scored 13 and 16 on two identical runs.

## Final results (competition closed Dec 2, 2026)

Last-day entries were built as zips in `Downloads/research/gamma 4/`; they were not run locally
(the lab PC was offline and 31B does not fit its GPU).

| Entry | Model | Public | Private | Final? |
|---|---|---|---|---|
| public notebook, unchanged (flexonafft "Budget-Aware Short-Prompt" v37: thinking 1024, 28 calls, 10 min, write_file on) | 31B | 0.13 (notebook listed at 0.22) | **0.15** | yes |
| no-write_file + thinking 2048 (`variants/agent_e4b_nowf_think`) | E4B | 0.08, resubmitted 0.03 | **0.05** | yes (small-model bonus) |
| short-prompt port to E4B (thinking 1024, 7 min, no write_file, pinned issue, assert-once edit fallback) | E4B | built, not confirmed submitted | | |
| the same short prompt with the same fixes (`submission_31b_improved`) | 31B | not submitted | | |

Lessons:
- E4B's ceiling was the model, not the prompt: eight E4B submissions scored 0.03–0.08 (mean about 0.05),
  and the private score (0.05) matched that mean. The same style of agent on 31B scored 0.15 privately.
- One leaderboard score is mostly noise. With 58 public tasks one task is 0.017, and identical
  bundles varied by ±2–3 tasks: our zip scored 0.08 then 0.03, and a public bundle scored
  0.24 / 0.17 / no-score on three tries (coltondowning, "The 0.24 config is below median").
  Choose finals by the mean across runs plus local evidence, not by the best single score.
- Local dev-set scores did not predict Kaggle (17/129 locally gave 0.03 publicly), so tuning against
  the local bench cost submissions without improving the score.
- The public 0.22 notebook scored 0.13 on our draw; a listed public score is also a single run.

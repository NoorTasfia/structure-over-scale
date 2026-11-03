# Structure over Scale

**Can code-graph navigation tools make up for smaller and quantized Gemma 4 coding agents?**
One repo, two deliverables:

1. **[Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper)** — this study.
   Deadline: **2026-11-12 23:59 UTC** (5:29 AM IST, Nov 13). Max 3,000 words.
2. **[Main competition](https://www.kaggle.com/competitions/gemma-4-developer-agent)** — an offline
   bug-fixing agent whose design (model size + toolset) is chosen by the paper's results.
   Entry/rules-acceptance gate: **Nov 25**. Final submission: **Dec 2, 23:59 UTC**.

## Research questions
- **RQ1:** Do graph tools (definition, references, callees, outline) improve bug localization over grep/read?
- **RQ2:** Does that gain grow as the model gets smaller or more heavily quantized? *This is the main result.*
- **RQ3:** Where does quantization break agent behaviour: tool-call format, navigation, or answer quality?

## Design

| Factor | Levels |
|---|---|
| Tools | **A** list_dir/read_file/grep · **B** A + outline/find_definition/find_references/callees · **C** A + issue-ranked repo map in the prompt |
| Precision axis | gemma-4-**E2B**-it at BF16 / Q8_0 / Q4_0 (only size whose BF16 fits in 12 GB) |
| Size axis | **E2B / E4B / 12B**-it, all at Q4_0 |
| Tasks | 60 random SWE-bench Lite instances (seed 0), localization only |

Models are the official `ggml-org/gemma-4-*-it-GGUF` builds. That is 5 distinct labels
(`e2b-bf16`, `e2b-q8`, `e2b-q4`, `e4b-q4`, `12b-q4`) × 3 toolsets × 60 = **900 episodes**.
Metrics: `file_acc1`, `file_hit5`,
`file_all5`, `func_hit5`, submit rate, invalid tool calls per episode, turns, tokens, seconds.
Gold labels are the files and enclosing functions touched by each instance's reference patch.

Hero figure: x = model/precision (12b-q4 → e2b-bf16 → e2b-q4), y = `file_hit5`, one line per toolset.

## Compute: MAIM lab PC (primary), Kaggle (overflow)
Lab PC: RTX 4070 12 GB, 64 GB RAM, Windows.
Repo at `D:\structure-over-scale` (venv in `.venv`), llama.cpp CUDA build in `D:\llama\bin`,
GGUFs in `D:\models`. All five labels fit entirely in VRAM.

```powershell
# serve (one model at a time); --jinja applies Gemma 4's chat template from the GGUF
D:\llama\bin\llama-server.exe -m D:\models\gemma-4-E4B-it-Q4_0.gguf --n-gpu-layers 99 -c 16384 --port 8000 --jinja
# run (second shell)
cd D:\structure-over-scale
.venv\Scripts\python run.py --label e4b-q4 --toolset B --n 60
.venv\Scripts\python summarize.py
```
`run.py` is resumable, so crashes and reboots only cost the in-flight episode.
Kaggle T4×2 notebooks remain as backup if the lab PC is busy; same commands, Linux paths.

## Team split
| | You | Teammate |
|---|---|---|
| Build | Harness, tools and prompts (this repo) | Kaggle backup notebook; spot-check gold labels on 10 instances |
| Run | Lab PC queue: precision axis (e2b-bf16/q8/q4) | Lab PC queue: size axis (e4b-q4, 12b-q4); Kaggle overflow |
| Write | Method, results, RQ2 analysis | Related work, setup, failure taxonomy (label about 50 trajectories) |

## Schedule
| Dates | Work |
|---|---|
| Nov 2 | Lab PC set up (done: tests pass); server running; 5-task smoke run |
| Nov 3 | Pilot 10 tasks × all cells; fix parsing and timeouts; **freeze prompts**; time-per-episode estimate (cut n if needed) |
| Nov 4–7 | Main runs, queued one model at a time on the lab PC |
| Nov 8 | Re-run failures caused by infrastructure; optional extra seed for the e2b-q4 cells |
| Nov 9 | Figures, statistics (paired bootstrap per instance), failure taxonomy |
| Nov 10–11 | Write the paper |
| Nov 12 | Polish and submit |

## Main track: the agent the paper justifies

The main competition scores a packaged agent SWE-bench-style on ~120 hidden Python bug-fix
tasks (pass = validation tests pass after the patch). Details below are from a competitor's
starter writeup and **must be re-verified against the official rules page before building**:

- **Package:** `submission.zip` ≤ 3 GiB, `agent.yaml` at the zip root (ADK agent config),
  built by a Kaggle notebook; no symlinks or `../` paths; 1 submission per day.
- **Model:** exactly one of the QAT `w4a16` builds — 31B / 12B / **E4B / E2B** (one base model
  for all sub-agents; separate LoRA adapters allowed). A **$10k Small Model Bonus** goes to the
  highest-ranked E2B/E4B entry that is one of the team's two final submissions.
- **Environment:** Kaggle L4×4 (96 GB), vLLM at 32k context, **no internet**, 12 h total budget.
- **Dev set:** 129 public tasks from fastapi / rich / requests / httpx.

How this repo feeds it: the localization stage reuses `gemma_nav.tools` (the winning toolset
from RQ1/RQ2), and the paper's size/precision result picks the base model — the plan is an
**E2B or E4B entry targeting the Small Model Bonus**, extended with a patch-propose → run-tests
→ repair loop. The paper cites the agent; the agent cites the paper. Both stay in this repo
(main-track code under `agent/`, to be added after the paper freeze).

| Dates | Main-track work |
|---|---|
| by Nov 13 | Accept main-track rules on Kaggle (both teammates); verify the spec above against the official rules |
| Nov 13–19 | ADK `agent.yaml` + patch-and-test loop around the winning toolset; dev-set runs on Kaggle L4×4 |
| Nov 20–25 | First `submission.zip` early (1/day limit — start before the Nov 25 gate, not on it) |
| Nov 26–Dec 1 | Iterate on the public split; pick the two finals, one E2B/E4B for the bonus |
| Dec 2 | Final submissions |

## Paper outline (~3,000 words)
1. Introduction (350): coding agents on everyday hardware; structure vs. scale; contributions
2. Related work (250): SWE-bench/SWE-agent, Agentless, repo maps/RepoGraph, quantization and reasoning
3. Method (500): agent loop, toolsets A/B/C, graph construction (jedi + ast)
4. Setup (400): models, precisions, tasks, metrics, hardware
5. Results (800): RQ1, RQ2 (hero figure), RQ3 (failure breakdown)
6. Discussion (400): when graph tools hurt; practical recommendations
7. Limitations and conclusion (200)
8. Reproducibility (100): code and trajectories released

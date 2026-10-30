# Structure over Scale

**Can code-graph navigation tools make up for smaller and quantized Gemma 4 coding agents?**
Entry for the [Gemma 4 Developer Agent Paper Track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper).
Deadline: **2026-11-12 23:59 UTC** (5:29 AM IST, Nov 13). Max 3,000 words.

## Research questions
- **RQ1:** Do graph tools (definition, references, callees, outline) improve bug localization over grep/read?
- **RQ2:** Does that gain grow as the model gets smaller or more heavily quantized? *This is the main result.*
- **RQ3:** Where does quantization break agent behaviour: tool-call format, navigation, or answer quality?

## Design

| Factor | Levels |
|---|---|
| Tools | **A** list_dir/read_file/grep · **B** A + outline/find_definition/find_references/callees · **C** A + issue-ranked repo map in the prompt |
| Small model | F16, Q8_0, Q4_K_M (GGUF, same llama.cpp engine for all) |
| Large model | Largest Gemma 4 that fits on 2×T4 at Q4_K_M (ceiling reference) |
| Tasks | 60 random SWE-bench Lite instances (seed 0), localization only |

That is 4 model/precision labels × 3 toolsets × 60 = **720 episodes**. Metrics: `file_acc1`, `file_hit5`,
`file_all5`, `func_hit5`, submit rate, invalid tool calls per episode, turns, tokens, seconds.
Gold labels are the files and enclosing functions touched by each instance's reference patch.

Hero figure: x = model/precision (large-Q4 → small-F16 → small-Q4), y = `file_hit5`, one line per toolset.

## Compute: Kaggle only
Every run happens in Kaggle notebooks (GPU T4×2, Internet **on**, which needs a phone-verified account).
Each account gets about 30 GPU-hours a week, and each team member runs their own cells.
Sessions stop after 12 hours, but `run.py` resumes where it left off.

```bash
git clone <this repo> && cd <repo> && pip install -r requirements.txt pytest && python -m pytest tests
# Serve a GGUF with an OpenAI-compatible endpoint (check that this llama.cpp build supports Gemma 4):
pip install "llama-cpp-python[server]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
nohup python -m llama_cpp.server --model /kaggle/input/<gguf> --n_gpu_layers -1 --n_ctx 16384 --port 8000 > server.log 2>&1 &
python run.py --label small-q4 --toolset A --n 60
python run.py --label small-q4 --toolset B --n 60
python run.py --label small-q4 --toolset C --n 60
python summarize.py
```
Copy `runs/*.jsonl` to a Kaggle dataset or download them before the session ends.

## Team split
| | You | Teammate |
|---|---|---|
| Build | Harness, tools and prompts (this repo) | Kaggle serving notebook, GGUF downloads, checking Gemma 4 support |
| Run | small-F16, small-Q8 | small-Q4, large-Q4 |
| Write | Method, results, RQ2 analysis | Related work, setup, failure taxonomy (label about 50 trajectories) |

## Schedule
| Dates | Work |
|---|---|
| Oct 30–31 | Pass the offline tests on Kaggle; get the server running; 5-task smoke run |
| Nov 1–2 | Pilot 10 tasks × all cells; fix parsing and timeouts; **freeze prompts**; time-per-episode estimate (cut n if needed) |
| Nov 3–6 | Main runs (both accounts in parallel) |
| Nov 7 | Re-run failures caused by infrastructure; optional extra seed for the small-Q4 cells |
| Nov 8–9 | Figures, statistics (paired bootstrap per instance), failure taxonomy |
| Nov 10–11 | Write the paper |
| Nov 12 | Polish and submit |

## Paper outline (~3,000 words)
1. Introduction (350): coding agents on everyday hardware; structure vs. scale; contributions
2. Related work (250): SWE-bench/SWE-agent, Agentless, repo maps/RepoGraph, quantization and reasoning
3. Method (500): agent loop, toolsets A/B/C, graph construction (jedi + ast)
4. Setup (400): models, precisions, tasks, metrics, hardware
5. Results (800): RQ1, RQ2 (hero figure), RQ3 (failure breakdown)
6. Discussion (400): when graph tools hurt; practical recommendations
7. Limitations and conclusion (200)
8. Reproducibility (100): code and trajectories released

# Main-track agent (`submission.zip`)

The offline bug-fixing agent for the [main competition](https://www.kaggle.com/competitions/gemma-4-developer-agent),
designed from the paper's results. Spec verified against the official `swegemma`
HARNESS_README (mirrored in several competitor repos; local copy was read in full).

## Design → evidence

| Choice | Why (paper / harness) |
|---|---|
| Base model `gemma-4-e4b-it` | Paper: E4B-Q4 ≈ 4× E2B-Q4 accuracy at the same precision; registered alias; qualifies for the $10k Small Model Bonus (one of our two finals must be E2B/E4B) |
| Graph tools on (`get_code_neighbors`, `search_similar_code`, `get_code_subgraph`) | Paper RQ1: graph toolset B beats search-only A at every scale (+5.3 pts pooled, p=.031) and *reduces* invalid calls; tools are budget-gated, prompt says when to prefer them |
| `thinking_budget: 2048`, `max_output_tokens: 8192` | Paper RQ3: 12B lost ~80% of episodes to thinking overrunning the reply budget at the submit step. Cap deliberation so a tool call always fits; harness nudges exist but each one burns a turn |
| No repo map in prompt | Paper RQ2: pre-digested maps *hurt* capable models (E4B: −20 pts); E4B navigates better than a 0.35-recall ranking |
| Single root agent, no sub-agents (v1) | 32k context with harness-side compaction (interval 15, retain 5); AgentTool isolation is the planned v2 if dev traces show context pressure |
| temperature 0, seed 0 | Deterministic; matches the study; repair diversity can come later via per-task retry, not sampling noise |

## Submission contract (verified facts)

- `submission.zip`, **< 3 GiB unpacked**, `agent.yaml` at the zip root; declarative YAML only
  (no Python entrypoint — YAML is compiled against closed tool/model registries).
- Allowed extensions: `.yaml .yml .md .txt .py .json .safetensors`; no symlinks, no `..`.
- One base model across all agents; LoRA adapters under `adapters/<name>/`
  (`adapter_config.json` + `adapter_model.safetensors`, PEFT, rank ≤ 128, ≤ 8 adapters).
- Serving: vLLM on 4×L4 (96 GB), tp=4, `max_model_len=32768`, gemma4 tool-call and
  reasoning parsers, OpenAI-compatible API at `127.0.0.1:8000/v1`.
- Scoring: per task, agent runs in an air-gapped container (4 GiB RAM / 2 vCPU) on
  `/workspace` at the buggy commit; patch = `git add -N . && git diff HEAD`; a fresh
  container applies the patch + hidden `test_patch` and runs pytest — **exit 0 = resolved**.
  Unsubmitted working-tree changes are still extracted and graded.
- Budgets (defaults, overridable by scorer env): 60 min/task wall-clock (container setup
  excluded), tool calls optional cap, 500 turns, 300 s/command, 5,000-char outputs,
  150-line/10k-char `read_file`.
- Gotchas encoded in the prompt: scratch files to `/tmp` (anything left in `/workspace`
  enters the patch); never touch `pytest.ini`/`conftest.py`/test files (reset + graded
  hermetically); `submit_patch()` and `get_status()` are free; 3 consecutive no-tool-call
  turns end the session.

## Dev-set intel (from `tasks.jsonl` + the official starter kit, 2026-11-05)

Measured on the 129 public dev tasks (fastapi 67, rich 48, requests 13, httpx 1); the
prompt (v1.1) encodes each point:

- Only **10/129** problem statements name the gold file — localization dominates, which
  is exactly the regime where the paper showed graph tools pay off.
- **91/129** gold patches touch a single file; median added text is ~344 chars
  (p90 ≈ 3.7k) — "smallest correct change" is the right target.
- **11 tasks create a new source file** (tasks are mined from real PRs, so some are
  small features, not bugs) → prompt now covers `write_file` + feature framing.
- **44 tasks are graded by brand-new hidden test files** — the agent can never see
  them; 34 gold-file paths are under fastapi's `docs_src/` → prompt points there.
- Graph/embedding data exists for **127 base commits covering all four repos**, so the
  code-intelligence tools will actually be live on (almost) every task.
- The starter kit's `eval_config.yaml` (optional per-task budgets) sets 1 min/10 calls —
  a deliberately weak reference. **We omit the file** and inherit scorer defaults
  (60 min, 500 turns); whether a participant config can raise limits is a local
  experiment, not a submission risk worth taking.
- Starter baseline = 31B QAT + dummy LoRAs + 2 sub-agent levels; our E4B entry competes
  for the Small Model Bonus against it.

## Local eval on the lab PC

The harness itself ships separately from the task data: Kaggle dataset
`gemma-4-developer-agent-wheelhouse` (`swegemma`, `adk-submission`, `adk-eval-core`,
`google-adk` wheels). Once installed into the lab venv:

```powershell
# shell 1 — serve E4B via llama.cpp (vLLM does not run on Windows)
D:\llama\bin\llama-server.exe -m D:\models\gemma-4-E4B-it-Q4_0.gguf --n-gpu-layers 99 -c 32768 --port 8000 --jinja
# shell 2 — evaluate (no Docker on the lab PC -> subprocess sandbox)
swegemma eval --tasks D:\kaggle-data\tasks.jsonl --snapshots-dir D:\kaggle-data\snapshots `
  --submission-dir agent --results-dir results\dev_run01 --sandbox subprocess `
  --models-yaml models.local.yaml --concurrency 1
```

`models.local.yaml` (repo root) maps `gemma-4-e4b-it` to the local server — an
officially supported flag, not a hack. Local scores are a *proxy* (Q4 GGUF + llama.cpp
parsers vs the scorer's bf16 vLLM): use them to rank variants, not to predict the
leaderboard number.

## Build & submit

```bash
python scripts/build_submission.py agent submission.zip
```

On Kaggle: add this repo as a private dataset (or paste the three agent files), run the
same command with output `/kaggle/working/submission.zip`, and submit that notebook.
Deadlines: entry/team-merge **Nov 25**, finals **Dec 2** (23:59 UTC), 1 submission/day.

## Dev-run checklist (first Kaggle session)

1. Run the official starter notebook once, unchanged, as a baseline score.
2. Confirm `gemma-4-e4b-it` resolves in the scorer's registry (it is listed in the
   harness doc's `setup_gemma_model_registry()`; the starter default is the 31B QAT).
3. Local eval on the 129 public dev tasks (fastapi/rich/requests/httpx):
   `swegemma eval --submission-dir agent --tasks ... --max-time-minutes 10 --concurrency 2`.
4. Read `traces/` for: thinking truncation nudges (lower thinking_budget if frequent),
   context compaction frequency (consider AgentTool sub-agent if heavy), edit_file
   failure loops, and whether graph tools get called.

## Iteration plan

- **v1 (this)**: prompt + budgets only. Target: beat the starter baseline.
- **v2**: read-only `code_analyzer` AgentTool (`skip_summarization: true`) to keep
  exploration out of the root context; tune per-task strategy by repo.
- **v3 (if time)**: LoRA adapter(s) trained on dev-set trajectories — rank 16–32 fits
  dozens of adapters in the 3 GiB budget; E4B at bf16 trains on the lab 4070 with QLoRA.

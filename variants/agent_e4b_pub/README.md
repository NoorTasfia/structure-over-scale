# E4B on the public 0.22 configuration

Base: the public "Budget-Aware Short-Prompt" notebook (flexonafft), which scores 0.22 with
31B: temperature 0.2 / top_p 0.95, thinking 4096 with `include_thoughts: true`, 40 tool calls,
240 s per command, 80 turns, the issue pinned at the end of the system prompt
(`{problem_description}` / `{hints?}`) so it survives history compaction, and a fast exit.

E4B-specific changes, each backed by our own dev-set traces:
- `write_file` removed: E4B overwrote whole library modules with snippets in 73/129 dev tasks.
  New files are created with a run_command heredoc; existing files only via `edit_file` or the
  prompt's assert-once Python fallback.
- Graph tools removed from the tool list (the public prompt already forbids them).
- 7-minute cap instead of 8 to keep ~120 sequential tasks under the 12-hour limit.

Why: our own prompt scored 0.10 on 31B where this one scores 0.22, and our local dev-set
scores (13–17/129) did not predict Kaggle (17/129 locally → 0.03 public).

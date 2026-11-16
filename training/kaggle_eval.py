"""Local eval with the Kaggle scorer's App settings (HARNESS_README section 7).

`swegemma eval` (the local CLI) builds the ADK App without context management, but the
Kaggle scorer (scripts/inference.py, not shipped) sets:
  EventsCompactionConfig(compaction_interval=15, overlap_size=2,
                         token_threshold=14336, event_retention_size=5)
  ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10)
  max_tool_calls default 100, plus the submission's eval_config.yaml budgets.
Token-threshold compaction replaces all but the last 5 events with an LLM summary whose
input keeps only text parts, so tool calls/results are erased from the agent's memory.

Usage (WSL, /opt/swe/bin/python):
  kaggle_eval.py --submission-dir agent --results-dir results/x --models-yaml m.yaml \
      [--task-ids a b c] [--no-compaction]
"""
import argparse
import asyncio
import sys
from pathlib import Path

import yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.cli import Evaluator, EvalConfig, _build_cli_model_registry, _suppress_warnings


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=Path, default=Path('/mnt/d/kaggle-data/tasks.jsonl'))
    p.add_argument('--snapshots-dir', type=Path, default=Path('/mnt/d/kaggle-data/snapshots'))
    p.add_argument('--submission-dir', type=Path, required=True)
    p.add_argument('--results-dir', type=Path, required=True)
    p.add_argument('--models-yaml', type=Path, required=True)
    p.add_argument('--task-ids', nargs='+', default=None)
    p.add_argument('--no-compaction', action='store_true')
    p.add_argument('--time-override', type=float, default=None,
                   help='per-task minutes, replacing eval_config.yaml (for slow local servers)')
    a = p.parse_args()

    # Budgets exactly as inference.py: defaults overridden by the submission's eval_config.yaml.
    budget = {'max_time_minutes': 60.0, 'max_tool_calls': 100, 'max_turns': None, 'timeout_seconds': None}
    cfg_path = a.submission_dir / 'eval_config.yaml'
    if cfg_path.exists():
        budget.update((yaml.safe_load(cfg_path.read_text()) or {}).get('evaluation', {}) or {})
    if a.time_override is not None:
        budget['max_time_minutes'] = a.time_override
    print('budget:', budget, '| compaction:', not a.no_compaction, flush=True)

    _suppress_warnings()
    models = _build_cli_model_registry(submission_dir=a.submission_dir, models_yaml_path=a.models_yaml)
    config = EvalConfig(
        tasks_path=a.tasks,
        snapshots_dir=a.snapshots_dir,
        results_dir=a.results_dir,
        submission_dir=a.submission_dir,
        models=models,
        sandbox='subprocess',
        timeout_seconds=budget['timeout_seconds'],
        max_tool_calls=budget['max_tool_calls'],
        max_turns=budget['max_turns'],
        max_time_minutes=budget['max_time_minutes'],
        task_ids=a.task_ids,
        concurrency=1,
        display_mode='quiet',
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=None if a.no_compaction else EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
    )
    result = asyncio.run(Evaluator(config).run())
    print(f'Evaluation complete: {result.resolved}/{result.total} resolved', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

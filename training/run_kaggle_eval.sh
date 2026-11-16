#!/bin/bash
# Kaggle-faithful dev eval (compaction + budgets from eval_config.yaml). Resumable.
# Usage: run_kaggle_eval.sh <agent_dir> <run_name> [task ids...]
# VLLM_LOCAL=1 targets a vLLM server inside WSL (127.0.0.1) instead of llama-server on Windows.
export PYTHONIOENCODING=utf-8
AGENT=/mnt/d/structure-over-scale/$1
NAME=$2
shift 2
GW=$(ip route show default | awk '{print $3}')
[ "$VLLM_LOCAL" = "1" ] && GW=127.0.0.1
export MODEL_PROXY_URL=http://$GW:8000/v1
sed "s/127\.0\.0\.1/$GW/g" /mnt/d/structure-over-scale/models.local.yaml > /tmp/models.wsl.yaml
ln -sfn /mnt/d/kaggle-data/wheels /tmp/wheelhouse
cd /mnt/d/structure-over-scale
BASE=/mnt/d/structure-over-scale/results/$NAME
LOG=/mnt/d/$NAME.log
mkdir -p "$BASE"
WANT="$*"
REMAINING=$(/opt/swe/bin/python - "$BASE" "$WANT" <<'EOF'
import json, sys, glob, os
done = set()
for f in glob.glob(os.path.join(sys.argv[1], 'part_*', 'task_results.jsonl')):
    for line in open(f, encoding='utf-8'):
        if line.strip():
            done.add(json.loads(line)['instance_id'])
want = sys.argv[2].split()
todo = want or [json.loads(l)['instance_id'] for l in open('/mnt/d/kaggle-data/tasks.jsonl', encoding='utf-8') if l.strip()]
print(' '.join(i for i in todo if i not in done))
EOF
)
if [ -z "$REMAINING" ]; then echo "$(date -u) ALL TASKS ALREADY DONE" >> $LOG; exit 0; fi
PART="$BASE/part_$(date +%Y%m%d_%H%M%S)"
echo "$(date -u) $NAME: $(echo $REMAINING | wc -w) tasks -> $PART (agent $AGENT)" >> $LOG
/opt/swe/bin/python /mnt/d/structure-over-scale/training/kaggle_eval.py \
  --submission-dir "$AGENT" --results-dir "$PART" --models-yaml /tmp/models.wsl.yaml \
  ${TIME_OVERRIDE:+--time-override $TIME_OVERRIDE} \
  ${NO_COMPACTION:+--no-compaction} \
  --task-ids $REMAINING >> $LOG 2>&1
echo "$(date -u) part finished, exit: $?" >> $LOG

#!/bin/bash
# Rejection-sampling data generation: temperature-0.8 v3 agent over all 129 dev tasks.
# Usage: run_datagen.sh <pass_numbers...>   e.g. run_datagen.sh 1 2   (resumable per pass)
export PYTHONIOENCODING=utf-8
GW=$(ip route show default | awk '{print $3}')
sed "s/127\.0\.0\.1/$GW/g" /mnt/d/structure-over-scale/models.local.yaml > /tmp/models.wsl.yaml
ln -sfn /mnt/d/kaggle-data/wheels /tmp/wheelhouse
cd /mnt/d/structure-over-scale
for PASS in "$@"; do
  BASE=/mnt/d/structure-over-scale/results/datagen_p$PASS
  mkdir -p "$BASE"
  REMAINING=$(/opt/swe/bin/python - "$BASE" <<'EOF'
import json, sys, glob, os
base = sys.argv[1]
done = set()
for f in glob.glob(os.path.join(base, 'part_*', 'task_results.jsonl')):
    for line in open(f, encoding='utf-8'):
        if line.strip():
            done.add(json.loads(line)['instance_id'])
todo = [json.loads(l)['instance_id'] for l in open('/mnt/d/kaggle-data/tasks.jsonl', encoding='utf-8') if l.strip()]
print(' '.join(i for i in todo if i not in done))
EOF
)
  if [ -z "$REMAINING" ]; then echo "$(date -u) pass $PASS already done" >> /mnt/d/datagen.log; continue; fi
  PART="$BASE/part_$(date +%Y%m%d_%H%M%S)"
  echo "$(date -u) datagen pass $PASS: $(echo $REMAINING | wc -w) tasks -> $PART" >> /mnt/d/datagen.log
  /opt/swe/bin/swegemma eval \
    --tasks /mnt/d/kaggle-data/tasks.jsonl \
    --snapshots-dir /mnt/d/kaggle-data/snapshots \
    --submission-dir /mnt/d/structure-over-scale/training/datagen_agent \
    --results-dir "$PART" \
    --sandbox subprocess \
    --models-yaml /tmp/models.wsl.yaml \
    --concurrency 1 --display quiet \
    --max-time-minutes 20 \
    --task-ids $REMAINING \
    >> /mnt/d/datagen.log 2>&1
  echo "$(date -u) pass $PASS part finished, exit: $?" >> /mnt/d/datagen.log
done
echo "$(date -u) DATAGEN_ALL_DONE" >> /mnt/d/datagen.log

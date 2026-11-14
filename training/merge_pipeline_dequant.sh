#!/bin/bash
# Same as merge_pipeline.sh but merging into the DEQUANTIZED Kaggle W4A16 base (for v5.2+ adapters trained on it).
# Then on Windows: llama-quantize <f16.gguf> <q4_0.gguf> Q4_0 (same quant as the base GGUF).
# Usage: merge_pipeline.sh <adapter_name>    e.g. merge_pipeline.sh v5_1
set -e
export PYTHONIOENCODING=utf-8
N=$1
T=/mnt/d/structure-over-scale/training
M=/mnt/d/models/merged/$N
LOG=/mnt/d/merge_$N.log
mkdir -p /mnt/d/models/merged
echo "$(date -u) merge start" > $LOG
cd /tmp
/opt/swe/bin/python $T/merge_adapter.py /mnt/d/models/hf/gemma-4-E4B-it-w4a16-dequant $T/adapters/$N $M 2>&1 \
  | grep -v -i "warning\|loading weights" >> $LOG
cd /mnt/d/llama.cpp-src
/opt/swe/bin/python convert_hf_to_gguf.py $M --outtype f16 --outfile /mnt/d/models/merged/$N-f16.gguf 2>&1 | tail -3 >> $LOG
ls -la /mnt/d/models/merged/ >> $LOG
echo "$(date -u) MERGE_DONE" >> $LOG

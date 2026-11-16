#!/bin/bash
# Serve the Kaggle W4A16 QAT checkpoint with vLLM using the Kaggle scorer's flags
# (HARNESS_README section 3: tool_call_parser=gemma4, reasoning_parser=gemma4,
# reasoning_config start/end strings, max_model_len=32768, gpu_memory_utilization=0.90; 0.85 here because Windows reserves part of the card).
# Lab-only deviations for a 12 GB RTX 4070: TP=1, 7 GB of weights offloaded to CPU (UVA offload needs eager mode: it breaks torch.compile),
# vision/audio inputs disabled. Runs in the foreground (keep the ssh session open).
export PYTHONIOENCODING=utf-8
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer JIT needs nvcc, not installed in WSL
M=/mnt/d/models/hf/gemma-4-E4B-it-qat-w4a16-ct
cd /tmp
exec /opt/vllm/bin/vllm serve "$M" \
  --served-model-name gemma-4-e4b-it-qat-w4a16-ct \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 \
  --gpu-memory-utilization ${GPU_UTIL:-0.85} \
  --enable-auto-tool-choice --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' \
  --cpu-offload-gb ${OFFLOAD_GB:-7} --enforce-eager \
  --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' \
  ${EXTRA_ARGS} > /mnt/d/vllm_kaggle.log 2>&1

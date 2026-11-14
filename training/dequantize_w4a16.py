"""Dequantize the W4A16 compressed-tensors QAT checkpoint (what Kaggle's vLLM serves)
into a plain bf16 HF checkpoint usable as a QLoRA training base.

Why: adapters are applied by vLLM on top of exactly these int4 weights. Training
against the dequantized form of the same weights (rather than the unrelated bf16
release) removes a base-model mismatch between training and scoring.

The state dict is written manually so the compressed-tensors quantizer cannot
re-compress it on save; config.json is copied without quantization_config.

Usage: python dequantize_w4a16.py <ct_checkpoint_dir> <out_dir>
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, CompressedTensorsConfig

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

model = AutoModelForImageTextToText.from_pretrained(
    src, quantization_config=CompressedTensorsConfig(dequantize=True),
    dtype=torch.bfloat16, device_map={"": "cpu"})
print("loaded", type(model).__name__, flush=True)

sd = {}
leftover = []
for k, v in model.state_dict().items():
    if v.dtype in (torch.int32, torch.int8, torch.uint8) or "weight_scale" in k or "weight_zero_point" in k \
            or "weight_packed" in k or "weight_shape" in k:
        leftover.append(k)
        continue
    sd[k] = v.detach().to(torch.bfloat16).contiguous()
print(f"tensors kept: {len(sd)} | skipped packed/scale tensors: {len(leftover)}", flush=True)
if leftover[:5]:
    print("  e.g.", leftover[:5])

# shard at ~4 GB so loaders stream comfortably
shards, cur, cur_size, idx = [], {}, 0, 0
for k, v in sd.items():
    n = v.numel() * v.element_size()
    if cur and cur_size + n > 4 * 2**30:
        shards.append(cur); cur, cur_size = {}, 0
    cur[k] = v; cur_size += n
if cur:
    shards.append(cur)
index = {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in sd.values())}, "weight_map": {}}
for i, shard in enumerate(shards, 1):
    name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
    save_file(shard, out / name, metadata={"format": "pt"})
    for k in shard:
        index["weight_map"][k] = name
    print("wrote", name, flush=True)
(out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))

cfg = json.loads((src / "config.json").read_text())
cfg.pop("quantization_config", None)
(out / "config.json").write_text(json.dumps(cfg, indent=2))
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "processor_config.json", "generation_config.json"]:
    if (src / f).exists():
        shutil.copy(src / f, out / f)
print("dequantized checkpoint saved to", out, flush=True)

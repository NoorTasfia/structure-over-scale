"""Merge a PEFT LoRA adapter into the bf16 base weights (CPU) and save a full HF checkpoint.

Used only for LOCAL evaluation: llama.cpp applying a LoRA at runtime on a Q4_0 base
corrupted outputs (e.g. `head -30` -> `head - 30`), while the same adapter generates
correctly in PEFT. Merging first, then quantizing the merged model exactly like the
base GGUF, gives a like-for-like comparison. Kaggle's vLLM loads the PEFT adapter itself.

Usage: python merge_adapter.py <base_dir> <adapter_dir> <out_dir>
"""
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

base, adapter, out = sys.argv[1], sys.argv[2], sys.argv[3]
model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
print("loaded", type(model).__name__, flush=True)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "processor_config.json", "generation_config.json"]:
    if (Path(base) / f).exists():
        shutil.copy(Path(base) / f, Path(out) / f)
print("merged checkpoint saved to", out, flush=True)

"""Load Gemma 4 E4B in 4-bit and report class, LoRA-target module names, and memory."""
import re
import sys

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from train_lora import TARGET_REGEX

path = "/mnt/d/models/hf/gemma-4-E4B-it"
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
m = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb, dtype=torch.bfloat16,
                                         device_map={"": 0})
print("class:", type(m).__name__)
names = [n for n, _ in m.named_modules()]
hits = [n for n in names if re.fullmatch(TARGET_REGEX, n)]
print("total modules:", len(names), "| regex hits:", len(hits))
print("sample hits:", hits[:3], "...", hits[-2:])
print("non-language linear sample:", [n for n in names if n.endswith("q_proj") and "language_model" not in n][:3])
print(f"GPU mem after load: {torch.cuda.memory_allocated()/2**30:.2f} GiB")

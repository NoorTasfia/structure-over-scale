"""Generate the first assistant turn for one task with the HF base model and with the PEFT adapter.

Distinguishes a training problem (adapter misbehaves in its native format too)
from a conversion/serving problem (only the llama.cpp GGUF path misbehaves).
Prompt = system + user turn taken from a resolved trajectory, rendered exactly
as at inference (tools, enable_thinking=False, generation prompt).

Usage: python gen_test.py <sft.jsonl> <instance_id> <adapter_dir>
"""
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from train_lora import offload_big_embeddings, render, strip_intermediate_text

MODEL = "/mnt/d/models/hf/gemma-4-E4B-it"
sft, iid, adapter = sys.argv[1], sys.argv[2], sys.argv[3]
N_MSGS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
ex = next(json.loads(l) for l in open(sft, encoding="utf-8") if json.loads(l)["meta"]["instance_id"] == iid)
tok = AutoTokenizer.from_pretrained(MODEL)
prompt = render(tok, strip_intermediate_text(ex["messages"])[:N_MSGS], ex["tools"], gen_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
print("prompt tokens:", ids.shape[1])

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.bfloat16,
                                             device_map={"": 0},
                                             attn_implementation={"text_config": "sdpa", "vision_config": "sdpa",
                                                                  "audio_config": "eager"})
offload_big_embeddings(model)
model.eval()


def gen(m, label):
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=200, do_sample=False)
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
    print(f"--- {label} ---\n{text}\n")


gen(model, "BASE (no adapter)")
model = PeftModel.from_pretrained(model, adapter)
gen(model, "WITH v5 ADAPTER (PEFT, native)")
print("--- reference (first assistant turn in the training trajectory) ---")
first = ex["messages"][N_MSGS] if N_MSGS < len(ex["messages"]) else {}
print(first.get("content", "")[:200], [tc["function"] for tc in first.get("tool_calls", [])])

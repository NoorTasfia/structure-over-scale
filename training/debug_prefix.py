"""Show where render(messages[:k]) stops being a prefix of render(all) for one example."""
import json
import sys

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from transformers import AutoTokenizer
from train_lora import render

tok = AutoTokenizer.from_pretrained("/mnt/d/models/hf/gemma-4-E4B-it")
ex = json.loads(open(sys.argv[1], encoding="utf-8").readline())
msgs, tools = ex["messages"], ex["tools"]
full = render(tok, msgs, tools)


def diverge(a, b):
    n = min(len(a), len(b))
    i = next((j for j in range(n) if a[j] != b[j]), n)
    return i


for k, m in enumerate(msgs[:6]):
    if m["role"] != "assistant":
        continue
    prefix = render(tok, msgs[:k], tools, gen_prompt=True)
    upto = render(tok, msgs[: k + 1], tools)
    i1, i2 = diverge(upto, full), diverge(prefix, upto)
    print(f"turn {k}: len prefix={len(prefix)} upto={len(upto)} full={len(full)}")
    print(f"  upto vs full diverge at {i1}: upto[{i1-60}:{i1+80}]={upto[max(0,i1-60):i1+80]!r}")
    print(f"                              full[...]={full[max(0,i1-60):i1+80]!r}")
    print(f"  prefix vs upto diverge at {i2}: prefix tail={prefix[max(0,i2-60):i2+60]!r}")
    print(f"                               upto={upto[max(0,i2-60):i2+60]!r}")
    break

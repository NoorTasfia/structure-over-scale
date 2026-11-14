"""For each assistant step k: is render(msgs[:k+1]) a continuation of the inference
prompt render(msgs[:k], gen_prompt=True)? Print the continuation for a few steps.
Intermediate assistant text is stripped (tool-call-only steps), as planned for v5.1."""
import json
import sys

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from transformers import AutoTokenizer
from train_lora import render

tok = AutoTokenizer.from_pretrained("/mnt/d/models/hf/gemma-4-E4B-it")
ex = next(json.loads(l) for l in open(sys.argv[1], encoding="utf-8")
          if json.loads(l)["meta"]["instance_id"] == sys.argv[2])
msgs = [dict(m) for m in ex["messages"]]
for m in msgs:
    if m["role"] == "assistant" and m.get("tool_calls"):
        m["content"] = ""
for k, m in enumerate(msgs):
    if m["role"] != "assistant":
        continue
    prompt = render(tok, msgs[:k], ex["tools"], gen_prompt=True)
    upto = render(tok, msgs[: k + 1], ex["tools"])
    ok = upto.startswith(prompt)
    tail = repr(prompt[-50:])
    cont = repr(upto[len(prompt):][:160]) if ok else "DIVERGES at " + str(
        next(i for i in range(min(len(prompt), len(upto))) if prompt[i] != upto[i]))
    print(f"k={k} prefix_ok={ok}\n  prompt tail: {tail}\n  target: {cont}")

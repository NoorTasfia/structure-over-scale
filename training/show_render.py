"""Print the rendered text around the first tool responses of one training example,
marking which characters are loss targets (inside [[ ]])."""
import json
import sys

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from transformers import AutoTokenizer
from train_lora import render, target_spans

tok = AutoTokenizer.from_pretrained("/mnt/d/models/hf/gemma-4-E4B-it")
iid = sys.argv[2]
ex = next(json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if json.loads(l)["meta"]["instance_id"] == iid)
full = render(tok, ex["messages"], ex["tools"])
spans = target_spans(full)
start = full.find("<|turn>model\n")
out, pos = [], start
for a, b in spans:
    if b <= start:
        continue
    a = max(a, start)
    out.append(full[pos:a])
    out.append("[[" + full[a:b] + "]]")
    pos = b
out.append(full[pos:])
text = "".join(out)


def clip(s):
    # shorten long tool-response bodies for readability
    import re
    return re.sub(r"(response:\w+\{value:<\|\"\|>)(.{60}).*?(<\|\"\|>\})", r"\1\2…\3", s, flags=re.S)


print(clip(text)[:2500])

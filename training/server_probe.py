"""Send the exact prompt probe_bench.py renders to a running llama-server and print its greedy reply.

Isolates serving from training: if the native PEFT adapter and the served (merged,
quantized) model answer the same prompt differently, the difference is in the
quantization/serving path, not in the adapter.

Usage: server_probe.py --trace <trace.json> --cut N [--strip-text] [--thinking] [--url http://HOST:8000]
"""
import argparse
import json
import sys
import urllib.request

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from probe_bench import TOOLS, trace_to_history  # noqa: E402
from train_lora import strip_intermediate_text  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trace", required=True)
ap.add_argument("--cut", type=int, required=True)
ap.add_argument("--strip-text", action="store_true")
ap.add_argument("--thinking", action="store_true")
ap.add_argument("--url", required=True)
ap.add_argument("--n", type=int, default=120)
args = ap.parse_args()

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/mnt/d/models/hf/gemma-4-E4B-it")
msgs = trace_to_history(json.load(open(args.trace, encoding="utf-8")), args.cut)
if args.strip_text:
    msgs = strip_intermediate_text(msgs)
prompt = tok.apply_chat_template(
    [dict(m, tool_calls=[{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])}}
                         for tc in m["tool_calls"]]) if m.get("tool_calls") else m for m in msgs],
    tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
body = json.dumps({"prompt": prompt, "n_predict": args.n, "temperature": 0, "cache_prompt": False}).encode()
req = urllib.request.Request(args.url.rstrip("/") + "/completion", data=body,
                             headers={"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=600))
print("model:", resp.get("model"), "| prompt tokens:", resp.get("tokens_evaluated"))
print("--- server greedy reply ---")
print(resp["content"])

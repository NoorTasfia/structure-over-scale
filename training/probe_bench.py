"""Native probe bench: what does base / adapter generate at chosen points of a real trajectory?

Builds the exact inference prompt (chat template, tools, thinking on/off) from a trace,
cut at a given agent step, and greedily generates the next reply with the HF model in
4-bit, optionally with a PEFT adapter. Lets a candidate adapter be checked in minutes
for the two failure modes seen so far: ending the turn after a tool result (v5) and
repeating an identical command after an error observation (v5.1).

Usage:
  probe_bench.py --trace <trace.json> --cut <n_agent_steps> [--adapter DIR] [--thinking]
                 [--strip-text] [--max-new 160]
The prompt contains the system prompt from the trace, the task, and the first n agent
steps (tool call + observation each). --strip-text drops assistant commentary, matching
the v5.1 training rendering; without it the history is rendered as ADK sends it.
"""
import argparse
import json
import sys

import torch

sys.path.insert(0, "/mnt/d/structure-over-scale/training")
from train_lora import offload_big_embeddings, render, strip_intermediate_text  # noqa: E402

TOOLS = json.load(open("/mnt/d/structure-over-scale/training/tool_schemas.json", encoding="utf-8"))
MODEL = "/mnt/d/models/hf/gemma-4-E4B-it"


def trace_to_history(trace, cut):
    """Messages for the first `cut` agent steps (a step = one model reply + its tool results)."""
    msgs = []
    steps = trace["steps"]
    sys_msg = next(s for s in steps if s["source"] == "system")["message"]
    user = next(s for s in steps if s["source"] == "user")["message"]
    msgs += [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}]
    pending, key, n = None, None, 0
    for s in steps:
        if s.get("source") != "agent":
            continue
        ts = (s.get("extra") or {}).get("timestamp")
        if pending is None or ts != key:
            if pending is not None:
                msgs.append(pending); msgs.extend(pending.pop("_tr")); n += 1
                if n >= cut:
                    return msgs
            pending = {"role": "assistant", "content": "", "tool_calls": [], "_tr": []}
            key = ts
        if s.get("message"):
            pending["content"] = (pending["content"] + "\n" + s["message"]).strip()
        for tc in s.get("tool_calls") or []:
            pending["tool_calls"].append({"id": tc["tool_call_id"], "type": "function",
                                          "function": {"name": tc["function_name"],
                                                       "arguments": json.dumps(tc["arguments"])}})
            obs = s.get("observation") or {}
            pending["_tr"].append({"role": "tool", "tool_call_id": tc["tool_call_id"],
                                   "name": tc["function_name"],
                                   "content": obs.get("content", "") if isinstance(obs, dict) else str(obs)})
    if pending is not None:
        msgs.append(pending); msgs.extend(pending.pop("_tr"))
    for m in msgs:
        if m["role"] == "assistant" and not m["tool_calls"]:
            del m["tool_calls"]
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--cut", type=int, required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--strip-text", action="store_true")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model)
    trace = json.load(open(args.trace, encoding="utf-8"))
    msgs = trace_to_history(trace, args.cut)
    if args.strip_text:
        msgs = strip_intermediate_text(msgs)
    prompt = tok.apply_chat_template(
        [dict(m, tool_calls=[{**tc, "function": {**tc["function"], "arguments": json.loads(tc["function"]["arguments"])}}
                             for tc in m["tool_calls"]]) if m.get("tool_calls") else m for m in msgs],
        tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
    last_tool = next((m for m in reversed(msgs) if m["role"] == "tool"), None)
    print(f"history: {args.cut} agent steps, {len(msgs)} messages | last tool result: "
          f"{(last_tool or {}).get('content', '')[:110]!r}")
    print(f"prompt tail: {prompt[-120:]!r}")
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    print("prompt tokens:", ids.shape[1])

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, dtype=torch.bfloat16,
                                                 device_map={"": 0},
                                                 attn_implementation={"text_config": "sdpa", "vision_config": "sdpa",
                                                                      "audio_config": "eager"})
    offload_big_embeddings(model)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.max_new, do_sample=False)
    print("--- generation ---")
    print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False))


if __name__ == "__main__":
    main()

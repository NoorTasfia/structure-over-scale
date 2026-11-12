"""Convert resolved swegemma ATIF traces into chat-format SFT examples.

Rejection sampling: only episodes whose task_results record says resolved=true
are kept. Each episode becomes one example: OpenAI-style messages (system,
user, assistant turns with tool_calls, tool results) plus the tool schemas,
so the trainer can render it with the model's own chat template exactly as
vLLM does at inference.

The system prompt is replaced with the shipped agent's prompt so the adapter
is conditioned on the instruction it will actually see. Runs that used tools
the shipped agent lacks (e.g. v4's code_analyzer) must be excluded via args.

Usage:
  python convert_traces.py --results <dir> [<dir> ...] --system-prompt agent/prompts/system.md
      --tools tool_schemas.json --out sft.jsonl [--max-per-task 4]
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def load_results(results_dir):
    recs = {}
    for f in glob.glob(os.path.join(results_dir, "part_*", "task_results.jsonl")) + \
             glob.glob(os.path.join(results_dir, "task_results.jsonl")):
        part = os.path.dirname(f)
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                recs[r["instance_id"]] = (r, part)
    return recs


def trace_to_messages(trace, system_prompt, allowed_tools):
    msgs = [{"role": "system", "content": system_prompt}]
    pending = None  # assistant message being assembled for one model call
    key = None

    def flush():
        nonlocal pending
        if pending is not None:
            if not pending["content"]:
                pending["content"] = ""
            msgs.append(pending)
            msgs.extend(pending.pop("_tool_results"))
        pending = None

    for s in trace["steps"]:
        src = s.get("source")
        if src == "system":
            continue
        if src == "user":
            flush()
            msgs.append({"role": "user", "content": s.get("message", "")})
            continue
        if src != "agent":
            continue
        ts = (s.get("extra") or {}).get("timestamp")
        if pending is None or ts != key:
            flush()
            pending = {"role": "assistant", "content": "", "tool_calls": [], "_tool_results": []}
            key = ts
        if s.get("message"):
            pending["content"] = (pending["content"] + "\n" + s["message"]).strip()
        for tc in s.get("tool_calls") or []:
            name = tc["function_name"]
            if name not in allowed_tools:
                return None
            pending["tool_calls"].append({
                "id": tc["tool_call_id"],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(tc["arguments"], ensure_ascii=False)},
            })
            obs = s.get("observation") or {}
            content = obs.get("content", "") if isinstance(obs, dict) else str(obs)
            pending["_tool_results"].append({
                "role": "tool", "tool_call_id": tc["tool_call_id"], "name": name,
                "content": content if isinstance(content, str) else json.dumps(content),
            })
    flush()
    for m in msgs:
        if m["role"] == "assistant" and not m["tool_calls"]:
            del m["tool_calls"]
    # must contain at least one successful submit_patch call
    if not any(tc["function"]["name"] == "submit_patch"
               for m in msgs if m["role"] == "assistant" for tc in m.get("tool_calls", [])):
        return None
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--system-prompt", required=True)
    ap.add_argument("--tools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-task", type=int, default=4)
    args = ap.parse_args()

    system_prompt = open(args.system_prompt, encoding="utf-8").read()
    tools = json.load(open(args.tools, encoding="utf-8"))
    allowed = {t["function"]["name"] for t in tools}

    per_task = defaultdict(list)
    stats = defaultdict(int)
    for rd in args.results:
        for iid, (r, part) in load_results(rd).items():
            if not r.get("resolved") or not r.get("agent_patch_size"):
                continue
            tpath = os.path.join(part, "traces", f"trace_{iid}.json")
            if not os.path.exists(tpath):
                stats["missing_trace"] += 1
                continue
            msgs = trace_to_messages(json.load(open(tpath, encoding="utf-8")), system_prompt, allowed)
            if msgs is None:
                stats["rejected"] += 1
                continue
            per_task[iid].append({"messages": msgs, "tools": tools,
                                  "meta": {"instance_id": iid, "repo": r["repo"], "source": rd,
                                           "tool_calls": r.get("tool_calls")}})

    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for iid, exs in sorted(per_task.items()):
            exs.sort(key=lambda e: e["meta"]["tool_calls"] or 999)  # prefer shorter episodes
            for e in exs[: args.max_per_task]:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
                n += 1
    print(f"tasks={len(per_task)} examples={n} stats={dict(stats)}")
    for iid, exs in sorted(per_task.items()):
        print(f"  {iid}: {len(exs)} available")


if __name__ == "__main__":
    main()

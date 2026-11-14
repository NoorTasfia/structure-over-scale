"""QLoRA fine-tune of Gemma 4 E4B on resolved agent trajectories (rejection-sampling SFT).

Each example is one whole trajectory rendered with the model's own chat template
(tools included, enable_thinking=False to match the deployed config). Loss is
applied only to assistant turns: for turn k the span is
  render(messages[:k+1]) minus render(messages[:k], add_generation_prompt=True).
The template must be prefix-stable for this; examples where it is not are
skipped and counted.

Usage (lab WSL, GPU free):
  python train_lora.py --data sft.jsonl --model /mnt/d/models/hf/gemma-4-E4B-it --out adapters/v5 [--dry-run]
"""
import argparse
import json
import math
import random

import torch

TARGET_REGEX = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def _deserialize_args(messages):
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = dict(m)
            m["tool_calls"] = [
                {**tc, "function": {**tc["function"],
                                    "arguments": json.loads(tc["function"]["arguments"])
                                    if isinstance(tc["function"]["arguments"], str)
                                    else tc["function"]["arguments"]}}
                for tc in m["tool_calls"]
            ]
        out.append(m)
    return out


def render(tok, messages, tools, gen_prompt=False):
    messages = _deserialize_args(messages)
    return tok.apply_chat_template(
        messages, tools=tools, tokenize=False,
        add_generation_prompt=gen_prompt, enable_thinking=False,
    )


MODEL_OPEN, TURN_CLOSE = "<|turn>model\n", "<turn|>"
RESP_OPEN, RESP_CLOSE = "<|tool_response>", "<tool_response|>"


def target_spans(full):
    """Character spans the model generates: model-turn bodies minus inserted tool results.

    In Gemma 4's template a tool-using episode is one model turn; tool results are
    inlined as <|tool_response>response:...<tool_response|>. The model itself emits the
    <|tool_response> marker (it ends the generation), so that marker stays a target and
    only the harness-inserted body through <tool_response|> is masked.
    """
    spans, pos = [], 0
    while True:
        s = full.find(MODEL_OPEN, pos)
        if s < 0:
            break
        s += len(MODEL_OPEN)
        e = full.find(TURN_CLOSE, s)
        e = len(full) if e < 0 else e + len(TURN_CLOSE)
        cur = s
        while True:
            r = full.find(RESP_OPEN, cur, e)
            if r < 0:
                spans.append((cur, e))
                break
            r_body = r + len(RESP_OPEN)
            spans.append((cur, r_body))
            c = full.find(RESP_CLOSE, r_body, e)
            if c < 0:
                break
            cur = c + len(RESP_CLOSE)
        pos = e
    return [(a, b) for a, b in spans if b > a]


def strip_intermediate_text(messages):
    """Drop commentary from assistant turns that make tool calls (keep the final summary).

    Gemma 4's template renders an assistant turn's text AFTER its tool response, and
    when history ends on such text it closes the turn with <turn|>. Training on
    trajectories that contain this text taught the adapter to end its turn after
    every tool result (v5 regression: <eos> straight after the first response).
    Without the text, every inference prompt is an exact prefix of the training
    rendering, so one whole-trajectory example equals per-step training.
    """
    out = []
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            m = {**m, "content": ""}
        out.append(m)
    return out


def build_example(tok, ex, max_len):
    msgs, tools = strip_intermediate_text(ex["messages"]), ex["tools"]
    full = render(tok, msgs, tools)
    spans = target_spans(full)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    labels = [-100] * len(ids)
    for i, (a, b) in enumerate(offs):
        if any(s <= a < e for s, e in spans):
            labels[i] = ids[i]
    if len(ids) > max_len:
        return None, "too_long"
    n_train = sum(1 for x in labels if x != -100)
    if n_train == 0:
        return None, "no_targets"
    return {"input_ids": ids, "labels": labels, "n_train": n_train}, None


def chunked_loss(model, d, chunk=512):
    """Mean next-token CE over target positions, projecting to the vocab in checkpointed chunks.

    The 262k-entry vocabulary makes full logits the memory peak: ~3k target positions
    in float32 plus soft-capping copies exceed 12 GB. The body runs once; each chunk of
    hidden states is projected, soft-capped and scored inside torch.utils.checkpoint so
    its logits are recomputed during backward rather than kept.
    """
    inner = model.base_model.model            # Gemma4ForConditionalGeneration
    cap = getattr(inner.config.get_text_config(), "final_logit_softcapping", None)
    ids = torch.tensor([d["input_ids"]], device="cuda")
    lab = torch.tensor(d["labels"], device="cuda")
    pos = torch.nonzero(lab[1:] != -100).squeeze(1)
    hidden = inner.model(input_ids=ids).last_hidden_state[0]
    hs, tgt = hidden[pos], lab[pos + 1]

    def piece(x, y):
        logits = inner.lm_head(x).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        return torch.nn.functional.cross_entropy(logits, y, reduction="sum")

    total = sum(torch.utils.checkpoint.checkpoint(piece, hs[i:i + chunk], tgt[i:i + chunk],
                                                  use_reentrant=False)
                for i in range(0, len(pos), chunk))
    return total / len(pos)


def offload_big_embeddings(model, min_params=1_000_000_000):
    """Move frozen, untied embedding tables over min_params to CPU; look rows up there.

    Gemma 4 E4B's per-layer embedding table is ~2.8B params (~5.6 GB in bf16) and
    is only ever indexed, so keeping it in CPU RAM frees about half of a 12 GB card.
    The input embedding is skipped because it is tied to the output head.
    """
    tied = model.get_input_embeddings()
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Embedding) or mod is tied:
            continue
        if mod.weight.numel() < min_params:
            continue
        mod.to("cpu")
        mod.weight.requires_grad_(False)
        mod.register_forward_pre_hook(lambda m, args: tuple(
            a.to("cpu") if torch.is_tensor(a) else a for a in args))
        mod.register_forward_hook(lambda m, args, out: out.to("cuda"))
        print(f"offloaded {name} ({mod.weight.numel()/1e9:.2f}B params) to CPU", flush=True)
    torch.cuda.empty_cache()
    print(f"GPU mem after offload: {torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=12288)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--probe", action="store_true", help="one fwd/bwd on the longest example, report peak memory")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    raw = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    data, skipped = [], {}
    for ex in raw:
        b, why = build_example(tok, ex, args.max_len)
        if b is None:
            skipped[why] = skipped.get(why, 0) + 1
        else:
            data.append(b)
    lens = sorted(len(d["input_ids"]) for d in data)
    print(f"examples={len(data)} skipped={skipped}")
    if lens:
        print(f"tokens: min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]} "
              f"train_tokens={sum(d['n_train'] for d in data)}")
    if args.dry_run:
        if data:
            d = data[0]
            tgt = [t for t, l in zip(d["input_ids"], d["labels"]) if l != -100]
            print("--- first target span sample ---")
            print(tok.decode(tgt[:300]))
        return

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                 dtype=torch.bfloat16, device_map={"": 0},
                                                 # SDPA for text (eager would build full LxL score
                                                 # matrices); the audio tower only supports eager.
                                                 attn_implementation={"text_config": "sdpa",
                                                                      "vision_config": "sdpa",
                                                                      "audio_config": "eager"})
    print("text attention:", model.config.text_config._attn_implementation, flush=True)
    offload_big_embeddings(model)
    # Not prepare_model_for_kbit_training: it upcasts every non-quantized weight to
    # fp32, and E4B's ~2.8B-param per-layer embedding tables alone would then fill the GPU.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=TARGET_REGEX, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(data) * args.epochs / args.grad_accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total_steps // 10)) *
        0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))

    model.train()
    torch.cuda.reset_peak_memory_stats()  # exclude the transient peak of 4-bit loading
    if args.probe:
        d = max(data, key=lambda x: len(x["input_ids"]))
        loss = chunked_loss(model, d)
        loss.backward()
        print(f"PROBE len={len(d['input_ids'])} loss={loss.item():.4f} "
              f"peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
        return
    rng = random.Random(0)
    n_micro = int(len(data) * args.epochs)
    order = []
    while len(order) < n_micro:
        perm = list(range(len(data)))
        rng.shuffle(perm)
        order.extend(perm)
    order = order[:n_micro]
    step, running = 0, 0.0
    for i, idx in enumerate(order):
        d = data[idx]
        loss = chunked_loss(model, d)
        (loss / args.grad_accum).backward()
        running += loss.item()
        if (i + 1) % args.grad_accum == 0 or i + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            print(f"step {step}/{total_steps} loss {running / args.grad_accum:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} mem {torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                  flush=True)
            running = 0.0
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()

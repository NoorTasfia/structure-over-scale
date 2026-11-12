"""Score eval runs separately on training tasks and held-out tasks.

The adapter is trained on trajectories for every dev task any earlier run solved,
so a full-129 score is inflated for it. The held-out tasks (never solved before,
never trained on) are the honest measure of generalisation.

Usage: python eval_split.py --sft sft_all.jsonl --runs <results_dir> [<results_dir> ...]
"""
import argparse
import glob
import json
import os


def resolved_ids(results_dir):
    out, total = set(), 0
    for f in glob.glob(os.path.join(results_dir, "part_*", "task_results.jsonl")):
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                total += 1
                if r.get("resolved"):
                    out.add(r["instance_id"])
    return out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    train = {json.loads(l)["meta"]["instance_id"] for l in open(args.sft, encoding="utf-8") if l.strip()}
    all_ids = {json.loads(l)["instance_id"] for l in open("/mnt/d/kaggle-data/tasks.jsonl", encoding="utf-8") if l.strip()}
    held = all_ids - train
    print(f"train tasks={len(train)} held-out tasks={len(held)}")
    print(f"{'run':<28}{'graded':>7}{'total':>7}{'train':>8}{'held-out':>10}")
    for rd in args.runs:
        res, n = resolved_ids(rd)
        name = os.path.basename(rd.rstrip("/"))
        print(f"{name:<28}{n:>7}{len(res):>7}{len(res & train):>5}/{len(train):<3}"
              f"{len(res & held):>6}/{len(held)}")
        new = sorted(res & held)
        if new:
            print("   held-out solved:", " ".join(new))


if __name__ == "__main__":
    main()

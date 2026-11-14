"""Package agent/ into submission.zip for the Gemma 4 Developer Agent competition,
enforcing the adk-submission contract locally (HARNESS_README §2) so a bad zip
never costs the 1-submission-per-day budget. Pure stdlib.

Usage: python scripts/build_submission.py [agent_dir] [out_zip]
On Kaggle: python scripts/build_submission.py agent /kaggle/working/submission.zip
"""
import os
import sys
import zipfile

ALLOWED_EXT = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
# Kaggle scoring (scripts/inference.py ALLOWED_MODEL_NAMES, HARNESS_README §2): any other
# name, e.g. the local-only alias "gemma-4-e4b-it", raises ParticipantVisibleError at
# compile time and the submission ends as "Notebook Threw Exception".
ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct", "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct",
}
ROOT_CONFIGS = {"agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml"}
MAX_TOTAL = 3 * 1024**3  # 3 GiB unpacked, adapters included
MAX_FILES = 10_000


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def main():
    agent_dir = sys.argv[1] if len(sys.argv) > 1 else "agent"
    out_zip = sys.argv[2] if len(sys.argv) > 2 else "submission.zip"

    roots = [f for f in os.listdir(agent_dir) if f in ROOT_CONFIGS]
    if len(roots) != 1:
        fail(f"need exactly one root config ({sorted(ROOT_CONFIGS)}), found {roots}")

    files, total = [], 0
    for dirpath, dirnames, filenames in os.walk(agent_dir):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, agent_dir).replace(os.sep, "/")
            if os.path.islink(path):
                fail(f"symlink not allowed: {rel}")
            ext = os.path.splitext(name)[1].lower()
            if ext not in ALLOWED_EXT:
                fail(f"extension {ext!r} not allowed: {rel}")
            if ".." in rel.split("/"):
                fail(f"path traversal: {rel}")
            total += os.path.getsize(path)
            files.append((path, rel))
    if not files:
        fail(f"no files under {agent_dir}")
    if len(files) > MAX_FILES:
        fail(f"{len(files)} files > {MAX_FILES}")
    if total >= MAX_TOTAL:
        fail(f"unpacked size {total} bytes >= 3 GiB")

    declared = set()
    for path, rel in files:
        if rel.endswith((".yaml", ".yml")):
            for line in open(path, encoding="utf-8"):
                s = line.strip()
                if s.startswith("model:"):
                    declared.add(s.split(":", 1)[1].strip().strip("'\""))
    bad = declared - ALLOWED_MODELS
    if bad:
        fail(f"model(s) {sorted(bad)} not accepted by the Kaggle scorer; use one of {sorted(ALLOWED_MODELS)}")
    if len(declared) > 1:
        fail(f"all agents must share ONE base model, found {sorted(declared)}")

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for path, rel in sorted(files, key=lambda t: t[1]):
            z.write(path, rel)

    print(f"OK: {out_zip} — {len(files)} files, {total/1024:.0f} KiB unpacked, root={roots[0]}")
    for _, rel in sorted(files, key=lambda t: t[1]):
        print(f"  {rel}")


if __name__ == "__main__":
    main()

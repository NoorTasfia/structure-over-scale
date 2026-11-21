"""Guarded replace-edit for a file under /workspace.

Usage (via run_skill_script args): {"path": ..., "old": ..., "new": ..., "all": "false"}
Matching tiers: exact -> un-escaped (\\n, \\") -> indentation-tolerant lines -> unique fuzzy.
A Python file is never written if the result does not compile; on a miss the closest
real lines are shown with line numbers so the next attempt can copy them verbatim.
"""
import difflib
import os
import sys

def _find_root():
    # The ADK skill wrapper chdir()s into a temp dir before running this script and keeps
    # the task's working directory in its local `_orig_cwd`; recover it from the stack.
    f = sys._getframe()
    while f is not None:
        cwd = f.f_locals.get("_orig_cwd")
        if isinstance(cwd, str) and os.path.isdir(cwd):
            return cwd
        f = f.f_back
    return "/workspace"


ROOT = _find_root()
ALIASES = {
    "path": "path", "filepath": "path", "file": "path", "file_path": "path",
    "old": "old", "old_string": "old", "new": "new", "new_string": "new",
    "all": "all", "allow_multiple": "all",
}


def parse(argv):
    out, key = {}, None
    for tok in argv:
        if key is None and tok.startswith("--") and tok[2:] in ALIASES:
            key = ALIASES[tok[2:]]
        elif key is not None:
            out[key] = tok
            key = None
    return out


def unescape(s):
    return (s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
             .replace('\\"', '"').replace("\\'", "'"))


def indent_of(line):
    return len(line) - len(line.lstrip(" \t"))


def trim_blank(lines):
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def reindent(new_lines, old_first, file_first):
    delta = indent_of(file_first) - indent_of(old_first)
    if delta == 0:
        return new_lines
    out = []
    for ln in new_lines:
        if not ln.strip():
            out.append(ln)
        elif delta > 0:
            out.append(" " * delta + ln)
        else:
            cut = min(-delta, indent_of(ln))
            out.append(ln[cut:])
    return out


def show(lines, lo, hi, mark=None):
    lo, hi = max(0, lo), min(len(lines), hi)
    return "\n".join(f"{i + 1:5d}{'>' if mark and mark[0] <= i < mark[1] else ' '} {lines[i]}"
                     for i in range(lo, hi))


def finish(path, src, new_src, a, b, how):
    if path.endswith(".py"):
        try:
            compile(new_src, path, "exec")
        except SyntaxError as e:
            nl = new_src.split("\n")
            n = (e.lineno or 1) - 1
            print(f"REJECTED (file NOT changed): the edit would cause SyntaxError: {e.msg} "
                  f"at line {e.lineno}. Result would have been:\n{show(nl, n - 4, n + 4, (n, n + 1))}\n"
                  "Fix the indentation/brackets in `new` and call again.")
            return 1
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new_src)
    nl = new_src.split("\n")
    print(f"OK ({how}): edited {os.path.relpath(path, ROOT)} lines {a + 1}-{b}. "
          f"File compiles. Now:\n{show(nl, a - 2, b + 2, (a, b))}")
    return 0


def main():
    args = parse(sys.argv[1:])
    if not all(k in args for k in ("path", "old", "new")):
        print('ERROR: need args {"path": "<file>", "old": "<exact current text>", "new": "<replacement>"}')
        return 2
    path = args["path"] if os.path.isabs(args["path"]) else os.path.join(ROOT, args["path"])
    if not os.path.isfile(path):
        print(f"ERROR: no such file {path}. To create a new file use run_command with a heredoc.")
        return 2
    allow_all = str(args.get("all", "false")).lower() in ("1", "true", "yes")
    with open(path, encoding="utf-8", newline="") as f:
        src = f.read()
    old, new = args["old"], args["new"]
    if not old.strip():
        print("ERROR: `old` is empty; copy 1-4 real lines from read_file output.")
        return 2

    # Tier 1/2: exact, then un-escaped copy of tool-output text.
    for how, o, n in (("exact", old, new), ("unescaped", unescape(old), unescape(new))):
        c = src.count(o)
        if c == 1 or (c > 1 and allow_all):
            new_src = src.replace(o, n)
            a = src[: src.index(o)].count("\n")
            return finish(path, src, new_src, a, a + n.count("\n") + 1, how)
        if c > 1:
            pos, starts = 0, []
            while (i := src.find(o, pos)) != -1:
                starts.append(src[:i].count("\n") + 1)
                pos = i + 1
            print(f"ERROR: `old` matches {c} places (lines {starts[:8]}). Add a neighbouring "
                  "line to make it unique, or pass \"all\": \"true\" to replace every one.")
            return 2

    # Tier 3/4: line-based, indentation-tolerant, then unique fuzzy.
    lines = src.split("\n")
    def lines_of(s):
        return (unescape(s) if ("\n" not in s and "\\n" in s) else s).split("\n")
    o_lines = trim_blank(lines_of(old))
    n_lines = lines_of(new)
    k = len(o_lines)
    key = [l.strip() for l in o_lines]
    exact_ws = [i for i in range(len(lines) - k + 1)
                if [l.strip() for l in lines[i:i + k]] == key]
    if len(exact_ws) == 1:
        i = exact_ws[0]
        rep = reindent(n_lines, o_lines[0], lines[i])
        new_src = "\n".join(lines[:i] + rep + lines[i + k:])
        return finish(path, src, new_src, i, i + len(rep), "indent-tolerant")
    target = "\n".join(key)
    scored = []
    for i in range(len(lines) - k + 1):
        win = "\n".join(l.strip() for l in lines[i:i + k])
        if abs(len(win) - len(target)) > 0.5 * len(target) + 5:
            continue
        scored.append((difflib.SequenceMatcher(None, target, win, autojunk=False).ratio(), i))
    scored.sort(reverse=True)
    if (scored and k >= 2 and scored[0][0] >= 0.90 and len(exact_ws) == 0
            and (len(scored) == 1 or scored[1][0] < scored[0][0] - 0.04)):
        r, i = scored[0]
        rep = reindent(n_lines, o_lines[0], lines[i])
        new_src = "\n".join(lines[:i] + rep + lines[i + k:])
        print(f"NOTE: `old` was not exact; replaced the closest block (similarity {r:.2f}), "
              f"original lines {i + 1}-{i + k} were:\n{show(lines, i, i + k)}")
        return finish(path, src, new_src, i, i + len(rep), "fuzzy")
    msg = "ERROR (file NOT changed): `old` not found."
    if len(exact_ws) > 1:
        msg = f"ERROR: `old` matches {len(exact_ws)} places (lines {[i + 1 for i in exact_ws[:8]]}); add a neighbouring line."
    print(msg)
    for r, i in scored[:2]:
        print(f"Closest real text (similarity {r:.2f}) — copy from here:\n{show(lines, i, i + k)}")
    return 2


if __name__ == "__main__":
    # Always exit 0: the skill wrapper turns a non-zero exit into an exception and the
    # model would lose the explanatory message printed above.
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {type(e).__name__}: {e}")

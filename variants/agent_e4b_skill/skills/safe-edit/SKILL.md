---
name: safe-edit
description: The ONLY way to change an existing file. Replaces `old` text with `new`, tolerates indentation/escape mistakes, and refuses edits that would break Python syntax.
---

Call it directly — no need to load anything else:

run_skill_script(skill_name="safe-edit", file_path="scripts/edit.py",
                 args={"path": "pkg/module.py", "old": "<1-6 lines copied from read_file>", "new": "<replacement lines>"})

- `file_path` is ALWAYS the literal "scripts/edit.py". The file you are changing goes in args.path, never in file_path.
- `path` is relative to /workspace.
- `old` must be text you saw in a tool output this episode (line-number prefixes removed). Indentation slips are tolerated.
- `new` is the full replacement for those lines, with real line breaks and real quotes.
- Add `"all": "true"` to replace every occurrence.
- Output starting `OK` shows the edited region with line numbers. Output starting `REJECTED` or `ERROR` means the file was NOT changed: read the message and retry with the text it shows.

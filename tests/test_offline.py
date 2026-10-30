"""Offline checks for the parts that don't need a model or network: python -m pytest tests"""
from gemma_nav import pyast
from gemma_nav.agent import parse_call
from gemma_nav.data import changed_lines
from gemma_nav.score import score
from gemma_nav.tools import Workspace

SRC = """\
class A:
    def f(self):
        x = 1
        return helper(x)

def helper(x):
    return x + 1
"""

PATCH = """\
diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -2,3 +2,3 @@ class A:
     def f(self):
-        x = 1
+        x = 2
         return helper(x)
@@ -6,2 +6,3 @@ def helper(x):
 def helper(x):
+    x = abs(x)
     return x + 1
diff --git a/pkg/new.py b/pkg/new.py
--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1 @@
+print("hi")
"""


def test_changed_lines_and_enclosing():
    lines = changed_lines(PATCH)
    assert dict(lines) == {"pkg/mod.py": {3, 6}}
    assert pyast.enclosing_functions(SRC, lines["pkg/mod.py"]) == {"A.f", "helper"}


def test_callees_and_outline():
    assert pyast.callees(SRC, "A.f") == ["helper"]
    assert pyast.outline(SRC)[1].strip().startswith("def f")


def test_parse_call():
    assert parse_call('think\n```json\n{"tool": "grep", "args": {"pattern": "x"}}\n```') == ("grep", {"pattern": "x"})
    assert parse_call("no json here") is None


def test_score():
    s = score(["a.py", "b.py"], ["./a.py::A.f"], ["b.py"], ["a.py::A.f"])
    assert s == {"file_acc1": False, "file_hit5": True, "file_all5": True, "func_hit5": True}


def test_workspace_tools(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(SRC)
    ws = Workspace(tmp_path)
    assert "mod.py" in ws.list_dir("pkg")
    assert "3:         x = 1" in ws.read_file("pkg/mod.py", 1, 5)
    assert "def helper" in ws.outline("pkg/mod.py")
    assert "pkg/mod.py" in ws.repo_map("helper is broken in mod")
    assert "pkg/mod.py:6" in ws.find_definition("helper")

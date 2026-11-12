"""Dump the exact OpenAI-format tool schemas the harness sends to the model.

Builds swegemma's tool callables with a dummy context, wraps each in ADK's
FunctionTool, and converts the declaration with the same LiteLlm helper the
inference path uses, so training examples render with identical tool text.

Usage (lab WSL): /opt/swe/bin/python dump_tool_schemas.py out.json
"""
import json
import sys
from types import SimpleNamespace

from google.adk.models import lite_llm
from google.adk.tools.function_tool import FunctionTool
from swegemma.tools import create_tools

V3_TOOLS = [
    "run_command", "read_file", "edit_file", "write_file", "get_status",
    "submit_patch", "get_code_neighbors", "search_similar_code", "get_code_subgraph",
]


def main(out_path):
    tools = create_tools(SimpleNamespace())
    schemas = []
    for name in V3_TOOLS:
        decl = FunctionTool(tools[name])._get_declaration()
        schemas.append(lite_llm._function_declaration_to_tool_param(decl))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(schemas, f, indent=1)
    for s in schemas:
        fn = s["function"]
        print(fn["name"], "params:", list(fn.get("parameters", {}).get("properties", {})))


if __name__ == "__main__":
    main(sys.argv[1])

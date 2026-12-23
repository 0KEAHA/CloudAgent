"""Read-only check plus an optional PATCH ARTIFACT for the inspected upstream.

Never edits the existing Lightning repository. The patch only addresses invalid
JSON arguments on Chat Completions; it is not a blanket protocol compatibility fix.
"""
from __future__ import annotations

import argparse
import difflib
import importlib.util
from pathlib import Path


def check(root: Path, patch_output: Path | None):
    path = root / "src/agl_code/protocols.py"
    spec = importlib.util.spec_from_file_location("inspected_lightning_protocols", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reply = {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "test", "type": "function", "function": {"name": "data_aggregate", "arguments": '{"metric":'}}]}}]}
    tools = [{"type": "function", "function": {"name": "data_aggregate", "parameters": {"type": "object"}}}]
    try:
        result = module.client_chat(reply, tools)
        assert result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"metric":'
        print("PASS: invalid model-generated JSON survives the Chat protocol adapter")
        return
    except ValueError as error:
        print(f"COMPATIBILITY GAP: {type(error).__name__} drops a policy-originated malformed action")
    if patch_output:
        before = path.read_text()
        needle = '                arguments = json.loads(function["arguments"])\n'
        if before.count(needle) != 1:
            raise SystemExit("Upstream source changed; inspect manually, no patch generated")
        replacement = ('                try:\n'
                       '                    arguments = json.loads(function["arguments"])\n'
                       '                except json.JSONDecodeError:\n'
                       '                    # Preserve the policy action; the tool layer reports invalid JSON.\n'
                       '                    continue\n')
        after = before.replace(needle, replacement)
        patch_output.parent.mkdir(parents=True, exist_ok=True)
        patch_output.write_text("".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                fromfile="a/src/agl_code/protocols.py", tofile="b/src/agl_code/protocols.py")))
        # Compile and execute the prospective module in memory; original file is unchanged.
        namespace = {"__name__": "prospective_protocols"}
        exec(compile(after, "prospective_protocols.py", "exec"), namespace)
        result = namespace["client_chat"](reply, tools)
        assert result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"metric":'
        print(f"Wrote {patch_output}; minimal prospective regression passed; upstream not modified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repository", type=Path)
    parser.add_argument("--patch-output", type=Path)
    args = parser.parse_args()
    check(args.repository, args.patch_output)

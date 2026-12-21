"""Claude Code PostToolUse hook: after Claude edits a .py file, check it compiles.

PostToolUse runs AFTER the edit, so it cannot undo it. Exiting with code 2 sends
stderr back to Claude as feedback, so it fixes the syntax error on its next step.
"""
import json
import py_compile
import sys

event = json.load(sys.stdin)
path = event.get("tool_input", {}).get("file_path", "")
if path.endswith(".py"):
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as err:
        print(f"Syntax error after edit in {path}:\n{err.msg}", file=sys.stderr)
        sys.exit(2)
sys.exit(0)
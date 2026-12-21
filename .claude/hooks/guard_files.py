"""Claude Code PreToolUse hook: block edits to secrets and generated data.

Claude Code sends the pending tool call as JSON on stdin, e.g.
  {"tool_name": "Edit", "tool_input": {"file_path": "/repo/.env", ...}, ...}
Exit code 2 = BLOCK the call; the stderr text is shown to Claude as the reason.
Exit code 0 = no objection (normal permission rules apply).
"""
import json
import sys
from pathlib import PurePath

event = json.load(sys.stdin)
path = PurePath(event.get("tool_input", {}).get("file_path", ""))

if path.name.startswith(".env") and path.name != ".env.example":
    print("Blocked: .env holds secrets. Edit .env.example instead.", file=sys.stderr)
    sys.exit(2)
if "data" in path.parts and path.suffix in {".csv", ".jsonl", ".txt"}:
    print("Blocked: files in data/ are generated. Change claimsense/data/generate.py and re-run it.",
          file=sys.stderr)
    sys.exit(2)
sys.exit(0)
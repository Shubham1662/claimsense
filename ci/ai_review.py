"""AI code review for pull requests (Scenario 5: Continuous Integration).

  git diff ──per file──> Claude (forced JSON via tool schema) ──> code filters ──> review.json
                                                                                 └> markdown summary

False-positive reduction, in layers:
  1. Explicit review criteria: what to report AND what NOT to report (style, naming...).
  2. Each finding must quote the exact changed line as evidence.
  3. Code drops findings whose evidence is not literally in the diff (hallucinated lines),
     findings below a confidence threshold, and low-severity nits.
  4. Review each file separately (focused attention) in an independent session:
     the reviewer did not write the code, so it does not inherit the author's assumptions.

Usage (locally or in GitHub Actions):
  python ci/ai_review.py --base origin/main --out review.json [--fail-on-high]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # allow "python ci/ai_review.py"

from claimsense.config import settings  # noqa: E402
from claimsense.llm import call_forced_tool, get_client  # noqa: E402

REVIEW_TOOL = {
    "name": "submit_review",
    "description": "Submit review findings for ONE file's diff. Return an empty list if nothing qualifies.",
    "input_schema": {"type": "object", "required": ["findings"], "properties": {"findings": {
        "type": "array", "items": {"type": "object",
                                   "required": ["line", "severity", "category", "evidence", "issue", "fix", "confidence"],
                                   "properties": {
                                       "line": {"type": "integer", "description": "Line number in the new file"},
                                       "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                                       "category": {"type": "string", "enum": [
                                           "bug", "security", "phi_privacy", "actuarial_logic", "missing_test"]},
                                       "evidence": {"type": "string", "description": "Exact added line copied from the diff"},
                                       "issue": {"type": "string"},
                                       "fix": {"type": "string"},
                                       "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}}}},
}

REVIEW_SYSTEM = """You review pull-request diffs for a health-insurance analytics codebase.

REPORT ONLY:
- bug: wrong results, crashes, unhandled None, off-by-one, wrong pandas join/groupby.
- security: secrets in code, shell/SQL injection, unsafe deserialization.
- phi_privacy: member names, DOB, IDs or other personal data written to logs, prompts or outputs that don't need them.
- actuarial_logic: wrong PMPM/loss-ratio denominators, including pending claims as reported, wrong IBNR math.
- missing_test: new public function with branching logic and no test in the diff.

DO NOT REPORT: style, naming, formatting, docstrings, type hints, import order, anything a linter
catches, or speculative issues you cannot point to in the added lines. When unsure, leave it out.

Severity: high = wrong numbers or data exposure in production; medium = likely bug in an edge case;
low = minor. Only comment on lines starting with '+'.

Example of a REAL finding: evidence "+    pmpm = paid / len(members)" -> actuarial_logic, high:
PMPM must divide by member MONTHS, not member count.
Example of a FALSE POSITIVE to avoid: "+    df = df.copy()" -> "unnecessary copy" (style/perf nit, skip)."""


def git_diff(base: str) -> str:
    return subprocess.run(["git", "diff", "--unified=3", f"{base}...HEAD", "--", "*.py"],
                          capture_output=True, text=True, check=True).stdout


def split_by_file(diff: str) -> dict[str, str]:
    """Split a unified diff into {filename: diff_text}."""
    files, current = {}, None
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            current = line.split(" b/")[-1]
            files[current] = ""
        if current:
            files[current] += line + "\n"
    return files


def filter_findings(findings: list[dict], file_diff: str, min_conf: float) -> list[dict]:
    """Deterministic false-positive filter applied AFTER the model."""
    added = {l[1:].strip() for l in file_diff.splitlines() if l.startswith("+") and not l.startswith("+++")}
    kept = []
    for f in findings:
        evidence = f.get("evidence", "").lstrip("+").strip()
        if f.get("severity") == "low" or f.get("confidence", 0) < min_conf:
            continue
        if not evidence or evidence not in added:       # model quoted a line that is not in the diff
            continue
        kept.append(f)
    return kept


def review(diff: str, client=None, min_conf: float | None = None) -> list[dict]:
    client = client or get_client()
    min_conf = settings.review_min_confidence if min_conf is None else min_conf
    all_findings = []
    for path, file_diff in split_by_file(diff).items():
        if path.startswith("tests/"):
            continue
        data, _ = call_forced_tool(client, model=settings.agent_model, system=REVIEW_SYSTEM, tool=REVIEW_TOOL,
                                   messages=[{"role": "user", "content": f"File: {path}\n<diff>\n{file_diff}</diff>"}])
        for f in filter_findings(data.get("findings", []), file_diff, min_conf):
            all_findings.append({"file": path, **f})
    return all_findings


def to_markdown(findings: list[dict]) -> str:
    if not findings:
        return "### 🤖 AI review\nNo high-confidence issues found."
    rows = [f"| {f['severity']} | {f['category']} | `{f['file']}:{f['line']}` | {f['issue']} | {f['fix']} |"
            for f in findings]
    return "### 🤖 AI review\n| Severity | Category | Location | Issue | Suggested fix |\n|---|---|---|---|---|\n" \
        + "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--diff-file", help="Review a saved diff instead of running git")
    ap.add_argument("--out", default="review.json")
    ap.add_argument("--fail-on-high", action="store_true")
    a = ap.parse_args()
    diff = Path(a.diff_file).read_text() if a.diff_file else git_diff(a.base)
    if not diff.strip():
        print("No Python changes to review.")
        return 0
    findings = review(diff)
    Path(a.out).write_text(json.dumps({"findings": findings}, indent=2))
    print(to_markdown(findings))
    return 1 if a.fail_on_high and any(f["severity"] == "high" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
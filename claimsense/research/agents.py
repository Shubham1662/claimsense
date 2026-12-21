"""Multi-agent actuarial research system (Scenario 3).

  Coordinator ──plan──> [subagent A] [subagent B] [subagent C]   (run in PARALLEL)
       ^                      │            │            │
       └──── structured findings with source citations ─┘
  Coordinator ──synthesis──> final report with [S#] citations + coverage gaps

Key ideas
  * Hub-and-spoke: subagents never talk to each other; everything flows via the coordinator.
  * Explicit context passing: a subagent does NOT inherit the coordinator's conversation.
    It receives only its task + the sources it needs (smaller, focused context).
  * Citations: numbers come from code (analytics.research_sources); every finding must cite
    a source_id, and uncited/unknown citations are dropped by code.
  * Error handling: a failed subagent returns a structured failure; the coordinator reports
    it as a coverage gap instead of silently pretending the analysis was complete.

Run:  python -m claimsense.research.agents "Why did 2025 costs rise and how reliable are recent months?"
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from claimsense.analytics import research_sources
from claimsense.config import settings
from claimsense.llm import first_tool_use, get_async_client, text_of

SUBAGENTS: dict[str, dict] = {
    "cost_trend_analyst": {
        "sources": ["S1", "S2", "S3"],
        "role": "You analyse PMPM and loss-ratio trends by service category and month.",
    },
    "pharmacy_analyst": {
        "sources": ["S2", "S5"],
        "role": "You analyse pharmacy cost drivers, e.g. specific drug codes driving spend growth.",
    },
    "reserving_analyst": {
        "sources": ["S1", "S4"],
        "role": "You analyse claim completion and IBNR, and warn when recent months are immature.",
    },
}

PLAN_TOOL = {
    "name": "assign_research_tasks",
    "description": "Split the user's question into 1-3 focused tasks, each for one specialist.",
    "input_schema": {"type": "object", "required": ["tasks"], "properties": {"tasks": {
        "type": "array", "minItems": 1, "maxItems": 3, "items": {
            "type": "object", "required": ["agent", "task"], "properties": {
                "agent": {"type": "string", "enum": list(SUBAGENTS)},
                "task": {"type": "string", "description": "A self-contained instruction; the specialist "
                                                           "cannot see this conversation."}}}}}},
}

FINDINGS_TOOL = {
    "name": "report_findings",
    "description": "Report findings. Every finding must cite the source_id(s) its numbers come from.",
    "input_schema": {"type": "object", "required": ["findings", "limitations"], "properties": {
        "findings": {"type": "array", "items": {"type": "object", "required": ["finding", "source_ids"],
                                                "properties": {
                                                    "finding": {"type": "string"},
                                                    "source_ids": {"type": "array", "items": {"type": "string"}}}}},
        "limitations": {"type": "array", "items": {"type": "string"}}}},
}

COORDINATOR_SYSTEM = (
    "You coordinate actuarial research on a SYNTHETIC US health plan. Specialists: "
    + "; ".join(f"{k}: {v['role']}" for k, v in SUBAGENTS.items())
    + ". Only assign the specialists the question actually needs."
)


@dataclass
class SubagentResult:
    agent: str
    task: str
    status: str                                   # ok | failed
    findings: list[dict] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class ResearchReport:
    question: str
    plan: list[dict]
    results: list[SubagentResult]
    report: str
    invalid_citations: list[str]


async def plan(client: Any, question: str) -> list[dict]:
    resp = await client.messages.create(
        model=settings.agent_model, max_tokens=800, system=COORDINATOR_SYSTEM,
        messages=[{"role": "user", "content": question}],
        tools=[PLAN_TOOL], tool_choice={"type": "tool", "name": PLAN_TOOL["name"]})
    return first_tool_use(resp).input["tasks"]


async def run_subagent(client: Any, agent: str, task: str, sources: dict[str, dict],
                       timeout_s: float = 90) -> SubagentResult:
    spec = SUBAGENTS[agent]
    allowed = {sid: sources[sid] for sid in spec["sources"]}
    context = "\n".join(f"<source id=\"{sid}\" title=\"{s['title']}\">{json.dumps(s, default=str)}</source>"
                        for sid, s in allowed.items())
    system = (f"{spec['role']} Use ONLY the sources provided. Cite source ids for every number. "
              "If the sources cannot answer something, say so in limitations.")
    try:
        resp = await asyncio.wait_for(client.messages.create(
            model=settings.agent_model, max_tokens=1500, system=system,
            messages=[{"role": "user", "content": f"{context}\n\nTask: {task}"}],
            tools=[FINDINGS_TOOL], tool_choice={"type": "tool", "name": FINDINGS_TOOL["name"]}), timeout_s)
        data = first_tool_use(resp).input
    except Exception as exc:                       # timeout, API error, malformed output...
        return SubagentResult(agent, task, "failed", error=f"{type(exc).__name__}: {exc}")
    # Code-level citation check: keep only findings whose citations are real and were provided.
    kept = [f for f in data.get("findings", []) if f.get("source_ids") and set(f["source_ids"]) <= set(allowed)]
    dropped = len(data.get("findings", [])) - len(kept)
    limits = list(data.get("limitations", [])) + ([f"{dropped} uncited finding(s) removed"] if dropped else [])
    return SubagentResult(agent, task, "ok", kept, limits)


async def synthesize(client: Any, question: str, results: list[SubagentResult], titles: dict[str, str]) -> str:
    payload = [r.__dict__ for r in results]        # findings only, not full subagent transcripts
    resp = await client.messages.create(
        model=settings.agent_model, max_tokens=1800,
        system=COORDINATOR_SYSTEM + " Write a concise markdown report for an actuary. Keep every [S#] "
               "citation from the findings. Do not add numbers that are not in the findings. End with a "
               "'Coverage gaps' section listing failed specialists and limitations.",
        messages=[{"role": "user", "content": f"Question: {question}\nSources: {json.dumps(titles)}\n"
                                              f"Findings: {json.dumps(payload)}"}])
    return text_of(resp)


async def research(question: str, client: Any = None) -> ResearchReport:
    client = client or get_async_client()
    sources = {s["source_id"]: s for s in research_sources()}
    tasks = await plan(client, question)
    # Parallel fan-out: all subagents run at the same time.
    results = await asyncio.gather(*(run_subagent(client, t["agent"], t["task"], sources) for t in tasks))
    report = await synthesize(client, question, list(results), {k: v["title"] for k, v in sources.items()})
    invalid = sorted(set(re.findall(r"\[(S\d+)\]", report)) - set(sources))
    return ResearchReport(question, tasks, list(results), report, invalid)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Why did 2025 costs rise, and how reliable are the most recent months?"
    r = asyncio.run(research(q))
    for res in r.results:
        print(f"- {res.agent}: {res.status} ({len(res.findings)} findings) {res.error or ''}")
    print("\n" + r.report)
    if r.invalid_citations:
        print("WARNING: report cites unknown sources:", r.invalid_citations)
"""The same support agent, rebuilt on the Claude Agent SDK (Scenario 1, SDK flavour).

Compare with support/agent.py:
  * No hand-written loop: the SDK runs the agentic loop (the same engine as Claude Code).
  * Our tools become an IN-PROCESS MCP server via @tool + create_sdk_mcp_server.
  * Guardrails are real SDK hooks: a PreToolUse callback can DENY a tool call.
  * Tool names seen by hooks are namespaced: mcp__<server>__<tool>.

Install: pip install claude-agent-sdk   (the package bundles the Claude Code CLI)
Run:     python -m claimsense.support.agent_sdk_version
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher,
                              ResultMessage, TextBlock, create_sdk_mcp_server, tool)

from claimsense.config import settings
from claimsense.support import tools as T
from claimsense.support.agent import SYSTEM_PROMPT

SERVER = "claims"
STATE: dict[str, Any] = {"verified_member_id": None}


def _as_mcp(result: dict) -> dict:
    """Convert our dict result into the MCP tool-result shape the SDK expects."""
    return {"content": [{"type": "text", "text": json.dumps(result)}], "is_error": bool(result.get("isError"))}


def _schema(name: str) -> dict:
    return next(s["input_schema"] for s in T.TOOL_SCHEMAS if s["name"] == name)


def _desc(name: str) -> str:
    return next(s["description"] for s in T.TOOL_SCHEMAS if s["name"] == name)


@tool("verify_member", _desc("verify_member"), _schema("verify_member"))
async def verify_member(args: dict) -> dict:
    result = T.verify_member(**args)
    if not result.get("isError"):
        STATE["verified_member_id"] = result["member_id"]
    return _as_mcp(result)


@tool("get_claim_status", _desc("get_claim_status"), _schema("get_claim_status"))
async def get_claim_status(args: dict) -> dict:
    return _as_mcp(T.get_claim_status(**args))


@tool("get_premium_balance", _desc("get_premium_balance"), _schema("get_premium_balance"))
async def get_premium_balance(args: dict) -> dict:
    return _as_mcp(T.get_premium_balance(**args))


@tool("issue_premium_refund", _desc("issue_premium_refund"), _schema("issue_premium_refund"))
async def issue_premium_refund(args: dict) -> dict:
    return _as_mcp(T.issue_premium_refund(**args))


@tool("escalate_to_human", _desc("escalate_to_human"), _schema("escalate_to_human"))
async def escalate_to_human(args: dict) -> dict:
    return _as_mcp(T.escalate_to_human(**args))


def deny(event: str, reason: str) -> dict:
    """The SDK's hook output format for blocking a tool call."""
    return {"hookSpecificOutput": {"hookEventName": event, "permissionDecision": "deny",
                                   "permissionDecisionReason": reason}}


async def guard_account_tools(input_data: dict, tool_use_id: str | None, context: Any) -> dict:
    """PreToolUse hook: prerequisite gate + refund limit, enforced by code."""
    name = input_data["tool_name"].split("__")[-1]          # mcp__claims__issue_premium_refund -> issue_premium_refund
    args = input_data["tool_input"]
    if name in {"get_claim_status", "get_premium_balance", "issue_premium_refund"} \
            and STATE["verified_member_id"] != args.get("member_id"):
        return deny(input_data["hook_event_name"], "Identity not verified. Call verify_member first.")
    if name == "issue_premium_refund" and float(args.get("amount", 0)) > settings.refund_auto_limit_usd:
        return deny(input_data["hook_event_name"],
                    f"Refunds over ${settings.refund_auto_limit_usd:.0f} require a human. Call escalate_to_human.")
    return {}                                                  # no decision: allow normally


def build_options() -> ClaudeAgentOptions:
    server = create_sdk_mcp_server(name=SERVER, version="1.0.0",
                                   tools=[verify_member, get_claim_status, get_premium_balance,
                                          issue_premium_refund, escalate_to_human])
    tool_names = [f"mcp__{SERVER}__{s['name']}" for s in T.TOOL_SCHEMAS]
    return ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT,
        model=settings.agent_model,
        mcp_servers={SERVER: server},
        allowed_tools=tool_names,                 # auto-approve only our tools
        disallowed_tools=["Bash", "Write", "Edit", "Read", "WebFetch", "WebSearch"],  # support bot needs none
        hooks={"PreToolUse": [HookMatcher(matcher=f"mcp__{SERVER}__.*", hooks=[guard_account_tools])]},
        max_turns=10,
    )


async def main() -> None:
    async with ClaudeSDKClient(options=build_options()) as client:
        print("ClaimSense (Agent SDK). Type 'quit' to exit.")
        while (text := input("\nYou: ").strip()) not in {"quit", "exit"}:
            await client.query(text)
            async for message in client.receive_response():
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            print(f"Agent: {block.text}")
                elif isinstance(message, ResultMessage):
                    print(f"[turns={message.num_turns} cost=${message.total_cost_usd or 0:.4f}]")


if __name__ == "__main__":
    asyncio.run(main())

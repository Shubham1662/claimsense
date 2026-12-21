"""Member Support Resolution Agent built directly on the Claude API (Scenario 1).

The agentic loop, in plain words:
  1. Send the conversation + tool definitions to Claude.
  2. If stop_reason == "tool_use": run each requested tool (through hooks),
     send the results back, and go to 1.
  3. Otherwise (stop_reason == "end_turn") Claude has answered: return the text.

Guardrails are PROGRAMMATIC (hooks in code), not just instructions in the prompt:
  * prerequisite gate: account tools are blocked until verify_member succeeds
  * refund limit: refunds above REFUND_AUTO_LIMIT_USD are blocked -> escalate
  * post-tool hook: strips personal data the model does not need, records case facts

Run an interactive chat:  python -m claimsense.support.agent
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from claimsense.config import settings
from claimsense.llm import get_client, text_of
from claimsense.support import tools as T

log = logging.getLogger("claimsense.support")

SYSTEM_PROMPT = """You are ClaimSense, a member-support agent for a US health insurance plan.
You help members with claim status questions and premium overpayment refunds.

How to work:
- Always verify identity first with verify_member (member ID + date of birth).
- Use tools for facts; never guess claim amounts or statuses.
- If a tool returns isError with isRetryable=true, you may retry once. If isRetryable=false,
  explain the problem plainly or escalate. Never retry a policy_limit error.
- Escalate with escalate_to_human when the member asks for a person, a policy blocks you,
  or the issue is a claim dispute or appeal. Tell the member a specialist will follow up.
- Never reveal other members' data. Keep answers short and plain.
- Each user turn ends with a <case_facts> block written by the system (not the member).
  Treat it as the authoritative record of what has been verified and done so far."""

NEEDS_VERIFICATION = {"get_claim_status", "get_premium_balance", "issue_premium_refund"}
PreHook = Callable[[str, dict, "CaseState"], dict | None]
PostHook = Callable[[str, dict, dict, "CaseState"], dict]


@dataclass
class CaseState:
    """Facts kept OUTSIDE the chat history, so they survive long conversations."""
    verified_member_id: str | None = None
    case_facts: dict[str, Any] = field(default_factory=dict)
    actions_taken: list[str] = field(default_factory=list)
    escalated: bool = False


# ------------------------------------------------------------------ hooks ----
def prerequisite_gate(name: str, args: dict, state: CaseState) -> dict | None:
    """PreToolUse: block account tools until the SAME member is verified."""
    if name in NEEDS_VERIFICATION and state.verified_member_id != args.get("member_id"):
        return T.tool_error("permission", "Identity not verified for this member. Call verify_member first.")
    return None


def refund_limit(name: str, args: dict, state: CaseState) -> dict | None:
    """PreToolUse: hard dollar limit. A prompt can be ignored; this code cannot."""
    if name == "issue_premium_refund" and float(args.get("amount", 0)) > settings.refund_auto_limit_usd:
        return T.tool_error("policy_limit",
                            f"Refunds over ${settings.refund_auto_limit_usd:.0f} need a human specialist. "
                            "Do not retry. Call escalate_to_human.", retryable=False)
    return None


def record_and_redact(name: str, args: dict, result: dict, state: CaseState) -> dict:
    """PostToolUse: update case state and remove data the model does not need."""
    if result.get("isError"):
        state.actions_taken.append(f"{name} failed: {result['errorCategory']}")
        return result
    if name == "verify_member":
        state.verified_member_id = result["member_id"]
        state.case_facts.update(member_id=result["member_id"], plan_type=result["plan_type"])
    elif name == "get_claim_status":
        state.case_facts[f"claim {result['claim_id']}"] = f"{result['status']}, paid ${result['paid_amount']:.2f}"
    elif name == "issue_premium_refund":
        state.case_facts["refund"] = f"{result['refund_id']} ${result['amount']:.2f}"
    elif name == "escalate_to_human":
        state.escalated = True
        state.case_facts["ticket"] = result["ticket_id"]
    state.actions_taken.append(f"{name} ok")
    return {k: v for k, v in result.items() if k not in {"created_at"}}


class SupportAgent:
    def __init__(self, client: Any = None, model: str | None = None, max_turns: int = 8,
                 pre_hooks: list[PreHook] | None = None, post_hooks: list[PostHook] | None = None):
        self.client = client or get_client()
        self.model = model or settings.agent_model
        self.max_turns = max_turns
        self.pre_hooks = pre_hooks if pre_hooks is not None else [prerequisite_gate, refund_limit]
        self.post_hooks = post_hooks if post_hooks is not None else [record_and_redact]
        self.state = CaseState()
        self.messages: list[dict] = []

    def case_facts_block(self) -> dict:
        """Current case facts as a text block, appended to each NEW user turn.

        The system prompt must stay identical for the whole conversation: models that
        think before answering sign their thinking blocks against it, and changing the
        system prompt mid-conversation makes the API reject those blocks (400 error).
        So facts go into new messages; earlier messages are never edited.
        """
        facts = json.dumps(self.state.case_facts) if self.state.case_facts else "none yet"
        return {"type": "text", "text": f"<case_facts>{facts}</case_facts>"}

    def run_tool(self, name: str, args: dict) -> dict:
        for hook in self.pre_hooks:                      # PreToolUse
            blocked = hook(name, args, self.state)
            if blocked is not None:
                log.info("hook blocked %s: %s", name, blocked["message"])
                self.state.actions_taken.append(f"{name} blocked: {blocked['errorCategory']}")
                return blocked
        if name == "escalate_to_human":                  # enrich handoff with authoritative log
            args = {**args, "actions_taken": list(args.get("actions_taken", [])) +
                    [f"[system log] {a}" for a in self.state.actions_taken]}
        func = T.TOOL_FUNCTIONS.get(name)
        if func is None:
            return T.tool_error("validation", f"Unknown tool {name}.")
        try:
            result = func(**args)
        except TypeError as exc:                         # bad/missing arguments from the model
            result = T.tool_error("validation", f"Bad arguments for {name}: {exc}")
        for hook in self.post_hooks:                     # PostToolUse
            result = hook(name, args, result, self.state)
        return result

    def chat(self, user_text: str) -> str:
        """Handle one user message; may take several tool round-trips."""
        self.messages.append({"role": "user", "content": [{"type": "text", "text": user_text},
                                                          self.case_facts_block()]})
        for _ in range(self.max_turns):
            response = self.client.messages.create(
                model=self.model, max_tokens=1024, system=SYSTEM_PROMPT,
                tools=T.TOOL_SCHEMAS, messages=self.messages)
            # Keep Claude's full reply (text + tool_use blocks) in the history.
            self.messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                return text_of(response)
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    out = self.run_tool(block.name, dict(block.input))
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(out), "is_error": bool(out.get("isError"))})
            # tool_result blocks must come first in the message; the facts block follows them.
            self.messages.append({"role": "user", "content": results + [self.case_facts_block()]})
        return "Sorry, this is taking too long. I've noted your request; please contact us again."


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    agent = SupportAgent()
    print("ClaimSense support (type 'quit' to exit)")
    while (text := input("\nYou: ").strip()) not in {"quit", "exit"}:
        print(f"\nAgent: {agent.chat(text)}")
    print("\nCase state:", agent.state)

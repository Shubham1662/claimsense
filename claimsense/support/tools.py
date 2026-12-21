from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from functools import lru_cache
import pandas as pd
from claimsense.config import settings

CLAIMS_SYSTEM_DOWN = False   # flip to True in tests/demos to simulate an outage


def tool_error(category: str, message: str, retryable: bool = False, **extra) -> dict:
    """Categories: validation | not_found | permission | business_rule | policy_limit | transient."""
    return {"isError": True, "errorCategory": category, "isRetryable": retryable, "message": message, **extra}

@lru_cache(maxsize=1)
def _members() -> pd.DataFrame:
    return pd.read_csv(settings.data_dir / "members.csv", dtype={"zip_code": str}).set_index("member_id")

@lru_cache(maxsize=1)
def _claims() -> pd.DataFrame:
    return pd.read_csv(settings.data_dir / "claims.csv", dtype={"provider_npi": str}).set_index("claim_id")

def _append_jsonl(name: str, record: dict) -> None:
    with open(settings.data_dir / name, "a") as f:
        f.write(json.dumps(record) + "\n")

# ----------------------------------------------------------------- tools ----
def verify_member(member_id: str, dob: str) -> dict:
    """Identity check. Must succeed before any account-specific tool is used."""
    if member_id not in _members().index:
        return tool_error("not_found", f"No member with id {member_id}.")
    if _members().loc[member_id, "dob"] != dob:
        return tool_error("permission", "Date of birth does not match our records.")
    m = _members().loc[member_id]
    return {"verified": True, "member_id": member_id, "first_name": m["first_name"], "plan_type": m["plan_type"]}

def get_claim_status(member_id: str, claim_id: str) -> dict:
    if CLAIMS_SYSTEM_DOWN:
        return tool_error("transient", "Claims system timed out. Safe to retry.", retryable=True)
    if claim_id not in _claims().index:
        return tool_error("not_found", f"Claim {claim_id} not found. Ask the member to re-check the ID.")
    c = _claims().loc[claim_id]
    if c["member_id"] != member_id:
        return tool_error("permission", "This claim belongs to a different member.")
    return {"claim_id": claim_id, "status": c["status"], "service_date": c["service_date"],
            "category": c["category"], "billed_amount": float(c["billed_amount"]),
            "allowed_amount": float(c["allowed_amount"]), "paid_amount": float(c["paid_amount"]),
            "member_responsibility": round(float(c["allowed_amount"] - c["paid_amount"]), 2)}

def get_premium_balance(member_id: str) -> dict:
    m = _members().loc[member_id]
    return {"member_id": member_id, "overpaid_premium_credit": float(m["premium_balance"]),
            "monthly_premium": float(m["monthly_premium"])}

def issue_premium_refund(member_id: str, amount: float, reason: str) -> dict:
    """Refund an overpaid premium credit. The dollar LIMIT is enforced by a hook, not here."""
    if amount <= 0:
        return tool_error("validation", "Refund amount must be positive.")
    credit = float(_members().loc[member_id, "premium_balance"])
    if amount > credit:
        return tool_error("business_rule", f"Refund {amount:.2f} exceeds available credit {credit:.2f}.")
    refund = {"refund_id": f"RF-{uuid.uuid4().hex[:8].upper()}", "member_id": member_id, "amount": amount,
              "reason": reason, "created_at": datetime.now(timezone.utc).isoformat()}
    _append_jsonl("refunds.jsonl", refund)
    return {"refunded": True, **refund}

def escalate_to_human(member_id: str, issue_summary: str, actions_taken: list[str], reason: str,
                      priority: str = "normal") -> dict:
    """Create a ticket a human can act on WITHOUT reading the whole chat (a context handoff)."""
    ticket = {"ticket_id": f"ESC-{uuid.uuid4().hex[:6].upper()}", "member_id": member_id,
              "issue_summary": issue_summary, "actions_taken": actions_taken, "reason": reason,
              "priority": priority, "created_at": datetime.now(timezone.utc).isoformat()}
    _append_jsonl("escalations.jsonl", ticket)
    return {"escalated": True, **ticket}

TOOL_FUNCTIONS = {f.__name__: f for f in
                  [verify_member, get_claim_status, get_premium_balance, issue_premium_refund, escalate_to_human]}

# Tool descriptions are how Claude chooses tools: say WHAT, WHEN, and WHEN NOT.
TOOL_SCHEMAS = [
    {"name": "verify_member",
     "description": "Verify the caller's identity with member ID and date of birth. Call this FIRST, before any "
                    "tool that reads or changes a member's account.",
     "input_schema": {"type": "object", "required": ["member_id", "dob"], "properties": {
         "member_id": {"type": "string", "description": "Member ID like M100123"},
         "dob": {"type": "string", "description": "Date of birth YYYY-MM-DD"}}}},
    {"name": "get_claim_status",
     "description": "Look up one medical/pharmacy claim: status, billed, allowed, paid and what the member owes. "
                    "Use for questions about a specific claim ID. Not for premium/billing questions.",
     "input_schema": {"type": "object", "required": ["member_id", "claim_id"], "properties": {
         "member_id": {"type": "string"}, "claim_id": {"type": "string", "description": "e.g. C20250012345"}}}},
    {"name": "get_premium_balance",
     "description": "Get the member's monthly premium and any overpaid premium credit available for refund. "
                    "Use before issue_premium_refund.",
     "input_schema": {"type": "object", "required": ["member_id"], "properties": {"member_id": {"type": "string"}}}},
    {"name": "issue_premium_refund",
     "description": "Refund overpaid PREMIUM credit to the member. Only for premium overpayments, never for "
                    "claim payment disputes. Amount must not exceed the available credit.",
     "input_schema": {"type": "object", "required": ["member_id", "amount", "reason"], "properties": {
         "member_id": {"type": "string"}, "amount": {"type": "number", "description": "USD"},
         "reason": {"type": "string"}}}},
    {"name": "escalate_to_human",
     "description": "Hand the case to a human specialist. Use when: the member asks for a human, a policy limit "
                    "blocks you, the issue is a claim dispute/appeal, or you cannot resolve it with your tools. "
                    "Write a summary a specialist can act on without reading the chat.",
     "input_schema": {"type": "object", "required": ["member_id", "issue_summary", "actions_taken", "reason"],
                      "properties": {
                          "member_id": {"type": "string"},
                          "issue_summary": {"type": "string"},
                          "actions_taken": {"type": "array", "items": {"type": "string"}},
                          "reason": {"type": "string"},
                          "priority": {"type": "string", "enum": ["normal", "high"]}}}},
]
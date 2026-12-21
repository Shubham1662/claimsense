"""Small helpers around the Anthropic Python SDK (the Claude API).

Why a wrapper?
  * One place to create clients (API key, retries, timeouts).
  * One helper for "forced tool use", the most reliable way to get JSON
    that matches a schema out of Claude.
  * Every function takes the client as a parameter, so tests can pass a
    fake client and run with no network and no API key.
"""
from __future__ import annotations
import logging
from typing import Any
import anthropic
from claimsense.config import settings
log = logging.getLogger(__name__)


def get_client() -> anthropic.Anthropic:
    """Synchronous client. The SDK itself retries 429/5xx errors with backoff."""
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    return anthropic.Anthropic(api_key=settings.anthropic_api_key, max_retries=3, timeout=120)


def get_async_client() -> anthropic.AsyncAnthropic:
    """Async client, used to run several subagents in parallel."""
    if not settings.anthropic_api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    return anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key, max_retries=3, timeout=120)


def first_tool_use(response: Any) -> Any | None:
    """Return the first tool_use content block in a response, or None."""
    for block in response.content:
        if block.type == "tool_use":
            return block
    return None


def text_of(response: Any) -> str:
    """Join all text blocks of a response into one string."""
    return "".join(b.text for b in response.content if b.type == "text")


def call_forced_tool(
    client: Any,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tool: dict,
    max_tokens: int = 2000,
) -> tuple[dict, Any]:
    """Force Claude to reply by calling `tool`, and return (tool_input, raw_response).

    tool_choice={"type": "tool", "name": ...} guarantees the reply is a call
    to that tool, so the arguments follow the tool's input_schema.
    (Schema-shaped is not the same as correct: we still validate afterwards.)
    """
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
    )
    block = first_tool_use(response)
    if block is None:  # e.g. stop_reason == "max_tokens" cut the call off
        raise ValueError(f"Expected a {tool['name']} tool call, got stop_reason={response.stop_reason}")
    return dict(block.input), response

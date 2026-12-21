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


# Models that rejected forced tool_choice in this process (e.g. models that always think
# before answering). For these we switch to tool_choice="auto" plus an instruction.
_NO_FORCED_TOOL: set[str] = set()


def _forced_unsupported(exc: Exception) -> bool:
    """True for the API's 400 'tool_choice ... not supported for this model' error."""
    return getattr(exc, "status_code", None) == 400 and "tool_choice" in str(exc)


def _tool_request(model: str, system: str, messages: list[dict], tool: dict, max_tokens: int) -> dict:
    if model in _NO_FORCED_TOOL:
        # Fallback: let the model choose, but tell it plainly that it must use the tool.
        # (The system prompt then stays the same for the rest of the conversation.)
        return dict(model=model, max_tokens=max_tokens, messages=messages, tools=[tool],
                    tool_choice={"type": "auto"},
                    system=f"{system}\n\nAlways answer by calling the {tool['name']} tool. "
                           "Do not answer in plain text.")
    return dict(model=model, max_tokens=max_tokens, system=system, messages=messages, tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]})


def _nudge(messages: list[dict], response: Any, tool: dict) -> None:
    """No tool call came back in fallback mode: add the reply and a reminder, in place."""
    messages.append({"role": "assistant", "content": response.content})
    messages.append({"role": "user", "content": f"Please respond by calling the {tool['name']} tool now."})


def call_forced_tool(
    client: Any,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tool: dict,
    max_tokens: int = 4000,
) -> tuple[dict, Any]:
    """Make Claude reply by calling `tool`, and return (tool_input, raw_response).

    Preferred: tool_choice={"type": "tool", "name": ...} guarantees the reply is a call
    to that tool, so the arguments follow the tool's input_schema.
    Some models reject forced tool_choice (400 error). Then we fall back to
    tool_choice="auto" + an explicit instruction, and nudge once if needed.
    In that case `messages` may gain a reply + reminder turn (appended in place), so
    callers that continue the conversation keep a consistent history.
    (Schema-shaped is not the same as correct: we still validate afterwards.)
    max_tokens is generous because thinking models spend tokens before answering.
    """
    for _ in range(3):
        try:
            response = client.messages.create(**_tool_request(model, system, messages, tool, max_tokens))
        except Exception as exc:
            if _forced_unsupported(exc) and model not in _NO_FORCED_TOOL:
                log.info("model %s does not support forced tool_choice; using auto", model)
                _NO_FORCED_TOOL.add(model)
                continue
            raise
        block = first_tool_use(response)
        if block is not None:
            return dict(block.input), response
        if model not in _NO_FORCED_TOOL or response.stop_reason == "max_tokens":
            break
        _nudge(messages, response, tool)
    raise ValueError(f"Expected a {tool['name']} tool call, got stop_reason={response.stop_reason}")


async def acall_forced_tool(
    client: Any,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tool: dict,
    max_tokens: int = 4000,
) -> tuple[dict, Any]:
    """Async twin of call_forced_tool (same fallback rules), for parallel subagents."""
    for _ in range(3):
        try:
            response = await client.messages.create(**_tool_request(model, system, messages, tool, max_tokens))
        except Exception as exc:
            if _forced_unsupported(exc) and model not in _NO_FORCED_TOOL:
                log.info("model %s does not support forced tool_choice; using auto", model)
                _NO_FORCED_TOOL.add(model)
                continue
            raise
        block = first_tool_use(response)
        if block is not None:
            return dict(block.input), response
        if model not in _NO_FORCED_TOOL or response.stop_reason == "max_tokens":
            break
        _nudge(messages, response, tool)
    raise ValueError(f"Expected a {tool['name']} tool call, got stop_reason={response.stop_reason}")
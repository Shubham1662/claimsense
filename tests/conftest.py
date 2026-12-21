"""Shared test fixtures: synthetic data + a FAKE Claude client.

Unit tests must be fast, free and deterministic, so they never call the real API.
The fake client returns scripted responses shaped like the Anthropic SDK's objects
(response.content blocks with .type/.input/.id/.name/.text, response.stop_reason).
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

from claimsense.config import settings

_ids = itertools.count(1)


def tool_use(name: str, payload: dict) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=payload)


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def response(*blocks, stop_reason: str | None = None) -> SimpleNamespace:
    if stop_reason is None:
        stop_reason = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeClient:
    """Returns scripted responses in order and records every request it receives."""

    def __init__(self, scripted: list):
        self.scripted = list(scripted)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        item = self.scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class AsyncFakeClient(FakeClient):
    """Same, but messages.create is awaitable (for the async research agents)."""

    def __init__(self, scripted: list):
        super().__init__(scripted)

        async def acreate(**kwargs):
            return self._create(**kwargs)
        self.messages = SimpleNamespace(create=acreate)


@pytest.fixture(scope="session", autouse=True)
def synthetic_data():
    """Generate the synthetic dataset once if it is not there yet."""
    if not (settings.data_dir / "claims.csv").exists():
        from claimsense.data.generate import main
        main()
# ClaimSense – project memory for Claude Code
   
Synthetic US health-insurance claims + actuarial analytics, with Claude-powered
extraction, research agents and a member-support agent. ALL DATA IS SYNTHETIC.
  
## Commands
- Setup: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- Generate data: `python -m claimsense.data.generate`
- Tests (offline, no API key needed): `python -m pytest -q`
- App: `streamlit run app.py`
- MCP server (stdio): `python -m claimsense.mcp_server`

## Architecture (where things live)
- `claimsense/analytics.py` – deterministic pandas math (PMPM, loss ratio, trend, IBNR). No LLM here.
- `claimsense/extraction/` – schema.py (tool JSON schema + Pydantic), extractor.py (retry + routing), batch.py
- `claimsense/research/agents.py` – coordinator + parallel subagents with citations
- `claimsense/support/` – tools.py (business logic), agent.py (Claude API loop + hooks), agent_sdk_version.py
- `claimsense/mcp_server.py` – read-only MCP tools/resources over analytics
- `ci/ai_review.py` – PR review with JSON findings; `evals/` – extraction evaluation
  
## Rules
- Numbers are computed in Python, never by the LLM. Prompts may only explain and cite them.
- PMPM denominator = member MONTHS. Exclude `status == "pending"` claims from reported figures.
- Business limits (refund cap, verification) are enforced in code hooks, never only in prompts.
- Tools return structured errors via `tool_error(category, message, retryable)`; never raise to the model.
- Every Claude call goes through a client passed as a parameter so tests can use `tests/conftest.FakeClient`.
- Never log member names, DOB or IDs. Never commit `.env` or anything in `data/`.

## Testing conventions
- New logic needs a pytest test using FakeClient/AsyncFakeClient; tests must not hit the network.
- Run `python -m pytest -q` before finishing any change.

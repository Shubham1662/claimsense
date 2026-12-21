"""ClaimSense MCP server (Scenarios 1 and 4).

MCP (Model Context Protocol) is an open standard that lets any MCP client
(Claude Code, Claude Desktop, the Agent SDK, your own app) discover and call
tools and read resources from a server, without custom glue code per client.

  Tools      = actions the model can CALL (with arguments), e.g. compute IBNR.
  Resources  = read-only CONTENT the client can load as context, e.g. the data dictionary.

This server is read-only on purpose: it is for analysts and developers exploring the
data from Claude Code. Money-moving support tools stay inside the guarded support agent.

Run (stdio transport, which Claude Code starts for you via .mcp.json):
  python -m claimsense.mcp_server
"""
from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

from claimsense import analytics as A
from claimsense.support.tools import get_claim_status, tool_error

mcp = MCPServer(
    name="claimsense",
    instructions="Read-only access to SYNTHETIC health-insurance claims analytics: PMPM, loss ratio, "
                 "trend and IBNR. Read the claimsense://docs/data-dictionary resource before writing queries.",
)

DATA_DICTIONARY = """# ClaimSense data dictionary (synthetic data)
## members.csv
member_id (M + 6 digits), first_name, last_name, dob, zip_code, state, plan_type (HMO|PPO|HDHP),
monthly_premium (USD), enroll_start / enroll_end (first day of month), premium_balance (overpaid credit USD)
## claims.csv
claim_id, member_id, plan_type, category (professional|outpatient|inpatient|emergency|pharmacy),
procedure_code (CPT or NDC-...), diagnosis_code (ICD-10-CM), provider_npi (10 digits, Luhn check),
service_date, paid_date, billed_amount, allowed_amount, paid_amount, status (paid|denied|pending)
pending = paid after the valuation date (AS_OF_DATE): not yet reported -> IBNR.
"""

GLOSSARY = """# Actuarial glossary
- Member month (MM): one member enrolled for one month.
- PMPM: paid claims / member months.
- Loss ratio (MLR): paid claims / premium. ACA minimum MLR: 80% individual/small group, 85% large group.
- Trend: year-over-year change in PMPM (unit cost x utilization).
- IBNR: incurred but not reported claims liability.
- Chain ladder: estimates ultimate claims from historical payment development patterns.
- Completion factor: share of ultimate claims already paid at a given lag.
"""


@mcp.resource("claimsense://docs/data-dictionary", name="data-dictionary", mime_type="text/markdown",
              description="Column definitions for members.csv and claims.csv")
def data_dictionary() -> str:
    return DATA_DICTIONARY


@mcp.resource("claimsense://docs/glossary", name="actuarial-glossary", mime_type="text/markdown",
              description="Plain-English definitions of PMPM, MLR, trend, IBNR, chain ladder")
def glossary() -> str:
    return GLOSSARY


@mcp.tool(description="Monthly member months, premium, paid claims, PMPM and loss ratio. "
                      "Optionally limit to the last N months.")
def monthly_summary(last_n_months: int = 12) -> str:
    members, claims = A.load_data()
    df = A.monthly_summary(members, claims).tail(last_n_months)
    df["month"] = df["month"].astype(str)
    return df.round(3).to_json(orient="records")


@mcp.tool(description="Year-over-year PMPM change by service category (Jul-Sep 2025 vs Jul-Sep 2024).")
def yoy_trend() -> str:
    members, claims = A.load_data()
    return A.yoy_trend(members, claims).round(2).to_json(orient="records")


@mcp.tool(description="Paid chain-ladder IBNR estimate by incurred month, plus the total.")
def ibnr_estimate() -> str:
    _, claims = A.load_data()
    df = A.ibnr_chain_ladder(claims)
    return json.dumps({"total_ibnr": round(float(df["ibnr"].sum()), 2),
                       "by_month": json.loads(df.tail(12).round(2).to_json(orient="records"))})


@mcp.tool(description="Look up one claim by member_id and claim_id. Read-only.")
def claim_lookup(member_id: str, claim_id: str) -> str:
    if not claim_id.startswith("C"):
        return json.dumps(tool_error("validation", "claim_id must start with 'C'."))
    return json.dumps(get_claim_status(member_id, claim_id))


if __name__ == "__main__":
    mcp.run()          # default transport: stdio
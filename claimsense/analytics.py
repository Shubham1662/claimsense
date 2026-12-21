"""Deterministic actuarial analytics (plain pandas, no LLM).

Design rule: numbers are computed by CODE, never by the LLM. Claude only
reads these results, explains them and cites them by source_id. This keeps
the math auditable and stops the model from inventing figures.

Key actuarial terms
  member month (MM)  one member enrolled for one month
  PMPM               per member per month = paid claims / member months
  loss ratio (MLR)   paid claims / premium
  IBNR               incurred but not reported: claims for services that
                     already happened but have not been paid/reported yet
"""
from __future__ import annotations
from functools import lru_cache
import pandas as pd
from claimsense.config import settings

@lru_cache(maxsize=1)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load members and claims once (cached). Raises a clear error if missing."""
    m_path, c_path = settings.data_dir / "members.csv", settings.data_dir / "claims.csv"
    if not c_path.exists():
        raise FileNotFoundError("No data found. Run: python -m claimsense.data.generate")
    members = pd.read_csv(m_path, dtype={"zip_code": str})
    claims = pd.read_csv(c_path, dtype={"provider_npi": str}, parse_dates=["service_date", "paid_date"])
    return members, claims

def reported(claims: pd.DataFrame) -> pd.DataFrame:
    """Only claims known as of the valuation date (pending = not yet reported)."""
    return claims[claims["status"] != "pending"]

def member_months(members: pd.DataFrame) -> pd.DataFrame:
    """Expand enrollment windows into one row per member per month."""
    rows = []
    for m in members.itertuples():
        for month in pd.period_range(m.enroll_start, m.enroll_end, freq="M"):
            rows.append((month, m.plan_type, m.monthly_premium))
    mm = pd.DataFrame(rows, columns=["month", "plan_type", "premium"])
    return mm.groupby("month").agg(member_months=("premium", "size"), premium=("premium", "sum")).reset_index()

def monthly_summary(members: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """Month-level PMPM and loss ratio using reported claims only."""
    c = reported(claims).assign(month=lambda d: d["service_date"].dt.to_period("M"))
    paid = c.groupby("month")["paid_amount"].sum().rename("paid")
    out = member_months(members).merge(paid, on="month", how="left").fillna({"paid": 0.0})
    out["pmpm"] = out["paid"] / out["member_months"]
    out["loss_ratio"] = out["paid"] / out["premium"]
    return out

def pmpm_by_category(members: pd.DataFrame, claims: pd.DataFrame, year: int) -> pd.DataFrame:
    """Paid PMPM by service category for one calendar year."""
    mm = member_months(members)
    total_mm = mm[mm["month"].dt.year == year]["member_months"].sum()
    c = reported(claims)
    c = c[c["service_date"].dt.year == year]
    out = c.groupby("category")["paid_amount"].sum().div(total_mm).rename("pmpm").reset_index()
    return out.sort_values("pmpm", ascending=False)


def yoy_trend(members: pd.DataFrame, claims: pd.DataFrame, h2_only: bool = True) -> pd.DataFrame:
    """Year-over-year PMPM change by category (2025 vs 2024).

    h2_only=True compares Jul-Sep of each year: the latest quarter (Oct-Dec 2025)
    is still very incomplete, so including it would understate 2025.
    """
    mm = member_months(members)
    c = reported(claims).assign(month=lambda d: d["service_date"].dt.to_period("M"))
    rows = []
    for year in (2024, 2025):
        months = [pd.Period(f"{year}-{m:02d}", "M") for m in ((7, 8, 9) if h2_only else range(1, 13))]
        denom = mm[mm["month"].isin(months)]["member_months"].sum()
        by_cat = c[c["month"].isin(months)].groupby("category")["paid_amount"].sum() / denom
        rows.append(by_cat.rename(f"pmpm_{year}"))
    t = pd.concat(rows, axis=1).fillna(0.0)
    t["change_pct"] = (t["pmpm_2025"] / t["pmpm_2024"] - 1) * 100
    t["pmpm_change"] = t["pmpm_2025"] - t["pmpm_2024"]
    return t.reset_index().rename(columns={"index": "category"}).sort_values("pmpm_change", ascending=False)


def ibnr_chain_ladder(claims: pd.DataFrame, as_of: str | None = None) -> pd.DataFrame:
    """Simple paid chain-ladder IBNR estimate by service (incurred) month.

    1. Build a triangle: rows = incurred month, cols = development lag in months,
       values = cumulative paid.
    2. Age-to-age factors = volume-weighted ratio of cumulative paid at lag k+1 vs k.
    3. Completion factor at each lag = 1 / product of the remaining factors.
    4. Ultimate = paid to date / completion; IBNR = ultimate - paid to date.
    """
    as_of_p = pd.Period(as_of or settings.as_of_date, "M")
    c = reported(claims).assign(
        inc=lambda d: d["service_date"].dt.to_period("M"),
        lag=lambda d: (d["paid_date"].dt.to_period("M") - d["service_date"].dt.to_period("M")).apply(lambda x: x.n),
    )
    max_lag = 12
    c["lag"] = c["lag"].clip(upper=max_lag)
    tri = c.pivot_table(index="inc", columns="lag", values="paid_amount", aggfunc="sum", fill_value=0.0)
    tri = tri.reindex(columns=range(max_lag + 1), fill_value=0.0).cumsum(axis=1)
    # Blank out cells that are in the future relative to the as-of month.
    for inc in tri.index:
        age = (as_of_p - inc).n
        tri.loc[inc, [k for k in tri.columns if k > age]] = float("nan")

    factors = {}
    for k in range(max_lag):
        both = tri[[k, k + 1]].dropna()
        factors[k] = both[k + 1].sum() / both[k].sum() if len(both) and both[k].sum() > 0 else 1.0

    rows = []
    for inc in tri.index:
        age = min((as_of_p - inc).n, max_lag)
        paid_to_date = tri.loc[inc, age]
        cdf = 1.0
        for k in range(age, max_lag):
            cdf *= factors[k]
        rows.append(dict(incurred_month=str(inc), age_months=age, paid_to_date=paid_to_date,
                         completion=1 / cdf, ultimate=paid_to_date * cdf, ibnr=paid_to_date * (cdf - 1)))
    return pd.DataFrame(rows)


def research_sources() -> list[dict]:
    """Package analytics results as citable SOURCES for the research agents.

    Each source has a stable source_id (S1, S2, ...). Agents must cite these IDs,
    so every number in the final report can be traced back to code output.
    """
    members, claims = load_data()
    ms = monthly_summary(members, claims)
    ms["month"] = ms["month"].astype(str)
    ibnr = ibnr_chain_ladder(claims)
    recent = ibnr.tail(6)
    pharmacy = reported(claims)[reported(claims)["category"] == "pharmacy"]
    top_ndc = (pharmacy[pharmacy["service_date"] >= "2025-07-01"].groupby("procedure_code")["paid_amount"]
               .sum().sort_values(ascending=False).head(5).round(0))
    return [
        dict(source_id="S1", title="Monthly PMPM and loss ratio (reported claims)",
             data=ms.round(3).to_dict(orient="records")),
        dict(source_id="S2", title="Year-over-year PMPM by category, Jul-Sep 2025 vs Jul-Sep 2024",
             data=yoy_trend(members, claims).round(2).to_dict(orient="records")),
        dict(source_id="S3", title="PMPM by category, calendar 2024",
             data=pmpm_by_category(members, claims, 2024).round(2).to_dict(orient="records")),
        dict(source_id="S4", title="Chain-ladder IBNR, last 6 incurred months",
             data=recent.round(2).to_dict(orient="records"),
             note=f"Total IBNR all months: {ibnr['ibnr'].sum():,.0f} USD"),
        dict(source_id="S5", title="Top 5 pharmacy codes by paid amount since 2025-07",
             data=[{"code": k, "paid": v} for k, v in top_ndc.items()]),
    ]


if __name__ == "__main__":
    m, c = load_data()
    print(monthly_summary(m, c).tail(6).round({"pmpm": 2, "loss_ratio": 3}).to_string(index=False))
    print(yoy_trend(m, c).round(2).to_string(index=False))
    print(ibnr_chain_ladder(c).tail(6).round(2).to_string(index=False))
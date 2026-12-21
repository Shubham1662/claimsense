---
name: actuarial-metrics
description: Conventions for PMPM, loss ratio, trend and IBNR calculations in this repo. Use whenever
  reading, writing or reviewing code in claimsense/analytics.py or any code that computes claims metrics.
---

# Actuarial metric conventions

- **Member months** come from `analytics.member_months()`; never count members instead of months.
- **Reported claims** only: filter with `analytics.reported()` (drops `status == "pending"`).
- **PMPM** = paid_amount / member_months for the same period. **Loss ratio** = paid / premium.
- **Trend**: compare the same mature months across years (Jul–Sep). The last ~3 months are
incomplete (see completion factors), so never compare them directly.
- **IBNR**: use `analytics.ibnr_chain_ladder()`. Completion factors must be in (0, 1];
IBNR must be >= 0. Small populations make inpatient volatile: mention credibility.
- After any change, run `python -m pytest -q tests/test_analytics.py`.
  
See `reference.md` in this folder for worked formulas.

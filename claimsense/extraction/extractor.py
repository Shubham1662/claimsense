"""Structured data extraction from claim documents (Scenario 6).

Pipeline for ONE document:
  forced tool call -> Pydantic validation -> (retry with error feedback)
  -> business checks -> confidence-based routing (auto-accept or human review)

Run on one file:
  python -m claimsense.extraction.extractor data/claim_docs/DOC-001.txt
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from claimsense.config import settings
from claimsense.data.generate import npi_check_digit
from claimsense.extraction.schema import EXTRACT_TOOL, ClaimExtraction
from claimsense.llm import call_forced_tool, first_tool_use, get_client

SYSTEM_PROMPT = """You extract data from US health-insurance claim documents for a claims team.

Rules:
- Copy values only from the document. If a value is not written there, return null (or an empty list).
  A null is a correct answer; a guessed value is a wrong answer.
- Normalize dates to YYYY-MM-DD. Amounts are plain numbers (1234.5, no $ or commas).
- claim_type: only fill it if the document says it (e.g. "Claim type: professional").
- field_confidence: 1.0 = copied verbatim and unambiguous; 0.5 = had to interpret; 0.0 = absent.

Example
Document: "Member M100200 seen 03/04/2025, CPT 99213, dx J06.9, charges $210.00"
Call: member_id="M100200", service_date="2025-03-04", provider_npi=null, diagnosis_codes=["J06.9"],
      procedure_codes=["99213"], billed_amount=210.0, claim_type=null,
      field_confidence={member_id:1, service_date:1, provider_npi:0, diagnosis_codes:1,
      procedure_codes:1, billed_amount:1, claim_type:0}, notes="No NPI or claim type stated."
"""

REQUIRED_FOR_AUTO = ["member_id", "service_date", "provider_npi", "billed_amount"]


@dataclass
class ExtractionResult:
    doc_id: str
    status: str                       # auto_accepted | needs_review | failed
    record: dict[str, Any] | None = None
    reasons: list[str] = field(default_factory=list)
    attempts: int = 0
    min_confidence: float = 0.0


def valid_npi(npi: str) -> bool:
    return len(npi) == 10 and npi.isdigit() and npi_check_digit(npi[:9]) == npi[9]


def business_checks(rec: ClaimExtraction, known_members: set[str] | None) -> list[str]:
    """Semantic checks a schema cannot express. Returns a list of problems."""
    problems = []
    for f in REQUIRED_FOR_AUTO:
        if getattr(rec, f) is None:
            problems.append(f"missing {f}")
    if rec.provider_npi and not valid_npi(rec.provider_npi):
        problems.append("provider_npi fails check digit")
    if known_members is not None and rec.member_id and rec.member_id not in known_members:
        problems.append("member_id not found in eligibility file")
    as_of = date.fromisoformat(settings.as_of_date)
    if rec.service_date and not (as_of - timedelta(days=730) <= rec.service_date <= as_of):
        problems.append("service_date outside plausible window")
    if rec.billed_amount and rec.billed_amount > 500_000:
        problems.append("billed_amount unusually large")
    return problems


def route(rec: ClaimExtraction, known_members: set[str] | None) -> tuple[str, list[str], float]:
    """Confidence-based routing.

    Model self-confidence alone is poorly calibrated, so it is COMBINED with
    deterministic checks: any failed check forces human review regardless of
    how confident the model says it is.
    """
    problems = business_checks(rec, known_members)
    conf = [rec.field_confidence.get(f, 0.0) for f in REQUIRED_FOR_AUTO]
    min_conf = min(conf) if conf else 0.0
    if min_conf < settings.extraction_auto_accept:
        problems.append(f"low model confidence ({min_conf:.2f})")
    return ("needs_review" if problems else "auto_accepted"), problems, min_conf


def format_errors(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors())


def extract_document(client: Any, doc_id: str, text: str, *, known_members: set[str] | None = None,
                     model: str | None = None, max_retries: int = 2) -> ExtractionResult:
    messages: list[dict] = [{"role": "user", "content": f"<document id=\"{doc_id}\">\n{text}\n</document>"}]
    last_error = ""
    for attempt in range(1, max_retries + 2):
        data, response = call_forced_tool(client, model=model or settings.fast_model, system=SYSTEM_PROMPT,
                                          messages=messages, tool=EXTRACT_TOOL, max_tokens=1500)
        try:
            rec = ClaimExtraction.model_validate(data)
        except ValidationError as err:
            # Retry WITH the specific error: Claude sees exactly what to fix.
            last_error = format_errors(err)
            block = first_tool_use(response)
            messages += [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}]},
                {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": block.id, "is_error": True,
                    "content": f"Validation failed: {last_error}. Re-read the document and call the tool "
                               "again. Fix the format; use null if the value is not in the document.",
                }]},
            ]
            continue
        status, reasons, min_conf = route(rec, known_members)
        return ExtractionResult(doc_id, status, rec.model_dump(mode="json"), reasons, attempt, min_conf)
    return ExtractionResult(doc_id, "failed", None, [f"validation failed after retries: {last_error}"],
                            max_retries + 1)


def load_known_members() -> set[str]:
    import pandas as pd
    return set(pd.read_csv(settings.data_dir / "members.csv", usecols=["member_id"])["member_id"])


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else settings.data_dir / "claim_docs" / "DOC-001.txt")
    result = extract_document(get_client(), path.stem, path.read_text(), known_members=load_known_members())
    print(json.dumps(asdict(result), indent=2))
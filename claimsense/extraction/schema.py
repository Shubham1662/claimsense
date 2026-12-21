"""Schema for claim-document extraction (Scenario 6).

Two layers of checking, on purpose:
  1. The JSON schema (EXTRACT_TOOL) is sent to Claude. Forced tool use makes the
     reply follow its SHAPE (field names, types, enums).
  2. The Pydantic model re-validates FORMAT in our code (regexes, ranges).
     A format failure is fed back to Claude for a retry.
Business checks (does the member exist? is the NPI check digit right?) live in
extractor.py and send the record to human review instead of retrying,
because a retry cannot fix a value that is wrong or absent in the document.
"""

from __future__ import annotations
from datetime import date
import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator

ICD10_PATTERN = r"^[A-TV-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$"
MEMBER_PATTERN = r"^M\d{6}$"
CONFIDENCE_FIELDS = ["member_id", "service_date", "provider_npi", "diagnosis_codes",
                     "procedure_codes", "billed_amount", "claim_type"]

EXTRACT_TOOL = {
    "name": "record_claim_fields",
    "description": (
        "Record the fields found in ONE health-insurance claim document. "
        "Every field is required, but use null when the document does not state the value. "
        "Never guess or infer a value that is not written in the document."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "member_id": {"type": ["string", "null"], "description": "Member ID like M123456."},
            "service_date": {"type": ["string", "null"], "description": "Date of service as YYYY-MM-DD."},
            "provider_npi": {"type": ["string", "null"], "description": "10-digit rendering provider NPI."},
            "diagnosis_codes": {"type": "array", "items": {"type": "string"},
                                "description": "ICD-10-CM codes exactly as written, e.g. E11.9. Empty list if none."},
            "procedure_codes": {"type": "array", "items": {"type": "string"},
                                "description": "CPT/HCPCS codes, e.g. 99213. Empty list if none."},
            "billed_amount": {"type": ["number", "null"], "description": "Total billed charges in USD, number only."},
            "claim_type": {"type": ["string", "null"], "enum": ["professional", "institutional", "pharmacy", None],
                           "description": "Only if the document states it; otherwise null."},
            "field_confidence": {
                "type": "object",
                "description": "Your confidence 0.0-1.0 for each field name above.",
                "properties": {f: {"type": "number"} for f in CONFIDENCE_FIELDS},
                "required": CONFIDENCE_FIELDS,
            },
            "notes": {"type": ["string", "null"], "description": "Short note on any ambiguity, else null."},
        },
        "required": ["member_id", "service_date", "provider_npi", "diagnosis_codes", "procedure_codes",
                     "billed_amount", "claim_type", "field_confidence", "notes"],
    },
}

class ClaimExtraction(BaseModel):
    """Pydantic mirror of EXTRACT_TOOL's schema, with stricter format rules."""

    member_id: str | None = Field(default=None, pattern=MEMBER_PATTERN)
    service_date: date | None = None            # pydantic parses "YYYY-MM-DD" strictly
    provider_npi: str | None = Field(default=None, pattern=r"^\d{10}$")
    diagnosis_codes: list[str] = Field(default_factory=list)
    procedure_codes: list[str] = Field(default_factory=list)
    billed_amount: float | None = Field(default=None, gt=0)
    claim_type: Literal["professional", "institutional", "pharmacy"] | None = None
    field_confidence: dict[str, float] = Field(default_factory=dict)
    notes: str | None = None

    @field_validator("diagnosis_codes")
    @classmethod
    def icd10_format(cls, codes: list[str]) -> list[str]:
        bad = [c for c in codes if not re.match(ICD10_PATTERN, c)]
        if bad:
            raise ValueError(f"not valid ICD-10-CM format: {bad}")
        return codes

    @field_validator("field_confidence")
    @classmethod
    def confidence_range(cls, conf: dict[str, float]) -> dict[str, float]:
        bad = {k: v for k, v in conf.items() if not 0.0 <= v <= 1.0}
        if bad:
            raise ValueError(f"confidence must be between 0 and 1: {bad}")
        return conf

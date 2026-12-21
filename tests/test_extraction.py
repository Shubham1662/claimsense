from claimsense.extraction.extractor import extract_document
from tests.conftest import FakeClient, response, tool_use

CONF = {f: 0.95 for f in ["member_id", "service_date", "provider_npi", "diagnosis_codes",
                          "procedure_codes", "billed_amount", "claim_type"]}
GOOD = dict(member_id="M100001", service_date="2025-03-04", provider_npi="1234567893",
            diagnosis_codes=["J06.9"], procedure_codes=["99213"], billed_amount=210.0,
            claim_type="professional", field_confidence=CONF, notes=None)
KNOWN = {"M100001"}


def test_clean_document_is_auto_accepted():
    client = FakeClient([response(tool_use("record_claim_fields", GOOD))])
    res = extract_document(client, "D1", "text", known_members=KNOWN)
    assert res.status == "auto_accepted" and res.attempts == 1
    # Forced tool use was requested
    assert client.requests[0]["tool_choice"] == {"type": "tool", "name": "record_claim_fields"}


def test_missing_npi_goes_to_human_review():
    client = FakeClient([response(tool_use("record_claim_fields", {**GOOD, "provider_npi": None}))])
    res = extract_document(client, "D2", "text", known_members=KNOWN)
    assert res.status == "needs_review"
    assert "missing provider_npi" in res.reasons


def test_bad_check_digit_is_routed_not_retried():
    client = FakeClient([response(tool_use("record_claim_fields", {**GOOD, "provider_npi": "1234567890"}))])
    res = extract_document(client, "D3", "text", known_members=KNOWN)
    assert res.status == "needs_review" and res.attempts == 1


def test_format_error_triggers_retry_with_feedback():
    bad = {**GOOD, "service_date": "March 4th 2025"}
    client = FakeClient([response(tool_use("record_claim_fields", bad)),
                         response(tool_use("record_claim_fields", GOOD))])
    res = extract_document(client, "D4", "text", known_members=KNOWN)
    assert res.status == "auto_accepted" and res.attempts == 2
    feedback = client.requests[1]["messages"][-1]["content"][0]
    assert feedback["type"] == "tool_result" and feedback["is_error"] is True
    assert "service_date" in feedback["content"]


def test_gives_up_after_max_retries():
    bad = {**GOOD, "diagnosis_codes": ["not-a-code"]}
    client = FakeClient([response(tool_use("record_claim_fields", bad))] * 3)
    res = extract_document(client, "D5", "text", known_members=KNOWN, max_retries=2)
    assert res.status == "failed" and res.attempts == 3


def test_low_confidence_goes_to_review():
    low = {**GOOD, "field_confidence": {**CONF, "billed_amount": 0.4}}
    client = FakeClient([response(tool_use("record_claim_fields", low))])
    res = extract_document(client, "D6", "text", known_members=KNOWN)
    assert res.status == "needs_review"


class ToolChoiceRejected(Exception):
    """Mimics the API's 400 for models that reject forced tool_choice."""
    status_code = 400

    def __str__(self):
        return 'tool_choice: type "tool" and "any" are not supported for this model.'


def test_falls_back_to_auto_when_forced_tool_choice_is_rejected():
    from claimsense import llm
    from tests.conftest import text
    llm._NO_FORCED_TOOL.discard("thinking-model")
    client = FakeClient([ToolChoiceRejected(),
                         response(text("Let me look at this document.")),      # no tool call yet
                         response(tool_use("record_claim_fields", GOOD))])     # after the nudge
    res = extract_document(client, "D7", "text", known_members=KNOWN, model="thinking-model")
    assert res.status == "auto_accepted"
    assert client.requests[1]["tool_choice"] == {"type": "auto"}
    assert "Always answer by calling the record_claim_fields tool" in client.requests[1]["system"]
    assert client.requests[2]["system"] == client.requests[1]["system"]   # system stays fixed
    assert "thinking-model" in llm._NO_FORCED_TOOL                         # remembered for later calls
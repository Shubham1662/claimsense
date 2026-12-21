"""Batch extraction with the Message Batches API (Scenario 6).

When to use batches: large, NON-urgent backlogs (e.g. overnight claim intake).
  + about 50% cheaper than normal calls
  - results can take up to 24 hours; no live back-and-forth inside a request
So retries are done as a SECOND batch built from the failures of the first.

Usage:
  python -m claimsense.extraction.batch submit           -> prints batch id
  python -m claimsense.extraction.batch status <id>
  python -m claimsense.extraction.batch collect <id>     -> writes data/extractions.jsonl
"""
from __future__ import annotations
import json
import sys
from dataclasses import asdict
from typing import Any
from pydantic import ValidationError
from claimsense.config import settings
from claimsense.extraction.extractor import (SYSTEM_PROMPT, ExtractionResult, format_errors,load_known_members, route)
from claimsense.extraction.schema import EXTRACT_TOOL, ClaimExtraction
from claimsense.llm import get_client

def build_requests(doc_ids: list[str] | None = None) -> list[dict]:
    """One request per document. custom_id links each result back to its document."""
    docs = sorted((settings.data_dir / "claim_docs").glob("*.txt"))
    requests = []
    for path in docs:
        if doc_ids and path.stem not in doc_ids:
            continue
        requests.append({
            "custom_id": path.stem,
            "params": {
                "model": settings.fast_model,
                "max_tokens": 1500,
                "system": SYSTEM_PROMPT,
                "tools": [EXTRACT_TOOL],
                "tool_choice": {"type": "tool", "name": EXTRACT_TOOL["name"]},
                "messages": [{"role": "user",
                              "content": f"<document id=\"{path.stem}\">\n{path.read_text()}\n</document>"}],
            },
        })
    return requests

def submit(client: Any, doc_ids: list[str] | None = None) -> str:
    batch = client.messages.batches.create(requests=build_requests(doc_ids))
    print(f"Submitted batch {batch.id} with status {batch.processing_status}")
    return batch.id

def collect(client: Any, batch_id: str) -> list[ExtractionResult]:
    batch = client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        raise RuntimeError(f"Batch {batch_id} not finished yet: {batch.processing_status}")
    known = load_known_members()
    results: list[ExtractionResult] = []
    for entry in client.messages.batches.results(batch_id):
        if entry.result.type != "succeeded":          # errored / expired / canceled
            results.append(ExtractionResult(entry.custom_id, "failed", reasons=[entry.result.type]))
            continue
        block = next(b for b in entry.result.message.content if b.type == "tool_use")
        try:
            rec = ClaimExtraction.model_validate(block.input)
        except ValidationError as err:
            results.append(ExtractionResult(entry.custom_id, "failed", reasons=[format_errors(err)], attempts=1))
            continue
        status, reasons, conf = route(rec, known)
        results.append(ExtractionResult(entry.custom_id, status, rec.model_dump(mode="json"), reasons, 1, conf))

    out = settings.data_dir / "extractions.jsonl"
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")
    failed = [r.doc_id for r in results if r.status == "failed"]
    print(f"Wrote {len(results)} results to {out}. Failed: {failed or 'none'}")
    if failed:
        print("Resubmit failures with: python -m claimsense.extraction.batch submit " + " ".join(failed))
    return results

if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else "help"), sys.argv[2:]
    if cmd == "submit":
        submit(get_client(), args or None)
    elif cmd == "status":
        b = get_client().messages.batches.retrieve(args[0])
        print(b.processing_status, b.request_counts)
    elif cmd == "collect":
        collect(get_client(), args[0])
    else:
        print(__doc__)
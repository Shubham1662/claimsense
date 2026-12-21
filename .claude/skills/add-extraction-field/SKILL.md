---
name: add-extraction-field
description: Add a new field to the claim-document extraction pipeline end to end.
argument-hint: [field_name] [description]
disable-model-invocation: true
allowed-tools: Read Grep Glob Edit Bash(python -m pytest *) Bash(python -m claimsense.data.generate)
---

Add the extraction field `$0` ($1). Touch every layer, in this order: 
1. `claimsense/extraction/schema.py`: add it to `EXTRACT_TOOL.input_schema.properties`, to
   `required` (nullable type), to `CONFIDENCE_FIELDS`, and to `ClaimExtraction` with a validator if
   it has a format.
2. `claimsense/data/generate.py`: render it in the document TEMPLATES and write it to the truth file.
3. `evals/eval_extraction.py`: add it to `FIELDS`.
4. `claimsense/extraction/extractor.py`: add a business check only if a wrong value is costly.
5. `tests/test_extraction.py`: extend `GOOD` and `CONF`; add one test for the new validation.
6. Regenerate data and run `python -m pytest -q`. Report what changed in each file.

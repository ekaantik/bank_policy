# Policy Compliance API

A registry-first policy compliance pipeline for bank-vendor contract analysis.
PDFs are registered as versioned policy objects; structured clause segments are embedded
and searched semantically; cross-policy compliance gaps are surfaced through a structured
comparison job.

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [How It Works - Primary Flow](#how-it-works---primary-flow)
3. [Secondary Audit Workflow](#secondary-audit-workflow-question-driven)
4. [Public API Reference](#public-api-reference)
5. [Policy Reuse and Incremental Re-embedding](#policy-reuse-and-incremental-re-embedding)
6. [Project Structure](#project-structure)
7. [Running the Server](#running-the-server)
8. [Running Tests](#running-tests)
9. [Current Limitations](#current-limitations)
10. [Internal / Debug Endpoints](#internal--debug-endpoints-legacy)
11. [Environment Setup](#environment-setup)

---

## Quick Start

```bash
# Install (editable)
pip install -e .

# Install dev dependencies for tests
pip install -e ".[dev]"

# Start the API (port 8000)
uv run uvicorn app.fastapi_app:app --reload --port 8000
```

Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

Set `MISTRAL_API_KEY` in a `.env` file in the project root if you want LLM-powered
clause disambiguation during segmentation or question generation.

---

## How It Works - Primary Flow

The public workflow from registration to gap export is a six-step sequence.
Every step uses explicit `policy_id` and `version_id`; there is no implicit
"latest version" auto-selection.

```text
Step 1 -- POST /policies
          Register a named policy (bank or vendor).
          Returns: { policy_id, name, owner_type }

Step 2 -- POST /policies/{policy_id}/versions
          Upload a PDF. The SHA-256 of the bytes becomes the version_id.
          Same file -> existing version returned (reused=true, no re-parsing).
          New file -> hierarchical segmentation + embedding runs.
          Returns: { version_id, status, segment_count, scorable_segment_count }

Step 3 -- GET /policies/{policy_id}/versions/{version_id}
          Inspect version status and metadata.

Step 4 -- GET /policies/{policy_id}/versions/{version_id}/segments
          Browse or filter the structured PolicySegment manifest.
          Query params: segment_type, scorable_only, skip, limit.

Step 5 -- POST /comparisons
          Submit an explicit comparison job:
          {
            "source_policy_id":  "bank_policy_2025",
            "source_version_id": "<sha256>",
            "target_policy_id":  "vendor_policy_q1",
            "target_version_id": "<sha256>"
          }
          Returns: { comparison_id, status }

Step 6 -- GET /comparisons/{comparison_id}/results
          GET /comparisons/{comparison_id}/gaps
          POST /comparisons/{comparison_id}/export
```

---

## Secondary Audit Workflow (Question-Driven)

The question-driven workflow is an optional secondary analysis mode. It is
separate from the primary compliance score and does not replace or override it.
Use it to generate evidence-review artifacts and coverage reports alongside an
already-completed segment comparison.

```text
Step A -- POST /question-comparisons
          Submit an audit job using the same explicit version IDs as /comparisons:
          {
            "source_policy_id":   "bank_policy_2025",
            "source_version_id":  "<sha256>",
            "target_policy_id":   "vendor_policy_q1",
            "target_version_id":  "<sha256>",
            "questions_per_segment": 2,
            "mandatory_only": true
          }
          Returns: { job_id, status: "queued" }   (HTTP 202)

Step B -- GET /question-comparisons/{job_id}
          Poll until status == "completed".

Step C -- GET /question-comparisons/{job_id}/questions
          Paginated list of generated audit questions anchored to source segments.

Step D -- GET /question-comparisons/{job_id}/answers
          Target-policy retrieval results and supporting evidence snippets.

Step E -- GET /question-comparisons/{job_id}/gaps
          Coverage report (Answered / Weakly Answered / Unanswered) and
          mandatory-question gap list.
```

The primary registry-first segment comparison is faster and more reliable for
scoring and contractual gap analysis. The question-driven workflow adds LLM
question generation plus per-question retrieval, so it is slower and more
prompt-sensitive. Use it for evidence review and auditor handoff, not as the
authoritative compliance percentage.

---

## Public API Reference

### Policies

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/policies` | Register or update a named policy |
| `GET` | `/policies` | List all registered policies |
| `GET` | `/policies/{policy_id}` | Get policy metadata |
| `POST` | `/policies/{policy_id}/versions` | Upload a PDF and create a new version |
| `GET` | `/policies/{policy_id}/versions` | List all versions for a policy |
| `GET` | `/policies/{policy_id}/versions/{version_id}` | Get version metadata and status |
| `GET` | `/policies/{policy_id}/versions/{version_id}/segments` | Paginated segment list |

### Comparisons (Primary)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/comparisons` | Submit a new comparison job |
| `GET` | `/comparisons/{comparison_id}` | Job status and metadata |
| `GET` | `/comparisons/{comparison_id}/results` | Full per-clause comparison results |
| `GET` | `/comparisons/{comparison_id}/gaps` | Filtered list of compliance gaps |
| `POST` | `/comparisons/{comparison_id}/export` | Generate and download Excel report |

### Question-Comparisons (Secondary)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/question-comparisons` | Submit a question-driven audit job |
| `GET` | `/question-comparisons/{job_id}` | Job status and metadata |
| `GET` | `/question-comparisons/{job_id}/questions` | Paginated generated audit questions |
| `GET` | `/question-comparisons/{job_id}/answers` | Target-policy retrieval results and evidence |
| `GET` | `/question-comparisons/{job_id}/gaps` | Coverage report and unanswered mandatory gaps |

All routes above appear in the interactive OpenAPI docs at
[http://localhost:8000/docs](http://localhost:8000/docs).

---

## Policy Reuse and Incremental Re-embedding

The registry is designed to avoid redundant work:

| Scenario | Behavior |
|----------|----------|
| Same PDF uploaded again (same SHA-256) | Existing version returned, `reused=true`. No re-parsing, no re-embedding. |
| Updated PDF (different SHA-256) | New `version_id` created. Segment manifests are diffed against the previous version. |
| Unchanged segments | Segment IDs are deterministic (`SHA-256[:16]` of `clause_path + normalized_text`). Chroma upsert is idempotent, so unchanged segments are not re-computed. |
| Removed segments | Marked `active=false` in Chroma so historical comparison jobs that reference them remain valid. They are never deleted. |
| New segments | Embedded and upserted into the shared `policy_segments` Chroma collection. |

**Version ID** = `SHA-256(raw PDF bytes)`  
**Segment ID** = `SHA-256[:16](clause_path + "\x00" + normalized_text)`

---

## Project Structure

```text
app/
|-- fastapi_app.py
|-- views/
|   |-- policies_api.py
|   |-- comparisons_api.py
|   |-- question_comparisons_api.py
|   |-- system_api.py
|   |-- sessions_api.py
|   |-- comparison_api.py
|   `-- tools_api.py
|-- service/
|   |-- policy_registry.py
|   |-- comparison_service.py
|   |-- question_comparison_service.py
|   `-- document_service.py
|-- models/
|   |-- document_processor.py
|   |-- clause_segmenter.py
|   `-- base_clause_segmenter.py
`-- common/
    |-- schemas.py
    `-- llm_client.py

tests/
|-- test_version_diff.py
|-- test_search_segments_fallback.py
|-- test_hierarchical_segmenter.py
|-- test_comparison_scoring.py
|-- test_question_comparison_service.py
|-- test_question_comparisons_api.py
|-- test_secondary_workflow_integration.py
|-- test_openapi_schema_consistency.py
|-- test_gap_detector.py
|-- test_parser_normalization.py
|-- test_segmenter_noise.py
|-- test_sessions_api.py
`-- test_tools_api.py
```

Public routes:
- [policies_api.py](/D:/New%20folder/File%20Parsing/app/views/policies_api.py)
- [comparisons_api.py](/D:/New%20folder/File%20Parsing/app/views/comparisons_api.py)
- [question_comparisons_api.py](/D:/New%20folder/File%20Parsing/app/views/question_comparisons_api.py)
- [system_api.py](/D:/New%20folder/File%20Parsing/app/views/system_api.py)

Internal/debug routes, hidden from the public OpenAPI schema:
- [sessions_api.py](/D:/New%20folder/File%20Parsing/app/views/sessions_api.py)
- [comparison_api.py](/D:/New%20folder/File%20Parsing/app/views/comparison_api.py)
- [tools_api.py](/D:/New%20folder/File%20Parsing/app/views/tools_api.py)

---

## Running the Server

```bash
uv run uvicorn app.fastapi_app:app --reload --port 8000
```

Interactive OpenAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Running Tests

```bash
# All tests
uv run pytest

# Core guardrails
uv run pytest tests/test_version_diff.py tests/test_search_segments_fallback.py tests/test_hierarchical_segmenter.py tests/test_comparison_scoring.py -v

# Secondary workflow
uv run pytest tests/test_question_comparison_service.py tests/test_question_comparisons_api.py tests/test_secondary_workflow_integration.py -v

# Public-vs-internal schema consistency
uv run pytest tests/test_openapi_schema_consistency.py -v
```

`pytest` should be run inside the project venv after `pip install -e ".[dev]"`.
The repo config forces temp and cache directories into a workspace-local test
sandbox so Windows runs do not depend on the system temp directory.

---

## Current Limitations

| Area | Status | Detail |
|------|--------|--------|
| `search_segments()` fallback bug | Fixed | `sid` -> `raw_sid` reconstruction bug is covered by regression tests |
| Incremental re-embedding | Active | `diff_and_update()` only re-embeds changed and added segments |
| `ClauseSegmenter._segment_section()` shim | Kept | Legacy contract remains for internal/debug compatibility |
| `/sessions` public exposure | Hidden | Router is registered with `include_in_schema=False` |
| Auto-comparison of latest versions | Not supported | Explicit `source_version_id` and `target_version_id` are always required |
| Chroma isolation across policies | Fixed | Scoped IDs: `{policy_id}:{version_id[:16]}:{segment_id}` |
| Question-comparison workflow | Available | Optional secondary audit mode, not the authoritative score |

---

## Internal / Debug Endpoints (Legacy)

These endpoints are not part of the public product flow. They are retained for
internal debugging and support tooling only, and they are excluded from the
public OpenAPI schema via `include_in_schema=False`.

| Endpoint | Purpose |
|----------|---------|
| `POST /sessions` | One-shot document pair upload for the legacy comparison pipeline |
| `GET /sessions/{session_id}` | Retrieve session state |
| `POST /sessions/{session_id}/steps/*` | Step-by-step pipeline execution |
| `POST /compare/policies` | Legacy one-shot compare without the registry |
| `GET /tools/*` | Debug utilities such as segment inspection and re-embed triggers |

Do not build integrations against these endpoints.

---

## Environment Setup

Create a `.env` file in the project root:

```env
MISTRAL_API_KEY=your_key_here
```

The API works without a Mistral key. Only LLM-based clause disambiguation
(`use_llm_fallback=True`) and question generation are disabled.

---

## License

MIT

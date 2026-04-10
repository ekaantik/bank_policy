"""
/policies — Policy registry API endpoints.

Primary product flow:
    POST /policies                          register or upsert a policy record
    POST /policies/{policy_id}/versions     upload PDF → version_id, reuse/rebuild
    GET  /policies/{policy_id}              policy metadata
    GET  /policies/{policy_id}/versions/{version_id}  version metadata + status
    GET  /policies/{policy_id}/versions/{version_id}/segments  paginated segments
    POST /policies/{policy_id}/versions/{version_id}/search    segment-level search
"""
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter, Depends, File, HTTPException, Query, Request, UploadFile,
    BackgroundTasks,
)
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..service.policy_registry import get_policy_registry
from .deps import require_mistral_config
from .upload_utils import require_pdf_upload

router = APIRouter(prefix="/policies", tags=["policies"])


# ── Request / Response bodies ─────────────────────────────────────────────────

class RegisterPolicyRequest(BaseModel):
    policy_id: str
    name: str = ""
    owner_type: str = "bank"   # "bank" or "vendor"
    metadata: Dict[str, Any] = {}


class SearchRequest(BaseModel):
    query: str
    n_results: int = 10
    segment_type: Optional[str] = None   # "clause" | "sub_clause" | "bullet"
    scorable_only: bool = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_registry(request: Request):
    mistral_cfg = getattr(request.app.state, "mistral_config", None)
    return get_policy_registry(mistral_config=mistral_cfg)


def _policy_or_404(registry, policy_id: str):
    record = registry.get_policy(policy_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Policy '{policy_id}' not found")
    return record


def _version_or_404(registry, policy_id: str, version_id: str):
    version = registry.get_version(policy_id, version_id)
    if version is None:
        raise HTTPException(
            status_code=404,
            detail=f"Version '{version_id[:12]}' not found for policy '{policy_id}'",
        )
    return version


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("", summary="List all registered policies")
async def list_policies(request: Request):
    """Return all registered policy records."""
    registry = _get_registry(request)
    records = registry.list_policies()
    return {"policies": [r.model_dump(mode="json") for r in records], "count": len(records)}


@router.post("", summary="Register or upsert a policy record", status_code=201)
async def register_policy(body: RegisterPolicyRequest, request: Request):
    """
    Register a named policy.  Safe to call multiple times — upserts fields.

    - ``policy_id`` must be unique per tenant (caller-provided, not generated).
    - ``owner_type`` must be ``"bank"`` or ``"vendor"``.
    """
    if body.owner_type not in ("bank", "vendor"):
        raise HTTPException(422, detail="owner_type must be 'bank' or 'vendor'")
    registry = _get_registry(request)
    record = registry.register_policy(
        policy_id=body.policy_id,
        name=body.name,
        owner_type=body.owner_type,
        metadata=body.metadata,
    )
    return record.model_dump(mode="json")


@router.get("/{policy_id}", summary="Get policy metadata")
async def get_policy(policy_id: str, request: Request):
    registry = _get_registry(request)
    return _policy_or_404(registry, policy_id).model_dump(mode="json")


@router.post(
    "/{policy_id}/versions",
    summary="Upload a PDF to create a new version",
    status_code=202,
)
async def upload_version(
    policy_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    use_llm: bool = Query(False, description="Use LLM fallback for ambiguous segments"),
):
    """
    Upload a PDF for a named policy.

    - If the same file (SHA-256) was already uploaded, returns the existing version
      with ``reused: true`` — no re-parsing or re-embedding.
    - Processing (parse → segment → embed) runs in a background task.
      Poll ``GET /policies/{policy_id}/versions/{version_id}`` for status.

    Response includes ``version_id`` immediately so the caller can track progress.
    """
    require_pdf_upload(file, "file")
    pdf_bytes = await file.read()

    registry = _get_registry(request)

    # Ensure policy exists — auto-create if not
    if registry.get_policy(policy_id) is None:
        registry.register_policy(policy_id, name=policy_id)

    import hashlib
    version_id = hashlib.sha256(pdf_bytes).hexdigest()

    # Check for reuse before spawning background task
    existing = registry.get_version(policy_id, version_id)
    if existing and existing.status == "ready":
        existing.reused = True
        return {
            "version_id": version_id,
            "policy_id": policy_id,
            "reused": True,
            "status": "ready",
            "filename": existing.filename,
            "segment_count": existing.segment_count,
            "scorable_segment_count": existing.scorable_segment_count,
        }

    # Schedule background processing
    def _process():
        registry.register_version(
            policy_id=policy_id,
            pdf_bytes=pdf_bytes,
            filename=file.filename or "upload.pdf",
            use_llm_fallback=use_llm,
        )

    background_tasks.add_task(_process)

    return {
        "version_id": version_id,
        "policy_id": policy_id,
        "reused": False,
        "status": "processing",
        "message": (
            f"Processing started. "
            f"Poll GET /policies/{policy_id}/versions/{version_id} for status."
        ),
    }


@router.get("/{policy_id}/versions", summary="List all versions of a policy")
async def list_versions(policy_id: str, request: Request):
    registry = _get_registry(request)
    _policy_or_404(registry, policy_id)
    versions = registry.list_versions(policy_id)
    return {
        "policy_id": policy_id,
        "versions": [v.model_dump(mode="json") for v in versions],
        "count": len(versions),
    }


@router.get("/{policy_id}/versions/{version_id}", summary="Get version metadata and status")
async def get_version(policy_id: str, version_id: str, request: Request):
    registry = _get_registry(request)
    return _version_or_404(registry, policy_id, version_id).model_dump(mode="json")


@router.get(
    "/{policy_id}/versions/{version_id}/segments",
    summary="Paginated list of normalized segments",
)
async def get_segments(
    policy_id: str,
    version_id: str,
    request: Request,
    segment_type: Optional[str] = Query(None, description="Filter: clause | sub_clause | bullet"),
    scorable_only: bool = Query(False, description="Return only scorable segments"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
):
    """
    Return the parsed + normalized segment hierarchy for a specific policy version.

    Use this to inspect segment text, modality, clause_path, and is_scorable
    before running a comparison.
    """
    registry = _get_registry(request)
    version = _version_or_404(registry, policy_id, version_id)
    if version.status != "ready":
        raise HTTPException(
            400,
            detail=f"Version is not ready yet (status: {version.status}). Try again later.",
        )
    segments = registry.get_segments(
        policy_id, version_id,
        segment_type=segment_type,
        scorable_only=scorable_only,
        skip=skip,
        limit=limit,
    )
    return {
        "policy_id": policy_id,
        "version_id": version_id,
        "segments": [s.model_dump(mode="json") for s in segments],
        "count": len(segments),
        "skip": skip,
        "limit": limit,
    }


@router.post(
    "/{policy_id}/versions/{version_id}/search",
    summary="Segment-level semantic search",
)
async def search_segments(
    policy_id: str,
    version_id: str,
    body: SearchRequest,
    request: Request,
):
    """
    Search for segments in a specific policy version using semantic similarity.

    Returns ranked hits with similarity scores.
    """
    registry = _get_registry(request)
    version = _version_or_404(registry, policy_id, version_id)
    if version.status != "ready":
        raise HTTPException(400, detail=f"Version not ready (status: {version.status})")
    results = registry.search_segments(
        policy_id=policy_id,
        version_id=version_id,
        query=body.query,
        n_results=body.n_results,
        segment_type=body.segment_type,
        scorable_only=body.scorable_only,
    )
    return {
        "query": body.query,
        "policy_id": policy_id,
        "version_id": version_id,
        "results": [r.model_dump(mode="json") for r in results],
        "count": len(results),
    }

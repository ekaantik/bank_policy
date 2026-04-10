"""
/comparisons — Async comparison job API endpoints.

Primary product flow:
    POST /comparisons                       create async job
    GET  /comparisons/{id}                  job status + score summary
    GET  /comparisons/{id}/results          clause-level results
    GET  /comparisons/{id}/gaps             filtered gap view
    POST /comparisons/{id}/export           Excel export
    POST /comparisons/{id}/feedback         reviewer override
"""
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..service.comparison_service import ComparisonOrchestrator
from ..service.policy_registry import get_policy_registry
from .http_constants import EXCEL_MEDIA_TYPE

router = APIRouter(prefix="/comparisons", tags=["comparisons"])


# ── Request bodies ────────────────────────────────────────────────────────────

class CreateComparisonRequest(BaseModel):
    source_policy_id:  str
    source_version_id: str
    target_policy_id:  str
    target_version_id: str
    top_k: int = 5
    include_reverse: bool = False


class FeedbackRequest(BaseModel):
    segment_id: str
    override_status: str   # "Compliant" | "Partial" | "Non-Compliant" | "Missing"
    reviewer_note: str = ""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_orchestrator(request: Request) -> ComparisonOrchestrator:
    mistral_cfg = getattr(request.app.state, "mistral_config", None)
    return ComparisonOrchestrator(mistral_config=mistral_cfg)


def _job_or_404(orchestrator: ComparisonOrchestrator, comparison_id: str):
    job = orchestrator.get_job(comparison_id)
    if job is None:
        raise HTTPException(404, detail=f"Comparison job '{comparison_id}' not found")
    return job


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("", summary="Create a new comparison job", status_code=202)
async def create_comparison(
    body: CreateComparisonRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    """
    Create and queue an async compliance comparison job.

    Both policies must be registered and their versions must be in ``ready`` status
    before calling this endpoint.

    The job runs in the background.  Poll ``GET /comparisons/{comparison_id}``
    to track status.  Source→Target is the primary direction;
    set ``include_reverse: true`` to also compute Target→Source.
    """
    orchestrator = _get_orchestrator(request)

    # Validate both versions are ready
    registry = get_policy_registry(mistral_config=getattr(request.app.state, "mistral_config", None))
    for pid, vid, label in [
        (body.source_policy_id, body.source_version_id, "source"),
        (body.target_policy_id, body.target_version_id, "target"),
    ]:
        version = registry.get_version(pid, vid)
        if version is None:
            raise HTTPException(
                404,
                detail=f"{label.capitalize()} version '{vid[:12]}' not found for policy '{pid}'"
            )
        if version.status != "ready":
            raise HTTPException(
                400,
                detail=(
                    f"{label.capitalize()} version is not ready (status: {version.status}). "
                    f"Wait for processing to complete."
                ),
            )

    job = orchestrator.create_job(
        source_policy_id=body.source_policy_id,
        source_version_id=body.source_version_id,
        target_policy_id=body.target_policy_id,
        target_version_id=body.target_version_id,
        top_k=body.top_k,
        include_reverse=body.include_reverse,
    )

    # Run in background
    background_tasks.add_task(orchestrator.run_job, job.comparison_id)

    return {
        "comparison_id": job.comparison_id,
        "status": job.status,
        "source_policy_id": job.source_policy_id,
        "source_version_id": job.source_version_id,
        "target_policy_id": job.target_policy_id,
        "target_version_id": job.target_version_id,
        "include_reverse": job.include_reverse,
        "top_k": job.top_k,
        "message": f"Poll GET /comparisons/{job.comparison_id} for status.",
    }


@router.get("/{comparison_id}", summary="Job status and score summary")
async def get_comparison(comparison_id: str, request: Request):
    """
    Return the current status of a comparison job, including score summaries
    once the job is completed.
    """
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, comparison_id)
    out = job.model_dump(mode="json")
    out["_links"] = {
        "self":    f"/comparisons/{comparison_id}",
        "results": f"/comparisons/{comparison_id}/results",
        "gaps":    f"/comparisons/{comparison_id}/gaps",
        "export":  f"/comparisons/{comparison_id}/export",
    }
    return out


@router.get("/{comparison_id}/results", summary="Clause-level comparison results")
async def get_results(
    comparison_id: str,
    request: Request,
    direction: str = Query("source→target", description="source→target or target→source"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
):
    """
    Paginated clause-level comparison results for a completed job.
    """
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, comparison_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    results = orchestrator.get_results(comparison_id, direction)
    page = results[skip: skip + limit]
    return {
        "comparison_id": comparison_id,
        "direction": direction,
        "results": [r.model_dump(mode="json") for r in page],
        "count": len(page),
        "total": len(results),
        "skip": skip,
        "limit": limit,
    }


@router.get("/{comparison_id}/gaps", summary="Filtered gap view")
async def get_gaps(
    comparison_id: str,
    request: Request,
    dimension: Optional[str] = Query(
        None,
        description=(
            "Filter by gap dimension: missing_requirement | weaker_modality | "
            "missing_threshold | missing_scope | missing_frequency | "
            "missing_actor | missing_evidence"
        ),
    ),
):
    """
    Return all identified compliance gaps, optionally filtered by dimension type.
    """
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, comparison_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    gaps = orchestrator.get_gaps(comparison_id, dimension=dimension)
    return {
        "comparison_id": comparison_id,
        "dimension_filter": dimension,
        "gaps": [g.model_dump(mode="json") for g in gaps],
        "count": len(gaps),
    }


@router.post("/{comparison_id}/export", summary="Generate and download Excel report")
async def export_excel(
    comparison_id: str,
    request: Request,
    filename: Optional[str] = Query(None, description="Optional .xlsx filename"),
):
    """
    Generate an Excel compliance report from the comparison results.

    Returns the file as a download.
    """
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, comparison_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    try:
        report_path = orchestrator.export_excel(comparison_id, filename=filename)
    except Exception as exc:
        raise HTTPException(500, detail=f"Export failed: {exc}") from exc

    from pathlib import Path
    p = Path(report_path)
    if not p.is_file():
        raise HTTPException(500, detail="Report file not found after generation")

    return FileResponse(
        path=str(p),
        filename=p.name,
        media_type=EXCEL_MEDIA_TYPE,
    )


@router.post("/{comparison_id}/feedback", summary="Submit reviewer overrides", status_code=201)
async def submit_feedback(
    comparison_id: str,
    body: FeedbackRequest,
    request: Request,
):
    """
    Allow reviewers to override auto-detected compliance status for specific segments.

    Overrides are persisted alongside the job and can be used for future model
    calibration and audit trails.
    """
    valid_statuses = {"Compliant", "Partial", "Non-Compliant", "Missing"}
    if body.override_status not in valid_statuses:
        raise HTTPException(
            422,
            detail=f"override_status must be one of: {sorted(valid_statuses)}",
        )
    orchestrator = _get_orchestrator(request)
    _job_or_404(orchestrator, comparison_id)
    orchestrator.record_feedback(
        comparison_id=comparison_id,
        segment_id=body.segment_id,
        override_status=body.override_status,
        reviewer_note=body.reviewer_note,
    )
    return {"recorded": True, "comparison_id": comparison_id, "segment_id": body.segment_id}

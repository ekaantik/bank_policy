"""
/question-comparisons - async secondary question-driven analysis endpoints.

This workflow is intentionally separate from /comparisons.
"""
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from pydantic import BaseModel

from ..service.policy_registry import get_policy_registry
from ..service.question_comparison_service import QuestionComparisonOrchestrator

router = APIRouter(prefix="/question-comparisons", tags=["question-comparisons"])


class CreateQuestionComparisonRequest(BaseModel):
    source_policy_id: str
    source_version_id: str
    target_policy_id: str
    target_version_id: str
    questions_per_segment: int = 2
    mandatory_only: bool = True


def _get_orchestrator(request: Request) -> QuestionComparisonOrchestrator:
    mistral_cfg = getattr(request.app.state, "mistral_config", None)
    return QuestionComparisonOrchestrator(mistral_config=mistral_cfg)


def _job_or_404(orchestrator: QuestionComparisonOrchestrator, job_id: str):
    job = orchestrator.get_job(job_id)
    if job is None:
        raise HTTPException(404, detail=f"Question comparison job '{job_id}' not found")
    return job


@router.post("", summary="Create a question-comparison job", status_code=202)
async def create_question_comparison(
    body: CreateQuestionComparisonRequest,
    request: Request,
    background_tasks: BackgroundTasks,
):
    orchestrator = _get_orchestrator(request)
    registry = get_policy_registry(mistral_config=getattr(request.app.state, "mistral_config", None))

    for pid, vid, label in [
        (body.source_policy_id, body.source_version_id, "source"),
        (body.target_policy_id, body.target_version_id, "target"),
    ]:
        version = registry.get_version(pid, vid)
        if version is None:
            raise HTTPException(
                404,
                detail=f"{label.capitalize()} version '{vid[:12]}' not found for policy '{pid}'",
            )
        if version.status != "ready":
            raise HTTPException(
                400,
                detail=(
                    f"{label.capitalize()} version is not ready (status: {version.status}). "
                    "Wait for processing to complete."
                ),
            )

    job = orchestrator.create_job(
        source_policy_id=body.source_policy_id,
        source_version_id=body.source_version_id,
        target_policy_id=body.target_policy_id,
        target_version_id=body.target_version_id,
        questions_per_segment=body.questions_per_segment,
        mandatory_only=body.mandatory_only,
    )

    background_tasks.add_task(orchestrator.run_job, job.job_id)

    return {
        "job_id": job.job_id,
        "status": job.status,
        "source_policy_id": job.source_policy_id,
        "source_version_id": job.source_version_id,
        "target_policy_id": job.target_policy_id,
        "target_version_id": job.target_version_id,
        "questions_per_segment": job.questions_per_segment,
        "mandatory_only": job.mandatory_only,
        "message": f"Poll GET /question-comparisons/{job.job_id} for status.",
    }


@router.get("/{job_id}", summary="Question-comparison job status")
async def get_question_comparison(job_id: str, request: Request):
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, job_id)
    out = job.model_dump(mode="json")
    out["_links"] = {
        "self": f"/question-comparisons/{job_id}",
        "questions": f"/question-comparisons/{job_id}/questions",
        "answers": f"/question-comparisons/{job_id}/answers",
        "gaps": f"/question-comparisons/{job_id}/gaps",
    }
    return out


@router.get("/{job_id}/questions", summary="Generated audit questions")
async def get_question_items(
    job_id: str,
    request: Request,
    skip: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
):
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, job_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    questions = orchestrator.get_questions(job_id)
    page = questions[skip: skip + limit]
    return {
        "job_id": job_id,
        "questions": [q.model_dump(mode="json") for q in page],
        "count": len(page),
        "total": len(questions),
        "skip": skip,
        "limit": limit,
    }


@router.get("/{job_id}/answers", summary="Target-policy answers and evidence")
async def get_question_answers(
    job_id: str,
    request: Request,
    skip: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=1000),
):
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, job_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    answers = orchestrator.get_answers(job_id)
    page = answers[skip: skip + limit]
    return {
        "job_id": job_id,
        "answers": [a.model_dump(mode="json") for a in page],
        "count": len(page),
        "total": len(answers),
        "skip": skip,
        "limit": limit,
    }


@router.get("/{job_id}/gaps", summary="Question coverage gaps")
async def get_question_gaps(
    job_id: str,
    request: Request,
    status: Optional[str] = Query(None, description="Optional filter: Weakly Answered or Unanswered"),
):
    orchestrator = _get_orchestrator(request)
    job = _job_or_404(orchestrator, job_id)
    if job.status != "completed":
        raise HTTPException(400, detail=f"Job not completed yet (status: {job.status})")

    gaps = orchestrator.get_gaps(job_id)
    if status:
        gaps = [g for g in gaps if g.get("status") == status]

    return {
        "job_id": job_id,
        "status_filter": status,
        "coverage_report": job.coverage_report.model_dump(mode="json") if job.coverage_report else None,
        "gaps": gaps,
        "count": len(gaps),
    }

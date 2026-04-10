"""FastAPI question-comparison API contract tests."""
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.fastapi_app import app
from app.common.schemas import (
    QuestionComparisonAnswer,
    QuestionComparisonJob,
    QuestionComparisonQuestion,
    QuestionCoverageReport,
)


class _DummyVersion:
    def __init__(self, status: str = "ready"):
        self.status = status


class _DummyRegistry:
    def get_version(self, policy_id: str, version_id: str):
        if policy_id and version_id:
            return _DummyVersion("ready")
        return None


class _DummyOrchestrator:
    def __init__(self):
        self._job = QuestionComparisonJob(
            job_id="job123",
            source_policy_id="source-policy",
            source_version_id="source-version",
            target_policy_id="target-policy",
            target_version_id="target-version",
            questions_per_segment=2,
            mandatory_only=True,
            status="completed",
            created_at=datetime.now(),
            coverage_report=QuestionCoverageReport(
                total_questions=1,
                answered_count=1,
                weakly_answered_count=0,
                unanswered_count=0,
            ),
        )

    def create_job(self, **kwargs):
        self._job = self._job.model_copy(
            update={
                "source_policy_id": kwargs["source_policy_id"],
                "source_version_id": kwargs["source_version_id"],
                "target_policy_id": kwargs["target_policy_id"],
                "target_version_id": kwargs["target_version_id"],
                "questions_per_segment": kwargs["questions_per_segment"],
                "mandatory_only": kwargs["mandatory_only"],
                "status": "queued",
            }
        )
        return self._job

    def run_job(self, job_id: str):
        return self._job

    def get_job(self, job_id: str):
        if job_id == self._job.job_id:
            return self._job
        return None

    def get_questions(self, job_id: str):
        return [
            QuestionComparisonQuestion(
                question_id="q1",
                source_segment_id="seg1",
                source_clause_path="5.1",
                source_policy_id="source-policy",
                source_version_id="source-version",
                question="How does the target satisfy clause 5.1?",
                category="Data Security",
                modality="mandatory",
                expected_evidence_type="policy_clause",
                question_type="audit",
            )
        ]

    def get_answers(self, job_id: str):
        return [
            QuestionComparisonAnswer(
                question_id="q1",
                target_policy_id="target-policy",
                target_version_id="target-version",
                answer_text="Clause 8.2 specifies encryption and key controls.",
                supporting_segment_ids=["tseg1", "tseg2"],
                supporting_snippets=["target snippet"],
                confidence=0.8,
            )
        ]

    def get_gaps(self, job_id: str):
        return []


@pytest.fixture
def client(monkeypatch):
    from app.views import question_comparisons_api as api

    dummy_orchestrator = _DummyOrchestrator()
    monkeypatch.setattr(api, "get_policy_registry", lambda **kwargs: _DummyRegistry())
    monkeypatch.setattr(api, "_get_orchestrator", lambda request: dummy_orchestrator)

    with TestClient(app) as c:
        yield c


def test_create_question_comparison(client):
    payload = {
        "source_policy_id": "source-policy",
        "source_version_id": "source-version",
        "target_policy_id": "target-policy",
        "target_version_id": "target-version",
        "questions_per_segment": 2,
        "mandatory_only": True,
    }

    response = client.post("/question-comparisons", json=payload)
    assert response.status_code == 202
    body = response.json()
    assert body["job_id"] == "job123"
    assert body["status"] == "queued"


def test_question_comparison_artifact_endpoints(client):
    status = client.get("/question-comparisons/job123")
    assert status.status_code == 200
    assert status.json()["job_id"] == "job123"

    questions = client.get("/question-comparisons/job123/questions")
    assert questions.status_code == 200
    assert questions.json()["count"] == 1
    assert questions.json()["questions"][0]["source_segment_id"] == "seg1"

    answers = client.get("/question-comparisons/job123/answers")
    assert answers.status_code == 200
    assert answers.json()["count"] == 1
    assert answers.json()["answers"][0]["target_version_id"] == "target-version"

    gaps = client.get("/question-comparisons/job123/gaps")
    assert gaps.status_code == 200
    assert gaps.json()["coverage_report"]["total_questions"] == 1

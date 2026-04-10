"""
Integration test: full secondary question-comparison workflow.

Exercises the complete pipeline without real Chroma / LLM calls:
  source segments
    -> filtered for modality
    -> questions generated (deterministic fallback)
    -> answers produced via mocked registry retrieval
    -> evaluations classify coverage
    -> QuestionCoverageReport assembled with correct counts

This is the "happy path" integration test called for in the test plan.
"""
from __future__ import annotations

from typing import List
from unittest.mock import MagicMock, patch

import pytest

from app.common.schemas import (
    PolicySegment,
    QuestionCoverageReport,
    QuestionCoverageStatus,
)
from app.service.question_comparison_service import QuestionComparisonOrchestrator


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_segment(
    clause_path: str,
    text: str,
    modality: str = "mandatory",
    is_scorable: bool = True,
    category: str = "Data Security",
) -> PolicySegment:
    return PolicySegment(
        segment_id=f"seg_{clause_path.replace('.', '_')}",
        policy_id="source-bank",
        version_id="source-v1",
        segment_type="clause",
        clause_path=clause_path,
        title=f"Clause {clause_path}",
        text=text,
        normalized_text=text,
        modality=modality,
        is_scorable=is_scorable,
        is_requirement=(modality == "mandatory"),
        category=category,
    )


def _make_registry_adapter(hits_per_query: int = 2):
    """
    Returns a mock _RegistryVersionSearchAdapter whose search() always
    returns `hits_per_query` synthetic target segments.
    """
    from app.service.question_comparison_service import _RegistryVersionSearchAdapter

    adapter = MagicMock(spec=_RegistryVersionSearchAdapter)

    def _fake_search(query: str, n_results: int = 4):
        segs = [
            PolicySegment(
                segment_id=f"target_seg_{i}",
                policy_id="target-vendor",
                version_id="target-v1",
                segment_type="clause",
                clause_path=f"8.{i}",
                title=f"Target Clause 8.{i}",
                text=f"Target clause text {i} relevant to: {query[:60]}",
                normalized_text=f"Target clause text {i}",
                modality="mandatory",
                is_scorable=True,
            )
            for i in range(hits_per_query)
        ]
        return {
            "documents": [[s.normalized_text for s in segs]],
            "metadatas": [[{
                "segment_id": s.segment_id,
                "clause_path": s.clause_path,
                "category": s.category,
                "modality": s.modality,
            } for s in segs]],
            "distances": [[0.1 * (i + 1) for i in range(hits_per_query)]],
            "ids": [[s.segment_id for s in segs]],
        }

    adapter.search.side_effect = _fake_search
    return adapter


# ── Test: full pipeline produces a valid coverage report ─────────────────────

class TestFullSecondaryWorkflow:
    """
    End-to-end walkthrough of every internal stage of the secondary workflow.
    No filesystem writes, no real Chroma, no real LLM.
    """

    def _make_orchestrator(self) -> QuestionComparisonOrchestrator:
        return QuestionComparisonOrchestrator(
            embedding_model="all-MiniLM-L6-v2",
            mistral_config=None,   # no LLM → deterministic fallback questions
        )

    def test_filter_keeps_only_mandatory_when_flag_set(self):
        """_filter_source_segments must drop non-mandatory when mandatory_only=True."""
        orc = self._make_orchestrator()
        segs = [
            _make_segment("1", "Must encrypt all PII.", "mandatory"),
            _make_segment("2", "Should use TLS.", "advisory"),
            _make_segment("3", "Background context.", "informational"),
        ]
        result = orc._filter_source_segments(segs, mandatory_only=True)
        assert len(result) == 1
        assert result[0].modality == "mandatory"

    def test_filter_includes_advisory_when_mandatory_only_false(self):
        orc = self._make_orchestrator()
        segs = [
            _make_segment("1", "Must encrypt all PII.", "mandatory"),
            _make_segment("2", "Should use TLS.", "advisory"),
            _make_segment("3", "Background context.", "informational"),
        ]
        result = orc._filter_source_segments(segs, mandatory_only=False)
        assert len(result) == 2
        assert all(s.modality in ("mandatory", "advisory") for s in result)

    def test_fallback_question_generation_produces_expected_count(self):
        """
        With questions_per_segment=2 and 3 source segments, fallback must
        produce exactly 3 * 2 = 6 questions.
        """
        from app.common.schemas import QuestionComparisonJob
        from datetime import datetime

        orc = self._make_orchestrator()
        job = QuestionComparisonJob(
            job_id="test-job",
            source_policy_id="source-bank",
            source_version_id="source-v1",
            target_policy_id="target-vendor",
            target_version_id="target-v1",
            questions_per_segment=2,
            mandatory_only=True,
            created_at=datetime.now(),
        )
        segs = [
            _make_segment("5.1", "The vendor must implement AES-256 encryption."),
            _make_segment("5.2", "The vendor must conduct annual penetration tests."),
            _make_segment("5.3", "The vendor must maintain an incident response plan."),
        ]
        questions = orc._generate_questions_fallback(segs, job)
        assert len(questions) == 6
        # All questions must be anchored to a source segment
        assert all(q.source_policy_id == "source-bank" for q in questions)
        assert all(q.source_version_id == "source-v1" for q in questions)
        assert all(q.modality == "mandatory" for q in questions)
        assert all(q.question_type == "audit" for q in questions)

    def test_answer_question_uses_adapter_retrieval(self):
        """
        _answer_question must populate supporting_segment_ids from adapter hits
        and derive confidence from the number of hits.
        """
        from app.common.schemas import QuestionComparisonJob, QuestionComparisonQuestion
        from datetime import datetime

        orc = self._make_orchestrator()
        job = QuestionComparisonJob(
            job_id="test-job",
            source_policy_id="source-bank",
            source_version_id="source-v1",
            target_policy_id="target-vendor",
            target_version_id="target-v1",
            questions_per_segment=2,
            mandatory_only=True,
            created_at=datetime.now(),
        )
        question = QuestionComparisonQuestion(
            question_id="q1",
            source_segment_id="seg_5_1",
            source_clause_path="5.1",
            source_policy_id="source-bank",
            source_version_id="source-v1",
            question="Does the vendor implement AES-256 encryption?",
            category="Data Security",
            modality="mandatory",
            expected_evidence_type="policy_clause",
            question_type="audit",
        )
        adapter = _make_registry_adapter(hits_per_query=3)
        answer = orc._answer_question(question, adapter, job)

        assert answer.question_id == "q1"
        assert answer.target_policy_id == "target-vendor"
        assert len(answer.supporting_segment_ids) == 3
        assert answer.confidence == pytest.approx(3 / 4.0)

    def test_evaluate_answer_classifies_multi_evidence_as_answered(self):
        """Two or more supporting segments → ANSWERED."""
        from app.common.schemas import QuestionComparisonAnswer, QuestionComparisonQuestion

        orc = self._make_orchestrator()
        question = QuestionComparisonQuestion(
            question_id="q1",
            source_segment_id="s1",
            source_clause_path="5",
            source_policy_id="src",
            source_version_id="v1",
            question="Is encryption required?",
            category="Data Security",
            modality="mandatory",
            expected_evidence_type="policy_clause",
        )
        answer = QuestionComparisonQuestion(
            question_id="q1",
            source_segment_id="s1",
            source_clause_path="5",
            source_policy_id="src",
            source_version_id="v1",
            question="Is encryption required?",
            category="Data Security",
            modality="mandatory",
            expected_evidence_type="policy_clause",
        )
        # Use real answer schema
        from app.common.schemas import QuestionComparisonAnswer as QA
        real_answer = QA(
            question_id="q1",
            target_policy_id="tgt",
            target_version_id="v2",
            answer_text="Clauses 8.1 and 8.2 confirm AES-256 is required.",
            supporting_segment_ids=["t1", "t2"],
            supporting_snippets=["snippet_a", "snippet_b"],
            confidence=0.75,
        )
        ev = orc._evaluate_answer(question, real_answer)
        assert ev.status == QuestionCoverageStatus.ANSWERED

    def test_full_pipeline_produces_coverage_report_with_correct_totals(self):
        """
        Simulate the complete inner loop without a real LLM (mistral_config=None).

        In no-LLM mode _answer_question sets answer_text to
        "Retrieved target policy evidence is available, but model-generated
        answer is unavailable in this environment."
        The evaluator detects "unavailable" in the text and classifies the
        answer as UNANSWERED even when supporting_segment_ids is non-empty.

        The test asserts the correct no-LLM behaviour and validates that the
        coverage report totals are self-consistent: total = answered + weakly + unanswered.
        """
        from app.common.schemas import QuestionComparisonJob
        from datetime import datetime

        orc = self._make_orchestrator()
        job = QuestionComparisonJob(
            job_id="integration-job",
            source_policy_id="source-bank",
            source_version_id="source-v1",
            target_policy_id="target-vendor",
            target_version_id="target-v1",
            questions_per_segment=2,
            mandatory_only=True,
            created_at=datetime.now(),
        )
        source_segs = [
            _make_segment("5.1", "The vendor must encrypt all PII with AES-256."),
            _make_segment("5.2", "The vendor must perform annual penetration tests."),
            _make_segment("5.3", "The vendor must maintain a SOC2 Type II report."),
        ]
        # Adapter returns 2 target hits per question — supporting_segment_ids has 2 entries.
        # But because mistral_config is None, answer_text = "...unavailable..." which
        # triggers the UNANSWERED branch in the evaluator.
        adapter = _make_registry_adapter(hits_per_query=2)

        questions = orc._generate_questions_fallback(source_segs, job)
        assert len(questions) == 6  # 3 segs × 2 questions

        answers = [orc._answer_question(q, adapter, job) for q in questions]

        # No-LLM mode: all answers contain the "unavailable" fallback string
        for a in answers:
            assert "unavailable" in a.answer_text.lower(), (
                f"Expected no-LLM fallback text, got: {a.answer_text!r}"
            )
            # Evidence IDs are still populated from retrieval
            assert len(a.supporting_segment_ids) == 2

        evaluations = [orc._evaluate_answer(q, a) for q, a in zip(questions, answers)]

        # All classified as UNANSWERED because text contains "unavailable"
        for ev in evaluations:
            assert ev.status == QuestionCoverageStatus.UNANSWERED, (
                f"Expected UNANSWERED in no-LLM mode, got {ev.status}"
            )

        report = orc._build_coverage_report(questions, evaluations)
        assert isinstance(report, QuestionCoverageReport)
        assert report.total_questions == 6
        # All 6 are UNANSWERED
        assert report.unanswered_count == 6
        assert report.answered_count == 0
        assert report.weakly_answered_count == 0
        # All 6 questions are mandatory → all 6 appear in mandatory gap tracking
        assert report.unanswered_mandatory_count == 6
        assert len(report.unanswered_mandatory_question_ids) == 6
        # Coverage totals must sum to total_questions
        total = report.answered_count + report.weakly_answered_count + report.unanswered_count
        assert total == report.total_questions
        assert "Data Security" in report.counts_by_category

    def test_unanswered_mandatory_question_tracked_separately(self):
        """
        When a mandatory question gets UNANSWERED status, it must appear in
        unanswered_mandatory_question_ids and increment unanswered_mandatory_count.
        """
        from app.common.schemas import (
            QuestionComparisonAnswer,
            QuestionComparisonEvaluation,
            QuestionComparisonQuestion,
        )

        orc = self._make_orchestrator()
        question = QuestionComparisonQuestion(
            question_id="q-mand",
            source_segment_id="s1",
            source_clause_path="7",
            source_policy_id="src",
            source_version_id="v1",
            question="How does the vendor handle MFA?",
            category="Access Control",
            modality="mandatory",       # mandatory — must be tracked specifically
            expected_evidence_type="policy_clause",
        )
        answered = QuestionComparisonQuestion(
            question_id="q-adv",
            source_segment_id="s2",
            source_clause_path="8",
            source_policy_id="src",
            source_version_id="v1",
            question="Does the vendor produce audit logs?",
            category="Audit",
            modality="advisory",
            expected_evidence_type="policy_clause",
        )

        evaluations = [
            QuestionComparisonEvaluation(
                question_id="q-mand",
                status=QuestionCoverageStatus.UNANSWERED,
                reason="No evidence retrieved",
                confidence=0.0,
            ),
            QuestionComparisonEvaluation(
                question_id="q-adv",
                status=QuestionCoverageStatus.ANSWERED,
                reason="Two supporting segments",
                confidence=0.8,
            ),
        ]
        report = orc._build_coverage_report([question, answered], evaluations)

        assert report.unanswered_mandatory_count == 1
        assert "q-mand" in report.unanswered_mandatory_question_ids
        assert report.answered_count == 1
        assert report.unanswered_count == 1

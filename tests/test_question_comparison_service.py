"""Question-comparison service behavior tests."""
from app.common.schemas import (
    QuestionComparisonAnswer,
    QuestionComparisonQuestion,
    QuestionCoverageStatus,
)
from app.service.question_comparison_service import QuestionComparisonOrchestrator


def _question() -> QuestionComparisonQuestion:
    return QuestionComparisonQuestion(
        question_id="q1",
        source_segment_id="s1",
        source_clause_path="7.2",
        source_policy_id="source",
        source_version_id="v1",
        question="What target evidence satisfies this requirement?",
        category="Data Security",
        modality="mandatory",
        expected_evidence_type="policy_clause",
    )


def test_evaluator_answered():
    orchestrator = QuestionComparisonOrchestrator()
    evaluation = orchestrator._evaluate_answer(
        _question(),
        QuestionComparisonAnswer(
            question_id="q1",
            target_policy_id="target",
            target_version_id="v2",
            answer_text="Target clauses 8.1 and 8.2 define controls and evidence.",
            supporting_segment_ids=["t1", "t2"],
            supporting_snippets=["a", "b"],
            confidence=0.7,
        ),
    )
    assert evaluation.status == QuestionCoverageStatus.ANSWERED


def test_evaluator_weakly_answered():
    orchestrator = QuestionComparisonOrchestrator()
    evaluation = orchestrator._evaluate_answer(
        _question(),
        QuestionComparisonAnswer(
            question_id="q1",
            target_policy_id="target",
            target_version_id="v2",
            answer_text="One clause appears relevant.",
            supporting_segment_ids=["t1"],
            supporting_snippets=["a"],
            confidence=0.5,
        ),
    )
    assert evaluation.status == QuestionCoverageStatus.WEAKLY_ANSWERED


def test_evaluator_unanswered():
    orchestrator = QuestionComparisonOrchestrator()
    evaluation = orchestrator._evaluate_answer(
        _question(),
        QuestionComparisonAnswer(
            question_id="q1",
            target_policy_id="target",
            target_version_id="v2",
            answer_text="No relevant target-policy evidence retrieved.",
            supporting_segment_ids=[],
            supporting_snippets=[],
            confidence=0.0,
        ),
    )
    assert evaluation.status == QuestionCoverageStatus.UNANSWERED

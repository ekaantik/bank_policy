"""
QuestionComparisonOrchestrator - secondary question-driven policy analysis.

This workflow is intentionally separate from primary segment-to-segment scoring.
It generates audit questions from source-policy segments, answers them against
one explicit target policy version, classifies answer sufficiency, and produces
coverage/gap artifacts.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from ..common.rag_qa import get_response_from_query
from ..common.schemas import (
    PolicySegment,
    QuestionComparisonAnswer,
    QuestionComparisonEvaluation,
    QuestionComparisonJob,
    QuestionComparisonQuestion,
    QuestionCoverageReport,
    QuestionCoverageStatus,
)
from ..models.policy_analyzer import PolicyCategory, PolicyStatement
from ..models.question_generator import QuestionGenerator
from .policy_registry import get_policy_registry


_QC_ROOT = Path(__file__).resolve().parents[1] / "data" / "question-comparisons"


def _job_dir(job_id: str) -> Path:
    return _QC_ROOT / job_id


def _job_path(job_id: str) -> Path:
    return _job_dir(job_id) / "job.json"


def _read_job(job_id: str) -> Optional[QuestionComparisonJob]:
    path = _job_path(job_id)
    if not path.is_file():
        return None
    return QuestionComparisonJob.model_validate_json(path.read_text(encoding="utf-8"))


def _write_job(job: QuestionComparisonJob) -> None:
    path = _job_path(job.job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(job.model_dump_json(indent=2), encoding="utf-8")


def _to_policy_category(value: str) -> PolicyCategory:
    if not value:
        return PolicyCategory.GENERAL
    lowered = value.strip().lower()
    for item in PolicyCategory:
        if item.value.lower() == lowered:
            return item
    return PolicyCategory.GENERAL


class _RegistryVersionSearchAdapter:
    """Adapter that exposes registry version search with embedder-like interface."""

    def __init__(self, registry, policy_id: str, version_id: str):
        self.registry = registry
        self.policy_id = policy_id
        self.version_id = version_id

    def search(self, query: str, n_results: int = 4):
        hits = self.registry.search_segments(
            policy_id=self.policy_id,
            version_id=self.version_id,
            query=query,
            n_results=n_results,
            scorable_only=True,
        )
        return {
            "documents": [[h.segment.normalized_text or h.segment.text for h in hits]],
            "metadatas": [[{
                "segment_id": h.segment.segment_id,
                "clause_path": h.segment.clause_path,
                "category": h.segment.category,
                "modality": h.segment.modality,
            } for h in hits]],
            "distances": [[max(0.0, 1.0 - h.similarity_score) for h in hits]],
            "ids": [[h.segment.segment_id for h in hits]],
        }


class QuestionComparisonOrchestrator:
    """Runs async question-driven comparison jobs."""

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        mistral_config=None,
    ):
        self.embedding_model = embedding_model
        self.mistral_config = mistral_config

    def create_job(
        self,
        source_policy_id: str,
        source_version_id: str,
        target_policy_id: str,
        target_version_id: str,
        questions_per_segment: int = 2,
        mandatory_only: bool = True,
    ) -> QuestionComparisonJob:
        job = QuestionComparisonJob(
            job_id=uuid.uuid4().hex,
            source_policy_id=source_policy_id,
            source_version_id=source_version_id,
            target_policy_id=target_policy_id,
            target_version_id=target_version_id,
            questions_per_segment=max(1, min(questions_per_segment, 3)),
            mandatory_only=mandatory_only,
            status="queued",
        )
        _write_job(job)
        return job

    def run_job(self, job_id: str) -> QuestionComparisonJob:
        job = _read_job(job_id)
        if job is None:
            raise FileNotFoundError(f"Question comparison job {job_id} not found")
        if job.status == "completed":
            return job

        registry = get_policy_registry(self.embedding_model, self.mistral_config)

        job.status = "running"
        _write_job(job)

        try:
            source_segments = registry.get_segments(
                policy_id=job.source_policy_id,
                version_id=job.source_version_id,
                scorable_only=True,
                limit=10000,
            )
            if not source_segments:
                raise ValueError("No scorable source segments available")

            filtered_source = self._filter_source_segments(source_segments, job.mandatory_only)
            if not filtered_source:
                raise ValueError("No eligible source segments after modality filter")

            questions = self._generate_questions(filtered_source, job)
            adapter = _RegistryVersionSearchAdapter(
                registry=registry,
                policy_id=job.target_policy_id,
                version_id=job.target_version_id,
            )

            answers: List[QuestionComparisonAnswer] = []
            evaluations: List[QuestionComparisonEvaluation] = []
            for question in questions:
                answer = self._answer_question(question, adapter, job)
                answers.append(answer)
                evaluations.append(self._evaluate_answer(question, answer))

            coverage = self._build_coverage_report(questions, evaluations)
            gaps = [
                {
                    "question_id": ev.question_id,
                    "status": ev.status.value,
                    "reason": ev.reason,
                }
                for ev in evaluations
                if ev.status != QuestionCoverageStatus.ANSWERED
            ]

            jdir = _job_dir(job.job_id)
            jdir.mkdir(parents=True, exist_ok=True)

            questions_path = jdir / "questions.json"
            answers_path = jdir / "answers.json"
            evaluations_path = jdir / "evaluations.json"
            gaps_path = jdir / "gaps.json"

            questions_path.write_text(
                json.dumps([q.model_dump(mode="json") for q in questions], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            answers_path.write_text(
                json.dumps([a.model_dump(mode="json") for a in answers], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            evaluations_path.write_text(
                json.dumps([e.model_dump(mode="json") for e in evaluations], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            gaps_path.write_text(json.dumps(gaps, indent=2, ensure_ascii=False), encoding="utf-8")

            job.status = "completed"
            job.completed_at = datetime.now()
            job.questions_path = str(questions_path)
            job.answers_path = str(answers_path)
            job.gaps_path = str(gaps_path)
            job.coverage_report = coverage

        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)[:500]

        _write_job(job)
        return job

    def get_job(self, job_id: str) -> Optional[QuestionComparisonJob]:
        return _read_job(job_id)

    def get_questions(self, job_id: str) -> List[QuestionComparisonQuestion]:
        path = _job_dir(job_id) / "questions.json"
        if not path.is_file():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [QuestionComparisonQuestion.model_validate(item) for item in payload]

    def get_answers(self, job_id: str) -> List[QuestionComparisonAnswer]:
        path = _job_dir(job_id) / "answers.json"
        if not path.is_file():
            return []
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [QuestionComparisonAnswer.model_validate(item) for item in payload]

    def get_gaps(self, job_id: str) -> List[Dict[str, str]]:
        path = _job_dir(job_id) / "gaps.json"
        if not path.is_file():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def _filter_source_segments(self, source_segments: List[PolicySegment], mandatory_only: bool) -> List[PolicySegment]:
        if mandatory_only:
            return [s for s in source_segments if s.modality == "mandatory"]
        return [s for s in source_segments if s.modality in {"mandatory", "advisory"}]

    def _generate_questions(
        self,
        source_segments: List[PolicySegment],
        job: QuestionComparisonJob,
    ) -> List[QuestionComparisonQuestion]:
        statements, segment_by_statement_key = self._build_statement_inputs(source_segments)
        llm_generated = self._generate_questions_with_llm(
            statements=statements,
            segment_by_statement_key=segment_by_statement_key,
            job=job,
        )
        if llm_generated:
            return llm_generated
        return self._generate_questions_fallback(source_segments, job)

    def _build_statement_inputs(
        self,
        source_segments: List[PolicySegment],
    ) -> tuple[List[PolicyStatement], Dict[str, PolicySegment]]:
        statements: List[PolicyStatement] = []
        segment_by_statement_key: Dict[str, PolicySegment] = {}
        for seg in source_segments:
            text = (seg.normalized_text or seg.text).strip()
            if not text:
                continue
            statements.append(
                PolicyStatement(
                    text=text,
                    category=_to_policy_category(seg.category),
                    section=seg.clause_path,
                    page=seg.page_start,
                    is_requirement=(seg.modality == "mandatory"),
                    confidence=1.0,
                )
            )
            segment_by_statement_key[text[:180].lower()] = seg
        return statements, segment_by_statement_key

    def _generate_questions_with_llm(
        self,
        statements: List[PolicyStatement],
        segment_by_statement_key: Dict[str, PolicySegment],
        job: QuestionComparisonJob,
    ) -> List[QuestionComparisonQuestion]:
        if self.mistral_config is None:
            return []
        try:
            generator = QuestionGenerator(
                api_key=self.mistral_config.api_key,
                model=self.mistral_config.model_name,
            )
            llm_questions = generator.generate_questions_from_statements(
                statements=statements,
                questions_per_statement=job.questions_per_segment,
            )
        except Exception:
            return []

        generated: List[QuestionComparisonQuestion] = []
        for item in llm_questions:
            key = (item.source_statement or "")[:180].lower()
            seg = segment_by_statement_key.get(key)
            if seg is None:
                continue
            generated.append(
                QuestionComparisonQuestion(
                    question_id=uuid.uuid4().hex,
                    source_segment_id=seg.segment_id,
                    source_clause_path=seg.clause_path,
                    source_policy_id=job.source_policy_id,
                    source_version_id=job.source_version_id,
                    question=item.question,
                    category=seg.category,
                    modality=seg.modality,
                    expected_evidence_type="policy_clause",
                    question_type=item.question_type,
                    rationale=item.rationale,
                )
            )
        return generated

    def _generate_questions_fallback(
        self,
        source_segments: List[PolicySegment],
        job: QuestionComparisonJob,
    ) -> List[QuestionComparisonQuestion]:
        generated: List[QuestionComparisonQuestion] = []
        max_q = max(1, min(job.questions_per_segment, 3))
        for seg in source_segments:
            text = (seg.normalized_text or seg.text).strip()
            if not text:
                continue
            base_prompts = [
                f"What evidence in the target policy confirms this requirement: {text[:220]}?",
                f"How does the target policy implement or satisfy clause {seg.clause_path}?",
                "Which target clause demonstrates compliance with this source requirement?",
            ]
            for prompt in base_prompts[:max_q]:
                generated.append(
                    QuestionComparisonQuestion(
                        question_id=uuid.uuid4().hex,
                        source_segment_id=seg.segment_id,
                        source_clause_path=seg.clause_path,
                        source_policy_id=job.source_policy_id,
                        source_version_id=job.source_version_id,
                        question=prompt,
                        category=seg.category,
                        modality=seg.modality,
                        expected_evidence_type="policy_clause",
                        question_type="audit",
                        rationale="Deterministic fallback question",
                    )
                )
        return generated

    def _answer_question(
        self,
        question: QuestionComparisonQuestion,
        adapter: _RegistryVersionSearchAdapter,
        job: QuestionComparisonJob,
    ) -> QuestionComparisonAnswer:
        raw = adapter.search(question.question, n_results=4)
        supporting_ids = []
        supporting_snippets = []

        metadatas = raw.get("metadatas", [[]])[0] if raw else []
        documents = raw.get("documents", [[]])[0] if raw else []
        for md in metadatas:
            sid = md.get("segment_id", "")
            if sid:
                supporting_ids.append(sid)
        for text in documents:
            if text:
                supporting_snippets.append(text[:400])

        answer_text = ""
        if self.mistral_config is not None:
            try:
                answer_text, _ = get_response_from_query(
                    embedder=adapter,
                    query=question.question,
                    llm_config=self.mistral_config,
                    depth=4,
                )
            except Exception:
                answer_text = ""

        if not answer_text:
            if supporting_snippets:
                answer_text = (
                    "Retrieved target policy evidence is available, but model-generated "
                    "answer is unavailable in this environment."
                )
            else:
                answer_text = "No relevant target-policy evidence retrieved."

        confidence = min(1.0, (len(supporting_ids) / 4.0))

        return QuestionComparisonAnswer(
            question_id=question.question_id,
            target_policy_id=job.target_policy_id,
            target_version_id=job.target_version_id,
            answer_text=answer_text,
            supporting_segment_ids=supporting_ids,
            supporting_snippets=supporting_snippets,
            confidence=confidence,
        )

    def _evaluate_answer(
        self,
        question: QuestionComparisonQuestion,
        answer: QuestionComparisonAnswer,
    ) -> QuestionComparisonEvaluation:
        text = (answer.answer_text or "").strip().lower()
        has_evidence = len(answer.supporting_segment_ids) > 0
        weak_markers = [
            "not enough information",
            "unavailable",
            "no relevant",
            "unable",
            "cannot determine",
        ]

        if not has_evidence or any(marker in text for marker in weak_markers):
            status = QuestionCoverageStatus.UNANSWERED
            reason = "No sufficient evidence retrieved from target policy"
            confidence = min(0.35, answer.confidence)
        elif len(answer.supporting_segment_ids) == 1:
            status = QuestionCoverageStatus.WEAKLY_ANSWERED
            reason = "Limited evidence retrieved; needs reviewer confirmation"
            confidence = max(0.4, min(0.69, answer.confidence))
        else:
            status = QuestionCoverageStatus.ANSWERED
            reason = "Answer supported by multiple target-policy segments"
            confidence = max(0.7, answer.confidence)

        return QuestionComparisonEvaluation(
            question_id=question.question_id,
            status=status,
            reason=reason,
            confidence=confidence,
        )

    def _build_coverage_report(
        self,
        questions: List[QuestionComparisonQuestion],
        evaluations: List[QuestionComparisonEvaluation],
    ) -> QuestionCoverageReport:
        ev_by_qid = {e.question_id: e for e in evaluations}
        report = QuestionCoverageReport(total_questions=len(questions))

        for question in questions:
            ev = ev_by_qid.get(question.question_id)
            if ev is None:
                continue

            cat = question.category or "General"
            if cat not in report.counts_by_category:
                report.counts_by_category[cat] = {
                    "Answered": 0,
                    "Weakly Answered": 0,
                    "Unanswered": 0,
                }

            if ev.status == QuestionCoverageStatus.ANSWERED:
                report.answered_count += 1
                report.counts_by_category[cat]["Answered"] += 1
            elif ev.status == QuestionCoverageStatus.WEAKLY_ANSWERED:
                report.weakly_answered_count += 1
                report.weak_evidence_question_ids.append(question.question_id)
                report.counts_by_category[cat]["Weakly Answered"] += 1
            else:
                report.unanswered_count += 1
                report.counts_by_category[cat]["Unanswered"] += 1
                if question.modality == "mandatory":
                    report.unanswered_mandatory_count += 1
                    report.unanswered_mandatory_question_ids.append(question.question_id)

        return report

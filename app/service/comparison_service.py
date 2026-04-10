"""
ComparisonOrchestrator — policy-registry-first comparison engine.

Flow:
    source segments (is_scorable=True)
        ↓ search top-10 candidates
        ↓ SemanticReranker → top-5
        ↓ ComplianceReasoner (structured candidates, not raw blobs)
        ↓ GapDimensionDetector → GapItem list
        ↓ WeightedScorer (mandatory 2×, advisory 1×)
        → ComplisonJob persisted to disk

The old PolicyComparisonPipeline (session-first, bidirectional by default)
is kept as a legacy class for the /sessions endpoints.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from ..common.schemas import (
    PolicySegment, PolicyClause,
    PolicyComparisonReport,
    ComplianceResult, ComplianceScore,
    ComplianceResultV2, GapItem, ComparisonJob,
    ComparisonScore as ComparisonScoreV2,
    ClauseMatch, ComplianceStatus,
    ParsedDocument, DocumentChunk, ClauseVectorMetadata,
)

# ── Stepwise session artifacts (legacy) ────────────────────────────────────────
FN_PARSED_A  = "parsed_policy_a.json"
FN_PARSED_B  = "parsed_policy_b.json"
FN_CLAUSES_A = "clauses_policy_a.json"
FN_CLAUSES_B = "clauses_policy_b.json"
FN_RESULTS_AB = "comparison_results_a_to_b.json"
FN_RESULTS_BA = "comparison_results_b_to_a.json"
FN_SCORES     = "comparison_scores.json"

from ..models.document_processor import NormalizedPDFParser, SimplePDFParser, DocumentChunker
from ..models.embedder import EmbeddingPipeline
from ..models.clause_segmenter import ClauseSegmenter, HierarchicalSegmenter
from ..models.clause_comparator import (
    ClauseMatcher, ComplianceReasoner, GapDetector,
    SemanticReranker, GapDimensionDetector,
    GAP_THRESHOLD, MISSING_THRESHOLD,
)
from ..models.compliance_scorer import ComplianceScorer, WeightedComplianceScorer
from ..common.excel_utils import ComparisonReportGenerator
from ..common.llm_client import MistralConfig, LANGCHAIN_AVAILABLE

import hashlib

try:
    from app.models.policy_analyzer import PolicyAnalyzer
    _POLICY_ANALYZER_AVAILABLE = True
except ImportError:
    _POLICY_ANALYZER_AVAILABLE = False


# ── Comparison-job persistence ─────────────────────────────────────────────────

_COMPARISONS_ROOT = Path(__file__).resolve().parents[1] / "data" / "comparisons"


def _job_dir(comparison_id: str) -> Path:
    return _COMPARISONS_ROOT / comparison_id


def _job_path(comparison_id: str) -> Path:
    return _job_dir(comparison_id) / "job.json"


def _read_job(comparison_id: str) -> Optional[ComparisonJob]:
    path = _job_path(comparison_id)
    if not path.is_file():
        return None
    return ComparisonJob.model_validate_json(path.read_text(encoding="utf-8"))


def _write_job(job: ComparisonJob) -> None:
    path = _job_path(job.comparison_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(job.model_dump_json(indent=2), encoding="utf-8")


# ── ComparisonOrchestrator ─────────────────────────────────────────────────────

class ComparisonOrchestrator:
    """
    Registry-first comparison: source_policy_id + version → target_policy_id + version.

    Default direction is source→target (one-way).  Reverse is optional.
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        mistral_config: Optional[MistralConfig] = None,
        top_k: int = 5,
        missing_threshold: float = MISSING_THRESHOLD,
        gap_threshold: float = GAP_THRESHOLD,
    ):
        self.embedding_model = embedding_model
        self.mistral_config  = mistral_config
        self.top_k           = top_k
        self.missing_threshold = missing_threshold
        self.gap_threshold   = gap_threshold

    # ── Public API ──────────────────────────────────────────────────────────────

    def create_job(
        self,
        source_policy_id:  str,
        source_version_id: str,
        target_policy_id:  str,
        target_version_id: str,
        top_k: int = 5,
        include_reverse: bool = False,
    ) -> ComparisonJob:
        """Create a new comparison job record (status=queued). Does NOT run it."""
        job = ComparisonJob(
            comparison_id=uuid.uuid4().hex,
            source_policy_id=source_policy_id,
            source_version_id=source_version_id,
            target_policy_id=target_policy_id,
            target_version_id=target_version_id,
            top_k=top_k,
            include_reverse=include_reverse,
            status="queued",
        )
        _write_job(job)
        return job

    def run_job(self, comparison_id: str) -> ComparisonJob:
        """
        Execute a queued job synchronously.  Updates job status on disk.
        Suitable for background thread / BackgroundTasks execution.
        """
        job = _read_job(comparison_id)
        if job is None:
            raise FileNotFoundError(f"Job {comparison_id} not found")
        if job.status == "completed":
            return job

        from .policy_registry import get_policy_registry
        registry = get_policy_registry(self.embedding_model, self.mistral_config)

        job.status = "running"
        _write_job(job)

        try:
            # Load source scorable segments
            source_segments = registry.get_segments(
                job.source_policy_id, job.source_version_id,
                scorable_only=True, limit=5000,
            )
            if not source_segments:
                raise ValueError(
                    f"No scorable segments for {job.source_policy_id}/{job.source_version_id[:12]}. "
                    "Run register_version first."
                )

            # Build reasoner + reranker + detectors
            reasoner  = _build_reasoner(self.mistral_config)
            reranker  = SemanticReranker()
            detector  = GapDetector(self.missing_threshold, self.gap_threshold)
            gap_det   = GapDimensionDetector()
            scorer    = WeightedComplianceScorer()

            # Source → Target
            print(f"\n[Orchestrator] {job.source_policy_id}→{job.target_policy_id}")
            results_st = self._run_one_direction(
                source_segments,
                job.target_policy_id,
                job.target_version_id,
                registry,
                reasoner,
                reranker,
                detector,
                gap_det,
                job.top_k,
                direction="source→target",
            )
            score_st = scorer.score(results_st, direction="source→target")

            results_ts: List[ComplianceResultV2] = []
            score_ts: Optional[ComparisonScoreV2] = None
            if job.include_reverse:
                target_segments = registry.get_segments(
                    job.target_policy_id, job.target_version_id,
                    scorable_only=True, limit=5000,
                )
                print(f"\n[Orchestrator] {job.target_policy_id}→{job.source_policy_id}")
                results_ts = self._run_one_direction(
                    target_segments,
                    job.source_policy_id,
                    job.source_version_id,
                    registry,
                    reasoner,
                    reranker,
                    detector,
                    gap_det,
                    job.top_k,
                    direction="target→source",
                )
                score_ts = scorer.score(results_ts, direction="target→source")

            # Persist results
            jdir = _job_dir(comparison_id)
            jdir.mkdir(parents=True, exist_ok=True)

            result_path = jdir / "results_st.json"
            result_path.write_text(
                json.dumps([r.model_dump(mode="json") for r in results_st], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            if results_ts:
                ts_path = jdir / "results_ts.json"
                ts_path.write_text(
                    json.dumps([r.model_dump(mode="json") for r in results_ts], indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

            # Build gap view
            all_gaps = [g for r in results_st for g in r.gaps]
            if results_ts:
                all_gaps += [g for r in results_ts for g in r.gaps]
            gaps_path = jdir / "gaps.json"
            gaps_path.write_text(
                json.dumps([g.model_dump(mode="json") for g in all_gaps], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            job.status = "completed"
            job.completed_at = datetime.now()
            job.source_to_target_score = score_st
            job.target_to_source_score = score_ts
            job.result_path = str(result_path)
            job.gaps_path   = str(gaps_path)

        except Exception as exc:
            job.status = "failed"
            job.error  = str(exc)[:500]
            print(f"[Orchestrator] Job {comparison_id} failed: {exc}")
            import traceback; traceback.print_exc()

        _write_job(job)
        return job

    def get_job(self, comparison_id: str) -> Optional[ComparisonJob]:
        return _read_job(comparison_id)

    def get_results(self, comparison_id: str, direction: str = "source→target") -> List[ComplianceResultV2]:
        fname = "results_st.json" if direction == "source→target" else "results_ts.json"
        path = _job_dir(comparison_id) / fname
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return [ComplianceResultV2.model_validate(r) for r in data]

    def get_gaps(self, comparison_id: str, dimension: Optional[str] = None) -> List[GapItem]:
        path = _job_dir(comparison_id) / "gaps.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        gaps = [GapItem.model_validate(g) for g in data]
        if dimension:
            gaps = [g for g in gaps if g.dimension == dimension]
        return gaps

    def export_excel(self, comparison_id: str, filename: Optional[str] = None) -> str:
        """Generate an Excel compliance report from comparison results."""
        job = _read_job(comparison_id)
        if job is None:
            raise FileNotFoundError(f"Job {comparison_id} not found")

        results_st = self.get_results(comparison_id, "source→target")
        results_ts = self.get_results(comparison_id, "target→source") if job.include_reverse else []

        # Convert v2 results to legacy format for report generator
        legacy_ab = [_v2_to_legacy(r) for r in results_st]
        legacy_ba = [_v2_to_legacy(r) for r in results_ts]

        scorer = ComplianceScorer()
        score_ab = scorer.score(legacy_ab, "source→target") if legacy_ab else None
        score_ba = scorer.score(legacy_ba, "target→source") if legacy_ba else None

        report = PolicyComparisonReport(
            policy_a_name=f"{job.source_policy_id} ({job.source_version_id[:8]})",
            policy_b_name=f"{job.target_policy_id} ({job.target_version_id[:8]})",
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            results_a_to_b=legacy_ab,
            results_b_to_a=legacy_ba,
            score_a_to_b=score_ab,
            score_b_to_a=score_ba,
        )
        output_dir = str(_job_dir(comparison_id))
        reporter = ComparisonReportGenerator(output_dir)
        return str(reporter.generate(report, filename=filename))

    def record_feedback(
        self,
        comparison_id: str,
        segment_id: str,
        override_status: str,
        reviewer_note: str = "",
    ) -> None:
        """Persist reviewer status override for future evaluation data."""
        jdir = _job_dir(comparison_id)
        feedback_path = jdir / "feedback.json"
        feedback: list = []
        if feedback_path.is_file():
            feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
        feedback.append({
            "segment_id": segment_id,
            "override_status": override_status,
            "reviewer_note": reviewer_note,
            "recorded_at": datetime.now().isoformat(),
        })
        jdir.mkdir(parents=True, exist_ok=True)
        feedback_path.write_text(
            json.dumps(feedback, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ── Internal ────────────────────────────────────────────────────────────────

    def _run_one_direction(
        self,
        source_segments: List[PolicySegment],
        target_policy_id: str,
        target_version_id: str,
        registry,
        reasoner,
        reranker: "SemanticReranker",
        detector: "GapDetector",
        gap_det: "GapDimensionDetector",
        top_k: int,
        direction: str,
    ) -> List[ComplianceResultV2]:
        results = []
        total = len(source_segments)
        for i, seg in enumerate(source_segments, 1):
            print(f"  [{i}/{total}] {seg.clause_path}: {seg.title[:60]}")

            # Retrieve top-10 semantic candidates
            raw_candidates = registry.search_segments(
                target_policy_id, target_version_id,
                query=f"{seg.title} {seg.normalized_text}"[:1000],
                n_results=10,
            )

            # Convert to ClauseMatch for reranker
            clause_matches = [
                ClauseMatch(
                    text=c.segment.normalized_text or c.segment.text,
                    clause_id=c.segment.segment_id,
                    similarity_score=c.similarity_score,
                    section=c.segment.clause_path,
                    page=c.segment.page_start,
                    filename="",
                    clause_title=c.segment.title,
                    policy_label=target_policy_id,
                    metadata={
                        "modality": c.segment.modality,
                        "clause_path": c.segment.clause_path,
                        "is_scorable": str(c.segment.is_scorable).lower(),
                    },
                )
                for c in raw_candidates
            ]

            # Rerank to top-5
            candidates = reranker.rerank(clause_matches, seg, top_k=min(top_k, 5))

            # LLM reasoning
            # Build a temporary PolicyClause for the legacy reasoner
            legacy_clause = _seg_to_legacy_clause(seg)
            llm_out = reasoner.compare(legacy_clause, candidates)

            # Gap detection + dimensions
            cr = detector.detect(legacy_clause, candidates, llm_out, direction)
            gaps = gap_det.detect_dimensions(seg, candidates[0] if candidates else None, llm_out)

            # Weighted score: mandatory=2, advisory=1
            weight = 2.0 if seg.modality == "mandatory" else 1.0
            status_weights = {
                ComplianceStatus.COMPLIANT: 1.0,
                ComplianceStatus.PARTIAL: 0.5,
                ComplianceStatus.NON_COMPLIANT: 0.0,
                ComplianceStatus.MISSING: 0.0,
            }
            ws = weight * status_weights.get(cr.status, 0.0)

            result = ComplianceResultV2(
                source_segment=seg,
                best_match=cr.best_match,
                all_candidates=candidates,
                status=cr.status,
                reason=cr.reason,
                gaps=gaps,
                confidence=cr.confidence,
                evidence_quote=cr.evidence_quote,
                direction=direction,
                weighted_score=ws,
            )
            results.append(result)
            time.sleep(0.3)

        return results


def _build_reasoner(config: Optional[MistralConfig]) -> "ComplianceReasoner":
    api_key = os.getenv("MISTRAL_API_KEY")
    if config is None and api_key:
        config = MistralConfig(api_key=api_key)
    return ComplianceReasoner(config=config)


def _seg_to_legacy_clause(seg: PolicySegment) -> PolicyClause:
    return PolicyClause(
        clause_id=seg.segment_id,
        title=seg.title,
        text=seg.normalized_text or seg.text,
        keywords=seg.keywords,
        context=seg.clause_path,
        page=seg.page_start,
        category=seg.category,
        is_requirement=seg.is_requirement,
        clause_number=seg.clause_path,
        policy_label=seg.policy_id,
        filename="",
        policy_id=seg.policy_id,
        file_id=seg.version_id,
    )


def _v2_to_legacy(r: ComplianceResultV2) -> ComplianceResult:
    """Convert v2 result to legacy ComplianceResult for Excel report generation."""
    legacy_clause = _seg_to_legacy_clause(r.source_segment)
    return ComplianceResult(
        clause_a=legacy_clause,
        best_match=r.best_match,
        all_candidates=r.all_candidates,
        status=r.status,
        reason=r.reason,
        gap_description="; ".join(g.description for g in r.gaps) if r.gaps else "",
        confidence=r.confidence,
        evidence_quote=r.evidence_quote,
        direction=r.direction,
    )


# ── Legacy PolicyComparisonPipeline (session-first) ───────────────────────────

class PolicyComparisonPipeline:
    """
    DEPRECATED — session-first comparison pipeline (kept for /sessions endpoints).

    New code should use ComparisonOrchestrator with the policy registry.
    """

    def __init__(
        self,
        output_dir: str = "./output",
        embedding_model: str = "all-MiniLM-L6-v2",
        mistral_model: str = "mistral-small-latest",
        api_key: str = None,
        top_k_candidates: int = 5,
        use_llm_segmentation: bool = True,
        chunk_by: str = "section",
        max_chunk_chars: int = 3000,
        min_chunk_chars: int = 200,
        missing_similarity_threshold: Optional[float] = None,
        gap_similarity_threshold: Optional[float] = None,
        config: Optional[MistralConfig] = None,
        session_id: Optional[str] = None,
    ):
        self.output_dir      = Path(output_dir)
        self.embedding_model = embedding_model
        self.mistral_model   = mistral_model
        self.api_key         = api_key or os.getenv("MISTRAL_API_KEY")
        self.top_k           = top_k_candidates
        self.use_llm_seg     = use_llm_segmentation
        self.missing_similarity_threshold = (
            MISSING_THRESHOLD if missing_similarity_threshold is None
            else missing_similarity_threshold
        )
        self.gap_similarity_threshold = (
            GAP_THRESHOLD if gap_similarity_threshold is None
            else gap_similarity_threshold
        )
        self._config    = config
        self.session_id = session_id or ""

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._parser  = SimplePDFParser()
        self._chunker = DocumentChunker(
            chunk_by=chunk_by,
            max_chars=max_chunk_chars,
            min_chars=min_chunk_chars,
        )
        self._scorer   = ComplianceScorer()
        self._reporter = ComparisonReportGenerator(str(self.output_dir))

        print("=" * 60)
        print("  Policy Comparison Pipeline [LEGACY — use /policies + /comparisons]")
        print(f"  Embedding model : {embedding_model}")
        print(f"  LLM model       : {mistral_model}")
        print(f"  Top-k candidates: {top_k_candidates}")
        if config:
            print("  MistralConfig   : injected ✓")
        print("=" * 60)

    # ── Public API (kept unchanged for /sessions) ───────────────────────────────

    def build_manifest(self, pdf_a: str, pdf_b: str) -> str:
        pdf_a, pdf_b = Path(pdf_a), Path(pdf_b)
        print(f"\n{'='*60}\n  Building segment manifest…\n{'='*60}\n")
        doc_a = self._parser.parse_pdf(str(pdf_a))
        doc_b = self._parser.parse_pdf(str(pdf_b))
        seg_a = ClauseSegmenter(policy_label="A", policy_id="policy_a", use_llm_fallback=False)
        seg_b = ClauseSegmenter(policy_label="B", policy_id="policy_b", use_llm_fallback=False)
        clauses_a = self._enrich_categories(seg_a.segment(doc_a))
        clauses_b = self._enrich_categories(seg_b.segment(doc_b))
        self._save_segment_manifest(clauses_a, clauses_b, pdf_a.name, pdf_b.name)
        manifest_path = str(self.output_dir / "segment_manifest.json")
        print(f"\n✅  Done — open: {manifest_path}\n")
        return manifest_path

    def compare(self, pdf_a: str, pdf_b: str, report_filename: str = None) -> str:
        pdf_a, pdf_b = Path(pdf_a), Path(pdf_b)
        print(f"\n{'='*60}\n  Comparing:\n    A: {pdf_a.name}\n    B: {pdf_b.name}\n{'='*60}\n")

        doc_a = self._parser.parse_pdf(str(pdf_a))
        doc_b = self._parser.parse_pdf(str(pdf_b))

        seg_a = ClauseSegmenter(
            policy_label="A", policy_id="policy_a",
            api_key=self.api_key, model=self.mistral_model,
            use_llm_fallback=self.use_llm_seg, config=self._config,
        )
        seg_b = ClauseSegmenter(
            policy_label="B", policy_id="policy_b",
            api_key=self.api_key, model=self.mistral_model,
            use_llm_fallback=self.use_llm_seg, config=self._config,
        )
        clauses_a = self._enrich_categories(seg_a.segment(doc_a))
        clauses_b = self._enrich_categories(seg_b.segment(doc_b))

        embedder_a = self._build_embedder("policy_a", clauses_a)
        embedder_b = self._build_embedder("policy_b", clauses_b)
        self._save_segment_manifest(clauses_a, clauses_b, pdf_a.name, pdf_b.name)

        reasoner = ComplianceReasoner(
            api_key=self.api_key, model=self.mistral_model, config=self._config,
        )
        detector = GapDetector(self.missing_similarity_threshold, self.gap_similarity_threshold)

        results_a_to_b = self._run_comparison(clauses_a, embedder_b, reasoner, detector, "A→B")
        results_b_to_a = self._run_comparison(clauses_b, embedder_a, reasoner, detector, "B→A")

        score_a_to_b = self._scorer.score(results_a_to_b, direction="A→B")
        score_b_to_a = self._scorer.score(results_b_to_a, direction="B→A")
        ComplianceScorer.print_summary(score_a_to_b)
        ComplianceScorer.print_summary(score_b_to_a)

        report = PolicyComparisonReport(
            policy_a_name=pdf_a.name,
            policy_b_name=pdf_b.name,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            results_a_to_b=results_a_to_b,
            results_b_to_a=results_b_to_a,
            score_a_to_b=score_a_to_b,
            score_b_to_a=score_b_to_a,
        )
        report_path = self._reporter.generate(report, filename=report_filename)
        self._save_json(report, pdf_a.stem, pdf_b.stem)

        print(f"\n{'='*60}\n  ✅ Comparison complete!\n  Excel report : {report_path}\n{'='*60}\n")
        return report_path

    # ── Stepwise API (sessions) ─────────────────────────────────────────────────

    def _is_stub_policy_b(self) -> bool:
        p = self.output_dir / FN_PARSED_B
        if not p.is_file():
            return False
        doc_b = ParsedDocument.model_validate_json(p.read_text(encoding="utf-8"))
        return bool(doc_b.metadata.get("single_file_mode"))

    def _artifact_paths(self) -> Dict[str, Path]:
        return {
            "parsed_a":   self.output_dir / FN_PARSED_A,
            "parsed_b":   self.output_dir / FN_PARSED_B,
            "clauses_a":  self.output_dir / FN_CLAUSES_A,
            "clauses_b":  self.output_dir / FN_CLAUSES_B,
            "results_ab": self.output_dir / FN_RESULTS_AB,
            "results_ba": self.output_dir / FN_RESULTS_BA,
            "scores":     self.output_dir / FN_SCORES,
        }

    @staticmethod
    def _parsed_summary(doc: ParsedDocument) -> Dict[str, Any]:
        return {
            "document_id": doc.document_id,
            "filename": doc.filename,
            "total_pages": doc.total_pages,
            "sections_count": len(doc.sections),
        }

    def step_parse(self, pdf_a: str, pdf_b: Optional[str] = None) -> Dict[str, Any]:
        pdf_a_p = Path(pdf_a)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        doc_a = self._parser.parse_pdf(str(pdf_a_p))
        if pdf_b:
            doc_b = self._parser.parse_pdf(str(Path(pdf_b)))
        else:
            import uuid as _uuid
            doc_b = ParsedDocument(
                document_id=str(_uuid.uuid4()),
                filename="(single-file mode — no policy B)",
                total_pages=0,
                sections=[],
                metadata={"parser": "none", "single_file_mode": True},
            )
        ap = self._artifact_paths()
        ap["parsed_a"].write_text(doc_a.model_dump_json(indent=2), encoding="utf-8")
        ap["parsed_b"].write_text(doc_b.model_dump_json(indent=2), encoding="utf-8")
        out: Dict[str, Any] = {
            "step": "parse",
            "policy_a": self._parsed_summary(doc_a),
            "policy_b": self._parsed_summary(doc_b),
            "artifacts": {
                "parsed_policy_a": str(ap["parsed_a"]),
                "parsed_policy_b": str(ap["parsed_b"]),
            },
        }
        if pdf_b is None:
            out["single_file_mode"] = True
        return out

    def _load_clauses_json(self, filename: str) -> List[PolicyClause]:
        path = self.output_dir / filename
        data = json.loads(path.read_text(encoding="utf-8"))
        return [PolicyClause.model_validate(x) for x in data]

    def step_segment(self) -> Dict[str, Any]:
        ap = self._artifact_paths()
        if not ap["parsed_a"].is_file() or not ap["parsed_b"].is_file():
            raise FileNotFoundError("Missing parsed JSON; run step_parse first.")
        doc_a = ParsedDocument.model_validate_json(ap["parsed_a"].read_text(encoding="utf-8"))
        doc_b = ParsedDocument.model_validate_json(ap["parsed_b"].read_text(encoding="utf-8"))
        seg_a = ClauseSegmenter(
            policy_label="A", policy_id="policy_a",
            api_key=self.api_key, model=self.mistral_model,
            use_llm_fallback=self.use_llm_seg, config=self._config,
        )
        seg_b = ClauseSegmenter(
            policy_label="B", policy_id="policy_b",
            api_key=self.api_key, model=self.mistral_model,
            use_llm_fallback=self.use_llm_seg, config=self._config,
        )
        clauses_a = self._enrich_categories(seg_a.segment(doc_a))
        clauses_b = self._enrich_categories(seg_b.segment(doc_b))
        ap["clauses_a"].write_text(
            json.dumps([c.model_dump(mode="json") for c in clauses_a], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ap["clauses_b"].write_text(
            json.dumps([c.model_dump(mode="json") for c in clauses_b], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "step": "segment",
            "clause_count_a": len(clauses_a),
            "clause_count_b": len(clauses_b),
            "artifacts": {
                "clauses_policy_a": str(ap["clauses_a"]),
                "clauses_policy_b": str(ap["clauses_b"]),
            },
        }

    def step_embed(self) -> Dict[str, Any]:
        ap = self._artifact_paths()
        if not ap["clauses_a"].is_file() or not ap["clauses_b"].is_file():
            raise FileNotFoundError("Missing clause JSON; run step_segment first.")
        clauses_a = self._load_clauses_json(FN_CLAUSES_A)
        clauses_b = self._load_clauses_json(FN_CLAUSES_B)
        doc_a = ParsedDocument.model_validate_json(ap["parsed_a"].read_text(encoding="utf-8"))
        doc_b = ParsedDocument.model_validate_json(ap["parsed_b"].read_text(encoding="utf-8"))
        embedder_a = self._build_embedder("policy_a", clauses_a)
        embedder_b = self._build_embedder("policy_b", clauses_b)
        self._save_segment_manifest(clauses_a, clauses_b, doc_a.filename, doc_b.filename)
        ca = sum(1 + len(c.sub_clauses) for c in clauses_a)
        cb = sum(1 + len(c.sub_clauses) for c in clauses_b)
        return {
            "step": "embed",
            "indexed_chunks_a": ca,
            "indexed_chunks_b": cb,
            "vectordb_policy_a": str(self.output_dir / "vectordb" / "policy_a"),
            "vectordb_policy_b": str(self.output_dir / "vectordb" / "policy_b"),
            "segment_manifest": str(self.output_dir / "segment_manifest.json"),
        }

    def _open_embedder(self, label: str) -> EmbeddingPipeline:
        return EmbeddingPipeline(
            model_name=self.embedding_model,
            db_path=str(self.output_dir / "vectordb" / label),
            collection_name=label,
        )

    def step_compare(self) -> Dict[str, Any]:
        if self._is_stub_policy_b():
            raise FileNotFoundError(
                "Single-file session: comparison needs a full session with policy A and B PDFs."
            )
        ap = self._artifact_paths()

        def _vdb_ok(sub: str) -> bool:
            p = self.output_dir / "vectordb" / sub
            return p.is_dir() and any(p.iterdir())

        if not ap["clauses_a"].is_file() or not ap["clauses_b"].is_file():
            raise FileNotFoundError("Missing clause JSON; run step_segment first.")
        if not _vdb_ok("policy_a") or not _vdb_ok("policy_b"):
            raise FileNotFoundError("Vector DB missing; run step_embed first.")

        clauses_a   = self._load_clauses_json(FN_CLAUSES_A)
        clauses_b   = self._load_clauses_json(FN_CLAUSES_B)
        embedder_a  = self._open_embedder("policy_a")
        embedder_b  = self._open_embedder("policy_b")
        reasoner    = ComplianceReasoner(api_key=self.api_key, model=self.mistral_model, config=self._config)
        detector    = GapDetector(self.missing_similarity_threshold, self.gap_similarity_threshold)

        print("\n[step_compare] A→B …")
        results_a_to_b = self._run_comparison(clauses_a, embedder_b, reasoner, detector, "A→B")
        print("\n[step_compare] B→A …")
        results_b_to_a = self._run_comparison(clauses_b, embedder_a, reasoner, detector, "B→A")
        ap["results_ab"].write_text(
            json.dumps([r.model_dump(mode="json") for r in results_a_to_b], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ap["results_ba"].write_text(
            json.dumps([r.model_dump(mode="json") for r in results_b_to_a], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "step": "compare",
            "results_a_to_b_count": len(results_a_to_b),
            "results_b_to_a_count": len(results_b_to_a),
            "artifacts": {
                "comparison_results_a_to_b": str(ap["results_ab"]),
                "comparison_results_b_to_a": str(ap["results_ba"]),
            },
        }

    def step_score(self) -> Dict[str, Any]:
        if self._is_stub_policy_b():
            raise FileNotFoundError(
                "Single-file session: scoring needs a full session with policy A and B PDFs."
            )
        ap = self._artifact_paths()
        if not ap["results_ab"].is_file() or not ap["results_ba"].is_file():
            raise FileNotFoundError("Missing comparison results; run step_compare first.")
        results_a_to_b = [
            ComplianceResult.model_validate(x)
            for x in json.loads(ap["results_ab"].read_text(encoding="utf-8"))
        ]
        results_b_to_a = [
            ComplianceResult.model_validate(x)
            for x in json.loads(ap["results_ba"].read_text(encoding="utf-8"))
        ]
        score_a_to_b = self._scorer.score(results_a_to_b, direction="A→B")
        score_b_to_a = self._scorer.score(results_b_to_a, direction="B→A")
        ComplianceScorer.print_summary(score_a_to_b)
        ComplianceScorer.print_summary(score_b_to_a)
        scores_payload = {
            "score_a_to_b": score_a_to_b.model_dump(mode="json"),
            "score_b_to_a": score_b_to_a.model_dump(mode="json"),
        }
        ap["scores"].write_text(json.dumps(scores_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {
            "step": "score",
            "scores": scores_payload,
            "artifact": str(ap["scores"]),
        }

    def step_export_excel(self, report_filename: Optional[str] = None) -> str:
        if self._is_stub_policy_b():
            raise FileNotFoundError(
                "Single-file session: export needs a full session with policy A and B PDFs."
            )
        ap = self._artifact_paths()
        if not ap["scores"].is_file():
            raise FileNotFoundError("Missing scores; run step_score first.")
        doc_a = ParsedDocument.model_validate_json(ap["parsed_a"].read_text(encoding="utf-8"))
        doc_b = ParsedDocument.model_validate_json(ap["parsed_b"].read_text(encoding="utf-8"))
        results_a_to_b = [
            ComplianceResult.model_validate(x)
            for x in json.loads(ap["results_ab"].read_text(encoding="utf-8"))
        ]
        results_b_to_a = [
            ComplianceResult.model_validate(x)
            for x in json.loads(ap["results_ba"].read_text(encoding="utf-8"))
        ]
        scores = json.loads(ap["scores"].read_text(encoding="utf-8"))
        score_a_to_b = ComplianceScore.model_validate(scores["score_a_to_b"])
        score_b_to_a = ComplianceScore.model_validate(scores["score_b_to_a"])
        report = PolicyComparisonReport(
            policy_a_name=doc_a.filename,
            policy_b_name=doc_b.filename,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            results_a_to_b=results_a_to_b,
            results_b_to_a=results_b_to_a,
            score_a_to_b=score_a_to_b,
            score_b_to_a=score_b_to_a,
        )
        report_path = self._reporter.generate(report, filename=report_filename)
        self._save_json(report, Path(doc_a.filename).stem, Path(doc_b.filename).stem)
        return str(report_path)

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _build_embedder(self, label: str, clauses: List[PolicyClause]) -> EmbeddingPipeline:
        db_path  = str(self.output_dir / "vectordb" / label)
        embedder = EmbeddingPipeline(model_name=self.embedding_model, db_path=db_path, collection_name=label)
        chunks: List[DocumentChunk] = []
        indexed_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

        for c in clauses:
            # FIX: embed each segment independently — do NOT append sub-clause text to parent
            parent_text = (c.text or c.title or "").strip()
            parent_meta = ClauseVectorMetadata.from_parent_clause(c).to_flat_metadata()
            parent_meta.update({
                "session_id": self.session_id,
                "indexed_at": indexed_at,
                "source_policy": c.policy_label or "",
                "source_pdf_name": c.filename or "",
                "source_page_start": int(c.page or 0),
                "source_page_end": int(c.page or 0),
                "text_sha256": hashlib.sha256(parent_text.encode()).hexdigest() if parent_text else "",
            })
            chunks.append(DocumentChunk(
                chunk_id=c.clause_id,
                document_id=c.policy_id,
                text=parent_text,
                chunk_type="clause",
                parent_context=[c.context],
                metadata=parent_meta,
                pages=[c.page],
            ))

            for sub in c.sub_clauses:
                if not sub.text:
                    continue
                sub_text = (sub.text or "").strip()
                sub_meta = ClauseVectorMetadata.from_sub_clause(c, sub).to_flat_metadata()
                sub_meta.update({
                    "session_id": self.session_id,
                    "indexed_at": indexed_at,
                    "source_policy": sub.policy_label or c.policy_label or "",
                    "source_pdf_name": sub.filename or c.filename or "",
                    "source_page_start": int(sub.page or c.page or 0),
                    "source_page_end": int(sub.page or c.page or 0),
                    "text_sha256": hashlib.sha256(sub_text.encode()).hexdigest() if sub_text else "",
                })
                chunks.append(DocumentChunk(
                    chunk_id=sub.clause_id,
                    document_id=c.policy_id,
                    text=sub_text,
                    chunk_type="sub_clause",
                    parent_context=[c.context, c.title],
                    metadata=sub_meta,
                    pages=[sub.page],
                ))

        print(f"  [{label}] Embedding {len(chunks)} chunks "
              f"({len(clauses)} clauses + {len(chunks)-len(clauses)} sub-clauses)")
        embedder.process_chunks(chunks)
        return embedder

    def _run_comparison(self, source_clauses, target_embedder, reasoner, detector, direction):
        matcher = ClauseMatcher(target_embedder)
        results = []
        total = len(source_clauses)
        for i, clause in enumerate(source_clauses, 1):
            print(f"  [{i}/{total}] {clause.clause_id}: {clause.title[:60]}")
            candidates = matcher.find_matches(clause, top_k=self.top_k)
            llm_out    = reasoner.compare(clause, candidates)
            result     = detector.detect(clause, candidates, llm_out, direction)
            results.append(result)
            time.sleep(0.5)
        return results

    def _enrich_categories(self, clauses: List[PolicyClause]) -> List[PolicyClause]:
        if not _POLICY_ANALYZER_AVAILABLE:
            return clauses
        analyzer = PolicyAnalyzer()
        for clause in clauses:
            category, _ = analyzer._categorize_statement(clause.text)
            clause.category = category.value
        return clauses

    def _save_json(self, report: PolicyComparisonReport, stem_a: str, stem_b: str):
        json_path = self.output_dir / f"comparison_{stem_a}_vs_{stem_b}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))
        print(f"  JSON report  : {json_path}")

    def _save_segment_manifest(self, clauses_a, clauses_b, filename_a, filename_b):
        def _clause_to_dict(c, is_sub=False, parent_id=""):
            return {
                "chunk_id": c.clause_id,
                "clause_id": c.clause_id,
                "file_id": c.file_id,
                "policy_id": c.policy_id,
                "policy_label": c.policy_label,
                "filename": c.filename,
                "page": c.page,
                "section_title": c.context,
                "clause_number": c.clause_number,
                "clause_title": c.title,
                "is_sub_clause": is_sub,
                "parent_clause_id": parent_id,
                "sub_clause_id": c.clause_id if is_sub else "",
                "text": c.text or "",
            }

        def _flatten(clauses):
            rows = []
            for c in clauses:
                rows.append(_clause_to_dict(c))
                for sub in c.sub_clauses:
                    if sub.text:
                        rows.append(_clause_to_dict(sub, is_sub=True, parent_id=c.clause_id))
            return rows

        manifest = {
            "_description": (
                "Backtracking manifest — clause_id matches ChromaDB document ID."
            ),
            "policy_a": {"filename": filename_a, "policy_id": "policy_a",
                         "total_clauses": len(clauses_a), "chunks": _flatten(clauses_a)},
            "policy_b": {"filename": filename_b, "policy_id": "policy_b",
                         "total_clauses": len(clauses_b), "chunks": _flatten(clauses_b)},
        }
        manifest_path = self.output_dir / "segment_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        print(f"  Segment manifest saved: {manifest_path}")

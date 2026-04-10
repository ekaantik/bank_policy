"""
Schemas — Pydantic models for the entire policy compliance pipeline.

Canonical location: app/common/schemas.py

New in v2:
  PolicySegment      — stable, hierarchical segment with modality + scorability
  PolicyVersion      — one uploaded PDF version of a policy
  PolicyRecord       — named policy with version list
  ComparisonJob      — async comparison between two versions
  GapItem            — one dimension of a compliance gap

Legacy schemas kept for backward compatibility with /sessions endpoints.
"""
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class DocumentElement(BaseModel):
    """A document element (paragraph, heading, etc.)."""
    text: str
    element_type: str  # "heading", "paragraph", "list", "table"
    page: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentSection(BaseModel):
    """A document section with elements."""
    title: str
    level: int
    elements: List[DocumentElement]
    page_start: int
    page_end: int


class ParsedDocument(BaseModel):
    """Complete parsed document."""
    document_id: str
    filename: str
    total_pages: int
    sections: List[DocumentSection]
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)


class DocumentChunk(BaseModel):
    """Enriched document chunk."""
    chunk_id: str
    document_id: str
    text: str
    chunk_type: str
    parent_context: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    pages: List[int] = Field(default_factory=list)


class EmbeddedChunk(BaseModel):
    """Chunk with embedding vector."""
    chunk_id: str
    document_id: str
    text: str
    embedding: List[float]
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ============================================================
# Policy Comparison Schemas
# ============================================================

class ComplianceStatus(str, Enum):
    """Result of comparing one clause against another policy."""
    COMPLIANT = "Compliant"
    PARTIAL = "Partial"
    NON_COMPLIANT = "Non-Compliant"
    MISSING = "Missing"


class PolicyClause(BaseModel):
    """A single structured policy clause extracted from a document."""
    clause_id: str = ""
    title: str
    text: str
    sub_clauses: List['PolicyClause'] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    context: str = ""          # Parent section title
    page: int = 0
    category: str = "General"
    is_requirement: bool = False   # Contains must/shall?
    clause_number: str = ""        # Detected number e.g. "5.1.2"
    policy_label: str = ""         # "A" or "B"
    filename: str = ""             # Source document filename e.g. "Policy_A.pdf"
    policy_id: str = ""            # Stable policy identifier e.g. "policy_a"
    file_id: str = ""              # ParsedDocument.document_id — stable file instance id

    model_config = {"arbitrary_types_allowed": True}


PolicyClause.model_rebuild()


class ClauseVectorMetadata(BaseModel):
    """
    Metadata persisted with each clause/sub-clause embedding for retrieval and audit.

    Single place to define Chroma-facing fields (OOP): build from :class:`PolicyClause`
    via ``from_parent_clause`` / ``from_sub_clause``, then ``to_flat_metadata()`` for
    :class:`DocumentChunk` / indexing.
    """

    file_id: str = ""
    filename: str = ""
    policy_id: str = ""
    policy_label: str = ""
    clause_id: str = ""
    sub_clause_id: str = ""
    parent_clause_id: str = ""
    is_sub_clause: bool = False
    clause_number: str = ""
    clause_title: str = ""
    section_title: str = ""
    category: str = ""
    is_requirement: bool = False
    keywords: List[str] = Field(default_factory=list)
    page: int = 0
    chunk_type: str = "clause"
    sub_clause_count: int = 0
    # Traceability (run/session scoped)
    session_id: str = ""
    indexed_at: str = ""  # ISO timestamp
    source_policy: str = ""  # "A" / "B" (redundant but convenient filter)
    source_pdf_name: str = ""
    source_page_start: int = 0
    source_page_end: int = 0
    text_sha256: str = ""

    @classmethod
    def from_parent_clause(cls, clause: PolicyClause) -> "ClauseVectorMetadata":
        return cls(
            file_id=clause.file_id or "",
            filename=clause.filename or "",
            policy_id=clause.policy_id or "",
            policy_label=clause.policy_label or "",
            clause_id=clause.clause_id or "",
            sub_clause_id="",
            parent_clause_id="",
            is_sub_clause=False,
            clause_number=clause.clause_number or "",
            clause_title=clause.title or "",
            section_title=clause.context or "",
            category=clause.category or "General",
            is_requirement=bool(clause.is_requirement),
            keywords=list(clause.keywords),
            page=int(clause.page or 0),
            chunk_type="clause",
            sub_clause_count=len(clause.sub_clauses),
        )

    @classmethod
    def from_sub_clause(cls, parent: PolicyClause, sub: PolicyClause) -> "ClauseVectorMetadata":
        return cls(
            file_id=sub.file_id or parent.file_id or "",
            filename=sub.filename or parent.filename or "",
            policy_id=sub.policy_id or parent.policy_id or "",
            policy_label=sub.policy_label or parent.policy_label or "",
            clause_id=sub.clause_id or "",
            sub_clause_id=sub.clause_id or "",
            parent_clause_id=parent.clause_id or "",
            is_sub_clause=True,
            clause_number=sub.clause_number or parent.clause_number or "",
            clause_title=sub.title or "",
            section_title=parent.context or "",
            category=sub.category or parent.category or "General",
            is_requirement=bool(sub.is_requirement),
            keywords=list(sub.keywords),
            page=int(sub.page or parent.page or 0),
            chunk_type="sub_clause",
            sub_clause_count=0,
        )

    def to_flat_metadata(self) -> Dict[str, Any]:
        """Dict merged into ``DocumentChunk.metadata`` (Chroma-safe primitive values)."""
        import json

        d = self.model_dump()
        d["keywords"] = json.dumps(d["keywords"])
        return d


class ClauseMatch(BaseModel):
    """A candidate matching clause found via semantic search."""
    text: str
    clause_id: str = ""
    similarity_score: float
    section: str = ""
    page: int = 0
    filename: str = ""            # Source document filename of the matched clause
    clause_title: str = ""        # Title of the matched clause
    policy_label: str = ""        # "A" or "B" — which policy this match came from
    file_id: str = ""             # ParsedDocument.document_id of the matched file
    sub_clause_id: str = ""       # Empty if match is a parent clause row
    parent_clause_id: str = ""   # Parent clause id when match is a sub-clause
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ComplianceResult(BaseModel):
    """Full comparison result for a single source clause."""
    clause_a: PolicyClause
    best_match: Optional[ClauseMatch] = None
    all_candidates: List[ClauseMatch] = Field(default_factory=list)
    status: ComplianceStatus = ComplianceStatus.MISSING
    reason: str = ""
    gap_description: str = ""
    confidence: float = 0.0
    evidence_quote: str = ""
    direction: str = "A→B"


class ComplianceScore(BaseModel):
    """Aggregated compliance score for one direction."""
    overall_pct: float
    compliant_count: int
    partial_count: int
    non_compliant_count: int
    missing_count: int
    critical_gaps: int          # Gaps in mandatory (must/shall) clauses
    scores_by_category: Dict[str, float] = Field(default_factory=dict)
    total_clauses: int
    direction: str = "A→B"


class PolicyComparisonReport(BaseModel):
    """Full bidirectional compliance comparison report."""
    policy_a_name: str
    policy_b_name: str
    timestamp: str
    results_a_to_b: List[ComplianceResult] = Field(default_factory=list)
    results_b_to_a: List[ComplianceResult] = Field(default_factory=list)
    score_a_to_b: Optional[ComplianceScore] = None
    score_b_to_a: Optional[ComplianceScore] = None


# ============================================================
# v2 — Policy Registry & Hierarchical Segment Schemas
# ============================================================

class GapItem(BaseModel):
    """
    One dimension of a compliance gap identified during comparison.

    Dimensions:
        missing_requirement  — clause has no counterpart at all
        weaker_modality      — source says "must"; target says "should"
        missing_threshold    — specific value/standard absent (e.g. AES-256)
        missing_scope        — scope of applicability differs
        missing_frequency    — review cadence / retention period absent
        missing_actor        — responsible party not named
        missing_evidence     — audit/evidence requirement absent
    """
    dimension: str
    source_segment_id: str = ""
    target_segment_id: str = ""
    description: str = ""


class PolicySegment(BaseModel):
    """
    One stable, scorable unit from a policy hierarachy.

    Key design invariants:
      - ``text`` is ONLY the body text for this segment; it never includes
        concatenated sub-clause text (that distorted parent embeddings before).
      - ``segment_id`` is a deterministic SHA-256 hash of
        ``clause_path + normalized_text`` so the same wording always gets the
        same id across re-uploads.
      - ``is_scorable`` is False for pure headings, definition lists, TOC nodes,
        cover text, etc., which should be excluded from compliance denominators.
    """
    segment_id: str = ""              # SHA-256[:16] of clause_path + normalized_text
    policy_id: str = ""
    version_id: str = ""
    segment_type: Literal["clause", "sub_clause", "bullet"] = "clause"
    parent_segment_id: str = ""
    clause_path: str = ""             # e.g. "5", "5.3", "5.3(b)"
    title: str = ""
    text: str = ""                    # Own body only — no child concatenation
    normalized_text: str = ""         # Ligature/mojibake-repaired, for embedding
    keywords: List[str] = Field(default_factory=list)
    category: str = "General"
    modality: Literal["mandatory", "advisory", "informational"] = "informational"
    is_scorable: bool = True          # False for pure headings / definitions / TOC
    is_requirement: bool = False      # must/shall present
    page_start: int = 0
    page_end: int = 0
    children: List["PolicySegment"] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


PolicySegment.model_rebuild()


class SegmentSearchResult(BaseModel):
    """One hit from a segment-level semantic search."""
    segment: PolicySegment
    similarity_score: float
    rank: int


class PolicyVersion(BaseModel):
    """One uploaded PDF version of a named policy."""
    version_id: str               # SHA-256 of the raw PDF bytes
    policy_id: str
    filename: str = ""
    total_pages: int = 0
    segment_count: int = 0
    scorable_segment_count: int = 0
    status: str = "processing"    # "processing" | "ready" | "failed"
    reused: bool = False          # True when same file hash already existed
    artifact_dir: str = ""
    created_at: datetime = Field(default_factory=datetime.now)
    error: str = ""


class PolicyRecord(BaseModel):
    """Named policy owned by a bank or vendor."""
    policy_id: str                # Caller-provided; tenant-scoped
    name: str = ""
    owner_type: Literal["bank", "vendor"] = "bank"
    latest_version_id: str = ""
    versions: List[str] = Field(default_factory=list)  # ordered version_ids
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class ComplianceResultV2(BaseModel):
    """Per-segment comparison result (v2 — uses PolicySegment)."""
    source_segment: PolicySegment
    best_match: Optional[ClauseMatch] = None
    all_candidates: List[ClauseMatch] = Field(default_factory=list)
    status: ComplianceStatus = ComplianceStatus.MISSING
    reason: str = ""
    gaps: List[GapItem] = Field(default_factory=list)
    confidence: float = 0.0
    evidence_quote: str = ""
    direction: str = "source→target"
    weighted_score: float = 0.0   # 0.0–1.0; mandatory clauses weighted 2×


class ComparisonScore(BaseModel):
    """Aggregated score for one comparison direction."""
    overall_pct: float
    weighted_pct: float = 0.0     # Mandatory-weighted compliance %
    compliant_count: int
    partial_count: int
    non_compliant_count: int
    missing_count: int
    critical_gaps: int            # Gaps in mandatory (must/shall) clauses
    scores_by_category: Dict[str, float] = Field(default_factory=dict)
    total_scorable: int
    mandatory_scorable: int = 0
    direction: str = "source→target"


class ComparisonJob(BaseModel):
    """Async comparison job between two policy versions."""
    comparison_id: str
    source_policy_id: str
    source_version_id: str
    target_policy_id: str
    target_version_id: str
    include_reverse: bool = False
    top_k: int = 5
    status: str = "queued"        # "queued" | "running" | "completed" | "failed"
    created_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    error: str = ""
    # Scores populated after completion
    source_to_target_score: Optional[ComparisonScore] = None
    target_to_source_score: Optional[ComparisonScore] = None
    result_path: str = ""         # Path to full ComplianceResultV2 JSON
    gaps_path: str = ""           # Path to filtered gap view JSON


# ============================================================
# v2b — Question-Driven Comparison (secondary audit workflow)
# ============================================================

class QuestionCoverageStatus(str, Enum):
    """Coverage classification for question-driven audit results."""
    ANSWERED = "Answered"
    WEAKLY_ANSWERED = "Weakly Answered"
    UNANSWERED = "Unanswered"


class QuestionComparisonQuestion(BaseModel):
    """One generated audit question anchored to a source policy segment."""
    question_id: str
    source_segment_id: str
    source_clause_path: str = ""
    source_policy_id: str
    source_version_id: str
    question: str
    category: str = "General"
    modality: Literal["mandatory", "advisory", "informational"] = "informational"
    expected_evidence_type: str = "policy_text"
    question_type: str = "requirement"
    rationale: str = ""


class QuestionComparisonAnswer(BaseModel):
    """Answer generated against target policy retrieval context only."""
    question_id: str
    target_policy_id: str
    target_version_id: str
    answer_text: str = ""
    supporting_segment_ids: List[str] = Field(default_factory=list)
    supporting_snippets: List[str] = Field(default_factory=list)
    confidence: float = 0.0


class QuestionComparisonEvaluation(BaseModel):
    """Sufficiency classification for one answered question."""
    question_id: str
    status: QuestionCoverageStatus
    reason: str = ""
    confidence: float = 0.0


class QuestionCoverageReport(BaseModel):
    """Aggregate coverage metrics for question-driven secondary analysis."""
    total_questions: int = 0
    answered_count: int = 0
    weakly_answered_count: int = 0
    unanswered_count: int = 0
    unanswered_mandatory_count: int = 0
    unanswered_mandatory_question_ids: List[str] = Field(default_factory=list)
    weak_evidence_question_ids: List[str] = Field(default_factory=list)
    counts_by_category: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class QuestionComparisonJob(BaseModel):
    """Async question-comparison job between explicit source and target versions."""
    job_id: str
    source_policy_id: str
    source_version_id: str
    target_policy_id: str
    target_version_id: str
    questions_per_segment: int = 2
    mandatory_only: bool = True
    status: str = "queued"        # "queued" | "running" | "completed" | "failed"
    created_at: datetime = Field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    error: str = ""
    questions_path: str = ""
    answers_path: str = ""
    gaps_path: str = ""
    coverage_report: Optional[QuestionCoverageReport] = None

"""
Comparison scoring tests.

Validates:
  - WeightedComplianceScorer: mandatory 2×, advisory 1×
  - Informational segments excluded from denominator
  - Sub-clauses (bullets) included in scoring
  - Critical gaps counted only for mandatory segments
"""
import pytest
from app.models.compliance_scorer import ComplianceScorer, WeightedComplianceScorer
from app.common.schemas import (
    ComplianceResultV2, ComplianceStatus, PolicySegment, ClauseMatch,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_segment(
    clause_path: str = "1",
    modality: str = "mandatory",
    segment_type: str = "clause",
    is_scorable: bool = True,
    is_requirement: bool = True,
    category: str = "Security",
) -> PolicySegment:
    text = "The vendor must comply." if modality == "mandatory" else "The vendor should comply."
    return PolicySegment(
        segment_id=f"seg_{clause_path.replace('.', '_')}",
        policy_id="source",
        version_id="v1",
        segment_type=segment_type,
        clause_path=clause_path,
        title=f"Clause {clause_path}",
        text=text,
        normalized_text=text,
        modality=modality,
        is_scorable=is_scorable,
        is_requirement=is_requirement,
        category=category,
    )


def _make_result(
    segment: PolicySegment,
    status: ComplianceStatus,
    direction: str = "source→target",
) -> ComplianceResultV2:
    return ComplianceResultV2(
        source_segment=segment,
        best_match=None,
        all_candidates=[],
        status=status,
        reason="",
        gaps=[],
        confidence=0.8,
        evidence_quote="",
        direction=direction,
        weighted_score=0.0,
    )


# ── WeightedComplianceScorer ──────────────────────────────────────────────────

class TestWeightedComplianceScorer:
    scorer = WeightedComplianceScorer()

    def test_mandatory_clauses_weighted_2x(self):
        """
        One mandatory Compliant + one mandatory Missing:
          raw = (1.0 + 0.0) / 2 = 50%
          weighted = (2×1.0 + 2×0.0) / (2+2) = 50%  (same here)

        One mandatory Compliant + one advisory Missing:
          raw = (1.0 + 0.0) / 2 = 50%
          weighted = (2×1.0 + 1×0.0) / 3 = 66.7%  (mandatory compliance pulls it higher)
        """
        mandatory_compliant = _make_result(_make_segment("1", "mandatory"), ComplianceStatus.COMPLIANT)
        advisory_missing    = _make_result(_make_segment("2", "advisory"), ComplianceStatus.MISSING)

        score = self.scorer.score([mandatory_compliant, advisory_missing])
        # Weighted: (2×1.0 + 1×0.0) / (2+1) * 100  = 66.7%
        assert score.weighted_pct == pytest.approx(66.7, abs=0.2)
        # Raw: 50%
        assert score.overall_pct == 50.0

    def test_informational_excluded_from_denominator(self):
        """Informational segments must not count in compliance calculation."""
        informational_seg = _make_segment("intro_1", "informational", is_scorable=False)
        mandatory_missing = _make_segment("3", "mandatory")

        results = [
            _make_result(informational_seg, ComplianceStatus.COMPLIANT),  # should be excluded
            _make_result(mandatory_missing, ComplianceStatus.MISSING),
        ]
        score = self.scorer.score(results)
        assert score.total_scorable == 1, "Informational segment must be excluded from denominator"
        assert score.overall_pct == 0.0  # only the missing mandatory clause counts

    def test_sub_clauses_included_in_scoring(self):
        """Bullets and sub-clauses with is_scorable=True must be counted."""
        bullet_seg = _make_segment("5.3(a)", "mandatory", segment_type="bullet", is_scorable=True)
        results = [_make_result(bullet_seg, ComplianceStatus.PARTIAL)]
        score = self.scorer.score(results)
        assert score.total_scorable == 1
        assert score.partial_count == 1

    def test_critical_gaps_only_mandatory(self):
        """Critical gaps should only count missing/non-compliant mandatory clauses."""
        mandatory_missing    = _make_result(_make_segment("1", "mandatory"), ComplianceStatus.MISSING)
        advisory_missing     = _make_result(_make_segment("2", "advisory"),  ComplianceStatus.MISSING)
        mandatory_compliant  = _make_result(_make_segment("3", "mandatory"), ComplianceStatus.COMPLIANT)

        score = self.scorer.score([mandatory_missing, advisory_missing, mandatory_compliant])
        assert score.critical_gaps == 1, "Only mandatory missing clause should count as critical"

    def test_all_compliant_gives_100_pct(self):
        results = [
            _make_result(_make_segment("1", "mandatory"), ComplianceStatus.COMPLIANT),
            _make_result(_make_segment("2", "advisory"), ComplianceStatus.COMPLIANT),
        ]
        score = self.scorer.score(results)
        assert score.overall_pct == 100.0
        assert score.weighted_pct == 100.0

    def test_empty_results(self):
        score = self.scorer.score([])
        assert score.overall_pct == 0.0
        assert score.total_scorable == 0

    def test_mandatory_scorable_count(self):
        results = [
            _make_result(_make_segment("1", "mandatory"), ComplianceStatus.COMPLIANT),
            _make_result(_make_segment("2", "mandatory"), ComplianceStatus.PARTIAL),
            _make_result(_make_segment("3", "advisory"), ComplianceStatus.MISSING),
        ]
        score = self.scorer.score(results)
        assert score.mandatory_scorable == 2
        assert score.total_scorable == 3


# ── Legacy ComplianceScorer backward compat ───────────────────────────────────

class TestLegacyComplianceScorer:
    """Ensure old ComplianceScorer still works for /sessions endpoints."""
    from app.common.schemas import ComplianceResult, PolicyClause

    def _make_legacy_result(self, status, is_requirement=False):
        clause = self.PolicyClause(
            clause_id="A-001",
            title="Test Clause",
            text="The vendor must comply.",
            is_requirement=is_requirement,
        )
        return self.ComplianceResult(
            clause_a=clause,
            status=status,
            direction="A→B",
        )

    def test_legacy_overall_score(self):
        scorer = ComplianceScorer()
        results = [
            self._make_legacy_result(ComplianceStatus.COMPLIANT),
            self._make_legacy_result(ComplianceStatus.PARTIAL),
            self._make_legacy_result(ComplianceStatus.MISSING),
            self._make_legacy_result(ComplianceStatus.MISSING),
        ]
        score = scorer.score(results)
        # weighted: 1.0 + 0.5 + 0 + 0 = 1.5 / 4 = 37.5%
        assert score.overall_pct == 37.5
        assert score.total_clauses == 4

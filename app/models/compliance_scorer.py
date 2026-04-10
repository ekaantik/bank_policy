"""
ComplianceScorer — aggregates ComplianceResult / ComplianceResultV2 into scores.

Provides two scorers:
    ComplianceScorer        — legacy: flat weights, for /sessions endpoints
    WeightedComplianceScorer — v2: mandatory clauses weighted 2×, advisory 1×,
                                    informational excluded from denominator
"""
from typing import List, Dict

from ..common.schemas import (
    ComplianceResult, ComplianceResultV2, ComplianceStatus,
    ComplianceScore,                          # legacy
    ComparisonScore as ComparisonScoreV2,     # v2
)


# ── ComplianceScorer (legacy) ─────────────────────────────────────────────────

class ComplianceScorer:
    """
    Converts a list of ComplianceResult (legacy) into a ComplianceScore summary.

    Scoring weights:
        Compliant     → 1.0
        Partial       → 0.5
        Non-Compliant → 0.0
        Missing       → 0.0
    """

    WEIGHTS: Dict[ComplianceStatus, float] = {
        ComplianceStatus.COMPLIANT:     1.0,
        ComplianceStatus.PARTIAL:       0.5,
        ComplianceStatus.NON_COMPLIANT: 0.0,
        ComplianceStatus.MISSING:       0.0,
    }

    def score(
        self,
        results: List[ComplianceResult],
        direction: str = "A→B",
    ) -> ComplianceScore:
        if not results:
            return ComplianceScore(
                overall_pct=0.0,
                compliant_count=0,
                partial_count=0,
                non_compliant_count=0,
                missing_count=0,
                critical_gaps=0,
                scores_by_category={},
                total_clauses=0,
                direction=direction,
            )

        counts: Dict[ComplianceStatus, int] = {s: 0 for s in ComplianceStatus}
        for r in results:
            counts[r.status] += 1

        total_weight = sum(self.WEIGHTS[r.status] for r in results)
        overall_pct  = round((total_weight / len(results)) * 100, 1)

        critical_gaps = sum(
            1 for r in results
            if r.status in {ComplianceStatus.NON_COMPLIANT, ComplianceStatus.MISSING}
            and r.clause_a.is_requirement
        )

        return ComplianceScore(
            overall_pct=overall_pct,
            compliant_count=counts[ComplianceStatus.COMPLIANT],
            partial_count=counts[ComplianceStatus.PARTIAL],
            non_compliant_count=counts[ComplianceStatus.NON_COMPLIANT],
            missing_count=counts[ComplianceStatus.MISSING],
            critical_gaps=critical_gaps,
            scores_by_category=self._by_category(results),
            total_clauses=len(results),
            direction=direction,
        )

    def _by_category(self, results: List[ComplianceResult]) -> Dict[str, float]:
        groups: Dict[str, List[ComplianceResult]] = {}
        for r in results:
            cat = r.clause_a.category or "General"
            groups.setdefault(cat, []).append(r)
        return {
            cat: round(
                sum(self.WEIGHTS[r.status] for r in cat_results)
                / len(cat_results) * 100,
                1,
            )
            for cat, cat_results in groups.items()
        }

    @staticmethod
    def print_summary(score: ComplianceScore) -> None:
        print(f"\n{'='*55}")
        print(f"  Compliance Score ({score.direction})")
        print(f"{'='*55}")
        print(f"  Overall        : {score.overall_pct}%")
        print(f"  Total Clauses  : {score.total_clauses}")
        print(f"  ✅ Compliant   : {score.compliant_count}")
        print(f"  ⚠️  Partial     : {score.partial_count}")
        print(f"  ❌ Non-Compliant: {score.non_compliant_count}")
        print(f"  ➕ Missing      : {score.missing_count}")
        print(f"  🚨 Critical Gaps: {score.critical_gaps}")
        if score.scores_by_category:
            print(f"\n  By Category:")
            for cat, pct in sorted(score.scores_by_category.items()):
                bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                print(f"    {cat:<28} {bar} {pct}%")
        print(f"{'='*55}\n")


# ── WeightedComplianceScorer (v2) ─────────────────────────────────────────────

class WeightedComplianceScorer:
    """
    Compliance scorer for the v2 ComplianceResultV2 objects (PolicySegment-based).

    Scoring rules:
      - Informational segments are excluded from the denominator entirely.
      - Mandatory segments (must/shall) contribute with weight=2.0.
      - Advisory segments (should/may) contribute with weight=1.0.
      - Within each modality bucket: Compliant=1.0, Partial=0.5, else 0.0.
      - weighted_pct = sum(weight * per_result_score) / sum(weight) * 100
      - overall_pct  = raw count-based (all scorable equally weighted) for
                        easy comparison with legacy sessions output.
    """

    STATUS_SCORE: Dict[ComplianceStatus, float] = {
        ComplianceStatus.COMPLIANT:     1.0,
        ComplianceStatus.PARTIAL:       0.5,
        ComplianceStatus.NON_COMPLIANT: 0.0,
        ComplianceStatus.MISSING:       0.0,
    }

    MODALITY_WEIGHT = {
        "mandatory":    2.0,
        "advisory":     1.0,
        "informational": 0.0,   # excluded
    }

    def score(
        self,
        results: List[ComplianceResultV2],
        direction: str = "source→target",
    ) -> ComparisonScoreV2:
        # Exclude informational segments
        scorable = [
            r for r in results
            if r.source_segment.modality != "informational"
            and r.source_segment.is_scorable
        ]
        if not scorable:
            return ComparisonScoreV2(
                overall_pct=0.0,
                weighted_pct=0.0,
                compliant_count=0, partial_count=0,
                non_compliant_count=0, missing_count=0,
                critical_gaps=0, scores_by_category={},
                total_scorable=0, mandatory_scorable=0,
                direction=direction,
            )

        counts: Dict[ComplianceStatus, int] = {s: 0 for s in ComplianceStatus}
        for r in scorable:
            counts[r.status] += 1

        # Raw overall % (equal weight)
        raw_score = sum(self.STATUS_SCORE[r.status] for r in scorable)
        overall_pct = round(raw_score / len(scorable) * 100, 1)

        # Weighted % (mandatory clauses 2×)
        total_weight  = sum(self.MODALITY_WEIGHT.get(r.source_segment.modality, 1.0) for r in scorable)
        weighted_score = sum(
            self.MODALITY_WEIGHT.get(r.source_segment.modality, 1.0)
            * self.STATUS_SCORE[r.status]
            for r in scorable
        )
        weighted_pct = round(weighted_score / total_weight * 100, 1) if total_weight > 0 else 0.0

        mandatory_scorable = sum(
            1 for r in scorable if r.source_segment.modality == "mandatory"
        )
        critical_gaps = sum(
            1 for r in scorable
            if r.status in {ComplianceStatus.NON_COMPLIANT, ComplianceStatus.MISSING}
            and r.source_segment.modality == "mandatory"
        )

        return ComparisonScoreV2(
            overall_pct=overall_pct,
            weighted_pct=weighted_pct,
            compliant_count=counts[ComplianceStatus.COMPLIANT],
            partial_count=counts[ComplianceStatus.PARTIAL],
            non_compliant_count=counts[ComplianceStatus.NON_COMPLIANT],
            missing_count=counts[ComplianceStatus.MISSING],
            critical_gaps=critical_gaps,
            scores_by_category=self._by_category(scorable),
            total_scorable=len(scorable),
            mandatory_scorable=mandatory_scorable,
            direction=direction,
        )

    def _by_category(self, results: List[ComplianceResultV2]) -> Dict[str, float]:
        groups: Dict[str, List[ComplianceResultV2]] = {}
        for r in results:
            cat = r.source_segment.category or "General"
            groups.setdefault(cat, []).append(r)
        return {
            cat: round(
                sum(self.STATUS_SCORE[r.status] for r in cat_results)
                / len(cat_results) * 100,
                1,
            )
            for cat, cat_results in groups.items()
        }

    @staticmethod
    def print_summary(score: ComparisonScoreV2) -> None:
        print(f"\n{'='*60}")
        print(f"  Compliance Score ({score.direction})")
        print(f"{'='*60}")
        print(f"  Overall (raw)      : {score.overall_pct}%")
        print(f"  Overall (weighted) : {score.weighted_pct}%  "
              f"(mandatory clauses count 2×)")
        print(f"  Scorable Segments  : {score.total_scorable}  "
              f"(mandatory: {score.mandatory_scorable})")
        print(f"  ✅ Compliant       : {score.compliant_count}")
        print(f"  ⚠️  Partial         : {score.partial_count}")
        print(f"  ❌ Non-Compliant   : {score.non_compliant_count}")
        print(f"  ➕ Missing          : {score.missing_count}")
        print(f"  🚨 Critical Gaps   : {score.critical_gaps}  "
              f"(must/shall segments that are Non-Compliant or Missing)")
        if score.scores_by_category:
            print("\n  By Category:")
            for cat, pct in sorted(score.scores_by_category.items()):
                bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                print(f"    {cat:<30} {bar} {pct}%")
        print(f"{'='*60}\n")

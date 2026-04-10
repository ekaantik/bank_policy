"""
Clause Comparator — semantic matching, reranking, LLM reasoning, gap detection.

Components:
    ClauseMatcher          — top-k retrieval via ChromaDB (legacy /sessions)
    SemanticReranker       — rerank top-10 → top-5 using metadata + lexical overlap
    ComplianceReasoner     — Mistral LLM judgment (structured candidates)
    GapDetector            — rules engine: similarity + LLM status → ComplianceResult
    GapDimensionDetector   — produces typed GapItem list from LLM output + source segment
"""
import os
import re
import time
from typing import List, Optional, Set

from ..common.schemas import (
    PolicyClause, PolicySegment, ClauseMatch, ComplianceResult, ComplianceStatus, GapItem,
)
from .embedder import EmbeddingPipeline
from ..common.llm_client import MistralConfig, LANGCHAIN_AVAILABLE

try:
    from langchain_core.output_parsers import JsonOutputParser
except ImportError:
    pass

# ── Thresholds ─────────────────────────────────────────────────────────────────
MISSING_THRESHOLD = 0.30
GAP_THRESHOLD     = 0.50


# ── ClauseMatcher (legacy) ────────────────────────────────────────────────────

class ClauseMatcher:
    """
    Retrieves top-k semantically similar clauses from the *target* policy
    using the target ChromaDB (legacy /sessions flow).
    """

    def __init__(self, target_embedder: EmbeddingPipeline):
        self.embedder = target_embedder

    def find_matches(self, clause: PolicyClause, top_k: int = 5) -> List[ClauseMatch]:
        query = f"{clause.title} {clause.text}"[:1000]
        try:
            results = self.embedder.search(query, n_results=min(top_k, 10))
        except Exception as e:
            print(f"    [Matcher] Search error: {str(e)[:80]}")
            return []

        docs      = results.get('documents', [[]])[0]
        distances = results.get('distances', [[]])[0]
        metadatas = results.get('metadatas', [[]])[0]
        ids       = results.get('ids', [[]])[0]

        matches: List[ClauseMatch] = []
        for doc, dist, meta, cid in zip(docs, distances, metadatas, ids):
            similarity = max(0.0, 1.0 - float(dist))

            section = meta.get('section_title', '')
            if not section:
                ctx = meta.get('parent_context', '')
                section = ctx[0] if isinstance(ctx, list) else str(ctx)

            # FIX: read chunk_pages first, fall back to page/pages
            page = meta.get('page', 0)
            if not page:
                pages_raw = meta.get('chunk_pages', meta.get('pages', [0]))
                if isinstance(pages_raw, str):
                    import json
                    try:
                        pages_raw = json.loads(pages_raw)
                    except Exception:
                        pages_raw = [0]
                page = pages_raw[0] if isinstance(pages_raw, list) and pages_raw else 0

            matches.append(ClauseMatch(
                text=doc,
                clause_id=meta.get('clause_id', str(cid)),
                similarity_score=round(similarity, 4),
                section=section,
                page=page,
                filename=meta.get('filename', ''),
                clause_title=meta.get('clause_title', ''),
                policy_label=meta.get('policy_label', ''),
                file_id=str(meta.get('file_id', '') or ''),
                sub_clause_id=str(meta.get('sub_clause_id', '') or ''),
                parent_clause_id=str(meta.get('parent_clause_id', '') or ''),
                metadata=meta,
            ))

        matches.sort(key=lambda m: m.similarity_score, reverse=True)
        return matches


# ── SemanticReranker (v2) ─────────────────────────────────────────────────────

def _jaccard(a: str, b: str) -> float:
    """Word-level Jaccard overlap."""
    tokens_a: Set[str] = set(re.findall(r'\b\w{3,}\b', a.lower()))
    tokens_b: Set[str] = set(re.findall(r'\b\w{3,}\b', b.lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _clause_path_prefix_score(source_path: str, candidate_path: str) -> float:
    """
    Reward candidates whose clause path shares a prefix with the source.
    E.g. source=5.3, candidate=5 → score 0.5; candidate=5.3.1 → score 0.8.
    """
    if not source_path or not candidate_path:
        return 0.0
    sp = source_path.split(".")
    cp = candidate_path.split(".")
    common = 0
    for s, c in zip(sp, cp):
        if s == c:
            common += 1
        else:
            break
    return min(1.0, common / max(len(sp), 1))


class SemanticReranker:
    """
    Rerank a list of ClauseMatch candidates using a combination of:
      - Semantic similarity (from initial retrieval)
      - Clause path prefix overlap
      - Lexical (Jaccard) overlap
      - Modality alignment (mandatory source prefers mandatory candidate)
    """

    WEIGHTS = {
        "semantic":   0.55,
        "lexical":    0.20,
        "path":       0.15,
        "modality":   0.10,
    }

    def rerank(
        self,
        candidates: List[ClauseMatch],
        source_segment: "PolicySegment",
        top_k: int = 5,
    ) -> List[ClauseMatch]:
        if not candidates:
            return []

        source_text = (source_segment.normalized_text or source_segment.title or "").lower()
        source_path = source_segment.clause_path or ""
        source_modality = source_segment.modality

        scored = []
        for c in candidates:
            sem   = c.similarity_score
            lex   = _jaccard(source_text, c.text.lower())
            path  = _clause_path_prefix_score(
                source_path, c.metadata.get("clause_path", c.section or "")
            )
            cand_modality = c.metadata.get("modality", "informational")
            mod = 1.0 if cand_modality == source_modality else 0.5

            combined = (
                self.WEIGHTS["semantic"] * sem
                + self.WEIGHTS["lexical"]  * lex
                + self.WEIGHTS["path"]     * path
                + self.WEIGHTS["modality"] * mod
            )
            scored.append((combined, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:top_k]]


# ── ComplianceReasoner ─────────────────────────────────────────────────────────

class ComplianceReasoner:
    """
    Mistral LLM compliance judgment.  Accepts pre-built MistralConfig (DI).

    Prompt improvement: passes structured candidate metadata (modality, clause_path)
    to the LLM so it can reason about modal word differences explicitly.
    """

    _SYSTEM = (
        "You are an expert compliance auditor comparing two security/privacy policies. "
        "Determine whether the target policy adequately covers the source requirement. "
        "Pay attention to specific standards (e.g. AES-256, TLS 1.2), thresholds, "
        "and mandatory vs. advisory language (must vs. should). "
        "Respond ONLY with valid JSON."
    )

    _PROMPT = """\
[SOURCE POLICY — requirement to satisfy]
Title    : {source_title}
Modality : {source_modality}
Text     : "{source_text}"

[TARGET POLICY — candidates found via semantic search]
{candidates_block}

Does the target policy adequately cover the source requirement?

Return JSON exactly:
{{
  "status": "Compliant" | "Partial" | "Non-Compliant" | "Missing",
  "reason": "<2-3 sentence explanation>",
  "gap": "<specific missing requirement, or empty string if Compliant>",
  "gap_dimensions": ["missing_requirement" | "weaker_modality" | "missing_threshold" | "missing_scope" | "missing_frequency" | "missing_actor" | "missing_evidence"],
  "best_candidate_index": <1..{n} or 0 if none relevant>,
  "confidence": <0.0..1.0>,
  "evidence_quote": "<most relevant verbatim quote from target, or empty string>"
}}

Definitions:
  Compliant     — target fully satisfies the source requirement
  Partial       — target addresses the topic but omits specifics
  Non-Compliant — target contradicts or clearly falls short of the source
  Missing       — no relevant clause exists in the target at all
"""

    def __init__(
        self,
        api_key: str = None,
        model: str = "mistral-small-latest",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        config: "MistralConfig" = None,
    ):
        if not LANGCHAIN_AVAILABLE:
            raise ImportError("Install langchain-mistralai: pip install langchain-mistralai")

        if config is not None:
            _config = config
        else:
            _config = MistralConfig(
                api_key=api_key or os.getenv("MISTRAL_API_KEY"),
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        self.chain = _config.get_comparison_chain(embedder=None, system_prompt=self._SYSTEM)
        self.model_name = _config.model_name
        print(f"  ComplianceReasoner ready: {self.model_name}")

    def compare(
        self,
        source_clause: PolicyClause,
        candidates: List[ClauseMatch],
        max_retries: int = 3,
    ) -> dict:
        if not candidates:
            return {
                "status": "Missing",
                "reason": f"No relevant clauses found in target policy for: {source_clause.title}",
                "gap": f"Target policy has no clause addressing: {source_clause.title}",
                "gap_dimensions": ["missing_requirement"],
                "best_candidate_index": 0,
                "confidence": 0.95,
                "evidence_quote": "",
            }

        # Determine source modality from text
        text_lower = (source_clause.text or "").lower()
        if any(kw in text_lower for kw in ("must", "shall", "required", "mandatory")):
            source_modality = "mandatory"
        elif any(kw in text_lower for kw in ("should", "may", "can", "could")):
            source_modality = "advisory"
        else:
            source_modality = "informational"

        candidates_block = ""
        for i, c in enumerate(candidates[:5], 1):
            snippet = c.text[:400] + ("…" if len(c.text) > 400 else "")
            modality = c.metadata.get("modality", "unknown")
            path     = c.metadata.get("clause_path", c.section or "")
            candidates_block += (
                f"{i}. [Path: {path} | Similarity: {c.similarity_score:.2f} | Modality: {modality}]\n"
                f'   "{snippet}"\n\n'
            )

        input_text = self._PROMPT.format(
            source_title=source_clause.title[:120],
            source_modality=source_modality,
            source_text=source_clause.text[:600],
            candidates_block=candidates_block.strip(),
            n=len(candidates[:5]),
        )

        for attempt in range(max_retries):
            try:
                raw = self.chain.invoke({"input": input_text})
                return self._normalize(raw)
            except Exception as e:
                print(f"    [Reasoner] attempt {attempt+1} error: {str(e)[:100]}")
                time.sleep(5 * (2 ** attempt))

        return {
            "status": "Partial",
            "reason": "LLM unavailable; similarity score used as proxy.",
            "gap": "",
            "gap_dimensions": [],
            "best_candidate_index": 1,
            "confidence": 0.3,
            "evidence_quote": candidates[0].text[:200] if candidates else "",
        }

    @staticmethod
    def _normalize(raw: dict) -> dict:
        valid = {"Compliant", "Partial", "Non-Compliant", "Missing"}
        status = raw.get("status", "Partial")
        if status not in valid:
            status = "Partial"
        try:
            idx = int(raw.get("best_candidate_index", 1))
        except (ValueError, TypeError):
            idx = 1
        try:
            conf = min(1.0, max(0.0, float(raw.get("confidence", 0.5))))
        except (ValueError, TypeError):
            conf = 0.5
        dims = raw.get("gap_dimensions", [])
        if not isinstance(dims, list):
            dims = []
        return {
            "status": status,
            "reason": str(raw.get("reason", ""))[:500],
            "gap": str(raw.get("gap", ""))[:300],
            "gap_dimensions": [str(d) for d in dims],
            "best_candidate_index": idx,
            "confidence": conf,
            "evidence_quote": str(raw.get("evidence_quote", ""))[:300],
        }


# ── GapDetector (legacy + v2 compat) ─────────────────────────────────────────

class GapDetector:
    """
    Rules engine: combines similarity thresholds + LLM status → ComplianceResult.
    """

    def __init__(
        self,
        missing_threshold: Optional[float] = None,
        gap_threshold: Optional[float] = None,
    ):
        self.missing_threshold = MISSING_THRESHOLD if missing_threshold is None else missing_threshold
        self.gap_threshold     = GAP_THRESHOLD if gap_threshold is None else gap_threshold

    def detect(
        self,
        source_clause: PolicyClause,
        candidates: List[ClauseMatch],
        llm_result: dict,
        direction: str = "A→B",
    ) -> ComplianceResult:
        max_sim    = max((c.similarity_score for c in candidates), default=0.0)
        best_match = candidates[0] if candidates else None
        llm_status = llm_result.get("status", "Partial")
        reason     = llm_result.get("reason", "")
        gap        = llm_result.get("gap", "")
        evidence   = llm_result.get("evidence_quote", "")
        confidence = llm_result.get("confidence", 0.5)

        if max_sim < self.missing_threshold or not candidates:
            status = ComplianceStatus.MISSING
            reason = f"No relevant clause found (max similarity: {max_sim:.2f}). {reason}".strip()
            gap    = gap or f"Missing coverage for: {source_clause.title}"
            evidence = ""
        elif llm_status == "Missing":
            status = ComplianceStatus.MISSING
        elif max_sim < self.gap_threshold and llm_status == "Non-Compliant":
            status = ComplianceStatus.NON_COMPLIANT
        else:
            _map = {
                "Compliant":     ComplianceStatus.COMPLIANT,
                "Partial":       ComplianceStatus.PARTIAL,
                "Non-Compliant": ComplianceStatus.NON_COMPLIANT,
                "Missing":       ComplianceStatus.MISSING,
            }
            status = _map.get(llm_status, ComplianceStatus.PARTIAL)

        idx = llm_result.get("best_candidate_index", 1)
        if idx and 1 <= idx <= len(candidates):
            best_match = candidates[idx - 1]

        return ComplianceResult(
            clause_a=source_clause,
            best_match=best_match,
            all_candidates=candidates,
            status=status,
            reason=reason,
            gap_description=gap,
            confidence=confidence,
            evidence_quote=evidence,
            direction=direction,
        )


# ── GapDimensionDetector (v2) ─────────────────────────────────────────────────

_VALID_DIMENSIONS = {
    "missing_requirement",
    "weaker_modality",
    "missing_threshold",
    "missing_scope",
    "missing_frequency",
    "missing_actor",
    "missing_evidence",
}


class GapDimensionDetector:
    """
    Converts LLM output + source-segment metadata into typed GapItem objects.

    Falls back to rule-based detection when the LLM does not produce
    gap_dimensions (e.g. when using the legacy reasoner prompt).
    """

    def detect_dimensions(
        self,
        source_segment: "PolicySegment",
        best_match: Optional[ClauseMatch],
        llm_out: dict,
    ) -> List[GapItem]:
        status = llm_out.get("status", "Compliant")
        if status == "Compliant":
            return []

        # Start with LLM-reported dimensions
        llm_dims = [d for d in llm_out.get("gap_dimensions", []) if d in _VALID_DIMENSIONS]

        # Rule-based fallback
        if not llm_dims:
            llm_dims = self._rule_based_dims(source_segment, best_match, llm_out)

        source_id = source_segment.segment_id
        target_id = best_match.clause_id if best_match else ""
        gap_text  = llm_out.get("gap", "")

        return [
            GapItem(
                dimension=dim,
                source_segment_id=source_id,
                target_segment_id=target_id,
                description=gap_text or f"Gap dimension: {dim}",
            )
            for dim in (llm_dims or ["missing_requirement"])
        ]

    @staticmethod
    def _rule_based_dims(
        source_segment: "PolicySegment",
        best_match: Optional[ClauseMatch],
        llm_out: dict,
    ) -> List[str]:
        dims = []

        if llm_out.get("status") == "Missing":
            return ["missing_requirement"]

        src_text = (source_segment.normalized_text or "").lower()
        tgt_text = best_match.text.lower() if best_match else ""

        # Weaker modality: source is mandatory but target is not
        src_mandatory = any(kw in src_text for kw in ("must", "shall", "required"))
        tgt_mandatory = any(kw in tgt_text for kw in ("must", "shall", "required"))
        if src_mandatory and not tgt_mandatory:
            dims.append("weaker_modality")

        # Missing threshold: source has numbers/percentages, target doesn't
        _NUM_RE = re.compile(r'\d+')
        if _NUM_RE.search(src_text) and not _NUM_RE.search(tgt_text):
            dims.append("missing_threshold")

        # Missing actor: source names a role, target doesn't
        _ACTOR_RE = re.compile(
            r'\b(officer|committee|board|manager|vendor|team|department|ciso|dpo|admin)\b'
        )
        if _ACTOR_RE.search(src_text) and not _ACTOR_RE.search(tgt_text):
            dims.append("missing_actor")

        # Missing frequency: source has time-based terms, target doesn't
        _FREQ_RE = re.compile(
            r'\b(annual|quarterly|monthly|weekly|daily|periodic|regular|frequency|review cycle)\b'
        )
        if _FREQ_RE.search(src_text) and not _FREQ_RE.search(tgt_text):
            dims.append("missing_frequency")

        # Missing scope: source specifies an applicability scope, target doesn't
        _SCOPE_RE = re.compile(
            r'\b(all employees|third[- ]party|contractor|applicable to|within scope)\b'
        )
        if _SCOPE_RE.search(src_text) and not _SCOPE_RE.search(tgt_text):
            dims.append("missing_scope")

        # Missing evidence: source requires audit/evidence, target doesn't
        _EVID_RE = re.compile(
            r'\b(audit|evidence|log|record|report|document|certificate|attest)\b'
        )
        if _EVID_RE.search(src_text) and not _EVID_RE.search(tgt_text):
            dims.append("missing_evidence")

        return dims or ["missing_requirement"]

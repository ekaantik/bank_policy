"""
HierarchicalSegmenter — builds a stable PolicySegment tree from a ParsedDocument.

Key design decisions:
  - Segment hierarchy follows clause numbering: 5 → 5.3 → 5.3(b)
  - Each segment's ``text`` contains ONLY its own body — no child text appended.
    This prevents parent-clause embeddings from duplicating child evidence.
  - ``segment_id`` is a deterministic SHA-256[:16] of ``clause_path + normalized_text``
    so the same policy wording always maps to the same id across re-uploads.
  - Modality is derived from modal verbs: mandatory (must/shall), advisory (should/may),
    or informational (everything else).
  - ``is_scorable`` is False for pure structural headings that have no body text,
    definition sections, or TOC-like titles. These are excluded from compliance
    denominators.
  - LLM fallback is invoked only for large unstructured blocks (>1500 chars,
    no numbered or bullet markers).

Backward-compat shim:
  ``ClauseSegmenter`` is kept as an alias that converts the hierarchical
  tree back to the legacy flat ``PolicyClause`` list so the /sessions
  endpoints keep working unchanged.
"""
from __future__ import annotations

import hashlib
import re
import os
import time
from typing import List, Optional, Tuple, Dict

from .base_clause_segmenter import BaseClauseSegmenter
from ..common.schemas import (
    PolicyClause, PolicySegment, ParsedDocument, DocumentElement, DocumentSection,
)
from ..common.llm_client import MistralConfig, LANGCHAIN_AVAILABLE
from .document_processor import normalize_text

try:
    from langchain_core.output_parsers import JsonOutputParser
except ImportError:
    pass


# ── Constants ─────────────────────────────────────────────────────────────────

MANDATORY_KEYWORDS  = {'must', 'shall', 'required', 'mandatory', 'will', 'need to', 'have to'}
ADVISORY_KEYWORDS   = {'should', 'may', 'can', 'could', 'recommend', 'encouraged'}

LLM_FALLBACK_CHARS  = 1500

STOPWORDS = {
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
    'for', 'of', 'with', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
    'would', 'could', 'should', 'may', 'might', 'must', 'shall',
    'that', 'this', 'these', 'those', 'it', 'its', 'all', 'any',
    'each', 'every', 'both', 'either', 'neither', 'not', 'no',
    'such', 'other', 'than', 'then', 'so', 'if', 'when', 'where',
    'which', 'who', 'how', 'as', 'by', 'from', 'into', 'through',
}

# Numbered clause patterns — ordered from most specific to least
NUMBERED_CLAUSE_PATTERNS: List[Tuple[str, str]] = [
    (r'^(\d+(?:\.\d+){2,})\s+(.+)',                      'deep_sub'),    # 5.3.1
    (r'^(\d+(?:\.\d+)+)\s+(.+)',                          'sub_section'), # 5.3
    (r'^(\d+\.)\s+([A-Z].+)',                             'section'),     # 5.
    (r'^([A-Z]\.)\s+(.+)',                                'alpha'),       # A.
    (r'^(?:Section|Clause|Article)\s+(\d+[\.\d]*)\s*[:\-]?\s*(.+)', 'named'),
    (r'^(\d{1,2})\s+([A-Z][A-Za-z ]{2,59})$',            'bare_num'),    # 5 Data Retention
]

BULLET_PATTERNS = [
    r'^[•\u2022\u2023\u25E6]\s+',
    r'^[-–—]\s+',
    r'^\*\s+',
    r'^[a-z]\)\s+',
    r'^\([a-z]\)\s+',
    r'^\([ivxlcdm]+\)\s+',
    r'^\d+\)\s+',
]

_NOISE_RE = re.compile(
    r'(©|all rights reserved|^reference\s+[a-z0-9/()+_-]+'
    r'|^revision\s+\d|^public$|^policy$|^table of contents$|\.{5,})',
    re.IGNORECASE,
)

_STRUCTURAL_MARKER_RE = re.compile(
    r'^(?:\d+(?:\.\d+)*\.?|[A-Z]\.|[ivxlcdm]+\.?)$',
    re.IGNORECASE,
)

_TOC_TITLE_RE = re.compile(r'^(?:table of contents|contents)$', re.IGNORECASE)

_INFORMATIONAL_TITLE_RE = re.compile(
    r'^(?:introduction|scope|purpose|definitions?|glossary|abbreviations?|'
    r'appendix|references?|background|overview|foreword|preamble|'
    r'acknowledgements?)\s*$',
    re.IGNORECASE,
)

_LONE_BULLETS: frozenset = frozenset(['•', '\u2022', '\u2023', '\u25e6', '-', '–', '—', '*'])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_segment_id(clause_path: str, normalized_text: str) -> str:
    """Stable 16-hex-char SHA-256 of clause_path + normalized_text."""
    raw = f"{clause_path}\x00{normalized_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _detect_modality(text: str):
    """Return 'mandatory', 'advisory', or 'informational'."""
    t = text.lower()
    if any(kw in t for kw in MANDATORY_KEYWORDS):
        return "mandatory"
    if any(kw in t for kw in ADVISORY_KEYWORDS):
        return "advisory"
    return "informational"


def _keywords(text: str, max_kw: int = 8) -> List[str]:
    words = re.findall(r'\b[a-zA-Z]{4,}\b', text)
    seen: set = set()
    kws: List[str] = []
    for w in words:
        wl = w.lower()
        if wl not in STOPWORDS and wl not in seen:
            kws.append(wl)
            seen.add(wl)
        if len(kws) >= max_kw:
            break
    return kws


def _is_scorable_title(title: str) -> bool:
    """Return False for titles that should not create scorable segments."""
    if _TOC_TITLE_RE.match(title):
        return False
    if _INFORMATIONAL_TITLE_RE.match(title):
        return False
    return True


def _parse_clause_number(text: str) -> Optional[Tuple[str, str]]:
    """
    Try each numbered clause pattern.  Returns (number_str, title_str) or None.
    """
    for pattern, _ in NUMBERED_CLAUSE_PATTERNS:
        m = re.match(pattern, text, re.IGNORECASE)
        if m:
            g = m.groups()
            return (g[0].strip().rstrip('.'), g[1].strip()) if len(g) >= 2 else (g[0].strip(), text[len(g[0]):].strip())
    return None


def _number_depth(num: str) -> int:
    """Return the depth of a clause number: '5'→1, '5.3'→2, '5.3.1'→3."""
    return len(num.split('.'))


def _is_bullet_text(text: str) -> bool:
    return any(re.match(p, text) for p in BULLET_PATTERNS)


def _strip_bullet(text: str) -> str:
    for p in BULLET_PATTERNS:
        cleaned = re.sub(p, '', text, count=1).strip()
        if cleaned != text:
            return cleaned
    return text.lstrip('•-–—*').strip()


# ── HierarchicalSegmenter ─────────────────────────────────────────────────────

class HierarchicalSegmenter(BaseClauseSegmenter):
    """
    Convert a ParsedDocument into a flat list of PolicySegments with hierarchy.

    All segments are linked via ``parent_segment_id``.  The caller can
    reconstruct the tree or iterate the flat list for embedding/comparison.
    """

    def __init__(
        self,
        policy_id: str = "policy",
        version_id: str = "",
        api_key: str = None,
        model: str = "mistral-small-latest",
        use_llm_fallback: bool = True,
        config: Optional[MistralConfig] = None,
    ):
        self.policy_id = policy_id
        self.version_id = version_id
        self.use_llm_fallback = use_llm_fallback
        self._llm_chain = None

        if use_llm_fallback and LANGCHAIN_AVAILABLE:
            if config is not None:
                self._llm_chain = config.build_chain(
                    system_prompt=(
                        "You are a policy document analyst. Extract distinct clauses "
                        "from the given policy text. Respond ONLY with valid JSON, no extra text."
                    ),
                    output_parser=JsonOutputParser(),
                )
            else:
                key = api_key or os.getenv("MISTRAL_API_KEY")
                if key:
                    cfg = MistralConfig(api_key=key, model=model, temperature=0.1, max_tokens=2048)
                    self._llm_chain = cfg.build_chain(
                        system_prompt=(
                            "You are a policy document analyst. Extract distinct clauses "
                            "from the given policy text. Respond ONLY with valid JSON, no extra text."
                        ),
                        output_parser=JsonOutputParser(),
                    )

    # ── Public API ────────────────────────────────────────────────────────────

    def segment(self, document: ParsedDocument) -> List[PolicySegment]:
        """
        Parse ParsedDocument → flat list of PolicySegment objects.

        Returns ALL segments (scorable and informational).  Callers should
        filter on ``is_scorable`` for compliance calculations.
        """
        print(f"\n[HierarchicalSegmenter] {document.filename}")
        print(f"  Sections to process: {len(document.sections)}")

        segments: List[PolicySegment] = []
        for section in document.sections:
            section_segments = self._segment_section(section)
            segments.extend(section_segments)

        scorable = sum(1 for s in segments if s.is_scorable)
        print(f"  → {len(segments)} segments total, {scorable} scorable")
        return segments

    # ── Section processing ────────────────────────────────────────────────────

    def _segment_section(self, section: DocumentSection) -> List[PolicySegment]:
        """Turn one DocumentSection into PolicySegment objects."""
        elements = self._preprocess_elements(section.elements)

        # Stack: (segment, body_lines[], depth)
        stack: List[Tuple[PolicySegment, List[str]]] = []
        root_path = ""          # Will be set when we see the first numbered clause

        result: List[PolicySegment] = []

        def _flush_body(seg: PolicySegment, body: List[str]) -> PolicySegment:
            seg.text = "\n".join(body).strip() or seg.title
            seg.normalized_text = normalize_text(seg.text)
            seg.segment_id = _compute_segment_id(seg.clause_path, seg.normalized_text)
            seg.modality = _detect_modality(seg.normalized_text)
            seg.is_requirement = seg.modality == "mandatory"
            seg.keywords = _keywords(seg.normalized_text)
            seg.is_scorable = bool(seg.normalized_text.strip()) and _is_scorable_title(seg.title)
            return seg

        def _current() -> Optional[Tuple[PolicySegment, List[str]]]:
            return stack[-1] if stack else None

        def _push(seg: PolicySegment) -> List[str]:
            body: List[str] = []
            stack.append((seg, body))
            return body

        def _pop_to_depth(target_depth: int):
            """Flush and collect segments until we reach the right parent."""
            while len(stack) > target_depth:
                seg, body = stack.pop()
                _flush_body(seg, body)
                result.append(seg)

        for elem in elements:
            text = elem.text.strip()
            if not text:
                continue

            # ── Numbered clause ───────────────────────────────────────────────
            matched = _parse_clause_number(text)
            if matched:
                num_str, clause_title = matched
                depth = _number_depth(num_str)

                # Flush deeper items — this assigns segment_id on popped segments
                _pop_to_depth(depth - 1)

                # Read parent AFTER flushing so its segment_id is already computed
                parent_seg = stack[-1][0] if stack else None
                clause_path = num_str   # Numeric path is self-describing

                seg = PolicySegment(
                    policy_id=self.policy_id,
                    version_id=self.version_id,
                    segment_type="clause" if depth == 1 else "sub_clause",
                    # segment_id for parent is set in _flush_body; use a sentinel
                    # that will be back-patched in _pop_to_depth after our flush.
                    # For now store the clause_path as a temporary marker.
                    parent_segment_id=parent_seg.segment_id if parent_seg else "",
                    clause_path=clause_path,
                    title=clause_title,
                    page_start=elem.page,
                    page_end=elem.page,
                )
                _push(seg)
                continue

            # ── Bullet ───────────────────────────────────────────────────────
            if _is_bullet_text(text):
                bullet_text = _strip_bullet(text)
                cur = _current()
                parent_seg = cur[0] if cur else None
                parent_path = parent_seg.clause_path if parent_seg else ""

                # Count existing bullets whose parent_segment_id matches this
                # parent's *clause_path* (segment_id may not be finalised yet).
                # We use clause_path as a proxy because it is always set early.
                parent_clause_path = parent_seg.clause_path if parent_seg else ""
                bullet_siblings = sum(
                    1 for s in result
                    if s.segment_type == "bullet"
                    and s.clause_path.startswith(f"{parent_clause_path}(")
                )
                letter = chr(ord('a') + bullet_siblings)
                clause_path = f"{parent_clause_path}({letter})" if parent_clause_path else f"({letter})"

                nt = normalize_text(bullet_text)
                seg = PolicySegment(
                    policy_id=self.policy_id,
                    version_id=self.version_id,
                    segment_type="bullet",
                    # parent_segment_id will be back-patched after the stack is
                    # flushed; store an empty string as sentinel for now.
                    parent_segment_id="",
                    clause_path=clause_path,
                    title=bullet_text[:80],
                    text=bullet_text,
                    normalized_text=nt,
                    segment_id=_compute_segment_id(clause_path, nt),
                    modality=_detect_modality(nt),
                    is_requirement=_detect_modality(nt) == "mandatory",
                    is_scorable=bool(nt.strip()),
                    keywords=_keywords(nt),
                    page_start=elem.page,
                    page_end=elem.page,
                )
                result.append(seg)
                # NOTE: bullet text is intentionally NOT appended to parent body.
                # Adding it would duplicate text in the parent embedding, which
                # was the bug that originally distorted parent-clause similarity.
                continue

            # ── Structural marker only (bare number/letter line) ──────────────
            if _STRUCTURAL_MARKER_RE.match(text):
                continue

            # ── Implicit heading (large font / bold, short, no period) ────────
            # e.g. "Scope" at 16pt — treat it the same as a numbered clause
            # heading and push it onto the stack so body text is collected under it.
            font_size  = elem.metadata.get("font_size", 11) if elem.metadata else 11
            is_bold    = elem.metadata.get("is_bold", False) if elem.metadata else False
            word_count = len(text.split())
            is_heading_style = (
                not text.endswith(".")       # headings don't end with period
                and word_count <= 6          # short title-like phrases only
                and len(text) >= 2           # skip single chars
                and (font_size >= 13 or is_bold)
            )
            if is_heading_style and not _current():
                # Treat as an implicit top-level clause header
                clause_path = f"sec_{len(result) + len(stack)}"
                seg = PolicySegment(
                    policy_id=self.policy_id,
                    version_id=self.version_id,
                    segment_type="clause",
                    clause_path=clause_path,
                    title=text[:80],
                    page_start=elem.page,
                    page_end=elem.page,
                )
                _push(seg)
                continue

            # ── Body text ────────────────────────────────────────────────────
            cur = _current()
            if cur:
                seg, body = cur
                body.append(text)
                seg.page_end = elem.page
            else:
                # Orphan prose — only keep if it's long enough to be meaningful
                if len(text) < 30:
                    continue
                nt = normalize_text(text)
                title = text[:80]
                clause_path = f"intro_{len(result)}"
                orphan = PolicySegment(
                    policy_id=self.policy_id,
                    version_id=self.version_id,
                    segment_type="clause",
                    clause_path=clause_path,
                    title=title,
                    text=text,
                    normalized_text=nt,
                    segment_id=_compute_segment_id(clause_path, nt),
                    modality=_detect_modality(nt),
                    is_requirement=_detect_modality(nt) == "mandatory",
                    is_scorable=_is_scorable_title(title) and bool(nt.strip()),
                    keywords=_keywords(nt),
                    page_start=elem.page,
                    page_end=elem.page,
                )
                result.append(orphan)


        # Flush remaining stack in proper order (deepest first)
        while stack:
            seg, body = stack.pop()
            _flush_body(seg, body)
            result.append(seg)

        # Back-patch parent_segment_id for bullets and sub-clauses.
        # Now that _flush_body has run on all stack items, all segment_ids
        # are finalised.  Build a clause_path → segment_id lookup.
        path_to_id: Dict[str, str] = {
            s.clause_path: s.segment_id for s in result if s.segment_id
        }
        for s in result:
            if s.parent_segment_id:
                # Already set correctly (numbered clauses read parent after flush)
                continue
            # Infer parent path from our own clause_path
            if s.segment_type == "bullet":
                # clause_path pattern: "5.3(a)" → parent is "5.3"
                m = re.match(r'^(.*?)\([a-z]+\)$', s.clause_path)
                if m:
                    parent_path = m.group(1).rstrip('.')
                    s.parent_segment_id = path_to_id.get(parent_path, "")
            elif s.segment_type == "sub_clause":
                # clause_path "5.3" → parent is "5"
                parts = s.clause_path.rsplit('.', 1)
                if len(parts) == 2:
                    s.parent_segment_id = path_to_id.get(parts[0], "")

        # Apply section-level scorability: if the section title is informational,
        # its children are scored but the section header itself is not.
        if not _is_scorable_title(section.title):
            for s in result:
                if s.clause_path.startswith("intro_"):
                    s.is_scorable = False

        # LLM fallback for large unstructured bodies
        if self.use_llm_fallback and self._llm_chain:
            result = self._llm_refine(result, section)

        return result

    # ── Element preprocessing (from v1) ───────────────────────────────────────

    def _preprocess_elements(self, elements: List[DocumentElement]) -> List[DocumentElement]:
        """Merge split bullets/fragments, drop noise."""
        out: List[DocumentElement] = []
        i = 0
        n = len(elements)

        while i < n:
            elem = elements[i]
            text = elem.text.strip()

            if not text or _NOISE_RE.search(text):
                i += 1
                continue

            j = i + 1
            while j < n and not elements[j].text.strip():
                j += 1
            next_elem = elements[j] if j < n else None
            next_text = next_elem.text.strip() if next_elem else ""

            # Lone bullet marker: merge with next line
            if text in _LONE_BULLETS:
                if next_elem and next_text:
                    out.append(DocumentElement(
                        text=f"\u2022 {next_text}",
                        element_type=elem.element_type,
                        page=elem.page,
                        metadata=dict(elem.metadata),
                    ))
                    i = j + 1
                else:
                    i += 1
                continue

            # Bare section number: try to merge with next heading
            if re.match(r'^\d{1,2}$', text) and next_elem:
                if (next_text and next_text[0].isupper()
                        and len(next_text) < 80
                        and len(next_text.split()) <= 6
                        and not next_text.endswith('.')
                        and not _NOISE_RE.search(next_text)):
                    merged = DocumentElement(
                        text=f"{text}. {next_text}",
                        element_type=next_elem.element_type,
                        page=elem.page,
                        metadata=dict(next_elem.metadata),
                    )
                    out.append(merged)
                    i = j + 1
                    continue

            # Fragment continuation: merge word-wrapped lines
            if (next_elem and next_text
                    and text and text[-1] not in '.!?:;'
                    and text not in _LONE_BULLETS
                    and next_text[0].islower()
                    and next_text not in _LONE_BULLETS
                    and not _NOISE_RE.search(next_text)
                    and not re.match(r'^\d{1,2}$', next_text)):
                merged_elem = DocumentElement(
                    text=f"{text} {next_text}",
                    element_type=elem.element_type,
                    page=elem.page,
                    metadata=dict(elem.metadata),
                )
                elements = list(elements[:i]) + [merged_elem] + list(elements[j + 1:])
                n = len(elements)
                continue

            out.append(elem)
            i += 1

        return out

    # ── LLM fallback ─────────────────────────────────────────────────────────

    def _llm_refine(self, segments: List[PolicySegment], section: DocumentSection) -> List[PolicySegment]:
        """Replace large unstructured segments with LLM-extracted sub-segments."""
        refined: List[PolicySegment] = []
        for seg in segments:
            if (len(seg.normalized_text) > LLM_FALLBACK_CHARS
                    and not seg.children
                    and seg.segment_type == "clause"):
                llm_segs = self._llm_split(seg, section)
                refined.extend(llm_segs if llm_segs else [seg])
            else:
                refined.append(seg)
        return refined

    def _llm_split(self, seg: PolicySegment, section: DocumentSection, max_retries: int = 2) -> List[PolicySegment]:
        excerpt = seg.normalized_text[:2000]
        prompt = (
            f'Section: "{section.title}"\n\n'
            f'Policy text:\n"""\n{excerpt}\n"""\n\n'
            'Identify distinct policy clauses in this text.\n'
            'Return a JSON array:\n'
            '[\n'
            '  {"title": "short title", "text": "full clause text"}\n'
            ']\n'
            'Rules:\n'
            '- Only split where there are truly separate topics.\n'
            '- If it is already one clause, return a single-item array.\n'
            '- Do not invent content not present in the text.'
        )
        for attempt in range(max_retries):
            try:
                result = self._llm_chain.invoke({"input": prompt})
                if not isinstance(result, list):
                    return []
                new_segs: List[PolicySegment] = []
                for idx, item in enumerate(result):
                    if isinstance(item, dict) and item.get('text'):
                        raw_text = item['text']
                        nt = normalize_text(raw_text)
                        cpath = f"{seg.clause_path}.llm{idx+1}"
                        new_seg = PolicySegment(
                            policy_id=self.policy_id,
                            version_id=self.version_id,
                            segment_type="sub_clause",
                            parent_segment_id=seg.segment_id,
                            clause_path=cpath,
                            title=item.get('title', raw_text[:80]),
                            text=raw_text,
                            normalized_text=nt,
                            segment_id=_compute_segment_id(cpath, nt),
                            modality=_detect_modality(nt),
                            is_requirement=_detect_modality(nt) == "mandatory",
                            is_scorable=True,
                            keywords=_keywords(nt),
                            page_start=seg.page_start,
                            page_end=seg.page_end,
                        )
                        new_segs.append(new_seg)
                if new_segs:
                    print(f"    LLM split 1 segment → {len(new_segs)}")
                    return new_segs
            except Exception as e:
                print(f"    LLM fallback error (attempt {attempt+1}): {str(e)[:80]}")
                time.sleep(3 * (attempt + 1))
        return []


# ── Legacy PolicyClause adapter ────────────────────────────────────────────────

def segments_to_legacy_clauses(
    segments: List[PolicySegment],
    policy_label: str = "A",
    filename: str = "",
) -> List[PolicyClause]:
    """
    Convert PolicySegment flat list back to PolicyClause objects for the
    legacy /sessions endpoints.

    Only top-level (depth=1) clauses become PolicyClause objects.
    Their direct sub_clauses and bullets are attached as PolicyClause.sub_clauses.
    """
    # Build id→segment lookup
    by_id: Dict[str, PolicySegment] = {s.segment_id: s for s in segments}

    # Top-level: segments whose parent_segment_id is absent or doesn't map
    # to any segment in this batch (handles the shim case where section-level
    # "body" segments have no numbered-clause parent).
    top_level = [s for s in segments if not s.parent_segment_id or s.parent_segment_id not in by_id]

    # If ALL output segments are bullets with no non-bullet top-level segment,
    # the section had no numbered clause — group them under the first body segment.
    non_bullet_top = [s for s in top_level if s.segment_type != "bullet"]
    bullet_top     = [s for s in top_level if s.segment_type == "bullet"]

    if not non_bullet_top and bullet_top:
        # No parent clause was produced; create a synthetic one from the section
        first = bullet_top[0]
        synthetic = PolicySegment(
            segment_id="synthetic-root",
            policy_id=first.policy_id,
            version_id=first.version_id,
            segment_type="clause",
            clause_path="1",
            title=first.title,
            text=" ".join(s.text for s in bullet_top),
            normalized_text=" ".join(s.normalized_text for s in bullet_top),
            modality=first.modality,
            is_scorable=first.is_scorable,
        )
        top_level = [synthetic]
        # Mark bullets as children of the synthetic clause
        for b in bullet_top:
            b.parent_segment_id = "synthetic-root"
        by_id["synthetic-root"] = synthetic

    result: List[PolicyClause] = []

    for i, seg in enumerate(top_level, 1):
        clause = _seg_to_clause(seg, policy_label, filename, i)
        # Attach immediate children as sub_clauses
        children = [
            s for s in segments
            if s.parent_segment_id == seg.segment_id
        ]
        for j, child in enumerate(children, 1):
            sub = _seg_to_clause(child, policy_label, filename, f"{i}-S{j:02d}")
            clause.sub_clauses.append(sub)
        result.append(clause)

    return result


def _seg_to_clause(seg: PolicySegment, policy_label: str, filename: str, idx) -> PolicyClause:
    return PolicyClause(
        clause_id=f"{policy_label}-{idx}",
        title=seg.title,
        text=seg.text or seg.title,
        keywords=seg.keywords,
        context=seg.clause_path,
        page=seg.page_start,
        category=seg.category,
        is_requirement=seg.is_requirement,
        clause_number=seg.clause_path,
        policy_label=policy_label,
        filename=filename,
        policy_id=seg.policy_id,
        file_id=seg.version_id,
    )


# ── Legacy ClauseSegmenter shim ────────────────────────────────────────────────

class ClauseSegmenter(BaseClauseSegmenter):
    """
    Backward-compatible shim that wraps HierarchicalSegmenter and returns
    the old PolicyClause flat list.  Used by /sessions endpoints.

    New code should use HierarchicalSegmenter directly.
    """

    def __init__(
        self,
        policy_label: str = "A",
        policy_id: str = "",
        api_key: str = None,
        model: str = "mistral-small-latest",
        use_llm_fallback: bool = True,
        config: Optional[MistralConfig] = None,
    ):
        self.policy_label = policy_label
        self.policy_id = policy_id or f"policy_{policy_label.lower()}"
        self._inner = HierarchicalSegmenter(
            policy_id=self.policy_id,
            version_id="",
            api_key=api_key,
            model=model,
            use_llm_fallback=use_llm_fallback,
            config=config,
        )

    def segment(self, document: ParsedDocument) -> List[PolicyClause]:
        segments = self._inner.segment(document)
        clauses = segments_to_legacy_clauses(segments, self.policy_label, document.filename)
        # Apply sequential IDs for legacy compat
        for i, clause in enumerate(clauses, 1):
            clause.clause_id = f"{self.policy_label}-{i:03d}"
            clause.policy_id = self.policy_id
            clause.file_id = document.document_id
            for j, sub in enumerate(clause.sub_clauses, 1):
                sub.clause_id = f"{self.policy_label}-{i:03d}-S{j:02d}"
                sub.policy_id = self.policy_id
                sub.file_id = document.document_id
        return clauses

    def _segment_section(self, section: DocumentSection) -> List[PolicyClause]:
        """
        Shim: segment a single DocumentSection and return legacy PolicyClause objects.

        The existing contract test (test_segmenter_noise.py) calls this method
        directly.  We satisfy it by wrapping a one-section ParsedDocument through
        the inner HierarchicalSegmenter and converting the result.
        """
        import uuid as _uuid
        from ..common.schemas import ParsedDocument as _PD
        stub_doc = _PD(
            document_id=str(_uuid.uuid4()),
            filename="_shim_",
            total_pages=1,
            sections=[section],
            metadata={},
        )
        segments = self._inner.segment(stub_doc)
        clauses = segments_to_legacy_clauses(segments, self.policy_label, "")
        return clauses

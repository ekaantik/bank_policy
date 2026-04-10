"""
Hierarchical segmenter tests.

Validates:
  - Numbered clause parsing → correct depth and clause_path
  - Parent segment text only contains its OWN body (not child text)
  - segment_id stability: same text → same id across calls
  - Modality detection: mandatory / advisory / informational
  - is_scorable correctly set for heading-only segments
"""
import pytest
from app.models.clause_segmenter import (
    HierarchicalSegmenter,
    _compute_segment_id,
    _detect_modality,
    _parse_clause_number,
    _number_depth,
    _is_scorable_title,
)
from app.common.schemas import DocumentElement, DocumentSection, ParsedDocument


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_elem(text: str, page: int = 1, font_size: float = 11.0, is_bold: bool = False):
    return DocumentElement(
        text=text,
        element_type="paragraph",
        page=page,
        metadata={"font_size": font_size, "is_bold": is_bold, "x_indent": 72},
    )


def _make_section(title: str, elements, page_start=1, page_end=1):
    return DocumentSection(
        title=title,
        level=1,
        elements=elements,
        page_start=page_start,
        page_end=page_end,
    )


def _make_document(sections, filename="test.pdf"):
    return ParsedDocument(
        document_id="test_doc_id",
        filename=filename,
        total_pages=5,
        sections=sections,
        metadata={},
    )


def _segmenter(policy_id="test_policy"):
    return HierarchicalSegmenter(policy_id=policy_id, version_id="v1", use_llm_fallback=False)


# ── _parse_clause_number ──────────────────────────────────────────────────────

class TestParseClauseNumber:
    def test_top_level(self):
        result = _parse_clause_number("5. Data Retention")
        assert result is not None
        num, title = result
        assert num == "5"
        assert title == "Data Retention"

    def test_sub_section(self):
        result = _parse_clause_number("5.3 Encryption Standards")
        assert result is not None
        num, title = result
        assert num == "5.3"

    def test_deep_sub(self):
        result = _parse_clause_number("5.3.1 AES-256 Requirements")
        assert result is not None
        num, _ = result
        assert num == "5.3.1"

    def test_no_match(self):
        assert _parse_clause_number("This is just a sentence.") is None

    def test_bare_number(self):
        result = _parse_clause_number("3 Access Control")
        assert result is not None and result[0] == "3"


class TestNumberDepth:
    def test_depth_1(self):
        assert _number_depth("5") == 1

    def test_depth_2(self):
        assert _number_depth("5.3") == 2

    def test_depth_3(self):
        assert _number_depth("5.3.1") == 3


# ── _compute_segment_id ───────────────────────────────────────────────────────

class TestComputeSegmentId:
    def test_stable_across_calls(self):
        id1 = _compute_segment_id("5.3", "The vendor must use AES-256.")
        id2 = _compute_segment_id("5.3", "The vendor must use AES-256.")
        assert id1 == id2

    def test_different_text_different_id(self):
        id1 = _compute_segment_id("5.3", "The vendor must use AES-256.")
        id2 = _compute_segment_id("5.3", "The vendor should use TLS 1.2.")
        assert id1 != id2

    def test_different_path_different_id(self):
        id1 = _compute_segment_id("5.3", "Same text")
        id2 = _compute_segment_id("5.4", "Same text")
        assert id1 != id2

    def test_id_is_16_hex_chars(self):
        sid = _compute_segment_id("5", "Some clause text")
        assert len(sid) == 16
        assert all(c in "0123456789abcdef" for c in sid)


# ── _detect_modality ─────────────────────────────────────────────────────────

class TestDetectModality:
    def test_mandatory_must(self):
        assert _detect_modality("The vendor must encrypt all data.") == "mandatory"

    def test_mandatory_shall(self):
        assert _detect_modality("The bank shall conduct annual reviews.") == "mandatory"

    def test_advisory_should(self):
        assert _detect_modality("The vendor should implement MFA.") == "advisory"

    def test_advisory_may(self):
        assert _detect_modality("The vendor may use cloud services.") == "advisory"

    def test_informational(self):
        assert _detect_modality("This document describes the policy.") == "informational"


# ── _is_scorable_title ────────────────────────────────────────────────────────

class TestIsScorableTitle:
    def test_informational_titles_not_scorable(self):
        for title in ["Introduction", "Scope", "Definitions", "Glossary", "Appendix"]:
            assert not _is_scorable_title(title), f"'{title}' should not be scorable"

    def test_toc_not_scorable(self):
        assert not _is_scorable_title("Table of Contents")

    def test_normal_clauses_are_scorable(self):
        for title in ["Data Retention", "Encryption Standards", "Access Control", "5.3 MFA"]:
            assert _is_scorable_title(title), f"'{title}' should be scorable"


# ── HierarchicalSegmenter ─────────────────────────────────────────────────────

class TestHierarchicalSegmenter:

    def test_parent_text_does_not_include_child_text(self):
        """
        CRITICAL: Parent segment text must only contain its own body.
        Before the fix, parent clauses had child text appended, which skewed embeddings.
        """
        elements = [
            _make_elem("5. Data Security"),
            _make_elem("The vendor shall implement appropriate safeguards."),
            _make_elem("5.1 Encryption"),
            _make_elem("All data must be encrypted using AES-256."),
        ]
        section = _make_section("Security", elements)
        doc = _make_document([section])
        segmenter = _segmenter()
        segments = segmenter.segment(doc)

        parent_5 = next((s for s in segments if s.clause_path == "5"), None)
        child_51 = next((s for s in segments if s.clause_path == "5.1"), None)

        assert parent_5 is not None, "Clause 5 not found"
        assert child_51 is not None, "Clause 5.1 not found"

        # Parent text must NOT contain child body text
        assert "AES-256" not in parent_5.text, (
            "Parent clause 5 text must not include child clause 5.1 text"
        )

    def test_numbered_clauses_get_correct_depth(self):
        elements = [
            _make_elem("1. Overview"),
            _make_elem("This section provides an overview."),
            _make_elem("1.1 Background"),
            _make_elem("The policy was established in 2020."),
            _make_elem("1.1.1 History"),
            _make_elem("Originally written for regulation X."),
        ]
        section = _make_section("Intro", elements)
        doc = _make_document([section])
        segments = _segmenter().segment(doc)

        paths = {s.clause_path for s in segments}
        assert "1" in paths
        assert "1.1" in paths
        assert "1.1.1" in paths

    def test_segment_ids_are_stable(self):
        elements = [
            _make_elem("3. Access Control"),
            _make_elem("All users must authenticate using MFA."),
        ]
        section = _make_section("Security", elements)
        doc = _make_document([section])
        segmenter = _segmenter()

        segs1 = segmenter.segment(doc)
        segs2 = segmenter.segment(doc)

        ids1 = {s.segment_id for s in segs1}
        ids2 = {s.segment_id for s in segs2}
        assert ids1 == ids2, "Segment IDs must be stable across calls"

    def test_bullets_get_lettered_clause_path(self):
        elements = [
            _make_elem("4. Incident Response"),
            _make_elem("The following steps must be followed:"),
            _make_elem("• Identify the incident"),
            _make_elem("• Contain the threat"),
            _make_elem("• Notify stakeholders"),
        ]
        section = _make_section("Security", elements)
        doc = _make_document([section])
        segments = _segmenter().segment(doc)

        bullet_paths = [s.clause_path for s in segments if s.segment_type == "bullet"]
        assert "(a)" in " ".join(bullet_paths) or any("(a)" in p for p in bullet_paths), \
            "First bullet should get path ending in (a)"

    def test_informational_sections_not_scorable(self):
        elements = [
            _make_elem("This document defines the scope of the policy."),
        ]
        section = _make_section("Introduction", elements)  # "Introduction" → not scorable
        doc = _make_document([section])
        segments = _segmenter().segment(doc)

        intro_segs = [s for s in segments if s.clause_path.startswith("intro_")]
        for seg in intro_segs:
            assert not seg.is_scorable, f"Intro segment '{seg.title}' should not be scorable"

    def test_mandatory_modality_detected(self):
        elements = [
            _make_elem("6. Encryption"),
            _make_elem("The vendor shall use AES-256 for all data at rest."),
        ]
        section = _make_section("Security", elements)
        doc = _make_document([section])
        segments = _segmenter().segment(doc)

        enc = next((s for s in segments if "6" in s.clause_path), None)
        assert enc is not None
        assert enc.modality == "mandatory"
        assert enc.is_requirement is True

    def test_advisory_modality_detected(self):
        elements = [
            _make_elem("7. Recommendations"),
            _make_elem("The vendor should review logs daily."),
        ]
        section = _make_section("Security", elements)
        doc = _make_document([section])
        segments = _segmenter().segment(doc)

        rec = next((s for s in segments if "7" in s.clause_path), None)
        assert rec is not None
        assert rec.modality == "advisory"

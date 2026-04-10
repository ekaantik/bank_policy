"""
Parser normalization regression tests.

Tests the following defects that previously distorted all downstream stages:
  - Ligature repair: ﬁ → fi, ﬂ → fl, ﬀ → ff
  - Mojibake repair: ï¬ → fi, ï¬‚ → fl
  - Stray artefact removal: Ÿ, ź
  - TOC line detection: "Section Name .......14"
  - Page-number-only line detection: "3", "iv", "XIV"
  - Repeated header/footer suppression via cross-page frequency
"""
import pytest
from app.models.document_processor import (
    normalize_text,
    _is_toc_line,
    _is_page_number_only,
    _detect_repeated_lines,
)


# ── normalize_text ────────────────────────────────────────────────────────────

class TestNormalizeText:
    def test_ligature_fi(self):
        assert normalize_text("ﬁnancial") == "financial"

    def test_ligature_fl(self):
        assert normalize_text("ﬂexible") == "flexible"

    def test_ligature_ff(self):
        # ﬀ (U+FB00) → "ff"; "ﬀectively" (ligature before "ectively") → "ffectively"
        assert normalize_text("\ufb00ectively") == "ffectively"

    def test_ligature_ffi(self):
        assert normalize_text("eﬃciency") == "efficiency"

    def test_mojibake_fi(self):
        # ï¬ is a common PDF extraction artefact for fi
        assert normalize_text("ï¬nancial") == "financial"

    def test_stray_yacute(self):
        # Ÿ (Ÿ) appears as a stray artefact in some PDFs
        assert "Ÿ" not in normalize_text("ŸSecurity Policy")

    def test_stray_z_acute(self):
        assert "ź" not in normalize_text("ź Introduction")

    def test_smart_quotes_normalized(self):
        result = normalize_text("\u201cHello\u201d and \u2018world\u2019")
        assert '"' in result and "'" in result
        assert "\u201c" not in result and "\u2018" not in result

    def test_em_dash_becomes_hyphen(self):
        assert "\u2014" not in normalize_text("data \u2014 security")

    def test_non_breaking_space_removed(self):
        result = normalize_text("A\u00a0B")
        assert "\u00a0" not in result

    def test_multiple_spaces_collapsed(self):
        assert normalize_text("too   many   spaces") == "too many spaces"

    def test_clean_text_unchanged(self):
        text = "The vendor shall implement AES-256 encryption."
        assert normalize_text(text) == text


# ── _is_toc_line ──────────────────────────────────────────────────────────────

class TestIsTocLine:
    def test_classic_toc_line(self):
        assert _is_toc_line("Data Retention Policy .......14")

    def test_toc_double_dots(self):
        assert _is_toc_line("3. Scope ..5")

    def test_normal_sentence_not_toc(self):
        assert not _is_toc_line("The vendor must retain logs for 90 days.")

    def test_heading_not_toc(self):
        assert not _is_toc_line("5. Data Retention")

    def test_toc_with_spaces(self):
        assert _is_toc_line("Incident Management ............. 22")


# ── _is_page_number_only ──────────────────────────────────────────────────────

class TestIsPageNumberOnly:
    def test_bare_integer(self):
        assert _is_page_number_only("7")

    def test_integer_with_spaces(self):
        assert _is_page_number_only("  12  ")

    def test_roman_numeral_lowercase(self):
        assert _is_page_number_only("iv")

    def test_roman_numeral_uppercase(self):
        assert _is_page_number_only("XIV")

    def test_normal_sentence_not_page_num(self):
        assert not _is_page_number_only("The vendor shall maintain records.")

    def test_section_number_not_page_num(self):
        assert not _is_page_number_only("5.3 Data Security")


# ── _detect_repeated_lines ────────────────────────────────────────────────────

class TestDetectRepeatedLines:
    def _make_pages(self, header, footer, body_text, n_pages):
        """Helper: create page_texts with a repeated header and footer."""
        pages = []
        for i in range(n_pages):
            pages.append([
                header,
                f"{body_text} paragraph {i} sentence one.",
                f"{body_text} paragraph {i} sentence two.",
                footer,
            ])
        return pages

    def test_suppresses_header_appearing_on_all_pages(self):
        pages = self._make_pages("CONFIDENTIAL", "Page 1", "Regular body.", 10)
        repeated = _detect_repeated_lines(pages, total_pages=10)
        assert "CONFIDENTIAL" in repeated

    def test_doesnt_suppress_content_appearing_once(self):
        pages = self._make_pages("HEADER", "FOOTER", "Unique content", 10)
        pages[3].insert(1, "Special clause text that appears only once")
        repeated = _detect_repeated_lines(pages, total_pages=10)
        assert "Special clause text that appears only once" not in repeated

    def test_threshold_requires_minimum_pages(self):
        # Line appears on only 1 of 20 pages — should not be suppressed
        pages = [["Section heading", "Body text"] for _ in range(20)]
        pages[0][0] = "Unique first page line"
        repeated = _detect_repeated_lines(pages, total_pages=20)
        assert "Unique first page line" not in repeated

    def test_page_number_not_included_as_repeated(self):
        # Page numbers are filtered inside _detect_repeated_lines
        pages = [[f"BANK POLICY DOCUMENT", "Content", f"{i}"] for i in range(10)]
        repeated = _detect_repeated_lines(pages, total_pages=10)
        # Page numbers like "0", "1", ... should be skipped, not in repeated
        for i in range(10):
            assert str(i) not in repeated

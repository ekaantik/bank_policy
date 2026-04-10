"""
Document Processor — PDF parsing, noise filtering, and normalized chunking.

Concrete implementations of BaseDocumentProcessor using the shared abstract API:

    NormalizedPDFParser  — PDF → ParsedDocument with clean text
    DocumentChunker      — ParsedDocument → List[DocumentChunk]

Key improvements over v1:
  * Text normalization repairs ligatures (ﬁ→fi, ﬂ→fl) and mojibake before
    anything downstream sees the text.
  * Cross-page frequency analysis identifies repeated headers/footers and
    suppresses them from element output.
  * TOC lines (``Section Name .......5``) and page-number-only lines are dropped.
  * document_id is a 16-char SHA-256 prefix of the raw file bytes, making
    reuse detection reliable across sessions.
  * Full SHA-256 stored in ParsedDocument.metadata["file_sha256"].

Backward-compat alias: ``SimplePDFParser = NormalizedPDFParser`` so existing
code that imports SimplePDFParser keeps working.
"""
import fitz  # PyMuPDF
import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import List, Dict, Optional

from .base_document_processor import BaseDocumentProcessor
from ..common.schemas import (
    DocumentElement, DocumentSection, ParsedDocument, DocumentChunk,
)


# ============================================================
# Text normalisation helpers
# ============================================================

# Ligature + Common Mojibake Repair Map
_LIGATURE_MAP = str.maketrans({
    '\ufb01': 'fi',    # ﬁ LATIN SMALL LIGATURE FI
    '\ufb02': 'fl',    # ﬂ LATIN SMALL LIGATURE FL
    '\ufb00': 'ff',    # ﬀ
    '\ufb03': 'ffi',   # ﬃ
    '\ufb04': 'ffl',   # ﬄ
    '\u2019': "'",     # RIGHT SINGLE QUOTATION MARK
    '\u2018': "'",     # LEFT SINGLE QUOTATION MARK
    '\u201c': '"',     # LEFT DOUBLE QUOTATION MARK
    '\u201d': '"',     # RIGHT DOUBLE QUOTATION MARK
    '\u2013': '-',     # EN DASH
    '\u2014': '-',     # EM DASH
    '\u00a0': ' ',     # NON-BREAKING SPACE
})

# Regex-based mojibake repairs (byte-level encoding artefacts)
_MOJIBAKE_PATTERNS = [
    (re.compile(r'ï¬\x82'), 'fl'),   # UTF-8 bytes mis-decoded
    (re.compile(r'ï¬'), 'fi'),
    (re.compile(r'\u017a'), ''),      # ź artefact — often stray
    (re.compile(r'\u0178'), ''),      # Ÿ artefact — often stray
    (re.compile(r'Ÿ'), ''),
    (re.compile(r'ź'), ''),
]

# TOC line: ends with 2+ dots followed by a page number
_TOC_LINE_RE = re.compile(r'\.{2,}\s*\d+\s*$')

# Page-number-only lines: a bare integer, possibly roman numeral, possibly
# followed by whitespace — nothing else on the line.
_PAGE_NUM_RE = re.compile(r'^\s*(?:[ivxlcdmIVXLCDM]+|\d+)\s*$')

# Minimum frequency (across pages) for a line to be classified as a header/footer
_HEADER_FOOTER_MIN_PAGES = 3
_HEADER_FOOTER_MIN_RATIO = 0.25     # must appear on ≥25% of all pages


def normalize_text(text: str) -> str:
    """Repair ligatures, mojibake, and stray Unicode artefacts."""
    text = text.translate(_LIGATURE_MAP)
    for pattern, replacement in _MOJIBAKE_PATTERNS:
        text = pattern.sub(replacement, text)
    # Collapse multiple spaces
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


def _is_toc_line(text: str) -> bool:
    """True for lines like 'Data Retention .......14'."""
    return bool(_TOC_LINE_RE.search(text))


def _is_page_number_only(text: str) -> bool:
    """True for lines that are only a page number."""
    return bool(_PAGE_NUM_RE.fullmatch(text.strip()))


def _detect_repeated_lines(page_texts: List[List[str]], total_pages: int) -> set:
    """
    Identify header/footer lines that appear on many pages.

    Args:
        page_texts: List (one per page) of lists of line strings.
        total_pages: Total number of pages in the document.

    Returns:
        Set of normalised line strings to suppress.
    """
    freq: Counter = Counter()
    for lines in page_texts:
        # Check only first 3 and last 3 lines per page (headers/footers)
        candidates = lines[:3] + lines[-3:]
        for line in candidates:
            line = line.strip()
            if len(line) < 3 or _is_page_number_only(line):
                continue
            freq[line] += 1

    threshold_pages = max(
        _HEADER_FOOTER_MIN_PAGES,
        int(total_pages * _HEADER_FOOTER_MIN_RATIO),
    )
    return {line for line, count in freq.items() if count >= threshold_pages}


# ============================================================
# NormalizedPDFParser
# ============================================================

class NormalizedPDFParser(BaseDocumentProcessor):
    """
    Parse PDFs using PyMuPDF with noise filtering and text normalization.

    Improvements over SimplePDFParser:
      - Full text normalization before any downstream processing.
      - Cross-page repeated line suppression (headers/footers).
      - TOC line and page-number-only line removal.
      - Stable document_id based on SHA-256 of raw file bytes.
    """

    def __init__(self):
        self.heading_patterns = [
            r'^#+\s+',
            r'^\d+\.\s+[A-Z]',
            r'^\d+\.\d+(\.\d+)*\s+[A-Z]',
            r'^[A-Z][A-Z\s]{3,}$',
        ]

    # ── BaseDocumentProcessor contract ─────────────────────────────────────────

    def document_loader(self, file_path: str) -> ParsedDocument:
        return self.parse_pdf(file_path)

    def text_splitter(self, documents: ParsedDocument) -> List[DocumentChunk]:
        chunker = DocumentChunker()
        return chunker.chunk_document(documents)

    def prepare_vectordb(self, docs: List[DocumentChunk], embedder) -> object:
        embedder.process_chunks(docs)
        return embedder

    # ── Core parsing ──────────────────────────────────────────────────────────

    def parse_pdf(self, pdf_path: str) -> ParsedDocument:
        pdf_path = Path(pdf_path)

        # Compute SHA-256 from raw bytes for stable document identity
        raw_bytes = pdf_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        document_id = sha256[:16]

        print(f"\nParsing PDF: {pdf_path.name}  (id={document_id})")
        print("-" * 60)

        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)
        print(f"Pages: {total_pages}")

        # Pass 1: collect all page lines for header/footer detection
        page_lines: List[List[str]] = []
        for page_num in range(total_pages):
            page = doc[page_num]
            lines = []
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    parts = [sp.get("text", "") for sp in line.get("spans", [])]
                    text = normalize_text(" ".join(parts))
                    if text:
                        lines.append(text)
            page_lines.append(lines)

        repeated_lines = _detect_repeated_lines(page_lines, total_pages)
        print(f"Suppressed {len(repeated_lines)} repeated header/footer lines")

        # Pass 2: build sections with filtered, normalized text
        all_sections: List[DocumentSection] = []
        current_section: Optional[DocumentSection] = None

        for page_num in range(total_pages):
            page = doc[page_num]
            blocks = page.get_text("dict")["blocks"]

            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    text_parts = []
                    is_bold = False
                    font_size = 12.0

                    for span in line.get("spans", []):
                        text_parts.append(span.get("text", ""))
                        font_size = max(font_size, float(span.get("size", 12)))
                        if "bold" in span.get("font", "").lower():
                            is_bold = True

                    raw_text = " ".join(text_parts)
                    text = normalize_text(raw_text)

                    if not text:
                        continue
                    if text in repeated_lines:
                        continue
                    if _is_toc_line(text):
                        continue
                    if _is_page_number_only(text):
                        continue

                    # Compute indentation from block x-coordinate for layout hints
                    x_indent = int(block.get("bbox", [0])[0])

                    is_heading = (
                        (is_bold and font_size > 13)
                        or self._looks_like_heading(text)
                    )

                    if is_heading:
                        if current_section and current_section.elements:
                            all_sections.append(current_section)
                        current_section = DocumentSection(
                            title=text,
                            level=1,
                            elements=[],
                            page_start=page_num + 1,
                            page_end=page_num + 1,
                        )
                    else:
                        if current_section is None:
                            current_section = DocumentSection(
                                title="Document Content",
                                level=1,
                                elements=[],
                                page_start=page_num + 1,
                                page_end=page_num + 1,
                            )
                        element = DocumentElement(
                            text=text,
                            element_type="paragraph",
                            page=page_num + 1,
                            metadata={
                                "font_size": font_size,
                                "is_bold": is_bold,
                                "x_indent": x_indent,
                            },
                        )
                        current_section.elements.append(element)
                        current_section.page_end = page_num + 1

        if current_section and current_section.elements:
            all_sections.append(current_section)

        doc.close()

        print(f"Extracted {len(all_sections)} sections after noise filtering")
        print("Parsing complete\n")

        return ParsedDocument(
            document_id=document_id,
            filename=pdf_path.name,
            total_pages=total_pages,
            sections=all_sections,
            metadata={
                "parser": "pymupdf_normalized",
                "file_sha256": sha256,
                "suppressed_header_footer_count": len(repeated_lines),
            },
        )

    def _looks_like_heading(self, text: str) -> bool:
        for pattern in self.heading_patterns:
            if re.match(pattern, text):
                return True
        return False


# Backward-compat alias so existing imports of SimplePDFParser keep working
SimplePDFParser = NormalizedPDFParser


# ============================================================
# Document Chunker  (implements text_splitter)
# ============================================================

class DocumentChunker(BaseDocumentProcessor):
    """
    Split documents into semantic chunks.

    Mirrors the RecursiveCharacterTextSplitter usage in the reference repo,
    but uses our custom section-aware splitting algorithm.
    """

    def __init__(
        self,
        chunk_by: str = "section",
        max_chars: int = 3000,
        min_chars: int = 500,
    ):
        self.chunk_by = chunk_by
        self.max_chars = max_chars
        self.min_chars = min_chars

    # ── BaseDocumentProcessor contract ─────────────────────────────────────────

    def document_loader(self, file_path: str):
        raise NotImplementedError(
            "DocumentChunker does not load files. Use NormalizedPDFParser.document_loader()."
        )

    def text_splitter(self, documents: ParsedDocument) -> List[DocumentChunk]:
        return self.chunk_document(documents)

    def prepare_vectordb(self, docs: List[DocumentChunk], embedder) -> object:
        embedder.process_chunks(docs)
        return embedder

    # ── Chunking logic ────────────────────────────────────────────────────────

    def chunk_document(self, doc: ParsedDocument) -> List[DocumentChunk]:
        import uuid
        chunks = []

        for section in doc.sections:
            if self.chunk_by == "section":
                section_chunks = self._chunk_section_intelligently(section, doc, uuid)
                chunks.extend(section_chunks)
            elif self.chunk_by == "paragraph":
                for elem in section.elements:
                    if len(elem.text.strip()) < 20:
                        continue
                    if len(elem.text) > self.max_chars:
                        for idx, text in enumerate(self._split_at_sentences(elem.text, self.max_chars)):
                            chunks.append(DocumentChunk(
                                chunk_id=str(uuid.uuid4()),
                                document_id=doc.document_id,
                                text=text,
                                chunk_type="paragraph",
                                parent_context=[section.title],
                                metadata={
                                    "section_title": section.title,
                                    "document": doc.filename,
                                    "chunk_index": idx,
                                    "split_paragraph": True,
                                },
                                pages=[elem.page],
                            ))
                    else:
                        chunks.append(DocumentChunk(
                            chunk_id=str(uuid.uuid4()),
                            document_id=doc.document_id,
                            text=elem.text,
                            chunk_type="paragraph",
                            parent_context=[section.title],
                            metadata={"section_title": section.title, "document": doc.filename},
                            pages=[elem.page],
                        ))

        print(f"Created {len(chunks)} chunks from {len(doc.sections)} sections")
        return chunks

    def _chunk_section_intelligently(self, section, doc: ParsedDocument, uuid) -> List[DocumentChunk]:
        paragraphs = [
            {"text": elem.text, "page": elem.page}
            for elem in section.elements
            if elem.text.strip()
        ]
        if not paragraphs:
            return []

        total_text = "\n\n".join(p["text"] for p in paragraphs)
        if len(total_text) <= self.max_chars:
            pages = sorted(set(p["page"] for p in paragraphs))
            return [DocumentChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=doc.document_id,
                text=total_text,
                chunk_type="section",
                parent_context=[section.title],
                metadata={
                    "section_title": section.title,
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "document": doc.filename,
                    "char_count": len(total_text),
                },
                pages=pages,
            )]

        return self._split_at_paragraph_boundaries(paragraphs, section, doc, uuid)

    def _split_at_paragraph_boundaries(self, paragraphs, section, doc, uuid) -> List[DocumentChunk]:
        chunks = []
        current_texts: List[str] = []
        current_pages: set = set()
        current_size = 0

        for para in paragraphs:
            para_size = len(para["text"])

            if para_size > self.max_chars:
                if current_texts:
                    chunks.append(self._create_chunk(
                        "\n\n".join(current_texts), sorted(current_pages),
                        section, doc, len(chunks), uuid,
                    ))
                    current_texts, current_pages, current_size = [], set(), 0
                for sent in self._split_at_sentences(para["text"], self.max_chars):
                    chunks.append(self._create_chunk(
                        sent, [para["page"]], section, doc, len(chunks), uuid,
                    ))
                continue

            if current_size + para_size > self.max_chars and current_texts:
                chunks.append(self._create_chunk(
                    "\n\n".join(current_texts), sorted(current_pages),
                    section, doc, len(chunks), uuid,
                ))
                current_texts, current_pages, current_size = [], set(), 0

            current_texts.append(para["text"])
            current_pages.add(para["page"])
            current_size += para_size + 2

        if current_texts:
            chunks.append(self._create_chunk(
                "\n\n".join(current_texts), sorted(current_pages),
                section, doc, len(chunks), uuid,
            ))

        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def _split_at_sentences(self, text: str, max_size: int) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current: List[str] = []
        current_size = 0

        for sentence in sentences:
            sz = len(sentence)
            if sz > max_size:
                if current:
                    chunks.append(" ".join(current))
                    current, current_size = [], 0
                chunks.append(sentence)
                continue
            if current_size + sz > max_size and current:
                chunks.append(" ".join(current))
                current, current_size = [], 0
            current.append(sentence)
            current_size += sz + 1

        if current:
            chunks.append(" ".join(current))

        return chunks or [text]

    def _create_chunk(
        self, text: str, pages: List[int], section,
        doc: ParsedDocument, chunk_index: int, uuid,
    ) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=str(uuid.uuid4()),
            document_id=doc.document_id,
            text=text,
            chunk_type="section",
            parent_context=[section.title],
            metadata={
                "section_title": section.title,
                "chunk_index": chunk_index,
                "document": doc.filename,
                "char_count": len(text),
                "section_level": section.level,
                "chunk_pages": pages,   # stored as "chunk_pages" to match search() fix
            },
            pages=pages,
        )

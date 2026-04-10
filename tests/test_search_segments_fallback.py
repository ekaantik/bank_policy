"""
Regression test: search_segments() fallback reconstruction uses raw_sid, not sid.

Before the fix, the fallback branch inside search_segments() referenced the
name `sid`, which is only defined in diff_and_update() — causing a NameError
every time a Chroma hit could not be found in the in-memory segment manifest.

This test exercises that exact code path:
  - One Chroma hit whose segment_id is NOT in the manifest (forces fallback).
  - Asserts the returned SegmentSearchResult has the correct segment_id.
"""
import pytest
from unittest.mock import MagicMock, patch

from app.service.policy_registry import PolicyRegistry
from app.common.schemas import PolicySegment


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_registry() -> PolicyRegistry:
    """Return a PolicyRegistry with all I/O and embedding mocked out."""
    with patch("app.service.policy_registry.chromadb.PersistentClient"), \
         patch("app.service.policy_registry._VECTORDB_ROOT"), \
         patch("app.service.policy_registry._POLICIES_ROOT"), \
         patch("app.service.policy_registry._ST_AVAILABLE", False):
        reg = PolicyRegistry.__new__(PolicyRegistry)
        reg.embedding_model_name = "all-MiniLM-L6-v2"
        reg.mistral_config = None
        reg._chroma = MagicMock()
        reg._collection = MagicMock()
    return reg


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestSearchSegmentsFallback:
    """
    Guards the undefined-name bug in the search_segments() fallback branch.

    The bug: `segment_id=sid` — `sid` is not in scope inside search_segments.
    The fix: `segment_id=raw_sid`.
    """

    def _build_registry_with_model(self) -> PolicyRegistry:
        reg = _make_registry()
        # encode() must return an object with .tolist() — the production code calls
        # `.tolist()` on the numpy array returned by SentenceTransformer.encode().
        mock_model = MagicMock()
        mock_vec = MagicMock()
        mock_vec.tolist.return_value = [0.1] * 384   # fake 384-dim embedding
        mock_model.encode.return_value = mock_vec
        reg._model = mock_model
        return reg

    def test_fallback_uses_raw_sid_not_undefined_sid(self):
        """
        When a Chroma search hit has no matching entry in the segment manifest,
        the fallback PolicySegment must be constructed with the correct
        `raw_sid` value — no NameError should be raised.
        """
        reg = self._build_registry_with_model()

        # The Chroma hit contains a raw segment_id in its metadata.
        # This segment does NOT appear in the manifest returned by get_segments(),
        # which forces the fallback branch.
        orphan_raw_sid = "aabbccdd11223344"   # 16-hex chars, valid format
        scoped_cid     = f"pol1:ver1_truncated:{ orphan_raw_sid}"

        raw_chroma_response = {
            "documents": [["All data must be encrypted."]],
            "distances": [[0.12]],
            "metadatas": [[{
                "policy_id":    "pol1",
                "version_id":   "ver1" * 4,
                "segment_id":   orphan_raw_sid,     # raw, pre-scoping id
                "segment_type": "clause",
                "clause_path":  "5.1",
                "title":        "Encryption",
                "active":       "true",
            }]],
            "ids": [[scoped_cid]],
        }

        with patch.object(reg._collection, "count", return_value=5), \
             patch.object(reg._collection, "query", return_value=raw_chroma_response), \
             patch.object(reg, "get_segments", return_value=[]):  # empty manifest → forces fallback
            # Before the fix this raised: NameError: name 'sid' is not defined
            results = reg.search_segments(
                policy_id="pol1",
                version_id="ver1" * 4,
                query="encryption",
                n_results=5,
            )

        assert len(results) == 1, "Should return exactly one reconstructed result"
        result = results[0]
        assert result.segment.segment_id == orphan_raw_sid, (
            f"Fallback segment_id must equal raw_sid from metadata, "
            f"got {result.segment.segment_id!r}"
        )
        assert result.segment.policy_id == "pol1"
        assert result.segment.version_id == "ver1" * 4
        assert result.segment.text == "All data must be encrypted."
        assert result.rank == 1

    def test_fallback_similarity_score_is_correct(self):
        """
        Similarity score should be ``1 - distance`` clamped to [0, 1].
        A cosine distance of 0.12 → similarity of 0.88.
        """
        reg = self._build_registry_with_model()

        raw_sid = "deadbeef00000001"
        raw_chroma_response = {
            "documents": [["Some clause text."]],
            "distances": [[0.12]],
            "metadatas": [[{
                "policy_id":    "p",
                "version_id":   "v",
                "segment_id":   raw_sid,
                "segment_type": "sub_clause",
                "clause_path":  "2.3",
                "title":        "Sub Clause",
                "active":       "true",
            }]],
            "ids": [["p:v:deadbeef00000001"]],
        }

        with patch.object(reg._collection, "count", return_value=1), \
             patch.object(reg._collection, "query", return_value=raw_chroma_response), \
             patch.object(reg, "get_segments", return_value=[]):
            results = reg.search_segments("p", "v", "clause")

        assert results[0].similarity_score == round(1.0 - 0.12, 4)

    def test_manifest_hit_returns_full_segment(self):
        """
        When the manifest DOES contain the segment, the full PolicySegment
        object (not the reconstructed one) must be returned.
        """
        from app.models.clause_segmenter import _compute_segment_id
        from app.models.document_processor import normalize_text

        reg = self._build_registry_with_model()

        text = "All data must be encrypted using AES-256."
        nt   = normalize_text(text)
        sid  = _compute_segment_id("5.1", nt)

        full_seg = PolicySegment(
            segment_id=sid,
            policy_id="pol1",
            version_id="v1",
            segment_type="clause",
            clause_path="5.1",
            title="Encryption",
            text=text,
            normalized_text=nt,
            modality="mandatory",
            is_scorable=True,
            is_requirement=True,
        )

        raw_chroma_response = {
            "documents": [[text]],
            "distances": [[0.05]],
            "metadatas": [[{
                "policy_id":    "pol1",
                "version_id":   "v1",
                "segment_id":   sid,
                "segment_type": "clause",
                "clause_path":  "5.1",
                "title":        "Encryption",
                "active":       "true",
            }]],
            "ids": [[f"pol1:v1_truncated_:{sid}"]],
        }

        with patch.object(reg._collection, "count", return_value=1), \
             patch.object(reg._collection, "query", return_value=raw_chroma_response), \
             patch.object(reg, "get_segments", return_value=[full_seg]):
            results = reg.search_segments("pol1", "v1", "encryption")

        assert len(results) == 1
        assert results[0].segment is full_seg, \
            "Manifest hit should return the original PolicySegment object"
        assert results[0].segment.is_scorable is True

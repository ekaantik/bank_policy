"""
Version diff / incremental re-embedding tests.

Validates that:
  - Same SHA-256 → version reused, no re-embed
  - diff_and_update correctly identifies unchanged / changed / added / removed
  - Removed segments in old version are NOT embedded for new version
  - Chroma document IDs are scoped so two policies with identical clause text
    do NOT overwrite each other's records
"""
import hashlib
import pytest
from unittest.mock import MagicMock, patch, call
from app.service.policy_registry import _chroma_doc_id
from app.models.clause_segmenter import _compute_segment_id
from app.common.schemas import PolicySegment


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_segment(clause_path: str, text: str, policy_id: str = "p1", version_id: str = "v1") -> PolicySegment:
    from app.models.document_processor import normalize_text
    nt = normalize_text(text)
    sid = _compute_segment_id(clause_path, nt)
    return PolicySegment(
        segment_id=sid,
        policy_id=policy_id,
        version_id=version_id,
        segment_type="clause",
        clause_path=clause_path,
        title=f"Clause {clause_path}",
        text=text,
        normalized_text=nt,
        modality="mandatory",
        is_scorable=True,
        is_requirement=True,
    )


# ── _chroma_doc_id ────────────────────────────────────────────────────────────

class TestChromaDocId:
    """Verifies the scoped ID format that prevents cross-policy collisions."""

    def test_format_is_scoped(self):
        # version_id is exactly 16 hex chars so [:16] is the full string
        cid = _chroma_doc_id("bank_policy", "abc123def4560123", "seg0001")
        assert cid == "bank_policy:abc123def4560123:seg0001"

    def test_same_segment_different_policies_different_cid(self):
        seg_id = "deadbeef00000000"
        cid_a = _chroma_doc_id("policy_a", "ver1" * 8, seg_id)
        cid_b = _chroma_doc_id("policy_b", "ver1" * 8, seg_id)
        assert cid_a != cid_b, (
            "Two different policies with the same clause text must get different Chroma IDs"
        )

    def test_same_segment_different_versions_different_cid(self):
        seg_id = "deadbeef00000000"
        policy = "bank_policy"
        cid_v1 = _chroma_doc_id(policy, "v1" + "0" * 30, seg_id)
        cid_v2 = _chroma_doc_id(policy, "v2" + "0" * 30, seg_id)
        assert cid_v1 != cid_v2, (
            "Same segment in two different versions must get different Chroma IDs"
        )

    def test_version_id_truncated_to_16(self):
        long_version = "a" * 64   # full SHA-256
        cid = _chroma_doc_id("p", long_version, "s")
        # version part between the two colons should be 16 chars
        parts = cid.split(":")
        assert len(parts[1]) == 16


# ── diff_and_update ───────────────────────────────────────────────────────────

class TestDiffAndUpdate:
    """
    Tests the incremental re-embedding logic without touching the filesystem
    or a real Chroma instance.
    """

    def _make_registry(self):
        """Return a PolicyRegistry with all I/O mocked out."""
        from app.service.policy_registry import PolicyRegistry
        with patch("app.service.policy_registry.chromadb.PersistentClient"), \
             patch("app.service.policy_registry._VECTORDB_ROOT"), \
             patch("app.service.policy_registry._POLICIES_ROOT"), \
             patch("app.service.policy_registry._ST_AVAILABLE", False):
            reg = PolicyRegistry.__new__(PolicyRegistry)
            reg.embedding_model_name = "all-MiniLM-L6-v2"
            reg.mistral_config = None
            reg._model = None
            reg._chroma = MagicMock()
            reg._collection = MagicMock()
        return reg

    def test_unchanged_segments_are_not_re_embedded(self):
        reg = self._make_registry()
        seg = _make_segment("5", "The vendor must use AES-256.")

        old_manifest = {"segments": [seg.model_dump(mode="json")]}
        new_segments = [seg]   # identical

        with patch("app.service.policy_registry._read_json", return_value=old_manifest), \
             patch.object(reg, "_embed_segments") as mock_embed:
            stats = reg.diff_and_update("p1", "old_ver", "new_ver", new_segments)

        mock_embed.assert_not_called(), "Unchanged segments must NOT be re-embedded"
        assert stats["unchanged"] == 1
        assert stats["changed"] == 0
        assert stats["added"] == 0

    def test_changed_text_triggers_re_embed(self):
        reg = self._make_registry()
        old_seg = _make_segment("5", "The vendor must use AES-256.")
        # Same clause_path but different text → different segment_id
        new_seg = _make_segment("5", "The vendor shall use AES-256 and TLS 1.3.")

        old_manifest = {"segments": [old_seg.model_dump(mode="json")]}
        new_segments = [new_seg]

        with patch("app.service.policy_registry._read_json", return_value=old_manifest), \
             patch.object(reg, "_embed_segments") as mock_embed:
            stats = reg.diff_and_update("p1", "old_ver", "new_ver", new_segments)

        mock_embed.assert_called_once()
        assert stats["added"] == 1     # new segment_id → counted as added
        assert stats["removed"] == 1   # old segment_id no longer present

    def test_removed_segments_marked_inactive(self):
        reg = self._make_registry()
        old_seg = _make_segment("6", "Old clause that will be removed.")
        # New version has nothing at all

        old_manifest = {"segments": [old_seg.model_dump(mode="json")]}
        new_segments: list = []

        with patch("app.service.policy_registry._read_json", return_value=old_manifest), \
             patch.object(reg, "_embed_segments"):
            stats = reg.diff_and_update("p1", "old_ver_id_123456789", "new_ver", new_segments)

        # _collection.update should be called with the scoped old Chroma ID
        update_calls = reg._collection.update.call_args_list
        # At least one update should set active="false"
        assert any(
            kw.get("metadatas", [{}])[0].get("active") == "false"
            for _, kw in (c for c in update_calls)
        ) or any(
            args[1] == [{"active": "false"}]
            for c in update_calls
            for args in [c[0]] if len(c[0]) >= 2
        ), "Removed segment must be marked active=false in Chroma"

        assert stats["removed"] == 1
        assert stats["unchanged"] == 0

    def test_new_segment_added(self):
        reg = self._make_registry()
        new_seg = _make_segment("7", "The vendor must implement MFA.")

        old_manifest = {"segments": []}   # no previous segments
        new_segments = [new_seg]

        with patch("app.service.policy_registry._read_json", return_value=old_manifest), \
             patch.object(reg, "_embed_segments") as mock_embed:
            stats = reg.diff_and_update("p1", "old_ver", "new_ver", new_segments)

        mock_embed.assert_called_once_with([new_seg], "p1", "new_ver")
        assert stats["added"] == 1
        assert stats["unchanged"] == 0
        assert stats["removed"] == 0


# ── Version reuse (same SHA-256) ──────────────────────────────────────────────

class TestVersionReuse:
    """
    Verifies that register_version returns early with reused=True when the
    same file hash already exists, without invoking parse/segment/embed again.
    """

    def test_same_file_returns_reused_true(self):
        """
        This is a lightweight structural test — it patches the registry's internal
        helpers to avoid hitting disk/Chroma but verifies the reuse branch is taken.
        """
        from app.service.policy_registry import PolicyRegistry, _version_path

        # Build minimal version record that looks "ready"
        from app.common.schemas import PolicyVersion
        from datetime import datetime
        pdf_bytes = b"fake pdf content for hashing"
        version_id = hashlib.sha256(pdf_bytes).hexdigest()

        existing_version = PolicyVersion(
            version_id=version_id,
            policy_id="bank",
            filename="bank_policy.pdf",
            status="ready",
            reused=False,
        )

        with patch("app.service.policy_registry.chromadb.PersistentClient"), \
             patch("app.service.policy_registry._ST_AVAILABLE", False), \
             patch("app.service.policy_registry._read_json") as mock_read, \
             patch("app.service.policy_registry._write_json"), \
             patch("app.service.policy_registry._version_path") as mock_vpath_fn:

            # vpath.is_file() must return True so the reuse branch is taken.
            # Without this, the real filesystem check fails (file doesn't exist),
            # the code falls through to the new-version branch, and parse fails.
            mock_vpath_fn.return_value.is_file.return_value = True

            # First call (get_policy check) → policy exists;
            # second call (_read_json(vpath)) → existing version record.
            mock_read.side_effect = [
                {"policy_id": "bank", "name": "Bank", "owner_type": "bank",
                 "versions": [version_id], "latest_version_id": version_id,
                 "metadata": {}, "created_at": datetime.now().isoformat(),
                 "updated_at": datetime.now().isoformat()},
                existing_version.model_dump(mode="json"),   # version file exists
            ]

            reg = PolicyRegistry.__new__(PolicyRegistry)
            reg._model = None
            reg._chroma = MagicMock()
            reg._collection = MagicMock()
            reg.embedding_model_name = "all-MiniLM-L6-v2"
            reg.mistral_config = None

            result = reg.register_version("bank", pdf_bytes, "bank_policy.pdf")

        assert result.reused is True, "Same SHA-256 must return reused=True"
        assert result.version_id == version_id

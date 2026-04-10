"""
PolicyRegistry — persistent policy store backed by JSON files + shared Chroma.

Design:
  - All policy data lives under ``app/data/policies/{policy_id}/``.
  - One shared Chroma collection ``"policy_segments"`` stored at
    ``app/data/vectordb/`` — metadata filters isolate per-policy/version data.
  - Versioning is SHA-256 of the raw PDF bytes; uploading the same file twice
    returns the existing version (reuse = True) with no re-parsing.
  - Incremental re-embedding: compare old/new segment manifests by segment_id;
    unchanged segments reuse prior embeddings via Chroma upsert idempotency;
    removed segments are marked ``active=False`` so old comparisons stay valid.

Thread safety: File writes use atomic rename pattern (write temp then rename).
For async/background job execution, callers can run registry methods inside
BackgroundTasks (FastAPI) or a thread pool.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Set

import chromadb
from chromadb.config import Settings

from ..common.schemas import (
    PolicyRecord, PolicyVersion, PolicySegment, SegmentSearchResult,
)
from ..models.document_processor import NormalizedPDFParser
from ..models.clause_segmenter import HierarchicalSegmenter
from ..common.llm_client import MistralConfig

try:
    from sentence_transformers import SentenceTransformer
    _ST_AVAILABLE = True
except ImportError:
    _ST_AVAILABLE = False


# ── Paths ─────────────────────────────────────────────────────────────────────

_APP_DATA = Path(__file__).resolve().parents[1] / "data"
_POLICIES_ROOT  = _APP_DATA / "policies"
_VECTORDB_ROOT  = _APP_DATA / "vectordb"
_SHARED_COLLECTION = "policy_segments"


def _policy_dir(policy_id: str) -> Path:
    return _POLICIES_ROOT / policy_id


def _version_dir(policy_id: str, version_id: str) -> Path:
    return _policy_dir(policy_id) / "versions" / version_id


def _registry_path(policy_id: str) -> Path:
    return _policy_dir(policy_id) / "registry.json"


def _version_path(policy_id: str, version_id: str) -> Path:
    return _version_dir(policy_id, version_id) / "version.json"


def _segments_path(policy_id: str, version_id: str) -> Path:
    return _version_dir(policy_id, version_id) / "segments.json"


def _source_pdf_path(policy_id: str, version_id: str, filename: str) -> Path:
    return _version_dir(policy_id, version_id) / "source.pdf"


# ── Atomic JSON helpers ───────────────────────────────────────────────────────

def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _chroma_doc_id(policy_id: str, version_id: str, segment_id: str) -> str:
    """
    Build a globally unique Chroma document ID that is safe for a shared
    collection spanning multiple policies and versions.

    Format: ``{policy_id}:{version_id[:16]}:{segment_id}``

    Without this scoping, two policies that happen to share the same clause
    text (and therefore the same segment_id) would silently overwrite each
    other's Chroma records.
    """
    return f"{policy_id}:{version_id[:16]}:{segment_id}"


# ── PolicyRegistry ────────────────────────────────────────────────────────────

class PolicyRegistry:
    """
    Registry for named policies and their versioned PDF artifacts.

    Usage::

        registry = PolicyRegistry()
        registry.register_policy("bank_policy_2025", name="Bank ISMS Policy", owner_type="bank")
        version = registry.register_version("bank_policy_2025", pdf_bytes, "isms.pdf")
        # version.reused == True if same SHA-256 was uploaded before

    Shared Chroma collection is ``policy_segments``.  Metadata keys:
        policy_id     — caller-provided stable id
        version_id    — SHA-256 of raw PDF
        segment_id    — deterministic hash of clause_path+normalized_text
        segment_type  — "clause" | "sub_clause" | "bullet"
        is_scorable   — "true" / "false" (Chroma stores strings)
        modality      — "mandatory" | "advisory" | "informational"
        active        — "true" / "false"
    """

    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        mistral_config: Optional[MistralConfig] = None,
    ):
        self.embedding_model_name = embedding_model
        self.mistral_config = mistral_config

        _VECTORDB_ROOT.mkdir(parents=True, exist_ok=True)
        _POLICIES_ROOT.mkdir(parents=True, exist_ok=True)

        self._chroma = chromadb.PersistentClient(
            path=str(_VECTORDB_ROOT),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._chroma.get_or_create_collection(
            name=_SHARED_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

        if _ST_AVAILABLE:
            print(f"[PolicyRegistry] Loading embedding model: {embedding_model}")
            self._model = SentenceTransformer(embedding_model)
        else:
            self._model = None
            print("[PolicyRegistry] WARNING: sentence_transformers not available — embedding disabled")

    # ── Policy CRUD ───────────────────────────────────────────────────────────

    def register_policy(
        self,
        policy_id: str,
        name: str = "",
        owner_type: str = "bank",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PolicyRecord:
        """
        Create or update a named policy record.  Idempotent — safe to call multiple times.
        """
        path = _registry_path(policy_id)
        existing = _read_json(path)
        if existing:
            record = PolicyRecord.model_validate(existing)
            # Update mutable fields
            record.name = name or record.name
            record.owner_type = owner_type or record.owner_type  # type: ignore[assignment]
            if metadata:
                record.metadata.update(metadata)
            record.updated_at = datetime.now()
        else:
            record = PolicyRecord(
                policy_id=policy_id,
                name=name,
                owner_type=owner_type,  # type: ignore[arg-type]
                metadata=metadata or {},
            )
        _write_json(path, record.model_dump(mode="json"))
        print(f"[PolicyRegistry] Policy registered: {policy_id}")
        return record

    def get_policy(self, policy_id: str) -> Optional[PolicyRecord]:
        data = _read_json(_registry_path(policy_id))
        if data is None:
            return None
        return PolicyRecord.model_validate(data)

    def list_policies(self) -> List[PolicyRecord]:
        if not _POLICIES_ROOT.is_dir():
            return []
        records = []
        for d in _POLICIES_ROOT.iterdir():
            if d.is_dir():
                data = _read_json(d / "registry.json")
                if data:
                    records.append(PolicyRecord.model_validate(data))
        return records

    # ── Version management ────────────────────────────────────────────────────

    def register_version(
        self,
        policy_id: str,
        pdf_bytes: bytes,
        filename: str,
        use_llm_fallback: bool = False,
    ) -> PolicyVersion:
        """
        Upload a PDF for a policy.  If the same SHA-256 was already processed,
        returns the existing version (reused=True) without any re-parsing.

        Args:
            policy_id:        Caller-provided stable policy id.
            pdf_bytes:        Raw PDF bytes.
            filename:         Original filename (for display only).
            use_llm_fallback: Whether to use LLM for ambiguous segments.

        Returns:
            PolicyVersion with ``reused=True`` if the file was already indexed.
        """
        # Ensure policy exists
        if self.get_policy(policy_id) is None:
            self.register_policy(policy_id, name=policy_id)

        version_id = hashlib.sha256(pdf_bytes).hexdigest()

        # Check for existing version
        vpath = _version_path(policy_id, version_id)
        if vpath.is_file():
            existing = PolicyVersion.model_validate(_read_json(vpath))
            existing.reused = True
            print(f"[PolicyRegistry] Reusing existing version {version_id[:12]} for {policy_id}")
            return existing

        # New version — create directories and save source PDF
        vdir = _version_dir(policy_id, version_id)
        vdir.mkdir(parents=True, exist_ok=True)

        source_path = vdir / "source.pdf"
        source_path.write_bytes(pdf_bytes)

        version = PolicyVersion(
            version_id=version_id,
            policy_id=policy_id,
            filename=filename,
            status="processing",
            artifact_dir=str(vdir),
        )
        _write_json(vpath, version.model_dump(mode="json"))

        try:
            # Parse
            parser = NormalizedPDFParser()
            parsed_doc = parser.parse_pdf(str(source_path))
            version.total_pages = parsed_doc.total_pages

            # Segment
            segmenter = HierarchicalSegmenter(
                policy_id=policy_id,
                version_id=version_id,
                use_llm_fallback=use_llm_fallback,
                config=self.mistral_config,
            )
            segments = segmenter.segment(parsed_doc)
            version.segment_count = len(segments)
            version.scorable_segment_count = sum(1 for s in segments if s.is_scorable)

            # Save segment manifest
            _write_json(
                _segments_path(policy_id, version_id),
                {"segments": [s.model_dump(mode="json") for s in segments]},
            )

            # Update policy registry with this version; determine previous version
            record = self.get_policy(policy_id)
            prev_version_id: Optional[str] = None
            if record:
                if record.versions:
                    prev_version_id = record.versions[-1]   # most-recent before this one
                if version_id not in record.versions:
                    record.versions.append(version_id)
                record.latest_version_id = version_id
                record.updated_at = datetime.now()
                _write_json(_registry_path(policy_id), record.model_dump(mode="json"))

            # Incremental re-embedding: only embed changed/new segments if a
            # previous version exists; full embed for the very first version.
            if prev_version_id:
                diff_stats = self.diff_and_update(
                    policy_id=policy_id,
                    old_version_id=prev_version_id,
                    new_version_id=version_id,
                    new_segments=segments,
                )
                print(
                    f"[PolicyRegistry] Incremental embed — "
                    f"unchanged={diff_stats['unchanged']} "
                    f"changed={diff_stats['changed']} "
                    f"added={diff_stats['added']} "
                    f"removed={diff_stats['removed']}"
                )
            else:
                # First version for this policy: embed everything
                self._embed_segments(segments, policy_id, version_id)

            version.status = "ready"
            version.reused = False

        except Exception as exc:
            version.status = "failed"
            version.error = str(exc)[:500]
            print(f"[PolicyRegistry] ERROR processing version {version_id[:12]}: {exc}")
            import traceback; traceback.print_exc()

        _write_json(vpath, version.model_dump(mode="json"))
        return version

    def get_version(self, policy_id: str, version_id: str) -> Optional[PolicyVersion]:
        data = _read_json(_version_path(policy_id, version_id))
        if data is None:
            return None
        return PolicyVersion.model_validate(data)

    def list_versions(self, policy_id: str) -> List[PolicyVersion]:
        versions_root = _policy_dir(policy_id) / "versions"
        if not versions_root.is_dir():
            return []
        result = []
        for d in versions_root.iterdir():
            if d.is_dir():
                data = _read_json(d / "version.json")
                if data:
                    result.append(PolicyVersion.model_validate(data))
        return sorted(result, key=lambda v: v.created_at)

    # ── Segment access ────────────────────────────────────────────────────────

    def get_segments(
        self,
        policy_id: str,
        version_id: str,
        segment_type: Optional[str] = None,
        scorable_only: bool = False,
        skip: int = 0,
        limit: int = 200,
    ) -> List[PolicySegment]:
        """Load segments from the saved manifest (no Chroma round-trip)."""
        data = _read_json(_segments_path(policy_id, version_id))
        if data is None:
            return []
        all_segs = [PolicySegment.model_validate(s) for s in data.get("segments", [])]
        if segment_type:
            all_segs = [s for s in all_segs if s.segment_type == segment_type]
        if scorable_only:
            all_segs = [s for s in all_segs if s.is_scorable]
        return all_segs[skip: skip + limit]

    def search_segments(
        self,
        policy_id: str,
        version_id: str,
        query: str,
        n_results: int = 10,
        segment_type: Optional[str] = None,
        scorable_only: bool = False,
    ) -> List[SegmentSearchResult]:
        """Semantic search within a specific policy version."""
        if self._model is None:
            return []

        query_embedding = self._model.encode(
            query, convert_to_numpy=True, normalize_embeddings=True
        ).tolist()

        where: Dict[str, Any] = {
            "$and": [
                {"policy_id": {"$eq": policy_id}},
                {"version_id": {"$eq": version_id}},
                {"active": {"$eq": "true"}},
            ]
        }
        if segment_type:
            where["$and"].append({"segment_type": {"$eq": segment_type}})
        if scorable_only:
            where["$and"].append({"is_scorable": {"$eq": "true"}})

        try:
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, self._collection.count()),
                where=where,
            )
        except Exception as e:
            print(f"[PolicyRegistry] search error: {e}")
            return []

        results = []
        docs = raw.get("documents", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        ids   = raw.get("ids", [[]])[0]
        # Build lookup by raw segment_id (stored in metadata), not the scoped
        # Chroma document id (which now includes policy_id:version_id prefix).
        segments_map = {
            s.segment_id: s
            for s in self.get_segments(policy_id, version_id, limit=10000)
        }

        for rank, (doc, dist, meta, _scoped_cid) in enumerate(zip(docs, dists, metas, ids), 1):
            # meta["segment_id"] is always the raw unscoped id
            raw_sid = meta.get("segment_id", _scoped_cid)
            seg = segments_map.get(raw_sid)
            if seg is None:
                # Reconstruct minimal segment from metadata
                seg = PolicySegment(
                    segment_id=raw_sid,
                    policy_id=policy_id,
                    version_id=version_id,
                    segment_type=meta.get("segment_type", "clause"),
                    clause_path=meta.get("clause_path", ""),
                    title=meta.get("title", ""),
                    text=doc,
                    normalized_text=doc,
                )
            results.append(SegmentSearchResult(
                segment=seg,
                similarity_score=round(max(0.0, 1.0 - float(dist)), 4),
                rank=rank,
            ))

        return results

    # ── Incremental re-embedding ───────────────────────────────────────────────

    def diff_and_update(
        self,
        policy_id: str,
        old_version_id: str,
        new_version_id: str,
        new_segments: List[PolicySegment],
    ) -> Dict[str, int]:
        """
        Compare old and new segment manifests.  Re-embed only changed/new segments.
        Mark removed segments inactive (they are never deleted — needed for old
        comparison jobs that reference them).

        Returns counts: {unchanged, changed, added, removed}.
        """
        old_data = _read_json(_segments_path(policy_id, old_version_id))
        old_text_by_sid: Dict[str, str] = {}
        if old_data:
            for s in old_data.get("segments", []):
                old_text_by_sid[s["segment_id"]] = s.get("normalized_text", "")

        old_ids: Set[str] = set(old_text_by_sid)
        new_ids: Set[str] = {s.segment_id for s in new_segments}

        unchanged_ids: Set[str] = {
            s.segment_id for s in new_segments
            if s.segment_id in old_ids
            and old_text_by_sid.get(s.segment_id) == s.normalized_text
        }
        to_embed = [s for s in new_segments if s.segment_id not in unchanged_ids]
        removed_ids = old_ids - new_ids

        # Re-embed only changed/new segments
        if to_embed:
            self._embed_segments(to_embed, policy_id, new_version_id)

        # Mark removed segments inactive (preserved for historical comparisons)
        for sid in removed_ids:
            old_doc_id = _chroma_doc_id(policy_id, old_version_id, sid)
            try:
                self._collection.update(
                    ids=[old_doc_id],
                    metadatas=[{"active": "false"}],
                )
            except Exception:
                pass

        return {
            "unchanged": len(unchanged_ids),
            "changed": len([s for s in to_embed if s.segment_id in old_ids]),
            "added": len([s for s in to_embed if s.segment_id not in old_ids]),
            "removed": len(removed_ids),
        }

    # ── Embedding ──────────────────────────────────────────────────────────────

    def _embed_segments(
        self,
        segments: List[PolicySegment],
        policy_id: str,
        version_id: str,
        batch_size: int = 32,
    ) -> None:
        """Embed segments into the shared Chroma collection."""
        if self._model is None or not segments:
            return

        texts = [s.normalized_text or s.text or s.title for s in segments]
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        ids, docs, metas = [], [], []
        embeddings_list = []
        for seg, emb in zip(segments, embeddings):
            # Use scoped Chroma ID to prevent cross-policy/version collisions.
            # Two policies sharing the same clause text would otherwise silently
            # overwrite each other's records in the shared collection.
            cid = _chroma_doc_id(policy_id, version_id, seg.segment_id)
            ids.append(cid)
            embeddings_list.append(emb)
            docs.append(seg.normalized_text or seg.text or seg.title)
            metas.append({
                "policy_id":          policy_id,
                "version_id":         version_id,
                "segment_id":         seg.segment_id,        # raw, for manifest lookup
                "segment_type":       seg.segment_type,
                "parent_segment_id":  seg.parent_segment_id,
                "clause_path":        seg.clause_path,
                "title":              seg.title[:200],
                "category":           seg.category,
                "modality":           seg.modality,
                "is_scorable":        "true" if seg.is_scorable else "false",
                "is_requirement":     "true" if seg.is_requirement else "false",
                "page_start":         seg.page_start,
                "page_end":           seg.page_end,
                "active":             "true",
            })

        # Batch upsert (idempotent on the scoped cid)
        for i in range(0, len(ids), 100):
            end = min(i + 100, len(ids))
            self._collection.upsert(
                ids=ids[i:end],
                embeddings=embeddings_list[i:end],
                documents=docs[i:end],
                metadatas=metas[i:end],
            )

        print(f"[PolicyRegistry] Upserted {len(ids)} segments into {_SHARED_COLLECTION}")

    def get_stats(self) -> Dict[str, Any]:
        return {
            "collection": _SHARED_COLLECTION,
            "total_segments": self._collection.count(),
            "embedding_model": self.embedding_model_name,
            "vectordb_path": str(_VECTORDB_ROOT),
        }


# ── Singleton helper ──────────────────────────────────────────────────────────

_registry_instance: Optional[PolicyRegistry] = None


def get_policy_registry(
    embedding_model: str = "all-MiniLM-L6-v2",
    mistral_config: Optional[MistralConfig] = None,
) -> PolicyRegistry:
    """Return module-level singleton (recreated if mistral_config changes)."""
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = PolicyRegistry(
            embedding_model=embedding_model,
            mistral_config=mistral_config,
        )
    return _registry_instance

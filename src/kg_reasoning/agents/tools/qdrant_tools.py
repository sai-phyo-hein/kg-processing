"""Qdrant tools for multi-agent reasoning system.

Provides LangChain tools for querying Qdrant registries to get canonical entities,
predicates, and community metadata.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from kg_extractor.utils.model_setup import (
    OPENAI_EMBEDDING_MODEL,
    EVIDENCE_EMBEDDING_MODEL,
    EVIDENCE_VECTOR_DIM,
    get_embedding_client,
)
from kg_extractor.utils.sparse_vectors import compute_query_sparse
from langchain_core.tools import tool
from qdrant_client import QdrantClient

load_dotenv()


class QdrantToolsManager:
    """Manager for Qdrant tools with shared client and configuration."""

    def __init__(
        self,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
    ):
        """Initialize Qdrant tools manager.

        Args:
            qdrant_url: Qdrant server URL
            qdrant_api_key: Qdrant API key
        """
        self.qdrant_url = qdrant_url or os.getenv("QDRANT_URL")
        self.qdrant_api_key = qdrant_api_key or os.getenv("QDRANT_API_KEY")

        # Initialize client
        self.client = QdrantClient(
            url=self.qdrant_url,
            api_key=self.qdrant_api_key,
        )

        # Load registry specs from JSON files
        project_root = Path(__file__).parent.parent.parent.parent.parent
        self.registry_info_dir = project_root / "registry_info"
        self._registry_specs = self._load_registry_specs()

    def _load_registry_specs(self) -> Dict[str, Dict[str, Any]]:
        """Load collection names and vector names from registry_info JSON files.

        Returns:
            Dict mapping registry key to its spec (collection_name, vector_names).
        """
        specs = {}
        for registry_key in ("entity_registry", "predicate_registry", "metadata_registry", "label_registry", "evidence_registry"):
            spec_file = self.registry_info_dir / f"{registry_key}.json"
            with open(spec_file) as f:
                data = json.load(f)
            vector_names = [
                data[key]
                for key in ("vector_name", "vector_name_en", "vector_name_th")
                if data.get(key)
            ]
            specs[registry_key] = {
                "collection_name": data["collection_name"],
                "vector_names": vector_names,
            }
        return specs

    def _get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for texts using the configured EMBEDDING_PROVIDER."""
        try:
            client = get_embedding_client()
            response = client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Warning: Failed to get embeddings: {e}")
            import random
            return [[random.random() for _ in range(1536)] for _ in texts]

    def _get_evidence_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Embed texts with text-embedding-3-large at EVIDENCE_VECTOR_DIM dimensions.

        Uses a separate model from entity/predicate embeddings because the evidence
        collection stores 3072-dim vectors (vs 1536 for entities/predicates).
        """
        try:
            client = get_embedding_client()
            texts = [t if t.strip() else " " for t in texts]
            response = client.embeddings.create(
                model=EVIDENCE_EMBEDDING_MODEL,
                input=texts,
                dimensions=EVIDENCE_VECTOR_DIM,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"Warning: Failed to get evidence embeddings: {e}")
            return [[0.0] * EVIDENCE_VECTOR_DIM for _ in texts]

    def _query_registry_parallel(
        self,
        registry_key: str,
        names: List[str],
        limit: int,
        threshold: float,
        embeddings: List[List[float]],
    ) -> List[Dict[str, Any]]:
        """Parallel canonical ID lookup shared by entity and predicate methods.

        Submits all (name, embedding, vector_name) Qdrant queries concurrently,
        then deduplicates per canonical_id keeping the best score.
        """
        spec = self._registry_specs[registry_key]
        collection = spec["collection_name"]
        populated = [v for v in spec["vector_names"] if v.endswith(("_en", "_th"))]

        # Build all query tasks upfront
        tasks: List[tuple] = []  # (name, embedding, vector_name)
        for name, embedding in zip(names, embeddings):
            for vector_name in populated:
                tasks.append((name, embedding, vector_name))

        def _run_query(task: tuple) -> List[tuple]:
            """Execute a single Qdrant query. Returns [(point, query_name)]."""
            name, embedding, vector_name = task
            try:
                search_results = self.client.query_points(
                    collection_name=collection,
                    query=embedding,
                    using=vector_name,
                    limit=limit,
                    with_payload=True,
                )
                return [(point, name) for point in search_results.points if point.score >= threshold]
            except Exception as e:
                print(f"Warning: Failed to query {registry_key} '{name}' via {vector_name}: {e}")
                return []

        # Run all queries concurrently
        all_hits: List[tuple] = []
        max_workers = min(len(tasks), 8) or 1
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for hits in pool.map(_run_query, tasks):
                all_hits.extend(hits)

        # Deduplicate by canonical_id per query name, keeping best score
        # Key: (query_name, canonical_id) → (score, point)
        best: Dict[tuple, tuple] = {}
        for point, query_name in all_hits:
            cid = point.payload.get("canonical_id") or str(point.id)
            key = (query_name, cid)
            if key not in best or point.score > best[key][0]:
                best[key] = (point.score, point)

        results: List[Dict[str, Any]] = []
        for (query_name, cid), (score, point) in best.items():
            results.append({
                "query": query_name,
                "canonical_id": cid,
                "name": point.payload.get("name"),
                "score": score,
                "metadata": point.payload,
            })

        return results

    def get_canonical_entities(
        self, entity_names: List[str], limit: int = 5, threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Get canonical entity IDs from entity_registry.

        Queries all (entity × vector_name) combinations concurrently.

        Args:
            entity_names: List of entity names to search for
            limit: Maximum number of results per entity
            threshold: Minimum similarity threshold

        Returns:
            List of canonical entities with IDs and metadata
        """
        if not entity_names:
            return []

        embeddings = self._get_embeddings(entity_names)
        return self._query_registry_parallel(
            registry_key="entity_registry",
            names=entity_names,
            limit=limit,
            threshold=threshold,
            embeddings=embeddings,
        )

    def get_canonical_predicates(
        self, predicate_names: List[str], limit: int = 5, threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Get canonical predicate IDs from predicate_registry.

        Queries all (predicate × vector_name) combinations concurrently.

        Args:
            predicate_names: List of predicate names to search for
            limit: Maximum number of results per predicate
            threshold: Minimum similarity threshold

        Returns:
            List of canonical predicates with IDs and metadata
        """
        if not predicate_names:
            return []

        embeddings = self._get_embeddings(predicate_names)
        return self._query_registry_parallel(
            registry_key="predicate_registry",
            names=predicate_names,
            limit=limit,
            threshold=threshold,
            embeddings=embeddings,
        )

    def _get_by_canonical_ids(
        self, registry_key: str, canonical_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Fetch canonical records directly by canonical_id payload filter.

        This is a SEPARATE action from get_canonical_entities/get_canonical_predicates:
        those two embed a RAW name and vector-search the registry, landing on
        whichever canonical point is closest — the raw name itself is never
        guaranteed to be the same string as the canonical record's own name.
        This method instead takes the canonical_id values already produced by
        that search and fetches those exact canonical records by ID, so the
        caller can hold both forms side by side: the raw surface form (from
        the name-search call) and the canonical record fetched here directly
        — together giving an explicit raw -> (linked) -> canonical mapping
        rather than assuming the name-search payload's "name" field alone is
        sufficient.

        No embedding call — this is a payload filter (canonical_id is an
        indexed keyword field on every entity_registry/predicate_registry
        point), not a vector search.

        Args:
            registry_key: "entity_registry" or "predicate_registry"
            canonical_ids: canonical_id values to fetch

        Returns:
            List of {"canonical_id", "name", "metadata"} dicts, one per
            canonical_id found. Missing IDs are simply absent from the
            result (not an error) — callers should check which IDs they
            asked for vs. which came back.
        """
        if not canonical_ids:
            return []

        from qdrant_client.http import models as qm

        spec = self._registry_specs[registry_key]
        collection = spec["collection_name"]

        try:
            scroll_result = self.client.scroll(
                collection_name=collection,
                scroll_filter=qm.Filter(
                    must=[
                        qm.FieldCondition(
                            key="canonical_id",
                            match=qm.MatchAny(any=canonical_ids),
                        )
                    ]
                ),
                limit=len(canonical_ids),
                with_payload=True,
            )
            points = scroll_result[0]
        except Exception as e:
            print(f"Warning: get_by_canonical_ids filter failed on {registry_key}: {e}")
            return []

        results = []
        for point in points:
            payload = point.payload or {}
            results.append({
                "canonical_id": payload.get("canonical_id", ""),
                "name": payload.get("name", ""),
                # name_en: English translation of the canonical name, if
                # the registry payload actually has one — read
                # defensively (falls back to "" rather than duplicating
                # "name") since whether this field exists depends on the
                # live Qdrant schema. Threaded through to preprocessor.py's
                # entity_details/predicate_details and from there into
                # aggregator.py's canonical link lines (see
                # _canonical_link_lines), which render
                # "raw -> (linked) -> canonical [canonical_en]" when
                # translations are present.
                "name_en": payload.get("name_en", ""),
                "metadata": payload,
            })
        return results

    def get_entities_by_canonical_ids(
        self, canonical_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Fetch canonical entity records directly by canonical_id.

        This is the second of the two lookups the preprocessor needs for
        raw -> canonical linkage: get_canonical_entities (name search) gives
        you the canonical_id a raw name resolved to; this method fetches
        that canonical entity's own record (its actual canonical name,
        which can differ in wording from the raw surface form even though
        they're semantically close).
        """
        return self._get_by_canonical_ids("entity_registry", canonical_ids)

    def get_predicates_by_canonical_ids(
        self, canonical_ids: List[str]
    ) -> List[Dict[str, Any]]:
        """Fetch canonical predicate records directly by canonical_id.

        Same purpose as get_entities_by_canonical_ids, for predicates —
        these are the canonical relationship types Neo4j edges use, which
        can differ in wording from the raw extracted predicate phrase.
        """
        return self._get_by_canonical_ids("predicate_registry", canonical_ids)

    def get_community_metadata(
        self, community_ids: Optional[List[str]] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get community metadata from metadata_registry.

        Args:
            community_ids: Optional list of specific community IDs to retrieve
            limit: Maximum number of results to return

        Returns:
            List of community metadata entries
        """
        try:
            spec = self._registry_specs["metadata_registry"]
            if community_ids:
                results = []
                offset = None

                while True:
                    scroll_result = self.client.scroll(
                        collection_name=spec["collection_name"],
                        limit=100,
                        offset=offset,
                        with_payload=True,
                    )

                    for point in scroll_result[0]:
                        community_id = point.payload.get("community_id") or point.payload.get("unique_id")
                        if community_id in community_ids:
                            results.append({
                                "community_id": community_id,
                                "metadata": point.payload,
                            })

                        if len(results) >= limit:
                            return results

                    offset = scroll_result[1]
                    if offset is None:
                        break

                return results
            else:
                results = []
                offset = None

                while len(results) < limit:
                    scroll_result = self.client.scroll(
                        collection_name=spec["collection_name"],
                        limit=min(100, limit - len(results)),
                        offset=offset,
                        with_payload=True,
                    )

                    for point in scroll_result[0]:
                        results.append({
                            "community_id": point.payload.get("community_id") or point.payload.get("unique_id"),
                            "metadata": point.payload,
                        })

                    offset = scroll_result[1]
                    if offset is None:
                        break

                return results

        except Exception as e:
            print(f"Warning: Failed to query metadata registry: {e}")
            return []

    def get_all_community_ids(self) -> List[str]:
        """Get all unique community IDs from metadata_registry.

        Returns:
            List of unique community IDs
        """
        try:
            spec = self._registry_specs["metadata_registry"]
            community_ids = set()
            offset = None

            while True:
                scroll_result = self.client.scroll(
                    collection_name=spec["collection_name"],
                    limit=100,
                    offset=offset,
                    with_payload=True,
                )

                for point in scroll_result[0]:
                    community_id = point.payload.get("community_id") or point.payload.get("unique_id")
                    if community_id:
                        community_ids.add(community_id)

                offset = scroll_result[1]
                if offset is None:
                    break

            return sorted(list(community_ids))

        except Exception as e:
            print(f"Warning: Failed to query all community IDs: {e}")
            return []

    def get_labels_by_group(
        self, label_group: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get labels from label_registry filtered by group.

        Args:
            label_group: The label group to filter by (e.g., "Community", "Person")
            limit: Maximum number of results to return

        Returns:
            List of labels with their metadata
        """
        if not label_group:
            return []

        try:
            spec = self._registry_specs["label_registry"]
            results = []
            offset = None

            while len(results) < limit:
                scroll_result = self.client.scroll(
                    collection_name=spec["collection_name"],
                    scroll_filter={
                        "must": [
                            {
                                "key": "group",
                                "match": {"value": label_group}
                            }
                        ]
                    },
                    limit=min(100, limit - len(results)),
                    offset=offset,
                    with_payload=True,
                )

                for point in scroll_result[0]:
                    results.append({
                        "canonical_id": point.payload.get("canonical_id") or str(point.id),
                        "name": point.payload.get("name"),
                        "group": point.payload.get("group"),
                        "label": point.payload.get("label"),
                        "type": point.payload.get("type"),
                        "metadata": point.payload,
                    })

                offset = scroll_result[1]
                if offset is None:
                    break

            return results

        except Exception as e:
            print(f"Warning: Failed to query labels by group '{label_group}': {e}")
            return []

    def get_entities_by_labels(
        self, label_names: List[str], limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get entities from entity_registry filtered by label.

        Args:
            label_names: List of label names to filter by
            limit: Maximum number of results per label

        Returns:
            List of entities with their metadata
        """
        if not label_names:
            return []

        results = []

        try:
            spec = self._registry_specs["entity_registry"]

            for label_name in label_names:
                offset = None
                label_results = []

                while len(label_results) < limit:
                    scroll_result = self.client.scroll(
                        collection_name=spec["collection_name"],
                        scroll_filter={
                            "must": [
                                {
                                    "key": "label",
                                    "match": {"value": label_name}
                                }
                            ]
                        },
                        limit=min(100, limit - len(label_results)),
                        offset=offset,
                        with_payload=True,
                    )

                    for point in scroll_result[0]:
                        label_results.append({
                            "canonical_id": point.payload.get("canonical_id") or str(point.id),
                            "name": point.payload.get("name"),
                            "label": point.payload.get("label"),
                            "type": point.payload.get("type"),
                            "metadata": point.payload,
                        })

                    offset = scroll_result[1]
                    if offset is None:
                        break

                results.extend(label_results)

        except Exception as e:
            print(f"Warning: Failed to query entities by labels: {e}")

        return results

    def get_evidence_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """Fetch full evidence payloads for specific chunk/point IDs.

        Args:
            chunk_ids: Qdrant point IDs (or chunk_id payload values) to retrieve

        Returns:
            List of evidence records
        """
        if not chunk_ids:
            return []

        spec = self._registry_specs["evidence_registry"]
        collection = spec["collection_name"]

        # Qdrant point IDs may be integers or UUIDs depending on ingestion.
        # Try integer cast first; fall back to passing as-is (UUID strings).
        def _cast_id(cid: str):
            try:
                return int(cid)
            except (ValueError, TypeError):
                return cid

        typed_ids = [_cast_id(cid) for cid in chunk_ids]

        points = []
        try:
            points = self.client.retrieve(
                collection_name=collection,
                ids=typed_ids,
                with_payload=True,
            )
        except Exception as e:
            print(f"Warning: direct retrieve failed for chunk_ids, "
                  f"falling back to payload filter: {e}")

        found_ids = {str(p.id) for p in points}
        missing = [cid for cid in chunk_ids if cid not in found_ids]

        # Fallback: filter by chunk_id payload field only — source_id and
        # source_ref are not indexed and will cause a 400 on most collections.
        if missing:
            try:
                from qdrant_client.http import models as qm

                scroll_result = self.client.scroll(
                    collection_name=collection,
                    scroll_filter=qm.Filter(
                        should=[
                            qm.FieldCondition(
                                key="chunk_id",
                                match=qm.MatchAny(any=missing),
                            )
                        ]
                    ),
                    limit=len(missing) * 2,
                    with_payload=True,
                )
                points.extend(scroll_result[0])
            except Exception as e:
                print(f"Warning: payload filter fallback also failed: {e}")

        results = []
        for point in points:
            payload = point.payload or {}
            chunk_id = (
                payload.get("chunk_id")
                or payload.get("source_id")
                or payload.get("source_ref")
                or str(point.id)
            )
            results.append({
                "chunk_id": chunk_id,
                "point_id": str(point.id),
                "entities": payload.get("entities", []),
                "predicates": payload.get("predicates", []),
                "evidence_quote": payload.get("evidence_quote", ""),
                "evidence_quote_en": payload.get("evidence_quote_en", ""),
                "community_id": payload.get("community_id"),
            })

        return results

    def get_surrounding_chunks(
        self,
        chunk_id: str,
        window: int = 2,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch chunks adjacent to an anchor chunk for discourse continuity.

        IMPORTANT DEPENDENCY: this requires the evidence registry payload to
        carry an ordering field — e.g. `chunk_index` (an integer position
        within its source document) and `source_doc_id` (grouping chunks
        from the same document). If your ingestion pipeline does not yet
        write these fields, this method falls back to returning chunks that
        merely share the same community_id as the anchor, which is a much
        weaker notion of "surrounding" — it's topical proximity, not
        positional proximity. Add chunk_index/source_doc_id to the evidence
        registry payload at ingestion time to get true surrounding-chunk
        behavior.

        Args:
            chunk_id: The anchor chunk's point ID or chunk_id payload value
            window: How many chunks before/after the anchor to include
            limit: Hard cap on total chunks returned

        Returns:
            List of evidence records ordered by chunk_index if available,
            otherwise an unordered same-community fallback set
        """
        anchor = self.get_evidence_by_ids([chunk_id])
        if not anchor:
            return []

        spec = self._registry_specs["evidence_registry"]
        collection = spec["collection_name"]

        # Re-fetch the anchor's raw payload to check for ordering fields —
        # get_evidence_by_ids already slims the payload down.
        try:
            raw_points = self.client.retrieve(
                collection_name=collection, ids=[chunk_id], with_payload=True,
            )
        except Exception:
            raw_points = []

        anchor_payload = raw_points[0].payload if raw_points else {}
        doc_id = anchor_payload.get("source_doc_id")
        chunk_index = anchor_payload.get("chunk_index")

        if doc_id is not None and chunk_index is not None:
            # True positional surrounding-chunk fetch.
            try:
                from qdrant_client.http import models as qm

                scroll_result = self.client.scroll(
                    collection_name=collection,
                    scroll_filter=qm.Filter(
                        must=[
                            qm.FieldCondition(key="source_doc_id", match=qm.MatchValue(value=doc_id)),
                            qm.FieldCondition(
                                key="chunk_index",
                                range=qm.Range(
                                    gte=max(0, chunk_index - window),
                                    lte=chunk_index + window,
                                ),
                            ),
                        ]
                    ),
                    limit=min(limit, window * 2 + 1),
                    with_payload=True,
                )
                points = scroll_result[0]
                points.sort(key=lambda p: p.payload.get("chunk_index", 0))
                return [
                    {
                        "chunk_id": p.payload.get("chunk_id") or str(p.id),
                        "chunk_index": p.payload.get("chunk_index"),
                        "entities": p.payload.get("entities", []),
                        "predicates": p.payload.get("predicates", []),
                        "evidence_quote": p.payload.get("evidence_quote", ""),
                        "evidence_quote_en": p.payload.get("evidence_quote_en", ""),
                        "community_id": p.payload.get("community_id"),
                    }
                    for p in points
                ]
            except Exception as e:
                print(f"Warning: positional surrounding-chunk fetch failed, "
                      f"falling back to community match: {e}")

        # Weak fallback: same-community chunks, unordered. Flag this clearly
        # in the result so callers (and ultimately the synthesizer) know
        # the context isn't a true contiguous passage.
        community_id = anchor[0].get("community_id")
        if not community_id:
            return anchor  # nothing better to return than the anchor itself

        try:
            from qdrant_client.http import models as qm

            scroll_result = self.client.scroll(
                collection_name=collection,
                scroll_filter=qm.Filter(
                    must=[qm.FieldCondition(key="community_id", match=qm.MatchValue(value=community_id))]
                ),
                limit=limit,
                with_payload=True,
            )
            return [
                {
                    "chunk_id": p.payload.get("chunk_id") or str(p.id),
                    "ordering": "approximate_same_community",
                    "entities": p.payload.get("entities", []),
                    "predicates": p.payload.get("predicates", []),
                    "evidence_quote": p.payload.get("evidence_quote", ""),
                    "evidence_quote_en": p.payload.get("evidence_quote_en", ""),
                    "community_id": p.payload.get("community_id"),
                }
                for p in scroll_result[0]
            ]
        except Exception as e:
            print(f"Warning: community-fallback surrounding-chunk fetch failed: {e}")
            return anchor

    def get_all_community_metadata(self) -> List[Dict[str, Any]]:
        """Scroll all points from metadata_registry and return their payloads.

        Used by the preprocessor's LLM-based community resolution step: all
        community metadata records are fetched in one pass and handed to the
        LLM, which decides which ones are relevant to the user's query.  This
        avoids embedding-based search entirely — the metadata_registry vectors
        are not text embeddings and cannot be used for semantic similarity
        against a free-form query.

        Returns:
            List of payload dicts, one per metadata_registry point.
            Each dict contains at minimum ``unique_id`` (the community
            identifier used as the filter key throughout the pipeline).
        """
        try:
            spec = self._registry_specs["metadata_registry"]
            collection = spec["collection_name"]
            results: List[Dict[str, Any]] = []
            offset = None

            while True:
                scroll_result = self.client.scroll(
                    collection_name=collection,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in scroll_result[0]:
                    if point.payload:
                        results.append(point.payload)

                offset = scroll_result[1]
                if offset is None:
                    break

            return results

        except Exception as e:
            print(f"Warning: Failed to scroll metadata_registry: {e}")
            return []

    def get_evidence_by_raw_names(
        self,
        raw_entity_names: Optional[List[str]] = None,
        raw_predicate_names: Optional[List[str]] = None,
        community_ids: Optional[List[str]] = None,
        match_all: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch evidence points by exact keyword match on entities/predicates.

        This is a payload FILTER, not a vector search — no embedding call,
        no LLM, no similarity threshold. entities and predicates are
        keyword-indexed arrays on evidence_registry points (see
        triple_refiner.py's _upsert_evidence_triples: groups[...]["entities"]
        is built from the raw, pre-canonicalization triple text), so any
        raw name the preprocessor already filtered down to in steps 5-6 can
        be matched directly here with zero additional API cost.

        Use this instead of a semantic re-search whenever the preprocessor
        has already identified which raw entity/predicate names are
        relevant — querying evidence_registry by exact name match is both
        cheaper and more precise than re-embedding a query string.

        Args:
            raw_entity_names: Raw extracted entity name strings to match
                against the entities[] keyword array (OR'd together).
            raw_predicate_names: Raw extracted predicate name strings to
                match against the predicates[] keyword array (OR'd together).
            community_ids: Optional community_id filter, ANDed on top.
            match_all: If True, a point must match ALL of the entity/predicate
                names given (AND); if False (default), it must match ANY (OR).
                Use match_all=True for "find evidence mentioning both X and Y".
            limit: Maximum points to return.

        Returns:
            List of evidence records: chunk_id, entities, predicates,
            evidence_quote, evidence_quote_en, community_id.
        """
        from qdrant_client.http import models as qm

        raw_entity_names = raw_entity_names or []
        raw_predicate_names = raw_predicate_names or []

        if not raw_entity_names and not raw_predicate_names:
            return []

        spec = self._registry_specs["evidence_registry"]
        collection = spec["collection_name"]

        name_conditions = []
        if raw_entity_names:
            name_conditions.append(
                qm.FieldCondition(key="entities", match=qm.MatchAny(any=raw_entity_names))
            )
        if raw_predicate_names:
            name_conditions.append(
                qm.FieldCondition(key="predicates", match=qm.MatchAny(any=raw_predicate_names))
            )

        must_conditions = []
        should_conditions = []

        if match_all:
            must_conditions.extend(name_conditions)
        else:
            # Plain `should=[...]` already gives OR semantics in Qdrant —
            # a point matches if it satisfies at least one should condition.
            # No need for the min_should/MinShould wrapper, which is only
            # required for "at least N of M" logic (N > 1).
            should_conditions.extend(name_conditions)

        if community_ids:
            must_conditions.append(
                qm.FieldCondition(key="community_id", match=qm.MatchAny(any=community_ids))
            )

        filter_kwargs: Dict[str, Any] = {}
        if must_conditions:
            filter_kwargs["must"] = must_conditions
        if should_conditions:
            filter_kwargs["should"] = should_conditions

        try:
            scroll_result = self.client.scroll(
                collection_name=collection,
                scroll_filter=qm.Filter(**filter_kwargs),
                limit=limit,
                with_payload=True,
            )
            points = scroll_result[0]
        except Exception as e:
            print(f"Warning: get_evidence_by_raw_names filter failed: {e}")
            return []

        results = []
        for point in points:
            payload = point.payload or {}
            results.append({
                "chunk_id": payload.get("chunk_id") or str(point.id),
                "entities": payload.get("entities", []),
                "predicates": payload.get("predicates", []),
                "evidence_quote": payload.get("evidence_quote", ""),
                "evidence_quote_en": payload.get("evidence_quote_en", ""),
                "community_id": payload.get("community_id"),
            })

        return results

    @staticmethod
    def _sparse_vector_names(spec: Dict[str, Any]) -> Dict[str, str]:
        """Map dense vector suffix ('_en' or '_th') to its sparse vector name.

        Reads ``sparse_vector_name_en`` / ``sparse_vector_name_th`` from the
        spec.  Returns a dict like ``{"_en": "evidence_vector_en", ...}``.
        """
        mapping: Dict[str, str] = {}
        for suffix in ("_en", "_th"):
            key = f"sparse_vector_name{suffix}"
            name = spec.get(key, "")
            if name:
                mapping[suffix] = name
        return mapping

    def search_evidence(
        self, query_texts: List[str], limit: int = 5, threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search evidence registry with hybrid dense + sparse (RRF fusion).

        Language variants (_en, _th) are queried concurrently for each query text.
        Deduplicates across languages by point ID (keeps best score).

        Args:
            query_texts: List of text queries to search for
            limit: Maximum number of results per query
            threshold: Minimum similarity threshold (applied only to
                dense-only results — see "score" below)

        Returns:
            List of matching evidence records with entities, predicates, and
            quotes. Each result's "score" is now ALWAYS a relevance value on
            a comparable [0, 1] scale, regardless of which retrieval path
            produced it:
              - Dense-only results: the real cosine similarity, unchanged.
              - RRF (hybrid dense+sparse fusion) results: min-max normalized
                against that query's own RRF result set, NOT the raw fusion
                score. Qdrant's RRF score is Σ 1/(k + rank) — bounded by rank
                position, not by how similar the result actually is to the
                query — so comparing or adding it directly to a cosine
                similarity (as any downstream consumer naturally would,
                since they're both just floats called "score") silently
                produces meaningless rankings. Normalizing here, once, at
                the source, means every caller of this function gets a
                consistent contract instead of having to know which
                retrieval path fired for which result.
            Each result also carries "raw_score" (the original, unnormalized
            Qdrant score) and "is_rrf" (bool) for debugging/audit — these are
            informational only and should not be used for ranking math.
        """
        from qdrant_client.http import models as qm

        if not query_texts:
            return []

        spec = self._registry_specs["evidence_registry"]
        collection = spec["collection_name"]
        populated = [v for v in spec["vector_names"] if v.endswith(("_en", "_th"))]
        sparse_map = self._sparse_vector_names(spec)
        embeddings = self._get_evidence_embeddings(query_texts)

        def _search_language(args: tuple):
            """Run one (query_text, embedding, dense_name) search.

            Returns (search_result, is_rrf) where is_rrf indicates whether the
            result came from RRF fusion (True) or dense-only fallback (False).
            RRF scores are rank-based and must not be filtered by a cosine
            similarity threshold — only limit controls result count for RRF.
            """
            query_text, embedding, dense_name = args
            suffix = "_en" if dense_name.endswith("_en") else "_th"
            sparse_name = sparse_map.get(suffix, "")

            # ── Attempt 1: Hybrid dense + sparse → RRF fusion ────────
            if sparse_name:
                try:
                    query_sparse = compute_query_sparse(query_text)
                    prefetch: list = [
                        qm.Prefetch(
                            query=embedding,
                            using=dense_name,
                            limit=limit * 4,
                        ),
                    ]
                    if query_sparse["indices"]:
                        prefetch.append(
                            qm.Prefetch(
                                query=qm.SparseVector(
                                    indices=query_sparse["indices"],
                                    values=query_sparse["values"],
                                ),
                                using=sparse_name,
                                limit=limit * 4,
                            )
                        )
                    result = self.client.query_points(
                        collection_name=collection,
                        prefetch=prefetch,
                        query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                        limit=limit,
                        with_payload=True,
                    )
                    return result, True  # is_rrf=True
                except Exception as hybrid_err:
                    # Hybrid failed — fall through to dense-only retry.
                    print(f"[Evidence] Hybrid search failed for '{query_text}' "
                          f"({dense_name}), retrying dense-only: {hybrid_err}")

            # ── Attempt 2: Dense-only ─────────────────────────────────
            # Reached when (a) no sparse name configured, or
            # (b) the hybrid attempt above raised an exception.
            try:
                result = self.client.query_points(
                    collection_name=collection,
                    query=embedding,
                    using=dense_name,
                    limit=limit,
                    with_payload=True,
                )
                return result, False  # is_rrf=False
            except Exception as e:
                print(f"Warning: Evidence search failed for '{query_text}': {e}")
                return None, False

        # Build all (query_text, embedding, dense_name) tasks
        tasks = []
        for query_text, embedding in zip(query_texts, embeddings):
            for dense_name in populated:
                tasks.append((query_text, embedding, dense_name))

        # Run all language searches concurrently
        all_results: List[tuple] = []  # (query_text, search_results, is_rrf)
        max_workers = min(len(tasks), 8) or 1
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for task, (result, is_rrf) in zip(tasks, pool.map(_search_language, tasks)):
                if result is not None:
                    all_results.append((task[0], result, is_rrf))

        # Deduplicate across languages per query text. Track is_rrf alongside
        # each point so downstream normalization (below) knows which scoring
        # regime produced it — RRF fusion scores and dense-only cosine
        # similarities are different kinds of numbers and must never be
        # compared or combined without normalizing first.
        # RRF fusion scores are rank-based (typically 0.01–0.03) and must NOT
        # be compared against the cosine-similarity threshold — doing so drops
        # nearly every result. Dense-only scores are cosine similarities where
        # the threshold is meaningful. Use limit to cap RRF result count instead.
        results_map: Dict[str, Dict[str, Any]] = {}  # query_text -> {seen, points_by_id, is_rrf_by_id}
        for query_text, search_results, is_rrf in all_results:
            if query_text not in results_map:
                results_map[query_text] = {"seen": {}, "points_by_id": {}, "is_rrf_by_id": {}}
            entry = results_map[query_text]

            for point in search_results.points:
                # Skip threshold for RRF — score is rank position, not similarity.
                if not is_rrf and point.score < threshold:
                    continue
                pid = str(point.id)
                if pid not in entry["seen"] or point.score > entry["seen"][pid]:
                    entry["seen"][pid] = point.score
                    entry["points_by_id"][pid] = point
                    entry["is_rrf_by_id"][pid] = is_rrf

        results = []
        for query_text, entry in results_map.items():
            # ---- Normalize RRF scores to a comparable [0, 1] relevance scale ----
            # RRF fusion scores (Σ 1/(k + rank), Qdrant's default k=60) are
            # bounded by rank position, not by query-result similarity — a
            # 0.02 from RRF and a 0.85 from dense-only cosine similarity are
            # NOT the same kind of number and must not be compared or added
            # directly (the original code did exactly that downstream, in
            # aggregator._score_result, which silently assumed every score
            # was a cosine similarity).
            #
            # The correct normalization for a rank-based score within one
            # query's own result set is min-max rescaling against that same
            # set: the top-ranked RRF result becomes 1.0, the lowest becomes
            # 0.0, everything else interpolates. This preserves RRF's actual
            # signal (its ranking) while putting it on the same scale
            # dense-only cosine similarity already uses, so a downstream
            # consumer can compare/combine scores regardless of which
            # retrieval path produced them — WITHOUT pretending RRF's
            # absolute magnitude means anything (it doesn't; only its
            # relative order does).
            rrf_pids = [pid for pid, is_r in entry["is_rrf_by_id"].items() if is_r]
            normalized_score: Dict[str, float] = {}
            if rrf_pids:
                rrf_scores = [entry["seen"][pid] for pid in rrf_pids]
                lo, hi = min(rrf_scores), max(rrf_scores)
                span = hi - lo
                for pid in rrf_pids:
                    raw = entry["seen"][pid]
                    normalized_score[pid] = (raw - lo) / span if span > 0 else 1.0

            for pid, point in entry["points_by_id"].items():
                # chunk_id resolution order:
                # 1. an explicit chunk/source reference in the payload, if the
                #    ingestion pipeline has been updated to store one (e.g. an
                #    S3 key or document ref) — this is the long-term correct field
                # 2. fall back to the Qdrant point ID itself, which is stable
                #    and already unique per evidence record even though it
                #    carries no inherent ordering for "surrounding" chunks
                chunk_id = (
                    point.payload.get("chunk_id")
                    or point.payload.get("source_id")
                    or point.payload.get("source_ref")
                    or pid
                )
                is_rrf = entry["is_rrf_by_id"].get(pid, False)
                results.append({
                    "query": query_text,
                    # "score" is now ALWAYS a comparable [0, 1] relevance
                    # value regardless of retrieval path: dense-only results
                    # keep their real cosine similarity unchanged; RRF
                    # results get their rank-normalized score instead of
                    # their raw, scale-incompatible fusion score.
                    "score": normalized_score[pid] if is_rrf else point.score,
                    # Raw, unnormalized score preserved for debugging/audit —
                    # never used for ranking math, since its scale depends on
                    # is_rrf.
                    "raw_score": point.score,
                    "is_rrf": is_rrf,
                    "chunk_id": chunk_id,
                    "entities": point.payload.get("entities", []),
                    "predicates": point.payload.get("predicates", []),
                    "evidence_quote": point.payload.get("evidence_quote", ""),
                    "evidence_quote_en": point.payload.get("evidence_quote_en", ""),
                    "community_id": point.payload.get("community_id") or point.payload.get("unique_id"),
                })

        return results


# Create global instance for tools
_manager = None


def _get_manager() -> QdrantToolsManager:
    """Get or create global QdrantToolsManager instance."""
    global _manager
    if _manager is None:
        _manager = QdrantToolsManager()
    return _manager


@tool
def get_canonical_entities(entity_names: str, limit: int = 5, threshold: float = 0.7) -> str:
    """Get canonical entity IDs from Qdrant entity_registry.

    Use this tool to find canonical IDs and names for entities mentioned in the user query.
    This helps standardize entity references for graph queries.

    Payload schema:
    - canonical_id (uuid): Unique identifier for the canonical entity
    - name (keyword): Human-readable canonical name of the entity

    Args:
        entity_names: Comma-separated list of entity names to search for
        limit: Maximum number of results per entity (default: 5)
        threshold: Minimum similarity threshold 0-1 (default: 0.7)

    Returns:
        JSON string with canonical entity matches. Each result contains:
        "canonical_id" (uuid) and "name" (keyword) from the payload, plus "score".
    """
    manager = _get_manager()
    names = [name.strip() for name in entity_names.split(",") if name.strip()]
    results = manager.get_canonical_entities(names, limit, threshold)
    return json.dumps(results, indent=2)


@tool
def get_canonical_predicates(
    predicate_names: str, limit: int = 5, threshold: float = 0.7
) -> str:
    """Get canonical predicate IDs from Qdrant predicate_registry.

    Use this tool to find canonical IDs and names for relationships/predicates in the query.
    This helps standardize relationship references for graph queries.

    Payload schema:
    - canonical_id (uuid): Unique identifier for the canonical predicate
    - name (keyword): Human-readable canonical name of the predicate

    Args:
        predicate_names: Comma-separated list of predicate names to search for
        limit: Maximum number of results per predicate (default: 5)
        threshold: Minimum similarity threshold 0-1 (default: 0.7)

    Returns:
        JSON string with canonical predicate matches. Each result contains:
        "canonical_id" (uuid) and "name" (keyword) from the payload, plus "score".
    """
    manager = _get_manager()
    names = [name.strip() for name in predicate_names.split(",") if name.strip()]
    results = manager.get_canonical_predicates(names, limit, threshold)
    return json.dumps(results, indent=2)


@tool
def get_entities_by_canonical_ids(canonical_ids: str) -> str:
    """Fetch canonical entity records directly by canonical_id, from Qdrant entity_registry.

    Use this AFTER get_canonical_entities, not instead of it. get_canonical_entities
    takes raw surface-form names and vector-searches for the closest canonical match —
    the raw name and the canonical record's own name can differ in wording even when
    they refer to the same thing. This tool takes the canonical_id values that search
    already produced and fetches those exact canonical records by ID (a payload filter,
    no embedding call), so you can see the canonical entity's own name explicitly rather
    than relying on the name field returned alongside the search match.

    Args:
        canonical_ids: Comma-separated canonical_id (UUID) values to fetch

    Returns:
        JSON string with one record per found canonical_id: "canonical_id" (uuid)
        and "name" (keyword) from the payload.
    """
    manager = _get_manager()
    ids = [cid.strip() for cid in canonical_ids.split(",") if cid.strip()]
    results = manager.get_entities_by_canonical_ids(ids)
    return json.dumps(results, indent=2)


@tool
def get_predicates_by_canonical_ids(canonical_ids: str) -> str:
    """Fetch canonical predicate records directly by canonical_id, from Qdrant predicate_registry.

    Same purpose as get_entities_by_canonical_ids, for predicates — fetches the
    canonical relationship type's own record by ID, distinct from the name-search
    that produced the canonical_id in the first place.

    Args:
        canonical_ids: Comma-separated canonical_id (UUID) values to fetch

    Returns:
        JSON string with one record per found canonical_id: "canonical_id" (uuid)
        and "name" (keyword) from the payload.
    """
    manager = _get_manager()
    ids = [cid.strip() for cid in canonical_ids.split(",") if cid.strip()]
    results = manager.get_predicates_by_canonical_ids(ids)
    return json.dumps(results, indent=2)


@tool
def get_community_metadata(community_ids: str = "", limit: int = 100) -> str:
    """Get community metadata from Qdrant metadata_registry.

    Use this tool to retrieve information about knowledge graph communities.
    Communities group related entities and can be used to filter graph queries.

    Args:
        community_ids: Comma-separated list of community IDs (empty for all communities)
        limit: Maximum number of results to return (default: 100)

    Returns:
        JSON string with community metadata entries
    """
    manager = _get_manager()
    ids = [cid.strip() for cid in community_ids.split(",") if cid.strip()] if community_ids else None
    results = manager.get_community_metadata(ids, limit)
    return json.dumps(results, indent=2)


@tool
def get_labels_by_group(label_group: str, limit: int = 50) -> str:
    """Get labels from Qdrant label_registry filtered by label group.

    Use this tool when the user query relates to a specific domain/category.
    First identify the label_group from configs/label_group_config.yaml, then use
    this tool to retrieve all labels in that group.

    Payload schema:
    - canonical_id (uuid): Unique identifier for the label
    - name (keyword): Label name
    - group (keyword): Label group (e.g., "Community", "Person", "Activity")
    - label (keyword): Label type
    - type (keyword): Entity type

    Args:
        label_group: The label group to filter by (e.g., "Community", "Person", "Activity")
        limit: Maximum number of results to return (default: 50)

    Returns:
        JSON string with labels matching the specified group
    """
    manager = _get_manager()
    results = manager.get_labels_by_group(label_group, limit)
    return json.dumps(results, indent=2)


@tool
def get_entities_by_labels(label_names: str, limit: int = 50) -> str:
    """Get entities from Qdrant entity_registry filtered by label.

    Use this tool after identifying relevant labels to find entities of those types.
    This helps narrow down entities based on their classification.

    Payload schema:
    - canonical_id (uuid): Unique identifier for the entity
    - name (keyword): Entity name
    - label (keyword): Entity label/type
    - type (keyword): Entity type

    Args:
        label_names: Comma-separated list of label names to filter by
        limit: Maximum number of results per label (default: 50)

    Returns:
        JSON string with entities matching the specified labels
    """
    manager = _get_manager()
    names = [name.strip() for name in label_names.split(",") if name.strip()]
    results = manager.get_entities_by_labels(names, limit)
    return json.dumps(results, indent=2)


@tool
def get_all_community_ids() -> str:
    """Get all unique community IDs from Qdrant metadata_registry.

    Use this tool to retrieve the complete list of available community IDs in the knowledge graph.
    This is useful for understanding what communities exist and for filtering queries by community.

    Returns:
        JSON string with list of all unique community IDs (e.g., ["หมู่ 1_village", "หมู่ 2_village"])
    """
    manager = _get_manager()
    results = manager.get_all_community_ids()
    return json.dumps(results, indent=2)
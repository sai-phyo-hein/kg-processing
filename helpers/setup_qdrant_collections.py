"""Create the Qdrant registry collections from ``registry_info/*.json``.

Safe to run repeatedly: it only creates what is missing and never deletes, recreates
or modifies an existing collection.  Use it for a first-time setup, or to rebuild the
empty collections after they were deleted.  (``danger_reset.py`` only deletes points,
so after that you do not need this script.)

Usage (from the repository root, with QDRANT_URL and QDRANT_API_KEY in ``.env``):

    uv run python helpers/setup_qdrant_collections.py              # create what is missing
    uv run python helpers/setup_qdrant_collections.py --dry-run    # show the plan only
    uv run python helpers/setup_qdrant_collections.py --verify     # compare existing collections
    uv run python helpers/setup_qdrant_collections.py --only ci_entity_registry
    uv run python helpers/setup_qdrant_collections.py --include-metadata

What is derived from the JSON specs: collection name, dense vector names, vector size,
distance, datatype, ``on_disk`` and HNSW settings.

What is NOT in the JSON and is therefore fixed in this file (see ``EXTRAS``):
  * which sparse vectors are really used (only the evidence registry uses any),
  * the payload indexes (the refiner also creates them on every run),
  * ``on_disk_payload`` and on-disk sparse indexes (assumed; they do not change results),
  * ``indexing_threshold`` (100, as in ``update_optimizer_config.py``).

``ci_metadata_registry`` is created automatically by the metadata step, so it is skipped
unless ``--include-metadata`` is given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models as qm

REGISTRY_DIR = Path(__file__).resolve().parent.parent / "registry_info"

INDEXING_THRESHOLD = 100
ON_DISK_PAYLOAD = True
SPARSE_ON_DISK = True
# sparse_vectors.py says the evidence sparse index is configured with modifier=idf (Qdrant then
# applies corpus-wide IDF at query time; the vectors are plain term frequencies).
SPARSE_IDF_COLLECTIONS = {"ci_evidence_registry"}

# Settings that registry_info/*.json does not record.  Keyed by collection name.
#   sparse:  sparse vector names that are really written and queried.
#   indexes: payload field -> schema type.
EXTRAS: dict[str, dict] = {
    "ci_entity_registry": {
        "sparse": [],
        "indexes": {"is_canonical": qm.PayloadSchemaType.BOOL},
    },
    "ci_predicate_registry": {
        "sparse": [],
        "indexes": {
            "is_canonical": qm.PayloadSchemaType.BOOL,
            "community_id": qm.PayloadSchemaType.KEYWORD,
        },
    },
    "ci_label_registry": {
        "sparse": [],
        "indexes": {"is_canonical": qm.PayloadSchemaType.BOOL},
    },
    "ci_evidence_registry": {
        "sparse": None,  # None -> take the sparse names from the JSON spec
        "indexes": {
            "community_id": qm.PayloadSchemaType.KEYWORD,
            "chunk_id": qm.PayloadSchemaType.KEYWORD,
        },
    },
    "ci_metadata_registry": {
        "sparse": None,
        "indexes": {},
    },
}


def load_specs() -> list[dict]:
    """Read every registry spec and work out its vector layout."""
    specs = []
    for path in sorted(REGISTRY_DIR.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        name = raw["collection_name"]
        base = raw.get("vector_name", path.stem)
        extras = EXTRAS.get(name, {"sparse": None, "indexes": {}})

        # "label" has no vector_name_en: its English vector is just "label".
        dense = {
            raw.get("vector_name_en", base),
            raw.get("vector_name_th", f"{base}_th"),
        }
        if raw["triple_role"] == "metadata":
            dense = {base}  # single-language collection

        if extras["sparse"] is None:
            sparse = [
                raw[k]
                for k in ("sparse_vector_name", "sparse_vector_name_en", "sparse_vector_name_th")
                if k in raw
            ]
        else:
            sparse = list(extras["sparse"])

        specs.append(
            {
                "name": name,
                "role": raw["triple_role"],
                "vector_config": raw["vector_config"],
                "dense": sorted(dense),
                "sparse": sparse,
                "indexes": extras["indexes"],
            }
        )
    return specs


def build_create_kwargs(spec: dict) -> dict:
    vc = spec["vector_config"]
    return dict(
        collection_name=spec["name"],
        vectors_config={
            v: qm.VectorParams(
                size=vc["size"],
                distance=qm.Distance(vc["distance"]),
                datatype=qm.Datatype(vc["datatype"]),
                on_disk=vc["on_disk"],
                hnsw_config=qm.HnswConfigDiff(**vc["hnsw_config"]),
            )
            for v in spec["dense"]
        },
        sparse_vectors_config={
            s: qm.SparseVectorParams(
                index=qm.SparseIndexParams(on_disk=SPARSE_ON_DISK),
                modifier=qm.Modifier.IDF if spec["name"] in SPARSE_IDF_COLLECTIONS else None,
            )
            for s in spec["sparse"]
        }
        or None,
        on_disk_payload=ON_DISK_PAYLOAD,
        optimizers_config=qm.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD),
    )


def describe(spec: dict) -> str:
    vc = spec["vector_config"]
    sparse = ", ".join(spec["sparse"]) or "none"
    idx = ", ".join(f"{k}:{getattr(v, 'value', v)}" for k, v in spec["indexes"].items()) or "none"
    return (
        f"dense [{', '.join(spec['dense'])}] size={vc['size']} {vc['distance']}; "
        f"sparse [{sparse}]; payload indexes [{idx}]"
    )


def create_indexes(client: QdrantClient, spec: dict) -> None:
    for field, schema in spec["indexes"].items():
        client.create_payload_index(
            collection_name=spec["name"], field_name=field, field_schema=schema
        )


def verify(client: QdrantClient, spec: dict) -> tuple[list[str], list[str]]:
    """Return (problems, warnings) comparing a live collection with its spec."""
    info = client.get_collection(spec["name"])
    cfg = info.config.params
    problems: list[str] = []
    warnings: list[str] = []

    dense = cfg.vectors if isinstance(cfg.vectors, dict) else {}
    want = spec["vector_config"]
    if set(dense) != set(spec["dense"]):
        problems.append(f"dense vectors {sorted(dense)} != expected {spec['dense']}")
    for vname, params in dense.items():
        if params.size != want["size"]:
            problems.append(f"{vname}: size {params.size} != {want['size']}")
        if params.distance.value.lower() != want["distance"].lower():
            problems.append(f"{vname}: distance {params.distance.value} != {want['distance']}")

    have_sparse = set((cfg.sparse_vectors or {}).keys())
    if have_sparse != set(spec["sparse"]):
        problems.append(f"sparse vectors {sorted(have_sparse)} != expected {spec['sparse']}")
    if spec["name"] in SPARSE_IDF_COLLECTIONS:
        for sname, sp in (cfg.sparse_vectors or {}).items():
            if sp.modifier != qm.Modifier.IDF:
                problems.append(f"{sname}: modifier {sp.modifier} != idf (hybrid ranking will differ)")

    schema = info.payload_schema or {}
    for field in spec["indexes"]:
        if field not in schema:
            warnings.append(f"payload index '{field}' missing (the refiner creates it on its next run)")
    return problems, warnings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print what would be created, change nothing")
    ap.add_argument("--verify", action="store_true", help="compare existing collections with the specs, change nothing")
    ap.add_argument("--only", action="append", metavar="NAME", help="limit to this collection (repeatable)")
    ap.add_argument("--include-metadata", action="store_true", help="also create ci_metadata_registry")
    ap.add_argument("--no-indexes", action="store_true", help="do not create payload indexes")
    args = ap.parse_args()

    specs = load_specs()
    if not args.include_metadata and not args.only:
        specs = [s for s in specs if s["role"] != "metadata"]
    if args.only:
        known = {s["name"] for s in specs}
        unknown = set(args.only) - known
        if unknown:
            print(f"Unknown collection(s): {sorted(unknown)}. Known: {sorted(known)}", file=sys.stderr)
            return 2
        specs = [s for s in specs if s["name"] in set(args.only)]

    if args.dry_run:
        for s in specs:
            print(f"would create if missing: {s['name']}\n    {describe(s)}")
        return 0

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # python-dotenv is optional here
        pass
    url, key = os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY")
    if not url:
        print("QDRANT_URL is not set (put it in .env or the environment).", file=sys.stderr)
        return 2
    client = QdrantClient(url=url, api_key=key)

    failed = 0
    for s in specs:
        exists = client.collection_exists(s["name"])
        if args.verify:
            if not exists:
                print(f"MISSING  {s['name']}")
                failed += 1
                continue
            problems, warnings = verify(client, s)
            if problems:
                failed += 1
            print(f"{'DIFFERS' if problems else 'OK     '}  {s['name']}")
            for p in problems:
                print(f"           - {p}")
            for w in warnings:
                print(f"           (note) {w}")
            continue

        if exists:
            print(f"exists, left untouched: {s['name']}")
            continue
        try:
            client.create_collection(**build_create_kwargs(s))
            if not args.no_indexes:
                create_indexes(client, s)
            print(f"created: {s['name']}\n    {describe(s)}")
        except Exception as exc:  # report and carry on with the rest
            failed += 1
            print(f"FAILED:  {s['name']}: {exc}", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

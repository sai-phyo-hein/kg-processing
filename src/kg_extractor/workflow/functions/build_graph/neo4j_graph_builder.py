"""Neo4j integration module for knowledge graph storage."""

import hashlib
import json
import re
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from kg_extractor.workflow.functions.build_graph.schema_parser import get_schema_parser


def _neo4j_safe(value: Any) -> Any:
    """Coerce a value to something Neo4j accepts as a property.

    Neo4j properties must be primitives or homogeneous lists of primitives; nested maps
    raise at write time.  Maps / mixed lists are stored as JSON text.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)) and all(
        isinstance(v, (str, int, float, bool)) for v in value
    ) and len({type(v) for v in value}) <= 1:
        return list(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _flatten_attributes(attrs: Optional[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    """Flatten ``relationship_attributes`` into ``<prefix><key>`` edge properties.

    ``relationship_attributes`` (value, reference_year, period, ...) sit next to
    ``properties`` in a triple, so they were never written to the graph.  They are stored
    as plain, queryable properties (``attr_value``, ``attr_reference_year``;
    ``attr_en_*`` for the English translation).  Values stay verbatim strings.
    """
    out: Dict[str, Any] = {}
    for key, value in (attrs or {}).items():
        if value is None or value == "":
            continue
        out[prefix + re.sub(r"\W", "_", str(key))] = _neo4j_safe(value)
    return out


def _triple_id(source_id: str, edge_type: str, target_id: str,
               community_id: Optional[str], attrs: Optional[Dict[str, Any]]) -> str:
    """Stable id of one FACT: same (subject, predicate, object, community, attributes).

    Used as the relationship's identity.  The same fact seen in several chunks collapses
    to one edge, while the same subject/predicate/object with a different value (another
    year, another figure) is a different edge instead of being silently dropped.  It is
    also the key to store on the evidence side to link an edge to its quote.
    """
    payload = json.dumps(
        [source_id, edge_type, target_id, community_id or "",
         sorted((str(k), str(v)) for k, v in (attrs or {}).items())],
        ensure_ascii=False,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def _group_relationships(relationships: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge relationship records that are the same fact into one, accumulating provenance."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for rel in relationships:
        existing = grouped.get(rel["triple_id"])
        chunk_id = rel["edge_props"].get("chunk_id")
        if existing is None:
            rec = dict(rel)
            rec["edge_props"] = dict(rel["edge_props"])
            rec["edge_props"]["chunk_ids"] = [chunk_id] if chunk_id is not None else []
            rec["edge_props"]["support_count"] = 1
            grouped[rel["triple_id"]] = rec
        else:
            props = existing["edge_props"]
            props["support_count"] += 1
            if chunk_id is not None and chunk_id not in props["chunk_ids"]:
                props["chunk_ids"].append(chunk_id)
    return list(grouped.values())


class Neo4jGraphBuilder:
    """Build knowledge graphs in Neo4j from refined triples."""
    
    # Evidence fields that should be excluded from Neo4j (stored in Qdrant instead)
    _EVIDENCE_KEYS = {"evidence_quote", "evidence_quote_en", "causal_link"}

    def __init__(
        self,
        neo4j_uri: Optional[str] = None,
        neo4j_user: Optional[str] = None,
        neo4j_password: Optional[str] = None,
    ):
        """Initialize the Neo4j graph builder.

        Args:
            neo4j_uri: Neo4j server URI (from env if not provided)
            neo4j_user: Neo4j username (from env if not provided)
            neo4j_password: Neo4j password (from env if not provided)
            schema_path: Path to schema.md file (default: utils/schema.md)
        """
        import os

        self.neo4j_uri = neo4j_uri or os.getenv("NEO4J_URI")
        self.neo4j_user = neo4j_user or os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME")
        self.neo4j_password = neo4j_password or os.getenv("NEO4J_PASSWORD")

        # Initialize Neo4j driver
        self._init_neo4j_driver()

    def _init_neo4j_driver(self):
        """Initialize Neo4j driver."""
        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
            )
            print(f"Connected to Neo4j at {self.neo4j_uri}")
        except ImportError:
            raise ImportError(
                "neo4j is required. Install with: pip install neo4j"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Neo4j driver: {e}")

    def close(self):
        """Close the Neo4j driver."""
        if hasattr(self, 'driver'):
            self.driver.close()

    def _generate_canonical_id(self, name: str) -> str:
        """Generate a deterministic UUID from an entity name.
        
        Args:
            name: Entity name (preferably the canonical English form)
            
        Returns:
            UUID string
        """
        namespace = uuid.UUID("00000000-0000-0000-0000-000000000000")
        return str(uuid.uuid5(namespace, name))

    def _create_constraints(self):
        """Create constraints for unique nodes."""
        constraints = [
            "CREATE CONSTRAINT qdrant_id_constraint IF NOT EXISTS FOR (e:Entity) REQUIRE e.canonical_id IS UNIQUE",
        ]

        with self.driver.session() as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                    print("Index/Constraint created successfully.")
                except Exception as e:
                    print(f"Warning: Failed to create constraint: {e}")

    def _validate_entity_type(self, entity_type: str) -> bool:
        """Validate entity type against schema.

        Args:
            entity_type: Entity type to validate

        Returns:
            True if valid, False otherwise
        """
        # Schema validation is currently disabled - accept all entity types
        # TODO: Enable schema validation by initializing self.schema_parser in __init__
        return True

    def _validate_relation(
        self,
        subject_type: str,
        relation: str,
        object_type: str,
    ) -> bool:
        """Validate relation against schema.

        Args:
            subject_type: Type of subject entity
            relation: Relation name
            object_type: Type of object entity

        Returns:
            True if valid, False otherwise
        """
        # Schema validation is currently disabled - accept all relations
        # TODO: Enable schema validation by initializing self.schema_parser in __init__
        return True

    def _batch_create_nodes(
        self,
        nodes_data: List[Dict[str, Any]],
        node_type: str,
    ) -> int:
        """Batch create nodes using UNWIND.

        Args:
            nodes_data: List of node data dictionaries
            node_type: Type of node (Entity, Predicate, Ontology)

        Returns:
            Number of nodes created
        """
        if not nodes_data:
            return 0

        # Validate node type if schema validation is enabled
        if not self._validate_entity_type(node_type):
            print(f"Warning: Invalid node type '{node_type}' according to schema. Skipping node creation.")
            return 0

        with self.driver.session() as session:
            query = f"""
            UNWIND $nodes_data AS node
            MERGE (n:{node_type} {{canonical_id: node.canonical_id}})
            SET n.name = node.name,
                n.type = node.type,
                n.updated_at = datetime()
            RETURN count(n) as count
            """

            result = session.run(query, nodes_data=nodes_data)
            record = result.single()
            return record["count"] if record else 0

    def _batch_create_relationships(
        self,
        relationships_data: List[Dict[str, Any]],
    ) -> int:
        """Batch create relationships using UNWIND and APOC.

        Args:
            relationships_data: List of relationship data dictionaries

        Returns:
            Number of relationships created
        """
        if not relationships_data:
            return 0

        # Filter relationships based on schema validation
        valid_relationships = []
        for rel in relationships_data:
            # Get source and target types from the relationship data
            # We need to look up the entity types from the nodes
            source_type = rel.get("source_type", "Entity")
            target_type = rel.get("target_type", "Entity")
            relation = rel.get("edge_type", "")

            # Validate relation if schema validation is enabled
            if self._validate_relation(source_type, relation, target_type):
                valid_relationships.append(rel)
            else:
                print(
                    f"Warning: Invalid relation '{relation}' from {source_type} to {target_type} "
                    f"according to schema. Skipping relationship creation."
                )

        if not valid_relationships:
            return 0

        with self.driver.session() as session:
            # Identity = triple_id (subject, predicate, object, community, attributes).
            # Properties are applied on create AND on match, so re-running refreshes them
            # (previously on-create only: a repeated fact kept the FIRST chunk's values and
            # every later one was silently discarded).  updated_at is set by Cypher; it used
            # to be passed as the literal string "datetime()".
            query = """
            UNWIND $relationships_data AS rel
            MATCH (source:Entity {canonical_id: rel.source_id})
            MATCH (target:Entity {canonical_id: rel.target_id})
            CALL apoc.merge.relationship(
                source,
                rel.edge_type,
                {triple_id: rel.triple_id},
                rel.edge_props,
                target,
                rel.edge_props
            ) YIELD rel as relationship
            SET relationship.updated_at = datetime()
            RETURN count(relationship) as count
            """

            result = session.run(query, relationships_data=valid_relationships)
            record = result.single()
            return record["count"] if record else 0

    def build_graph_from_triples(
        self,
        refined_triples_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build Neo4j graph from refined triples using batch processing.

        Args:
            refined_triples_data: Refined triples data

        Returns:
            Statistics about the graph building process
        """
        # Create constraints
        self._create_constraints()

        stats = {
            "entities_created": 0,
            "relationships_created": 0,
            "errors": [],
        }

        # Track created nodes to avoid duplicates
        created_entities = {}
        relationships_data = []

        for chunk_data in refined_triples_data.get("chunks", []):
            chunk_id = chunk_data["chunk_id"]

            for triple in chunk_data.get("triples", []):
                try:
                    # Get source entity (subject)
                    # Use canonical_id from refined triple (Qdrant point_id) if present;
                    # fall back to generating it from the canonical English name.
                    source_name = triple["subject"]["name"]
                    # Support both new "label" field and legacy "type" field
                    source_type = triple["subject"].get("label") or triple["subject"].get("type", "Entity")
                    source_name_for_id = triple["subject"].get("name_en", source_name)
                    source_canonical_id = (
                        triple["subject"].get("canonical_id")
                        or self._generate_canonical_id(source_name_for_id)
                    )

                    if source_canonical_id and source_canonical_id not in created_entities:
                        created_entities[source_canonical_id] = {
                            "canonical_id": source_canonical_id,
                            "name": source_name,
                            "type": source_type,
                        }

                    # Get target entity (object)
                    target_name = triple["object"]["name"]
                    # Support both new "label" field and legacy "type" field
                    target_type = triple["object"].get("label") or triple["object"].get("type", "Entity")
                    target_name_for_id = triple["object"].get("name_en", target_name)
                    target_canonical_id = (
                        triple["object"].get("canonical_id")
                        or self._generate_canonical_id(target_name_for_id)
                    )

                    if target_canonical_id and target_canonical_id not in created_entities:
                        created_entities[target_canonical_id] = {
                            "canonical_id": target_canonical_id,
                            "name": target_name,
                            "type": target_type,
                        }

                    # Get predicate name as edge type
                    predicate_name = triple["predicate"]

                    # Build edge properties from structural/semantic fields only.
                    # Evidence fields (evidence_quote, evidence_quote_en, causal_link) are stored in
                    # Qdrant's evidence_registry collection and excluded here.
                    edge_props = {
                        key: _neo4j_safe(value)
                        for key, value in triple["properties"].items()
                        if key not in self._EVIDENCE_KEYS
                    }

                    # relationship_attributes (value, reference_year, period, ...) live next
                    # to "properties" in a triple; store them as queryable attr_* properties.
                    rel_attrs = triple.get("relationship_attributes")
                    edge_props.update(_flatten_attributes(rel_attrs, "attr_"))
                    edge_props.update(
                        _flatten_attributes(triple.get("relationship_attributes_en"), "attr_en_")
                    )

                    # Add metadata (updated_at is set in Cypher, not here)
                    edge_props["chunk_id"] = chunk_id

                    # Canonical predicate id (Qdrant predicate_registry); queried by the
                    # reasoning layer as r.canonical_id.  Not part of triple_id.
                    if triple.get("predicate_canonical_id"):
                        edge_props["canonical_id"] = triple["predicate_canonical_id"]

                    # Collect relationship data with all triple properties
                    if source_canonical_id and target_canonical_id:
                        relationships_data.append({
                            "triple_id": _triple_id(
                                source_canonical_id, predicate_name, target_canonical_id,
                                triple["properties"].get("community_id"), rel_attrs,
                            ),
                            "source_id": source_canonical_id,
                            "source_type": source_type,
                            "target_id": target_canonical_id,
                            "target_type": target_type,
                            "edge_type": predicate_name,
                            "edge_props": edge_props,
                        })

                except Exception as e:
                    error_msg = f"Chunk {chunk_id}, Triple: {str(e)}"
                    stats["errors"].append(error_msg)
                    print(f"Warning: {error_msg}")

        # Batch create all entity nodes
        if created_entities:
            stats["entities_created"] = self._batch_create_nodes(
                list(created_entities.values()),
                "Entity",
            )

        # Batch create all relationships; identical facts from several chunks become one
        # edge that records every chunk_id.
        if relationships_data:
            grouped = _group_relationships(relationships_data)
            stats["triples_seen"] = len(relationships_data)
            stats["relationships_created"] = self._batch_create_relationships(grouped)

        return stats


def build_graph_from_file(
    input_path: str,
    neo4j_uri: Optional[str] = None,
    neo4j_user: Optional[str] = None,
    neo4j_password: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Neo4j graph from refined triples file.

    Args:
        input_path: Path to refined triples JSON file
        neo4j_uri: Neo4j server URI
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password

    Returns:
        Statistics about the graph building process
    """
    # Load refined triples
    with open(input_path, "r", encoding="utf-8") as f:
        refined_triples_data = json.load(f)

    # Create graph builder
    builder = Neo4jGraphBuilder(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password
    )

    try:
        # Build graph
        stats = builder.build_graph_from_triples(refined_triples_data)
        return stats
    finally:
        builder.close()
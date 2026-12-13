"""Tests for how refined triples become Neo4j edges (no database needed).

A fake session records every query and its parameters, so these tests check WHAT the builder
sends.  They cannot validate the Cypher itself or the APOC procedure; run a smoke test
against a real Neo4j + APOC before relying on this in production.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
BUILDER = SRC / "kg_extractor/workflow/functions/build_graph/neo4j_graph_builder.py"


def _load_builder_module(monkeypatch):
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *a, **k: None
    schema = types.ModuleType("kg_extractor.workflow.functions.build_graph.schema_parser")
    schema.get_schema_parser = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "dotenv", dotenv)
    monkeypatch.setitem(
        sys.modules, "kg_extractor.workflow.functions.build_graph.schema_parser", schema)
    spec = importlib.util.spec_from_file_location("neo4j_graph_builder_under_test", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Result:
    def __init__(self, n):
        self.n = n

    def single(self):
        return {"count": self.n}


class _Session:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.log.append((query, params))
        n = len(params.get("relationships_data") or params.get("nodes_data") or [])
        return _Result(n)


class _Driver:
    def __init__(self):
        self.log = []

    def session(self):
        return _Session(self.log)


@pytest.fixture
def builder(monkeypatch):
    mod = _load_builder_module(monkeypatch)
    b = object.__new__(mod.Neo4jGraphBuilder)   # skip the real driver connection
    b.driver = _Driver()
    b._mod = mod
    return b


def _triple(chunk_id, value, year="2024", community="comm-1", subj="ผู้สูงอายุ", obj="จำนวนผู้สูงอายุ"):
    return {
        "subject": {"name": subj, "name_en": "Elderly", "label": "Group", "canonical_id": "S1"},
        "object": {"name": obj, "name_en": "Elderly count", "label": "Metric", "canonical_id": "O1"},
        "predicate": "มีค่าเท่ากับ",
        "relationship_attributes": {"value": value, "reference_year": year},
        "relationship_attributes_en": {"value": value.replace("คน", "people")},
        "properties": {"label": "MEASUREMENT", "community_id": community,
                       "chunk_id": chunk_id, "causal_link": {"x": 1}, "evidence_quote": "q"},
    }


def _rels(builder):
    """The relationship records sent to Neo4j by the (single) relationship query."""
    sent = [p["relationships_data"] for q, p in builder.driver.log if "relationships_data" in p]
    assert len(sent) == 1
    return sent[0]


def _build(builder, triples_by_chunk):
    data = {"chunks": [{"chunk_id": cid, "triples": ts} for cid, ts in triples_by_chunk.items()]}
    return builder.build_graph_from_triples(data)


def test_relationship_attributes_reach_the_graph(builder):
    _build(builder, {1: [_triple(1, "120 คน")]})
    (rel,) = _rels(builder)
    p = rel["edge_props"]
    assert p["attr_value"] == "120 คน"                 # Thai value verbatim
    assert p["attr_reference_year"] == "2024"
    assert p["attr_en_value"] == "120 people"
    assert p["label"] == "MEASUREMENT" and p["community_id"] == "comm-1"


def test_evidence_and_causal_fields_stay_out_of_neo4j(builder):
    _build(builder, {1: [_triple(1, "120 คน")]})
    p = _rels(builder)[0]["edge_props"]
    assert "evidence_quote" not in p and "causal_link" not in p


def test_same_fact_in_several_chunks_is_one_edge_with_all_chunk_ids(builder):
    _build(builder, {1: [_triple(1, "120 คน")], 2: [_triple(2, "120 คน")], 5: [_triple(5, "120 คน")]})
    (rel,) = _rels(builder)
    assert rel["edge_props"]["chunk_ids"] == [1, 2, 5]
    assert rel["edge_props"]["support_count"] == 3


def test_different_value_or_community_is_a_different_edge(builder):
    _build(builder, {
        1: [_triple(1, "120 คน")],
        2: [_triple(2, "130 คน")],                       # same S/P/O, other value
        3: [_triple(3, "120 คน", community="comm-2")],   # same fact, other community
    })
    rels = _rels(builder)
    assert len(rels) == 3
    assert len({r["triple_id"] for r in rels}) == 3


def test_updated_at_is_set_by_cypher_not_a_literal_string(builder):
    _build(builder, {1: [_triple(1, "120 คน")]})
    assert all("updated_at" not in r["edge_props"] for r in _rels(builder))
    query = next(q for q, p in builder.driver.log if "relationships_data" in p)
    assert "SET relationship.updated_at = datetime()" in query
    assert "{triple_id: rel.triple_id}" in query         # identity
    assert query.count("rel.edge_props") == 2            # applied on create AND on match


def test_triple_id_is_deterministic_and_attribute_order_independent(builder):
    f = builder._mod._triple_id
    a = f("S", "p", "O", "c", {"value": "1", "reference_year": "2024"})
    b = f("S", "p", "O", "c", {"reference_year": "2024", "value": "1"})
    assert a == b and a != f("S", "p", "O", "c", {"value": "2", "reference_year": "2024"})
    assert f("S", "p", "O", None, None) == f("S", "p", "O", "", {})


def test_triples_without_attributes_or_community_still_work(builder):
    t = _triple(1, "x")
    t.pop("relationship_attributes"); t.pop("relationship_attributes_en")
    t["properties"].pop("community_id")
    _build(builder, {1: [t]})
    (rel,) = _rels(builder)
    assert not [k for k in rel["edge_props"] if k.startswith("attr_")]
    assert rel["triple_id"]


def test_nested_property_values_are_made_neo4j_safe(builder):
    t = _triple(1, "x")
    t["properties"]["extra"] = {"a": [1, 2], "b": "ก"}
    t["properties"]["tags"] = ["a", "b"]
    _build(builder, {1: [t]})
    p = _rels(builder)[0]["edge_props"]
    assert p["extra"] == '{"a": [1, 2], "b": "ก"}'      # map -> JSON text
    assert p["tags"] == ["a", "b"]                        # homogeneous list is fine


def test_stats_report_triples_seen_and_edges_written(builder):
    stats = _build(builder, {1: [_triple(1, "120 คน")], 2: [_triple(2, "120 คน")]})
    assert stats["triples_seen"] == 2 and stats["relationships_created"] == 1


def test_predicate_canonical_id_is_stored_on_the_edge(builder):
    tr = _triple(1, "120 คน")
    tr["predicate_canonical_id"] = "pred-uuid-1"
    _build(builder, {1: [tr]})
    assert _rels(builder)[0]["edge_props"]["canonical_id"] == "pred-uuid-1"


def test_edge_without_predicate_id_has_no_canonical_id_and_same_triple_id(builder):
    a = _triple(1, "120 คน")
    b = _triple(1, "120 คน")
    b["predicate_canonical_id"] = "pred-uuid-1"
    _build(builder, {1: [a]})
    first = _rels(builder)[0]
    builder.driver.log.clear()
    _build(builder, {1: [b]})
    second = _rels(builder)[0]
    assert "canonical_id" not in first["edge_props"]
    assert first["triple_id"] == second["triple_id"]      # identity unchanged by the new field


def test_relationship_type_filter_is_or_and_escaped(monkeypatch):
    for name, attrs in (("dotenv", {"load_dotenv": lambda *a, **k: None}),
                        ("langchain_core", {}), ("langchain_core.tools", {"tool": lambda *a, **k: (lambda f: f)}),
                        ("neo4j", {"GraphDatabase": object})):
        monkeypatch.setitem(sys.modules, name, _mod(name, attrs))
    path = SRC / "kg_reasoning/agents/tools/neo4j_tools.py"
    spec = importlib.util.spec_from_file_location("neo4j_tools_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    f = m.rel_type_pattern
    assert f([]) == ""
    assert f(["มีค่าเท่ากับ"]) == ":`มีค่าเท่ากับ`"
    assert f(["A", " B c "]) == ":`A`|`B c`"
    assert f(["x`; MATCH (n) DETACH DELETE n //"]) == ":`x``; MATCH (n) DETACH DELETE n //`"


def _mod(name, attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m

"""Compact, token-saving output format for triple extraction.

Why this exists
---------------
The original extraction prompt makes the LLM write one verbose JSON object per
triple: repeated keys, the subject/object names re-typed on every triple (Thai
text is expensive in tokens), ``evidence_lines`` ranges, ``validFrom``/``validTo``
and so on.  Most of that is bookkeeping the program can do itself.

The LLM now writes two kinds of record lines::

    E|e1|ทุนทางสังคม|SocialCapital                      declare an entity ONCE
    T|e1|ประกอบด้วย|e2|COMPOSITION|2|k=v;k=v            one triple per line
    <END>

``T`` fields: ``subject_id | predicate | object_id | REL_LABEL | line | attrs``.

* An entity name/label is written once and referenced by id, however many
  triples reuse it.
* ``line`` is just the source line (``N``) or range (``N-M``) that states the
  fact.  Code widens it to a >=3-line window and the existing
  ``_resolve_evidence_lines`` step turns it into ``evidence_quote``.
* ``attrs`` are free ``key=value`` pairs that become ``relationship_attributes``
  (values stay verbatim in the source language).  Reserved keys are lifted out:
  ``validFrom``, ``validTo`` (derived from ``reference_year`` when absent),
  ``cause``/``mech``/``w`` (-> ``properties.causal_link``).

OUTPUT SCHEMA IS UNCHANGED.  :func:`parse_compact_response` returns exactly the
dicts the JSON path produced (``subject``/``object`` with ``name`` + ``label``,
``predicate``, optional ``relationship_attributes``, ``properties`` with
``label`` and ``evidence_lines``), so translate_triples, refine_triples and
build_graph need no change.

This module deliberately has no third-party imports so it can be unit-tested
on its own.
"""

import re
from typing import Any, Dict, List, Tuple

ENTITY_PREFIX = "E|"
TRIPLE_PREFIX = "T|"
END_MARKER = "<END>"

MIN_SPAN = 3  # mirrors the evidence minimum used by _resolve_evidence_lines
EVIDENCE_BLOCK_LINES = 5  # evidence is snapped to aligned blocks of this many lines

_RESERVED_ATTRS = {"validFrom", "validTo", "cause", "mech", "w"}
_LINE_REF = re.compile(r"^\s*\[?(\d+)\]?\s*(?:[-–]\s*\[?(\d+)\]?)?\s*$")
_GREGORIAN_YEAR = re.compile(r"^(19|20)\d{2}$")


def _strip_record(raw: str) -> str:
    """Tolerate bullets / code fences the model sometimes adds around a record."""
    return raw.strip().lstrip("-*•` ").rstrip("` ")


def _evidence_window(start: int, end: int, n_lines: int) -> Dict[str, int]:
    """Snap a fact's source line(s) to a fixed block of lines (>= MIN_SPAN long).

    Blocks are aligned (1-5, 6-10, ...), NOT centred on each fact.  That matters for
    cost: translate_triples and refine_triples de-duplicate and embed per UNIQUE
    ``evidence_quote``.  A window centred on every line would make nearly every quote
    unique (and overlapping, so each source line would be translated ~3x); aligned blocks
    make all facts from nearby lines share one identical quote, like the shared wide
    ranges the old JSON prompt asked for.  A short tail block is merged into the previous
    one so no block is shorter than MIN_SPAN.
    """
    start = max(1, min(start, n_lines))
    end = max(start, min(end, n_lines))
    if n_lines < MIN_SPAN:
        return {"start": 1, "end": n_lines}

    starts = list(range(1, n_lines + 1, EVIDENCE_BLOCK_LINES))
    if len(starts) > 1 and n_lines - starts[-1] + 1 < MIN_SPAN:
        starts.pop()

    def block_start(line: int) -> int:
        return max(s for s in starts if s <= line)

    first = block_start(start)
    last = block_start(end)
    nxt = [s for s in starts if s > last]
    return {"start": first, "end": (nxt[0] - 1) if nxt else n_lines}


def _parse_attrs(field: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Split ``k=v;k=v`` into (relationship_attributes, reserved)."""
    rel_attrs: Dict[str, str] = {}
    reserved: Dict[str, str] = {}
    for pair in field.split(";"):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key or not value:
            continue
        (reserved if key in _RESERVED_ATTRS else rel_attrs)[key] = value
    return rel_attrs, reserved


def _derive_validity(rel_attrs: Dict[str, str], reserved: Dict[str, str]) -> Dict[str, str]:
    """validFrom/validTo from reference_year when the model did not give them.

    Only Gregorian years are derived; Buddhist-era years (25xx) are left alone
    rather than guessed.
    """
    out = {k: reserved[k] for k in ("validFrom", "validTo") if k in reserved}
    year = rel_attrs.get("reference_year", "")
    if _GREGORIAN_YEAR.match(year):
        out.setdefault("validFrom", f"{year}-01-01")
        out.setdefault("validTo", f"{year}-12-31")
    return out


def has_compact_records(response: str) -> bool:
    return any(
        _strip_record(l).startswith((ENTITY_PREFIX, TRIPLE_PREFIX))
        for l in (response or "").splitlines()
    )


def parse_compact_response(
    response: str,
    n_lines: int,
    drop_last_line: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Parse E|/T| records into triples in the repo's JSON-path schema.

    Args:
        response: raw LLM text.
        n_lines: number of lines in the original chunk (evidence clamp).
        drop_last_line: ignore the final line (used when the response was cut
            off by the token limit, so a half-written record is not trusted).

    Returns:
        (triples, skipped) where ``skipped`` counts malformed or unresolvable
        records (unknown entity id, self-link, bad line ref, too few fields).
    """
    lines = (response or "").splitlines()
    if drop_last_line and lines:
        lines = lines[:-1]

    entities: Dict[str, Dict[str, str]] = {}
    triple_records: List[str] = []
    skipped = 0

    # Pass 1: collect entities and triple records (order-independent).
    for raw in lines:
        line = _strip_record(raw)
        if line.startswith(ENTITY_PREFIX):
            parts = [p.strip() for p in line[len(ENTITY_PREFIX):].split("|", 2)]
            if len(parts) == 3 and parts[0] and parts[1] and parts[2]:
                entities[parts[0]] = {"name": parts[1], "label": parts[2]}
            else:
                skipped += 1
        elif line.startswith(TRIPLE_PREFIX):
            triple_records.append(line[len(TRIPLE_PREFIX):])

    # Pass 2: resolve triple records against the entity table.
    triples: List[Dict[str, Any]] = []
    seen = set()
    for rec in triple_records:
        parts = [p.strip() for p in rec.split("|", 5)]
        if len(parts) < 5:
            skipped += 1
            continue
        subj_id, predicate, obj_id, rel_label, line_ref = parts[:5]
        attrs_field = parts[5] if len(parts) > 5 else ""

        subj, obj = entities.get(subj_id), entities.get(obj_id)
        m = _LINE_REF.match(line_ref)
        if not subj or not obj or not predicate or subj_id == obj_id or not m:
            skipped += 1
            continue

        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else start
        if end < start:
            start, end = end, start

        rel_attrs, reserved = _parse_attrs(attrs_field)
        props: Dict[str, Any] = {
            "label": rel_label or "RELATED_TO",
            "evidence_lines": _evidence_window(start, end, n_lines),
        }
        props.update(_derive_validity(rel_attrs, reserved))
        if "cause" in reserved or "mech" in reserved:
            try:
                weight = float(reserved.get("w", 0.7))
            except ValueError:
                weight = 0.7
            props["causal_link"] = {
                "triggered_by": reserved.get("cause", ""),
                "mechanism": reserved.get("mech", ""),
                "causal_weight": weight,
            }

        triple: Dict[str, Any] = {
            "subject": dict(subj),
            "predicate": predicate,
            "object": dict(obj),
            "properties": props,
        }
        if rel_attrs:
            triple["relationship_attributes"] = rel_attrs

        key = (
            subj["name"], predicate, obj["name"],
            tuple(sorted(rel_attrs.items())),
            props["evidence_lines"]["start"], props["evidence_lines"]["end"],
        )
        if key in seen:
            continue
        seen.add(key)
        triples.append(triple)

    return triples, skipped

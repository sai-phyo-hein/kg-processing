"""Tests for the token-saving compact triple format.

The parser tests load compact_format.py directly (no third-party deps).  The
extractor test stubs the LLM/langchain imports and drives TripleExtractor with a
fake model, so it runs without API keys.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
FUNC_DIR = SRC / "kg_extractor" / "workflow" / "functions" / "extract_triples"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


cf = _load("compact_format_under_test", FUNC_DIR / "compact_format.py")

THAI_RESPONSE = """E|e1|ทุนทางสังคม|SocialCapital
E|e2|บุคคล|Actor
E|e3|ผู้นำ|CommunityRole
E|e4|ผู้พิการ|VulnerableGroup
E|e5|ค่าดัชนีสุขภาพ|HealthIndex
E|e6|Thai Market|Market
E|e7|Thai Market Annual Value|MarketValue
T|e1|ประกอบด้วย|e2|COMPOSITION|2
T|e2|รวมถึง|e3|CLASSIFICATION|2
T|e4|มีค่าเท่ากับ|e5|MEASUREMENT|3|value=ไม่ระบุ
T|e6|REACHED|e7|MARKET_PERFORMANCE|1|value=฿1.1 trillion;reference_year=2024
T|e1|เกิดจาก|e3|CAUSATION|1-2|cause=pooled resources;mech=mobilisation;w=0.9
<END>"""


def test_parse_builds_repo_schema():
    triples, skipped = cf.parse_compact_response(THAI_RESPONSE, n_lines=10)
    assert skipped == 0 and len(triples) == 5

    t = triples[0]
    assert t["subject"] == {"name": "ทุนทางสังคม", "label": "SocialCapital"}
    assert t["object"] == {"name": "บุคคล", "label": "Actor"}
    assert t["predicate"] == "ประกอบด้วย"
    assert t["properties"]["label"] == "COMPOSITION"
    assert "relationship_attributes" not in t  # omitted when empty, like the JSON path

    # Thai value kept verbatim
    assert triples[2]["relationship_attributes"] == {"value": "ไม่ระบุ"}

    # reference_year -> validFrom/validTo derived by code
    p = triples[3]["properties"]
    assert (p["validFrom"], p["validTo"]) == ("2024-01-01", "2024-12-31")
    assert triples[3]["relationship_attributes"]["value"] == "฿1.1 trillion"

    # causal link assembled in the legacy structure
    assert triples[4]["properties"]["causal_link"] == {
        "triggered_by": "pooled resources", "mechanism": "mobilisation", "causal_weight": 0.9,
    }


@pytest.mark.parametrize("start,end,n,expected", [
    (5, 5, 10, (1, 5)),
    (1, 1, 10, (1, 5)),
    (10, 10, 10, (6, 10)),
    (3, 4, 10, (1, 5)),
    (2, 9, 10, (1, 10)),      # spans two blocks
    (1, 1, 2, (1, 2)),        # chunk shorter than MIN_SPAN
    (11, 11, 11, (6, 11)),    # 1-line tail merged into the previous block
])
def test_evidence_window(start, end, n, expected):
    w = cf._evidence_window(start, end, n)
    assert (w["start"], w["end"]) == expected


def test_nearby_facts_share_one_identical_evidence_block():
    """Same quote => translate/refine de-dup and embed it once instead of per line."""
    windows = {(w["start"], w["end"]) for w in (cf._evidence_window(n, n, 20) for n in range(1, 6))}
    assert windows == {(1, 5)}
    n_unique = len({tuple(cf._evidence_window(n, n, 20).values()) for n in range(1, 21)})
    assert n_unique == 4      # 20 lines -> 4 unique quotes, not 20


def test_buddhist_era_year_not_converted():
    r = "E|e1|ก|A\nE|e2|ข|B\nT|e1|ทำ|e2|X|1|reference_year=2567\n<END>"
    triples, _ = cf.parse_compact_response(r, 5)
    assert "validFrom" not in triples[0]["properties"]


def test_bad_records_are_skipped_not_fatal():
    r = "\n".join([
        "E|e1|ก|A", "E|e2|ข|B",
        "T|e1|ทำ|e9|X|1",        # unknown object id
        "T|e1|ทำ|e1|X|1",        # self-link
        "T|e1|ทำ|e2|X|abc",      # bad line ref
        "T|e1|ทำ|e2",            # too few fields
        "T|e1|ทำ|e2|X|1",        # good
        "<END>",
    ])
    triples, skipped = cf.parse_compact_response(r, 5)
    assert len(triples) == 1 and skipped == 4


def test_tolerates_bullets_and_pipes_in_values():
    r = "- E|e1|ก|A\n* E|e2|ข|B\n- T|e1|ทำ|e2|X|2|value=a|b;period=y"
    triples, _ = cf.parse_compact_response(r, 5)
    assert triples[0]["relationship_attributes"] == {"value": "a|b", "period": "y"}


def test_truncated_response_drops_half_written_last_record():
    r = "E|e1|ก|A\nE|e2|ข|B\nT|e1|ทำ|e2|X|1\nT|e1|ทำ|e2|Y|2|value=12"  # cut mid-record
    full, _ = cf.parse_compact_response(r, 5)
    cut, _ = cf.parse_compact_response(r, 5, drop_last_line=True)
    assert len(full) == 2 and len(cut) == 1


def test_exact_duplicates_collapse():
    r = "E|e1|ก|A\nE|e2|ข|B\nT|e1|ทำ|e2|X|1\nT|e1|ทำ|e2|X|1"
    triples, _ = cf.parse_compact_response(r, 5)
    assert len(triples) == 1


# --------------------------------------------------------------------------- #
# TripleExtractor with a fake LLM (split-and-retry, legacy-JSON fallback)
# --------------------------------------------------------------------------- #

class _Msg:
    def __init__(self, content, finish="stop"):
        self.content = content
        self.response_metadata = {"finish_reason": finish}


class _FakeLLM:
    """Truncates any request covering more than `limit` lines, else answers per line."""

    def __init__(self, limit):
        self.limit = limit
        self.calls = 0

    def invoke(self, messages):
        import re
        self.calls += 1
        user = messages[-1].content
        nums = [int(n) for n in re.findall(r"^\[(\d{4})\]", user, re.M)]
        if len(nums) > self.limit:
            return _Msg("E|e1|x|A\nE|e2|y|B\nT|e1|p|e2|L|" + str(nums[0]) + "\nT|e1|", "length")
        out = ["E|e1|เรื่อง|Topic"]
        for i, n in enumerate(nums):
            out.append(f"E|o{i}|ข้อ {n}|Item")
            out.append(f"T|e1|มี|o{i}|LIST|{n}")
        out.append("<END>")
        return _Msg("\n".join(out))


def _import_extractor(monkeypatch, llm):
    stub = types.ModuleType
    mods = {
        "dotenv": stub("dotenv"),
        "kg_extractor.utils.model_setup": stub("model_setup"),
        "langchain_core": stub("langchain_core"),
        "langchain_core.messages": stub("messages"),
        "kg_extractor.workflow.functions.chunk_document.semantic_chunker": stub("semantic_chunker"),
    }
    mods["dotenv"].load_dotenv = lambda *a, **k: None
    ms = mods["kg_extractor.utils.model_setup"]
    ms.TRIPLET_PROVIDER, ms.TRIPLET_MODEL = "openai", "fake"
    ms.get_reasoning_llm = lambda **k: llm

    class _M:  # minimal message objects
        def __init__(self, content): self.content = content
    mods["langchain_core.messages"].HumanMessage = _M
    mods["langchain_core.messages"].SystemMessage = _M

    class SemanticChunker:
        @staticmethod
        def _build_numbered_content(lines, start_number=1):
            return "\n".join(f"[{start_number + i:04d}] {l}" for i, l in enumerate(lines))
    mods["kg_extractor.workflow.functions.chunk_document.semantic_chunker"].SemanticChunker = SemanticChunker

    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.syspath_prepend(str(SRC))
    for k in [k for k in sys.modules if k.startswith("kg_extractor.workflow.functions.extract_triples")]:
        monkeypatch.delitem(sys.modules, k)
    # import without running kg_extractor package __init__ chains beyond what is stubbed
    return _load("triple_extractor_under_test", FUNC_DIR / "triple_extractor.py")


def test_split_and_retry_covers_every_line(monkeypatch):
    # The package-relative import of compact_format inside triple_extractor needs registering.
    monkeypatch.setitem(
        sys.modules,
        "kg_extractor.workflow.functions.extract_triples.compact_format",
        cf,
    )
    llm = _FakeLLM(limit=3)
    te = _import_extractor(monkeypatch, llm)
    # prompts.py is imported for real; ensure it is importable without extra deps
    ex = te.TripleExtractor(output_format="compact")
    chunk = {"chunk_id": 7, "content": "\n".join(f"บรรทัด {i}" for i in range(1, 11))}
    result = ex._extract_triples_from_single_chunk(chunk, "doc.pdf")

    triples = result["triples"]
    assert len(triples) == 10                      # one per line, none lost to truncation
    assert llm.calls > 1                           # the 10-line chunk was split
    for t in triples:
        assert t["properties"]["evidence_quote"]   # evidence resolved from source lines
        assert "evidence_lines" not in t["properties"]
        assert set(t) >= {"subject", "predicate", "object", "properties"}


def test_legacy_json_answer_is_still_accepted(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "kg_extractor.workflow.functions.extract_triples.compact_format",
        cf,
    )

    class _JsonLLM:
        def invoke(self, messages):
            return _Msg('{"discovered_triples": [{"subject": {"name": "ก", "label": "A"}, '
                        '"predicate": "ทำ", "object": {"name": "ข", "label": "B"}, '
                        '"properties": {"label": "X", "evidence_lines": {"start": 1, "end": 3}}}]}')

    te = _import_extractor(monkeypatch, _JsonLLM())
    ex = te.TripleExtractor(output_format="compact")
    out = ex._extract_triples_from_single_chunk({"chunk_id": 1, "content": "a\nb\nc"}, "d")
    assert len(out["triples"]) == 1 and out["triples"][0]["properties"]["evidence_quote"] == "a\nb\nc"


# --------------------------------------------------------------------------- #
# End-to-end on a GENERATED Thai document
# --------------------------------------------------------------------------- #
import json
import re

_GROUPS = [
    ("ผู้พิการ", "ไม่ระบุ"), ("ผู้สูงอายุ", "120 คน"), ("เด็กเล็ก", "45 คน"),
    ("ผู้ป่วยติดเตียง", "ไม่ระบุ"), ("หญิงตั้งครรภ์", "8 คน"), ("เกษตรกร", "310 คน"),
    ("ผู้ว่างงาน", "27 คน"), ("นักเรียน", "198 คน"), ("แรงงานต่างถิ่น", "ไม่ระบุ"),
    ("อาสาสมัครสาธารณสุข", "16 คน"), ("ผู้นำชุมชน", "9 คน"), ("ปราชญ์ชาวบ้าน", "5 คน"),
]
_CAPITALS = ["บุคคล", "กลุ่ม", "สถาบัน"]


def generate_thai_document():
    """Deterministic Thai survey report: prose + verbalized table rows.

    Returns (chunks, expected) where expected is the set of
    (subject, predicate, object, value-or-None) facts a correct extraction
    contains, derived from the generator and not from the code under test.
    """
    prose = [
        "# รายงานสำรวจชุมชนบ้านป่าสักยาว",
        "ศักยภาพของชุมชนเกิดจากทุนทางสังคม",
        "ทุนทางสังคมประกอบด้วย " + " ".join(_CAPITALS),
    ]
    rows = [f"{g} มีค่าเท่ากับ {v}" for g, v in _GROUPS]
    chunks = [
        {"chunk_id": 1, "content": "\n".join(prose)},
        {"chunk_id": 2, "content": "\n".join(rows)},
    ]
    expected = {("ศักยภาพของชุมชน", "เกิดจาก", "ทุนทางสังคม", None)}
    expected |= {("ทุนทางสังคม", "ประกอบด้วย", c, None) for c in _CAPITALS}
    expected |= {(g, "มีค่าเท่ากับ", f"จำนวน{g}", v) for g, v in _GROUPS}
    return chunks, expected


class _OracleLLM:
    """Stand-in model: reads the numbered Thai lines and answers correctly, in either format.

    `fmt` = "compact" or "json".  Requests covering more than `limit` source lines are
    answered with a truncated response (finish_reason == "length"), like a real model
    that runs out of output tokens.
    """

    def __init__(self, fmt="compact", limit=10_000):
        self.fmt, self.limit = fmt, limit
        self.calls = 0
        self.answer_chars = 0

    @staticmethod
    def _facts(lines):
        """[(line_no, subject, predicate, object, value, rel_label)] for the numbered lines."""
        out = []
        for n, text in lines:
            if text.startswith("#"):
                continue
            m = re.match(r"^(.+?) มีค่าเท่ากับ (.+)$", text)
            if m:
                out.append((n, m.group(1), "มีค่าเท่ากับ", f"จำนวน{m.group(1)}", m.group(2), "MEASUREMENT"))
                continue
            m = re.match(r"^(.+?)ประกอบด้วย (.+)$", text)
            if m:
                out += [(n, m.group(1), "ประกอบด้วย", it, None, "COMPOSITION") for it in m.group(2).split()]
                continue
            m = re.match(r"^(.+?)เกิดจาก(.+)$", text)
            if m:
                out.append((n, m.group(1), "เกิดจาก", m.group(2), None, "CAUSATION"))
        return out

    def invoke(self, messages):
        self.calls += 1
        user = messages[-1].content
        lines = [(int(n), t) for n, t in re.findall(r"^\[(\d{4})\] (.*)$", user, re.M)]
        if len(lines) > self.limit:
            return _Msg("E|e1|ก|A\nT|e1|", "length")
        facts = self._facts(lines)
        if self.fmt == "compact":
            ids, rec = {}, []
            for _, s, _, o, _, _ in facts:
                for name in (s, o):
                    if name not in ids:
                        ids[name] = f"e{len(ids) + 1}"
                        rec.append(f"E|{ids[name]}|{name}|Entity{len(ids)}")
            for n, s, p, o, v, rel in facts:
                rec.append(f"T|{ids[s]}|{p}|{ids[o]}|{rel}|{n}" + (f"|value={v}" if v else ""))
            text = "\n".join(rec + ["<END>"])
        else:
            trip = []
            for n, s, p, o, v, rel in facts:
                t = {"subject": {"name": s, "label": "Entity"}, "predicate": p,
                     "object": {"name": o, "label": "Entity"},
                     "properties": {"label": rel, "evidence_lines": {"start": max(1, n - 1), "end": n + 1}}}
                if v:
                    t["relationship_attributes"] = {"value": v}
                trip.append(t)
            text = json.dumps({"discovered_triples": trip}, ensure_ascii=False, indent=2)
        self.answer_chars += len(text)
        return _Msg(text)


def _run_pipeline(monkeypatch, tmp_path, llm):
    monkeypatch.setitem(
        sys.modules, "kg_extractor.workflow.functions.extract_triples.compact_format", cf)
    te = _import_extractor(monkeypatch, llm)
    chunks, expected = generate_thai_document()
    out = te.extract_triples_from_chunks(
        chunks, source_file="survey.md", output_dir=str(tmp_path), max_workers=2)
    data = json.loads(Path(out).read_text(encoding="utf-8"))
    return data, chunks, expected


def _fact_set(data):
    got = set()
    for ch in data["chunks"]:
        for t in ch["triples"]:
            v = (t.get("relationship_attributes") or {}).get("value")
            got.add((t["subject"]["name"], t["predicate"], t["object"]["name"], v))
    return got


def test_generated_thai_document_end_to_end(monkeypatch, tmp_path):
    llm = _OracleLLM("compact")
    data, chunks, expected = _run_pipeline(monkeypatch, tmp_path, llm)

    # every expected fact is extracted, nothing invented
    assert _fact_set(data) == expected
    assert data["total_triples"] == len(expected) == 16

    all_lines = {l for c in chunks for l in c["content"].split("\n")}
    for ch in data["chunks"]:
        for t in ch["triples"]:
            p = t["properties"]
            assert set(t) >= {"subject", "predicate", "object", "properties"}   # repo schema
            assert "evidence_lines" not in p and p["evidence_quote"]            # resolved by code
            assert t["chunk_id"] == ch["chunk_id"]                              # stamped by code
            # the evidence quote is verbatim source text and contains the stating line
            quote_lines = p["evidence_quote"].split("\n")
            assert all(q in all_lines for q in quote_lines)
            stating = [l for l in quote_lines if t["subject"]["name"] in l]
            assert stating, (t["subject"]["name"], quote_lines)


def test_generated_document_survives_truncation(monkeypatch, tmp_path):
    # table chunk has 12 lines; a model that can only answer for 3 lines at a time
    llm = _OracleLLM("compact", limit=3)
    data, _, expected = _run_pipeline(monkeypatch, tmp_path, llm)
    assert _fact_set(data) == expected
    assert llm.calls > 2          # chunks were split and retried


def test_compact_matches_json_path_and_is_smaller(monkeypatch, tmp_path):
    compact_llm, json_llm = _OracleLLM("compact"), _OracleLLM("json")
    (tmp_path / "c").mkdir()
    (tmp_path / "j").mkdir()
    d_compact, _, _ = _run_pipeline(monkeypatch, tmp_path / "c", compact_llm)
    d_json, _, _ = _run_pipeline(monkeypatch, tmp_path / "j", json_llm)

    # same facts either way
    assert _fact_set(d_compact) == _fact_set(d_json)
    ratio = compact_llm.answer_chars / json_llm.answer_chars
    print(f"\nmodel output chars  compact={compact_llm.answer_chars}  json={json_llm.answer_chars}  "
          f"ratio={ratio:.2f}  (characters, a proxy for tokens)")
    assert ratio < 0.5


# --------------------------------------------------------------------------- #
# Retry / failure surfacing
# --------------------------------------------------------------------------- #

class _FlakyLLM(_OracleLLM):
    """Raises `exc` for the first `fail_n` calls, then behaves like the oracle."""

    def __init__(self, exc, fail_n):
        super().__init__("compact")
        self.exc, self.fail_n, self.attempts = exc, fail_n, 0

    def invoke(self, messages):
        self.attempts += 1
        if self.attempts <= self.fail_n:
            raise self.exc
        return super().invoke(messages)


def _extract_one(monkeypatch, llm):
    monkeypatch.setitem(
        sys.modules, "kg_extractor.workflow.functions.extract_triples.compact_format", cf)
    te = _import_extractor(monkeypatch, llm)
    monkeypatch.setattr(te.time, "sleep", lambda s: None)   # no real backoff in tests
    ex = te.TripleExtractor(output_format="compact")
    chunks, expected = generate_thai_document()
    return ex._extract_triples_from_single_chunk(chunks[1], "survey.md"), llm


def test_rate_limit_is_retried_not_lost(monkeypatch):
    res, llm = _extract_one(monkeypatch, _FlakyLLM(RuntimeError("Error 429: rate limit"), fail_n=2))
    assert "error" not in res and len(res["triples"]) == len(_GROUPS)
    assert llm.attempts == 3


def test_permanent_failure_is_flagged_not_silent(monkeypatch):
    res, llm = _extract_one(monkeypatch, _FlakyLLM(RuntimeError("401 invalid api key"), fail_n=99))
    assert res["triples"] == [] and "401" in res["error"]
    assert llm.attempts == 1                                  # non-transient: no pointless retries


# --------------------------------------------------------------------------- #
# JSON fallback path: failures must raise an alert, not pass silently
# --------------------------------------------------------------------------- #

_GOOD_JSON = ('{"discovered_triples": [{"subject": {"name": "ก", "label": "A"}, "predicate": "ทำ", '
              '"object": {"name": "ข", "label": "B"}, "properties": {"label": "X", '
              '"evidence_lines": {"start": 1, "end": 3}}}]}')


class _CannedLLM:
    def __init__(self, text=None, finish="stop", exc=None):
        self.text, self.finish, self.exc = text, finish, exc

    def invoke(self, messages):
        if self.exc:
            raise self.exc
        return _Msg(self.text, self.finish)


def _json_chunk(monkeypatch, llm):
    monkeypatch.setitem(
        sys.modules, "kg_extractor.workflow.functions.extract_triples.compact_format", cf)
    te = _import_extractor(monkeypatch, llm)
    monkeypatch.setattr(te.time, "sleep", lambda s: None)
    ex = te.TripleExtractor(output_format="json")
    return ex._extract_triples_from_single_chunk({"chunk_id": 4, "content": "a\nb\nc\nd"}, "d.md")


def test_json_path_valid_answer_has_no_error(monkeypatch):
    res = _json_chunk(monkeypatch, _CannedLLM(_GOOD_JSON))
    assert len(res["triples"]) == 1 and "error" not in res


def test_json_path_failed_call_is_flagged(monkeypatch):
    res = _json_chunk(monkeypatch, _CannedLLM(exc=RuntimeError("401 invalid api key")))
    assert res["triples"] == [] and "LLM call failed" in res["error"]


@pytest.mark.parametrize("text", ["I'll process this document and extract...", "", "   "])
def test_json_path_garbage_or_empty_is_flagged(monkeypatch, text):
    res = _json_chunk(monkeypatch, _CannedLLM(text))
    assert res["triples"] == [] and res["error"]


def test_json_path_truncation_is_flagged(monkeypatch):
    # The repo's JSON repair cannot close a cut-off object, so the chunk yields no triples;
    # the point of the alert is that this is no longer silent.
    cut = _GOOD_JSON[:-2] + ', {"subject": {"name": "ค'      # model stopped mid-object
    res = _json_chunk(monkeypatch, _CannedLLM(cut, finish="length"))
    assert "truncated" in res["error"]


class _HalfBrokenLLM(_OracleLLM):
    """Chunk 2 (the table rows) always fails; chunk 1 is answered normally."""

    def invoke(self, messages):
        if "มีค่าเท่ากับ" in messages[-1].content:
            raise RuntimeError("401 invalid api key")
        return super().invoke(messages)


@pytest.mark.parametrize("fmt", ["compact", "json"])
def test_run_level_alert_and_failed_chunk_ids(monkeypatch, tmp_path, capsys, fmt):
    monkeypatch.setitem(
        sys.modules, "kg_extractor.workflow.functions.extract_triples.compact_format", cf)
    te = _import_extractor(monkeypatch, _HalfBrokenLLM(fmt))
    monkeypatch.setattr(te.time, "sleep", lambda s: None)
    chunks, _ = generate_thai_document()
    out = te.extract_triples_from_chunks(
        chunks, source_file="survey.md", output_dir=str(tmp_path), max_workers=1)

    data = json.loads(Path(out).read_text(encoding="utf-8"))
    assert data["failed_chunk_ids"] == [2]
    by_id = {c["chunk_id"]: c for c in data["chunks"]}
    assert "error" not in by_id[1] and by_id[1]["triples"]  # healthy chunk untouched
    assert by_id[2]["error"] and by_id[2]["triples"] == []

    printed = capsys.readouterr().out
    assert "ALERT" in printed and "[2]" in printed

    # single-chunk re-extraction mode refreshes failed_chunk_ids (still failing -> still listed)
    out2 = te.extract_triples_from_chunks(
        chunks, source_file="survey.md", output_dir=str(tmp_path), chunk_id=2)
    assert json.loads(Path(out2).read_text(encoding="utf-8"))["failed_chunk_ids"] == [2]


def test_no_alert_when_everything_succeeds(monkeypatch, tmp_path, capsys):
    data, _, _ = _run_pipeline(monkeypatch, tmp_path, _OracleLLM("compact"))
    assert data["failed_chunk_ids"] == []
    assert "ALERT" not in capsys.readouterr().out

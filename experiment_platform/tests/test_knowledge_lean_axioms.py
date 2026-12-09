"""Lean audit verdicts: parsing, rejection rules, discovery, staleness, and the committed evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cognitive_core.knowledge import lean_axioms as la

PLATFORM = Path(__file__).resolve().parents[1]
LEAN_ROOT = PLATFORM / "formal_lean"
EVIDENCE = PLATFORM / "evidence" / "knowledge" / "lean-axioms.json"


def out(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def test_parse_both_output_forms():
    text = out(
        "'A.x' depends on axioms: [propext, Classical.choice, Quot.sound]",
        "'A.y' does not depend on any axioms",
    )
    assert la.parse_axioms(text) == {"A.x": ("propext", "Classical.choice", "Quot.sound"), "A.y": ()}


def test_judge_accepts_only_the_standard_axioms():
    good = out("'A.x' depends on axioms: [propext]", "'A.y' does not depend on any axioms")
    assert la.judge(["A.x", "A.y"], good, 0)["ok"]


@pytest.mark.parametrize(
    "expected, text, exit_code, forbidden, reason",
    [
        (["A.x"], out("'A.x' depends on axioms: [propext, sorryAx]"), 0, None, "sorry"),
        (["A.x"], out("'A.x' depends on axioms: [smuggled]"), 0, None, "user axiom"),
        (["A.x"], out("'A.x' depends on axioms: [Lean.ofReduceBool]"), 0, None, "native_decide"),
        (["A.x", "A.y"], out("'A.x' depends on axioms: [propext]"), 0, None, "missing theorem"),
        (["A.x"], out("F.lean:3:4: error: type mismatch", "'A.x' depends on axioms: [propext]"), 0, None, "error"),
        (["A.x"], out("'A.x' depends on axioms: [propext]"), 1, None, "exit code"),
        (["A.x"], out("'A.x' depends on axioms: [propext]"), 0, {"F.lean": ("sorry",)}, "source token"),
    ],
)
def test_judge_rejects(expected, text, exit_code, forbidden, reason):
    assert not la.judge(expected, text, exit_code, forbidden)["ok"], reason


def write_lib(root: Path, files: dict[str, str]) -> None:
    (root / la.LIBRARY).mkdir(parents=True)
    for name, text in files.items():
        (root / la.LIBRARY / name).write_text(text, encoding="utf-8")


def test_discover_qualifies_names_and_ignores_comments(tmp_path):
    write_lib(tmp_path, {
        "A.lean": "namespace N\nnamespace M\ntheorem t1 : True := trivial\nend M\n"
                  "/-- uses no sorry -/\nlemma t2 : True := trivial\n-- theorem fake : False\nend N\n"
                  "theorem top : True := trivial\n",
        "B.lean": "theorem bad : False := by\n  sorry\n",
    })
    found = {s.file: s for s in la.discover(tmp_path)}
    assert found["A.lean"].theorems == ("N.M.t1", "N.t2", "top")
    assert found["A.lean"].forbidden == ()
    assert found["B.lean"].forbidden == ("sorry",)
    audit = la.render_audit(found.values())
    assert "#print axioms N.M.t1" in audit and "#print axioms bad" in audit


def evidence_for(root: Path, ok: bool = True, validated: bool = True) -> dict:
    sources = la.discover(root)
    names = [n for s in sources for n in s.theorems]
    verdict = la.judge(names, "".join(f"'{n}' depends on axioms: [propext]\n" for n in names), 0 if ok else 1)
    return {"schema": la.SCHEMA, "sources": {s.file: {"sha256": s.sha256, "theorems": list(s.theorems)} for s in sources},
            "fixtures_all_rejected": validated, **verdict}


def test_proved_requires_matching_sources_a_clean_audit_and_a_validated_checker(tmp_path):
    write_lib(tmp_path, {"A.lean": "theorem t : True := trivial\n", "B.lean": "theorem u : True := trivial\n"})
    evidence = evidence_for(tmp_path)
    assert la.proved_theorems(evidence, tmp_path) == {"t": "proved", "u": "proved"}
    assert set(la.proved_theorems(evidence_for(tmp_path, validated=False), tmp_path).values()) == {"checker_unvalidated"}
    (tmp_path / la.LIBRARY / "A.lean").write_text("theorem t : True := by trivial\n", encoding="utf-8")
    assert la.proved_theorems(evidence, tmp_path) == {"t": "stale_source", "u": "proved"}
    assert la.proved_theorems(evidence_for(tmp_path, ok=False), tmp_path) == {"t": "audit_failed", "u": "audit_failed"}
    with pytest.raises(la.LeanAuditError):
        la.proved_theorems({**evidence, "schema": "other/1"})


def test_line_endings_do_not_make_sources_stale(tmp_path):
    write_lib(tmp_path, {"A.lean": ""})
    source = tmp_path / la.LIBRARY / "A.lean"
    source.write_bytes(b"theorem t : True := trivial\n")
    evidence = evidence_for(tmp_path)
    source.write_bytes(b"theorem t : True := trivial\r\n")
    assert la.proved_theorems(evidence, tmp_path) == {"t": "proved"}


@pytest.mark.skipif(not EVIDENCE.is_file(), reason="no committed Lean evidence")
def test_committed_evidence_covers_current_sources():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    status = la.proved_theorems(evidence, LEAN_ROOT)
    current = {n for s in la.discover(LEAN_ROOT) for n in s.theorems}
    assert evidence["ok"] and evidence["fixtures_all_rejected"]
    assert set(status) == current
    assert {k: v for k, v in status.items() if v != "proved"} == {}
    assert set(evidence["must_fail_fixtures"]) == {"SorryFixture", "FalseFixture", "AxiomFixture"}
    assert all(f["rejected"] for f in evidence["must_fail_fixtures"].values())

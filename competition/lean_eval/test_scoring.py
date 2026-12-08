"""Tests for the verdict read from Lean's output and for the report's seed-by-seed layout."""

import scoring


def test_read_verdict_accepts_only_the_kernel_axioms():
    assert scoring.read_verdict(0, "'t' depends on axioms: [propext, Classical.choice, Quot.sound]") == (True, "ok")
    assert scoring.read_verdict(0, "'t' does not depend on any axioms") == (True, "ok")
    assert scoring.read_verdict(0, "'t' depends on axioms: [propext, sorryAx]") == (False, "axioms: sorryAx")
    assert scoring.read_verdict(1, "'t' does not depend on any axioms") == (False, "lean error")
    assert scoring.read_verdict(0, "") == (False, "no axiom report")


def test_report_keeps_each_seed_with_its_own_verdicts():
    problems = [{"name": "a"}, {"name": "b"}]
    completions = [["  simp\n", "  omega\n"], ["  rfl\n", "  linarith\n"]]
    checks = scoring.extract_checks(problems, completions)
    assert [(problem["name"], proof) for problem, proof in checks] == [
        ("a", "  simp\n"),
        ("b", "  omega\n"),
        ("a", "  rfl\n"),
        ("b", "  linarith\n"),
    ]
    verdicts = [{"name": problem["name"], "passed": proof == "  rfl\n"} for problem, proof in checks]
    report = scoring.build_report({"model": "m"}, [5, 9], completions, checks, verdicts)
    assert [(run["seed"], run["passed"], run["pass_at_1"]) for run in report["runs"]] == [(5, 0, 0.0), (9, 1, 0.5)]
    assert report["runs"][1]["rows"][0] == {"name": "a", "passed": True, "completion": "  rfl\n", "proof": "  rfl\n"}
    assert report["mean_pass_at_1"] == 0.25
    assert report["model"] == "m" and report["problems"] == 2

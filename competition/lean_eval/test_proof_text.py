"""Checks of the proof extraction and of the duplicate test between training statements and eval problems."""

from proof_text import (
    NEAR_DUPLICATE_JACCARD,
    build_answer,
    build_prompt,
    extract_proof,
    jaccard,
    normalize_statement,
    split_at_proof,
    statement_ngrams,
)

CODE = "import Mathlib\n\ntheorem foo (a : ℕ) : a = a := by\n"


def test_extract_proof_takes_the_tactics_after_a_restated_theorem():
    completion = f"Some prose.\n```lean4\n{CODE}  simp\n  rfl\n```\nMore prose."
    assert extract_proof(completion, "foo") == "  simp\n  rfl\n"


def test_extract_proof_reads_the_last_block_and_an_unclosed_one():
    completion = f"```lean4\n{CODE}  wrong\n```\nBetter:\n```lean4\n{CODE}  rfl"
    assert extract_proof(completion, "foo") == "  rfl\n"


def test_extract_proof_indents_a_bare_tactic_block():
    assert extract_proof("```lean\nintro h\nexact h\n```", "foo") == "  intro h\n  exact h\n"


def test_extract_proof_drops_a_restated_theorem_without_a_tactic_block():
    assert extract_proof("```lean4\ntheorem foo (a : ℕ) : a = a := rfl\n```", "foo") == "\n"


def test_extract_proof_does_not_take_a_longer_name_for_the_theorem():
    completion = "```lean4\ntheorem foo' : True := by\n  trivial\n```"
    assert "theorem foo'" in extract_proof(completion, "foo")


def test_training_answer_round_trips_through_extraction():
    preamble, statement, tactics = split_at_proof(CODE + "  rfl\n", "foo")
    answer = build_answer(preamble + statement, tactics)
    assert extract_proof(answer, "foo") == "  rfl\n"
    assert build_prompt(preamble + statement).endswith(f"```lean4\n{CODE}```")


def test_normalize_statement_ignores_name_comments_and_spacing():
    first = "/-- doc -/\ntheorem a_name (x : ℝ) (h₀ : 2 * x = 4) :\n  x = 2 := by\n"
    second = "theorem other   (x : ℝ) (h₀ : 2*x = 4) : x = 2 := by sorry"
    assert normalize_statement(first) == normalize_statement(second)
    assert normalize_statement(first) != normalize_statement(second.replace("= 2", "= 3"))


def test_unused_variables_leave_a_statement_a_near_duplicate():
    problem = "theorem p (a b : ℝ) (h₀ : 3 * a + 2 * b = 12) (h₁ : a = 4) : b = 0 := by\n"
    padded = "theorem q (a b c d e f g h : ℝ) (h₀ : 3 * a + 2 * b = 12) (h₁ : a = 4) : b = 0 := by\n"
    unrelated = "theorem r (n : ℕ) (h : n % 5 = 3) : 2 * n % 5 = 1 := by\n"
    assert jaccard(statement_ngrams(problem), statement_ngrams(padded)) >= NEAR_DUPLICATE_JACCARD
    assert jaccard(statement_ngrams(problem), statement_ngrams(unrelated)) < NEAR_DUPLICATE_JACCARD

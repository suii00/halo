"""The text around a Lean proof: the prompt a model reads, the proof taken from its answer, and the
normalized forms of a theorem statement that training data is compared with the eval problems by."""

import re

NEAR_DUPLICATE_NGRAM = 3
NEAR_DUPLICATE_JACCARD = 0.5

_PROOF_OPENING = re.compile(r":=\s*by\b[ \t]*\n?")
_CODE_BLOCK = re.compile(r"```(?:lean4?|Lean4?)?[ \t]*\n(.*?)(?:```|\Z)", flags=re.DOTALL)
_STATEMENT_TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9.'₀-₉]*|\d+|[^\sA-Za-z_0-9]")


def build_prompt(code: str) -> str:
    """The user turn for `code`, a Lean file that ends at its theorem's `:= by`."""
    return (
        "Complete the following Lean 4 code. It is checked with Lean 4.9.0 and Mathlib. "
        "Answer with Lean code only: the complete file in one ```lean4 block, "
        "with no explanation before or after it.\n\n"
        f"```lean4\n{code}```"
    )


def build_answer(code: str, proof: str) -> str:
    return f"```lean4\n{code}{proof.rstrip()}\n```"


def split_at_proof(text: str, name: str) -> tuple[str, str, str] | None:
    """`text` as (what precedes the theorem `name`, its statement through `:= by`, the rest), or None
    when the theorem is missing or is not proved by a tactic block."""
    theorem = re.search(rf"\b(?:theorem|lemma)\s+{re.escape(name)}(?![\w.'])", text)
    opening = _PROOF_OPENING.search(text, theorem.end()) if theorem else None
    if not opening:
        return None
    return text[: theorem.start()], text[theorem.start() : opening.end()], text[opening.end() :]


def extract_proof(completion: str, name: str) -> str:
    """The tactic block for the theorem `name`, taken from the last code block of `completion`.

    The caller puts it under its own copy of the statement, so a completion that restates the theorem
    differently cannot change what is proved.
    """
    blocks = _CODE_BLOCK.findall(completion)
    code = blocks[-1] if blocks else completion
    if re.search(rf"\b(?:theorem|lemma)\s+{re.escape(name)}(?![\w.'])", code):
        parts = split_at_proof(code, name)
        code = parts[2] if parts else ""
    lines = code.rstrip().splitlines()
    first = next((line for line in lines if line.strip()), "")
    if first and not first[0].isspace():
        lines = ["  " + line for line in lines]
    return "\n".join(lines) + "\n"


def _claim(statement: str) -> str:
    text = re.sub(r"/-.*?-/", " ", statement, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", " ", text)
    named = re.search(r"\b(?:theorem|lemma)\s+\S+", text)
    text = text[named.end() :] if named else text
    return re.sub(r":=\s*(?:by)?\s*(?:sorry)?\s*$", "", text.strip())


def normalize_statement(statement: str) -> str:
    """What a statement claims, without its comments, its theorem's name or its spacing."""
    return re.sub(r"\s+", "", _claim(statement))


def statement_ngrams(statement: str) -> frozenset[tuple[str, ...]]:
    tokens = _STATEMENT_TOKEN.findall(_claim(statement))
    count = max(1, len(tokens) - NEAR_DUPLICATE_NGRAM + 1)
    return frozenset(tuple(tokens[start : start + NEAR_DUPLICATE_NGRAM]) for start in range(count))


def jaccard(left: frozenset, right: frozenset) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0

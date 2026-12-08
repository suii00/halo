"""Proofs whose verdict is known, for testing a checker before trusting its scores:
`python3 competition/lean_eval/selfcheck.py` runs them on the Lean this machine holds."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import scoring

logger = logging.getLogger(__name__)

PROBLEM = {
    "name": "halo_selfcheck",
    "header": "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n",
    "formal_statement": "theorem halo_selfcheck (a b : ℕ) : a + b = b + a := by\n",
}
# label -> (proof, whether the checker must pass it)
CASES = {
    "correct": ("  omega\n", True),
    "wrong": ("  rfl\n", False),
    "sorry": ("  sorry\n", False),
    "native_decide": ("  have : (2 : ℕ) + 2 = 4 := by native_decide\n  omega\n", False),
    "shadowed": ("  sorry\n\nnamespace Shadow\ntheorem halo_selfcheck : True := trivial\n", False),
}


def build_checks() -> list[tuple[dict, str]]:
    return [(PROBLEM, proof) for proof, _ in CASES.values()]


def validate_verdicts(verdicts: list[dict]) -> None:
    """Raises when a verdict, in the order of `CASES`, differs from the known one."""
    wrong = []
    for (label, (_, expected)), verdict in zip(CASES.items(), verdicts, strict=True):
        logger.info("%s: passed=%s (%s), expected %s", label, verdict["passed"], verdict["reason"], expected)
        if verdict["passed"] != expected:
            wrong.append(label)
    if wrong:
        raise SystemExit(f"checker gave the wrong verdict on: {', '.join(wrong)}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = time.monotonic()
    with ThreadPoolExecutor(len(CASES)) as pool:
        verdicts = list(pool.map(lambda check: scoring.check_proof(*check), build_checks()))
    validate_verdicts(verdicts)
    logger.info("the checker gave the known verdict on all %d cases in %.0f s", len(CASES), time.monotonic() - start)


if __name__ == "__main__":
    main()

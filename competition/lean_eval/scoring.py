"""What every miniF2F runner shares: the problems, the sampling settings, the Lean file a proof is checked in,
the verdict read from Lean's output, and the report."""

import json
import os
import random
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from proof_text import build_prompt, extract_proof

LEAN_TOOLCHAIN = "leanprover/lean4:v4.9.0-rc1"
MATHLIB_COMMIT = "2f65ba7f1a9144b20c8e7358513548e317d26de1"
MATHLIB_DIR = "/lean/mathlib4"
PROBLEMS_URL = (
    "https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/"
    "2c4ba9119eef74d0d611f494261b2c5bae98c69a/datasets/minif2f.jsonl"
)
# Lean's kernel axioms. Anything else (sorryAx, a declared axiom, native_decide's ofReduceBool) fails a proof.
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
CHECK_TIMEOUT_SECONDS = 300
MAX_PROOF_TOKENS = 4096
MAX_MODEL_LENGTH = 8192
TEMPERATURE = 1.0
TOP_P = 0.95


def load_problems(split: str, limit: int) -> list[dict]:
    """The split's problems, or a fixed random `limit` of them when `limit` is positive."""
    with urllib.request.urlopen(PROBLEMS_URL) as response:
        rows = [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]
    problems = sorted((row for row in rows if row["split"] == split), key=lambda row: row["name"])
    if not problems:
        raise ValueError(f"split {split!r} holds no problem; the file has 'valid' and 'test'")
    if limit > 0:
        problems = random.Random(0).sample(problems, limit)
    return problems


def build_prompts(problems: list[dict]) -> list[str]:
    return [
        build_prompt(problem["header"] + problem["informal_prefix"] + problem["formal_statement"])
        for problem in problems
    ]


def build_lean_file(problem: dict, proof: str) -> str:
    # `_root_` keeps a namespace the proof text opens from redirecting the axiom check to another theorem.
    return problem["header"] + problem["formal_statement"] + proof + f"\n\n#print axioms _root_.{problem['name']}\n"


def read_verdict(returncode: int, output: str) -> tuple[bool, str]:
    if returncode != 0:
        return False, "lean error"
    if "does not depend on any axioms" in output:
        return True, "ok"
    listed = re.search(r"depends on axioms:\s*\[(.*?)\]", output, flags=re.DOTALL)
    if not listed:
        return False, "no axiom report"
    axioms = {name.strip() for name in listed.group(1).split(",") if name.strip()}
    extra = sorted(axioms - ALLOWED_AXIOMS)
    return (False, f"axioms: {', '.join(extra)}") if extra else (True, "ok")


def lean_environment() -> dict[str, str]:
    """The environment `lean` finds Mathlib and its dependencies in. Lean runs without `lake`, which would
    clone a dependency again when its folder has no git history, as in the prebuilt archive."""
    build = Path(MATHLIB_DIR) / ".lake"
    libraries = [build / "build" / "lib", *sorted(build.glob("packages/*/.lake/build/lib"))]
    path = f"{Path.home() / '.elan' / 'bin'}:{os.environ['PATH']}"
    return {**os.environ, "PATH": path, "LEAN_PATH": ":".join(str(library) for library in libraries)}


def check_proof(problem: dict, proof: str) -> dict:
    """Lean's verdict on `proof` under the problem's own statement, with Mathlib built at `MATHLIB_DIR`."""
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as handle:
        handle.write(build_lean_file(problem, proof))
    try:
        run = subprocess.run(
            ["lean", handle.name],
            cwd=MATHLIB_DIR,
            env=lean_environment(),
            capture_output=True,
            text=True,
            timeout=CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"name": problem["name"], "passed": False, "reason": "timeout", "output": ""}
    output = run.stdout + run.stderr
    passed, reason = read_verdict(run.returncode, output)
    return {"name": problem["name"], "passed": passed, "reason": reason, "output": output[-2000:]}


def extract_checks(problems: list[dict], completions: list[list[str]]) -> list[tuple[dict, str]]:
    """One (problem, proof) per completion, seed by seed in the order of `completions`."""
    return [
        (problem, extract_proof(text, problem["name"]))
        for row in completions
        for text, problem in zip(row, problems, strict=True)
    ]


def build_report(
    settings: dict,
    seeds: list[int],
    completions: list[list[str]],
    checks: list[tuple[dict, str]],
    verdicts: list[dict],
) -> dict:
    """The result file: `settings`, then each seed's rows and pass@1, and the mean over seeds. `checks` and
    `verdicts` run seed by seed as `extract_checks` returns them."""
    problems = len(completions[0])
    runs = []
    for index, (seed, texts) in enumerate(zip(seeds, completions, strict=True)):
        block = slice(index * problems, (index + 1) * problems)
        rows = [
            {**verdict, "completion": text, "proof": proof}
            for verdict, text, (_, proof) in zip(verdicts[block], texts, checks[block], strict=True)
        ]
        passed = sum(row["passed"] for row in rows)
        runs.append({"seed": seed, "passed": passed, "pass_at_1": passed / problems, "rows": rows})
    return {
        **settings,
        "problems": problems,
        "max_tokens": MAX_PROOF_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "mean_pass_at_1": sum(run["pass_at_1"] for run in runs) / len(runs),
        "runs": runs,
    }

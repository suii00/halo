"""Scores a model on miniF2F in Lean 4: one whole proof per problem, checked by Lean, reported as pass@1.

Runs on Modal: `modal run competition/lean_eval/minif2f.py --model <hub id or volume path> --split valid`.
Generation uses Halo's vLLM image on one H100; each proof is checked in a container holding Lean and
Mathlib at the commit DeepSeek-Prover-V1.5 pins, which the problem file is written for.
"""

import json
import logging
import random
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

LEAN_TOOLCHAIN = "leanprover/lean4:v4.9.0-rc1"
MATHLIB_COMMIT = "2f65ba7f1a9144b20c8e7358513548e317d26de1"
PROBLEMS_URL = (
    "https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/"
    "2c4ba9119eef74d0d611f494261b2c5bae98c69a/datasets/minif2f.jsonl"
)
# Lean's kernel axioms. Anything else (sorryAx, a declared axiom, native_decide's ofReduceBool) fails a proof.
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
CHECK_TIMEOUT_SECONDS = 300
MAX_PROOF_TOKENS = 2048
MAX_MODEL_LENGTH = 8192
TEMPERATURE = 1.0
TOP_P = 0.95

MATHLIB_DIR = "/lean/mathlib4"
CACHE_DIR = "/cache"

app = modal.App("halo-lean-eval")
cache = modal.Volume.from_name("halo-lean", create_if_missing=True, version=2)


def build_mathlib() -> None:
    """Compiles Mathlib into the image: the cache server no longer holds this commit's build."""
    warm = Path("/tmp/warm.lean")
    warm.write_text("import Mathlib\nimport Aesop\nexample : (2 : ℕ) + 2 = 4 := by norm_num\n")
    subprocess.run(["lake", "build"], cwd=MATHLIB_DIR, check=True)
    subprocess.run(["lake", "env", "lean", str(warm)], cwd=MATHLIB_DIR, check=True)


lean_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "git", "ca-certificates")
    .run_commands(
        "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
        f" | sh -s -- -y --default-toolchain {LEAN_TOOLCHAIN}",
    )
    .env({"PATH": "/root/.elan/bin:/usr/local/bin:/usr/bin:/bin"})
    .run_commands(
        f"mkdir -p {MATHLIB_DIR} && cd {MATHLIB_DIR} && git init -q"
        " && git remote add origin https://github.com/leanprover-community/mathlib4"
        f" && git fetch -q --depth 1 origin {MATHLIB_COMMIT} && git checkout -q FETCH_HEAD",
    )
    .run_function(build_mathlib, cpu=32, memory=65536, timeout=3 * 3600)
)

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        # Modal looks for `python`, and the image has only `python3`.
        setup_dockerfile_commands=['RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{CACHE_DIR}/hf"})
)

with vllm_image.imports():
    from vllm import LLM, SamplingParams


def build_prompt(problem: dict) -> str:
    code = problem["header"] + problem["informal_prefix"] + problem["formal_statement"]
    return (
        "Complete the following Lean 4 code. It is checked with Lean 4.9.0 and Mathlib. "
        "Answer with the complete code in one ```lean4 block.\n\n"
        f"```lean4\n{code}```"
    )


def extract_proof(completion: str, problem: dict) -> str:
    """The tactic block that follows the problem's `:= by`, taken from the last code block of `completion`.

    The statement itself always comes from the problem, so a completion that restates the theorem
    differently cannot change what is proved.
    """
    blocks = re.findall(r"```(?:lean4?|Lean4?)?[ \t]*\n(.*?)(?:```|\Z)", completion, flags=re.DOTALL)
    code = blocks[-1] if blocks else completion
    restated = re.search(rf"\b(?:theorem|lemma)\s+{re.escape(problem['name'])}\b", code)
    if restated:
        after = code[restated.end() :]
        opening = re.search(r":=\s*by\b[ \t]*\n?", after)
        code = after[opening.end() :] if opening else ""
    lines = code.rstrip().splitlines()
    first = next((line for line in lines if line.strip()), "")
    if first and not first[0].isspace():
        lines = ["  " + line for line in lines]
    return "\n".join(lines) + "\n"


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


@app.function(image=lean_image, cpu=2, memory=8192, timeout=CHECK_TIMEOUT_SECONDS + 120, max_containers=32)
def check_proof(problem: dict, proof: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as handle:
        handle.write(build_lean_file(problem, proof))
    try:
        run = subprocess.run(
            ["lake", "env", "lean", handle.name],
            cwd=MATHLIB_DIR,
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


@app.function(image=vllm_image, gpu="H100", volumes={CACHE_DIR: cache}, timeout=3600)
def generate(model: str, prompts: list[str], seed: int) -> list[str]:
    engine = LLM(model=model, max_model_len=MAX_MODEL_LENGTH, seed=seed)
    cache.commit()
    sampling = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_PROOF_TOKENS, seed=seed)
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    return [output.outputs[0].text for output in engine.chat(conversations, sampling)]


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


@app.local_entrypoint()
def main(model: str, out: str, split: str = "valid", limit: int = 0, seed: int = 0) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    problems = load_problems(split, limit)
    completions = generate.remote(model, [build_prompt(problem) for problem in problems], seed)
    proofs = [extract_proof(completion, problem) for completion, problem in zip(completions, problems, strict=True)]
    verdicts = list(check_proof.starmap(zip(problems, proofs, strict=True)))
    passed = sum(verdict["passed"] for verdict in verdicts)
    report = {
        "model": model,
        "split": split,
        "seed": seed,
        "problems": len(problems),
        "passed": passed,
        "pass_at_1": passed / len(problems),
        "rows": [
            {**verdict, "completion": completion, "proof": proof}
            for verdict, completion, proof in zip(verdicts, completions, proofs, strict=True)
        ],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info(
        "pass@1 %d/%d = %.3f (%s, %s, seed %d) -> %s",
        passed,
        len(problems),
        report["pass_at_1"],
        model,
        split,
        seed,
        out,
    )


@app.local_entrypoint()
def selfcheck() -> None:
    """Runs the checker on proofs whose verdict is known, and raises when one comes out wrong."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    header = (
        "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\nopen BigOperators Real Nat Topology Rat\n\n"
    )
    problem = {
        "name": "halo_selfcheck",
        "header": header,
        "formal_statement": "theorem halo_selfcheck (a b : ℕ) : a + b = b + a := by\n",
    }
    cases = {
        "correct": ("  omega\n", True),
        "wrong": ("  rfl\n", False),
        "sorry": ("  sorry\n", False),
        "native_decide": ("  have : (2 : ℕ) + 2 = 4 := by native_decide\n  omega\n", False),
        "shadowed": ("  sorry\n\nnamespace Shadow\ntheorem halo_selfcheck : True := trivial\n", False),
    }
    verdicts = list(check_proof.starmap((problem, proof) for proof, _ in cases.values()))
    wrong = []
    for (label, (_, expected)), verdict in zip(cases.items(), verdicts, strict=True):
        logger.info("%s: passed=%s (%s), expected %s", label, verdict["passed"], verdict["reason"], expected)
        if verdict["passed"] != expected:
            wrong.append(label)
    if wrong:
        raise SystemExit(f"checker gave the wrong verdict on: {', '.join(wrong)}")

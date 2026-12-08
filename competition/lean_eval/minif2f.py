"""Scores a model on miniF2F in Lean 4: one whole proof per problem, checked by Lean, reported as pass@1.

Runs on Modal: `modal run competition/lean_eval/minif2f.py::main --model <hub id> --out <file>`, with
`--adapter <path on the halo-lean Volume, or a Hub ID>` to score a LoRA checkpoint served beside that base.
Halo's vLLM image generates on one H100, loading the model once for every seed; each proof is checked in a
container holding Lean and Mathlib at the commit DeepSeek-Prover-V1.5 pins, which the problems are written for.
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
from proof_text import build_prompt, extract_proof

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
MAX_PROOF_TOKENS = 4096
MAX_MODEL_LENGTH = 8192
MAX_LORA_RANK = 64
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
    .add_local_python_source("proof_text")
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
    .add_local_python_source("proof_text")
)

with vllm_image.imports():
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest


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


@app.function(image=vllm_image, gpu="H100", volumes={CACHE_DIR: cache}, timeout=2 * 3600)
def generate(model: str, adapter: str, prompts: list[str], seeds: list[int]) -> list[list[str]]:
    """One completion per prompt for each seed, in the order of `seeds`; `adapter` is a path under the
    Volume or else a Hub ID, or empty for the base model."""
    lora = {"enable_lora": True, "max_lora_rank": MAX_LORA_RANK} if adapter else {}
    engine = LLM(model=model, max_model_len=MAX_MODEL_LENGTH, seed=seeds[0], **lora)
    request = None
    if adapter:
        on_volume = Path(CACHE_DIR) / adapter
        request = LoRARequest("adapter", 1, str(on_volume) if on_volume.is_dir() else snapshot_download(adapter))
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    completions = []
    for seed in seeds:
        sampling = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_PROOF_TOKENS, seed=seed)
        completions.append(
            [output.outputs[0].text for output in engine.chat(conversations, sampling, lora_request=request)]
        )
    return completions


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
def main(model: str, out: str, adapter: str = "", split: str = "test", seeds: str = "0,1,2", limit: int = 0) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_list = [int(seed) for seed in seeds.split(",")]
    problems = load_problems(split, limit)
    prompts = [
        build_prompt(problem["header"] + problem["informal_prefix"] + problem["formal_statement"])
        for problem in problems
    ]
    completions = generate.remote(model, adapter, prompts, seed_list)
    proofs = [
        [extract_proof(text, problem["name"]) for text, problem in zip(row, problems, strict=True)]
        for row in completions
    ]
    checks = [(problem, proof) for row in proofs for problem, proof in zip(problems, row, strict=True)]
    verdicts = iter(list(check_proof.starmap(checks)))
    runs = []
    for seed, texts, seed_proofs in zip(seed_list, completions, proofs, strict=True):
        rows = [
            {**next(verdicts), "completion": text, "proof": proof}
            for text, proof in zip(texts, seed_proofs, strict=True)
        ]
        passed = sum(row["passed"] for row in rows)
        runs.append({"seed": seed, "passed": passed, "pass_at_1": passed / len(problems), "rows": rows})
        logger.info("seed %d: pass@1 %d/%d = %.4f", seed, passed, len(problems), passed / len(problems))
    mean = sum(run["pass_at_1"] for run in runs) / len(runs)
    report = {
        "model": model,
        "adapter": adapter,
        "split": split,
        "problems": len(problems),
        "max_tokens": MAX_PROOF_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "mean_pass_at_1": mean,
        "runs": runs,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("mean pass@1 %.4f over seeds %s (%s, %s) -> %s", mean, seeds, model, split, out)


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

"""Scores a model on miniF2F in Lean 4: one whole proof per problem, checked by Lean, reported as pass@1.

Runs on Modal: `modal run competition/lean_eval/minif2f.py::main --model <hub id> --out <file>`, with
`--adapter <path on the halo-lean Volume, or a Hub ID>` to score a LoRA checkpoint served beside that base.
Halo's vLLM image generates on one H100, loading the model once for every seed; each proof is checked in a
container holding Lean and Mathlib at the commit DeepSeek-Prover-V1.5 pins, which the problems are written for.
"""

import json
import logging
import subprocess
from pathlib import Path

import generation
import modal
import scoring
from scoring import LEAN_TOOLCHAIN, MATHLIB_COMMIT, MATHLIB_DIR

logger = logging.getLogger(__name__)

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
    .add_local_python_source("proof_text", "scoring", "generation")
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
    .add_local_python_source("proof_text", "scoring", "generation")
)

with vllm_image.imports():
    from huggingface_hub import snapshot_download


@app.function(image=lean_image, cpu=2, memory=8192, timeout=scoring.CHECK_TIMEOUT_SECONDS + 120, max_containers=32)
def check_proof(problem: dict, proof: str) -> dict:
    return scoring.check_proof(problem, proof)


@app.function(image=lean_image, cpu=8, memory=16384, volumes={CACHE_DIR: cache}, timeout=3600)
def archive_lean() -> int:
    """Packs the image's Lean toolchain and built Mathlib into `lean/lean4-mathlib.tar.gz` on the Volume, with
    paths from `/`, and returns the archive's size in bytes. `evaluate.py` unpacks it in the Halo image."""
    archive = Path(CACHE_DIR) / "lean" / "lean4-mathlib.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "-czf", str(archive), "--exclude=.git", "-C", "/", "root/.elan", MATHLIB_DIR.lstrip("/")],
        check=True,
    )
    cache.commit()
    return archive.stat().st_size


@app.function(image=vllm_image, gpu="H100", volumes={CACHE_DIR: cache}, timeout=2 * 3600)
def generate(model: str, adapter: str, prompts: list[str], seeds: list[int]) -> list[list[str]]:
    """One completion per prompt for each seed, in the order of `seeds`; `adapter` is a path under the
    Volume or else a Hub ID, or empty for the base model."""
    on_volume = Path(CACHE_DIR) / adapter
    path = "" if not adapter else str(on_volume) if on_volume.is_dir() else snapshot_download(adapter)
    return generation.generate_with_vllm(model, path, prompts, seeds)


@app.local_entrypoint()
def main(model: str, out: str, adapter: str = "", split: str = "test", seeds: str = "0,1,2", limit: int = 0) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_list = [int(seed) for seed in seeds.split(",")]
    problems = scoring.load_problems(split, limit)
    completions = generate.remote(model, adapter, scoring.build_prompts(problems), seed_list)
    checks = scoring.extract_checks(problems, completions)
    verdicts = list(check_proof.starmap(checks))
    settings = {"model": model, "adapter": adapter, "split": split}
    report = scoring.build_report(settings, seed_list, completions, checks, verdicts)
    for run in report["runs"]:
        logger.info("seed %d: pass@1 %d/%d = %.4f", run["seed"], run["passed"], len(problems), run["pass_at_1"])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("mean pass@1 %.4f over seeds %s (%s, %s) -> %s", report["mean_pass_at_1"], seeds, model, split, out)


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

"""Scores a model on miniF2F inside a Halo image, with no other service:
`python3 competition/lean_eval/evaluate.py --model <hub id> [--adapter <hub id or path>] --out <file>`.

Unpacks a prebuilt Lean toolchain and Mathlib from HuggingFace on first use, generates on one GPU and checks
every proof with Lean on the machine's CPUs. It generates with vLLM in Halo's serving image, the engine the
reported scores were measured on, and with transformers in the training image, which holds no vLLM. Run it as
root: the archive unpacks to `/root/.elan` and `/lean/mathlib4`, the paths Mathlib was built at.
"""

import argparse
import importlib.util
import json
import logging
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import generation
import scoring
from huggingface_hub import hf_hub_download, snapshot_download

logger = logging.getLogger(__name__)

LEAN_ARCHIVE_REPO = "ankounabe114/lean4-mathlib-minif2f-prebuilt"
LEAN_ARCHIVE_FILE = "lean4-mathlib.tar.gz"


def install_lean() -> None:
    """Downloads and unpacks the archive when the built Mathlib is absent."""
    if (Path(scoring.MATHLIB_DIR) / ".lake" / "build").is_dir():
        return
    start = time.monotonic()
    archive = hf_hub_download(LEAN_ARCHIVE_REPO, LEAN_ARCHIVE_FILE, repo_type="dataset")
    downloaded = time.monotonic()
    subprocess.run(["tar", "-xzf", archive, "-C", "/"], check=True)
    logger.info(
        "Lean and Mathlib: downloaded in %.0f s, unpacked in %.0f s", downloaded - start, time.monotonic() - downloaded
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--engine", choices=["vllm", "transformers"], default="")
    parser.add_argument("--batch-size", type=int, default=32, help="transformers engine only")
    parser.add_argument("--check-workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    install_lean()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    problems = scoring.load_problems(args.split, args.limit)
    start = time.monotonic()
    engine = args.engine or ("vllm" if importlib.util.find_spec("vllm") else "transformers")
    adapter = args.adapter
    if adapter and not Path(adapter).is_dir():
        adapter = snapshot_download(adapter)
    prompts = scoring.build_prompts(problems)
    if engine == "vllm":
        completions = generation.generate_with_vllm(args.model, adapter, prompts, seeds)
    else:
        completions = generation.generate_with_transformers(args.model, adapter, prompts, seeds, args.batch_size)
    generated = time.monotonic()
    checks = scoring.extract_checks(problems, completions)
    with ThreadPoolExecutor(args.check_workers) as pool:
        verdicts = list(pool.map(lambda check: scoring.check_proof(*check), checks))
    logger.info("generated in %.0f s, checked in %.0f s", generated - start, time.monotonic() - generated)
    settings = {"model": args.model, "adapter": args.adapter, "split": args.split, "engine": engine}
    report = scoring.build_report(settings, seeds, completions, checks, verdicts)
    for run in report["runs"]:
        logger.info("seed %d: pass@1 %d/%d = %.4f", run["seed"], run["passed"], len(problems), run["pass_at_1"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("mean pass@1 %.4f over seeds %s -> %s", report["mean_pass_at_1"], args.seeds, args.out)


if __name__ == "__main__":
    main()

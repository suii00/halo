"""Trains the Lean proof adapter with Halo on Modal: `modal run competition/lean_eval/train.py --run <name>`.
`--resume <checkpoint on the Volume> --epochs 2` continues that checkpoint's run into a second epoch.

The job runs `halo launch sft` on the recipe, on one H100, and keeps the checkpoints, the console log and
the GPU memory samples on the `halo-lean` Volume under `checkpoints/<name>` and `logs/<name>`.
"""

import subprocess
from pathlib import Path

import modal

RECIPE = "examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml"
ROOT = "/mnt/halo"
# `.parent` three times, not `parents[2]`: the container imports this file from /root, which has no such parent.
REPOSITORY = Path(__file__).resolve().parent.parent.parent
TIMEOUT_SECONDS = 100 * 60
MEMORY_SAMPLE_SECONDS = 5

app = modal.App("halo-lean-train")
volume = modal.Volume.from_name("halo-lean", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        # Modal looks for `python`, which an image with only `python3` lacks.
        setup_dockerfile_commands=['RUN command -v python || ln -s "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{ROOT}/hf",
            "HF_DATASETS_CACHE": f"{ROOT}/hf/datasets",
            "TMPDIR": f"{ROOT}/tmp",
            "HALO_DATA_ROOT": ROOT,
        }
    )
    .add_local_file(REPOSITORY / RECIPE, "/recipes/lean.yaml")
)


@app.function(image=image, gpu="H100", volumes={ROOT: volume}, timeout=TIMEOUT_SECONDS)
def train(run: str, max_steps: int, resume: str, epochs: float) -> int:
    """Runs the recipe and returns the trainer's exit code. `max_steps` and `epochs` of 0 keep the recipe's one
    epoch; `resume` is a checkpoint under the Volume, whose weights, step and LR schedule the run continues."""
    output = Path(ROOT) / "checkpoints" / run
    # Halo refuses an output directory that already holds files, so the job's own logs sit beside it.
    logs = Path(ROOT) / "logs" / run
    logs.mkdir(parents=True, exist_ok=True)
    (Path(ROOT) / "tmp").mkdir(exist_ok=True)
    command = ["halo", "launch", "sft", "/recipes/lean.yaml", "-n", "1", f"--output_dir={output}"]
    if max_steps > 0:
        command += [f"--max_steps={max_steps}", f"--save_steps={max_steps}"]
    if epochs > 0:
        command.append(f"--num_train_epochs={epochs}")
    if resume:
        command.append(f"--resume_from_checkpoint={Path(ROOT) / resume}")
    with (logs / "gpu_memory_mib.csv").open("w") as samples, (logs / "console.log").open("w") as console:
        sampler = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-l",
                str(MEMORY_SAMPLE_SECONDS),
            ],
            stdout=samples,
        )
        try:
            trainer = subprocess.run(command, cwd="/workspace", stdout=console, stderr=subprocess.STDOUT, check=False)
        finally:
            sampler.terminate()
            volume.commit()
    return trainer.returncode


@app.local_entrypoint()
def main(run: str, max_steps: int = 0, resume: str = "", epochs: float = 0.0) -> None:
    code = train.remote(run, max_steps, resume, epochs)
    if code != 0:
        raise SystemExit(f"the trainer exited with {code}; read logs/{run}/console.log on the halo-lean Volume")

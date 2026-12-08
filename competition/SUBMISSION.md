# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @suii00
- Branch of the public fork that holds the final code: work

## What changed and why

Gemma 4 26B-A4B learns to write whole Lean 4 proofs. Halo SFT trains LoRA on the model's attention
projections for two epochs on 29,681 proofs from Goedel-LM/Lean-workbook-proofs, on one H100. Proofs whose
statement matches a miniF2F problem of either split, exactly or nearly, are left out of training. The
one-epoch and the two-epoch checkpoint were compared on miniF2F valid, and the two-epoch one scored higher
there, so it is the one reported. The eval
asks for one proof per miniF2F test problem and counts it only when Lean 4.9 with Mathlib accepts it on the
kernel axioms alone. The recipe is `examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml`, and the
data, training and eval code is in `competition/lean_eval/`.

## Result

miniF2F test pass@1, as a fraction of 244 problems and the mean over 3 sampling seeds: 0.07923 for the base
model, 0.23224 with the adapter. Both models get the same prompt, one completion per problem, temperature
1.0, top_p 0.95 and max_tokens 4096, on vLLM 0.32.0 on one H100. A proof passes when Lean 4.9.0-rc1 with
Mathlib 2f65ba7 accepts it within 300 s. The training seed is 42.

- Sampling seed 0: 0.08197 base, 0.24180 with the adapter
- Sampling seed 1: 0.08197 base, 0.22541 with the adapter
- Sampling seed 2: 0.07377 base, 0.22951 with the adapter
- The one-epoch checkpoint, not the one submitted: 0.24180, 0.23770 and 0.21311 at seeds 0, 1 and 2

## How to reproduce

The adapter is `ankounabe114/gemma-4-26b-a4b-lean4-lora` on HuggingFace and the training rows are the dataset
`ankounabe114/lean-workbook-proofs-minif2f-filtered`. `run.command` scores the adapter on miniF2F test at
seeds 0, 1 and 2; without `--adapter` it scores the base model. It needs 1 GPU and was measured on H100. It
runs inside a Halo image: it unpacks a prebuilt Lean and Mathlib from HuggingFace (50 s in the Halo image),
generates with vLLM in `halo:vllm-0.32.0-1.3.0`, or with transformers in the training image, and checks the
proofs on the CPUs. It was run on 20 valid problems in each image, and both commands below on 5 valid
problems at one seed in the vLLM image. The reported scores come from the Modal runner,
`competition/lean_eval/minif2f.py`, with the same prompts, sampling settings and checker. The first command
scores the base model, the second the adapter:

```bash
python3 competition/lean_eval/evaluate.py --model google/gemma-4-26B-A4B-it --out base.json
python3 competition/lean_eval/evaluate.py --model google/gemma-4-26B-A4B-it --adapter ankounabe114/gemma-4-26b-a4b-lean4-lora --out tuned.json
```

`competition/lean_eval/Dockerfile.checker` builds the checker alone, Lean v4.9.0-rc1 with Mathlib `2f65ba7`,
as a Docker image that runs a five-case self-check and checks the proofs of a result file again.

## What it builds on

- Training proofs: [Goedel-LM/Lean-workbook-proofs](https://huggingface.co/datasets/Goedel-LM/Lean-workbook-proofs), revision b731852.
- Eval problems: the miniF2F file of [DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5/blob/2c4ba9119eef74d0d611f494261b2c5bae98c69a/datasets/minif2f.jsonl).
- Proof checker: [Mathlib](https://github.com/leanprover-community/mathlib4/tree/2f65ba7f1a9144b20c8e7358513548e317d26de1) at the commit DeepSeek-Prover-V1.5 pins, with Lean v4.9.0-rc1.

## Limits

One training run, and two checkpoints scored: on test they differ by one proof in 732, so the second epoch's
gain on valid did not carry over. The second epoch is a warm restart with a fresh optimizer. The eval is whole-proof pass@1 with no search and
no retries. Of the training proofs, 50 sampled ones were checked in the eval's Lean environment (49 passed,
1 timed out); the rest were not rechecked.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suii00, 2026-12-07

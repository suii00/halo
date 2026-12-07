# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): not an optimization track
- Reference row (optimization tracks): none
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Gemma 4 26B-A4B learns to write whole Lean 4 proofs. Halo SFT trains LoRA on the model's attention
projections for one epoch on 29,681 proofs from Goedel-LM/Lean-workbook-proofs, on one H100. Proofs whose
statement matches a miniF2F problem of either split, exactly or nearly, are left out of training. The eval
asks for one proof per miniF2F test problem and counts it only when Lean 4.9 with Mathlib accepts it on the
kernel axioms alone. The recipe is `examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml`, and the
data, training and eval code is in `competition/lean_eval/`.

## Result

miniF2F test pass@1, as a fraction of 244 problems and the mean over 3 sampling seeds: 0.07924 for the base
model, 0.23087 with the adapter. Both models get the same prompt, one completion per problem, temperature
1.0, top_p 0.95 and max_tokens 4096, on vLLM 0.32.0 on one H100. A proof passes when Lean 4.9.0-rc1 with
Mathlib 2f65ba7 accepts it within 300 s. The training seed is 42.

- Sampling seed 0: 0.08197 base, 0.24180 with the adapter
- Sampling seed 1: 0.08197 base, 0.23770 with the adapter
- Sampling seed 2: 0.07378 base, 0.21311 with the adapter

## How to reproduce

`run.command` is still empty. Training and eval run on Modal and read a Modal Volume, so neither runs from a
clean checkout until the adapter and the dataset are on HuggingFace. Both need 1 GPU and were measured on
H100. The commands as they ran:

```bash
modal run competition/lean_eval/train.py --run epoch1
modal run competition/lean_eval/minif2f.py::main --model google/gemma-4-26B-A4B-it --adapter checkpoints/epoch1/checkpoint-1447 --out results.json
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

One training run of one epoch, and one checkpoint scored. The eval is whole-proof pass@1 with no search and
no retries. Of the training proofs, 50 sampled ones were checked in the eval's Lean environment (49 passed,
1 timed out); the rest were not rechecked.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @suii00, 2026-12-07

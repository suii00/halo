# Gemma 4 26B-A4B writes Lean 4 proofs

Writeup for the WhiteCircle Halo competition, track `ft-gemma`. Team lead: @suii00

## What this is

A LoRA adapter for `google/gemma-4-26B-A4B-it` that writes a whole Lean 4 proof for a theorem statement, trained
with Halo SFT on one H100. On miniF2F test the share of problems proved at the first attempt goes from 0.079 to
0.232. Every proof is checked by Lean, so the score does not depend on a judge model or on string matching.

Why this task: I have long wanted to check the Lean code that AI models write, so I picked a topic I expect to
keep using. A proof is either accepted by the checker or not, which makes the gain easy to measure and hard to
inflate. The model is a compact one, with about 4B active parameters, but it let me bring post-training and this
interest together.

## Artifacts

- Adapter: https://huggingface.co/ankounabe114/gemma-4-26b-a4b-lean4-lora
- Training data: https://huggingface.co/datasets/ankounabe114/lean-workbook-proofs-minif2f-filtered
- Code: the recipe `examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml` and `competition/lean_eval/`

## Method

**Data.** The training proofs come from Goedel-LM/Lean-workbook-proofs (29,750 proofs). They are written for
the Lean and Mathlib versions the eval uses: of 50 sampled proofs, 49 passed the eval's checker and 1 timed out.
A proof is left out when its statement matches a miniF2F problem of either split: 3 match exactly after
normalization, and 65 reach a Jaccard similarity of 0.5 over token 3-grams. One chat over 4,096 tokens is left
out whole. That leaves 29,681 chats. Each has the Lean file up to `:= by` in the user turn and the complete
file in the assistant turn.

**Training.** Halo's `halo launch sft` with the recipe
`examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml`: LoRA of rank 64 (alpha 128) on the attention
projections of the language model, learning rate 1e-4 with a cosine schedule, rows packed to 4,096 tokens,
batch size 1 with 4 accumulation steps, seed 42. The model's experts stay frozen. One epoch is 1,447 steps
and took 3,445 s on one H100, at 57.25 GB of peak allocated memory. The second epoch is a warm restart from
the first epoch's last checkpoint, with a fresh optimizer, and took 2,905 s.

**Eval.** One completion per problem at temperature 1.0, top_p 0.95 and max_tokens 4096, with vLLM 0.32.0
serving the adapter beside the base model. The prompt is the same for the base model and the adapter. The
tactic block is taken from the answer and placed under the problem file's own statement, so an answer that
restates the theorem differently cannot change what is proved. Lean v4.9.0-rc1 with Mathlib `2f65ba7` checks
the file with a 300 s limit, and the theorem must depend on `propext`, `Classical.choice` and `Quot.sound`
alone, which fails `sorry` and `native_decide`. Each model is scored at sampling seeds 0, 1 and 2.

**Choosing the checkpoint.** The one-epoch and the two-epoch checkpoint were compared on miniF2F valid. The
two-epoch one scored higher there, so it is the one submitted. Test was not used for the choice.

## Results

Mean pass@1 over 3 sampling seeds, 244 problems per split. The numbers in brackets are proofs accepted per seed.

| Model | valid | test |
|---|---|---|
| Base model | 0.0833 (22, 23, 16) | 0.0792 (20, 20, 18) |
| One epoch | 0.2322 (58, 56, 56) | 0.2309 (59, 58, 52) |
| Two epochs, submitted | 0.2500 (58, 63, 62) | 0.2322 (59, 55, 56) |

On test, the base model proves 31 problems at one seed or more and the submitted adapter 83; at all three
seeds, 11 and 31. (The one-epoch checkpoint also proves 83 at one seed or more, and 32 at each seed.) With the
base model 10, 9 and 13 answers at the three seeds fail on a forbidden axiom. With the adapter none do: its
failures are Lean errors in the proof, and one timeout.

The second epoch added 13 proofs in 732 on valid and 1 on test. Its gain did not carry over to test.

## How to reproduce

Scoring is one script. It runs inside a Halo image with one GPU and needs no other service. The first
command scores the base model and the second the adapter:

```bash
python3 competition/lean_eval/evaluate.py --model google/gemma-4-26B-A4B-it --out base.json
python3 competition/lean_eval/evaluate.py --model google/gemma-4-26B-A4B-it --adapter ankounabe114/gemma-4-26b-a4b-lean4-lora --out tuned.json
```

On first use the script downloads a prebuilt Lean v4.9.0-rc1 and Mathlib from
https://huggingface.co/datasets/ankounabe114/lean4-mathlib-minif2f-prebuilt and unpacks it: 12 s to download
and 38 s to unpack in `halo:hopper-1.3.0`, with no rebuild and no restart. Mathlib's cache server no longer
holds the 2024 commit, so the archive stands in for a build from source. The script generates with vLLM in
`halo:vllm-0.32.0-1.3.0`, the engine the scores above were measured on. The training image holds no vLLM, and
there it generates with transformers, which is slow: 458 s to load the model and write 20 completions.

This script was run on 20 valid problems in each image (6, 9 and 6 proofs at three seeds with vLLM; 5 at one
seed with transformers). Both commands above were also run in the vLLM image on 5 valid problems at seed 0
(`--split valid --limit 5 --seeds 0`): the base model proved 0 of them and the adapter 1. The scores in the
table come from the Modal runner, which shares the prompts, the
sampling settings and the checker code, and ran the full splits:

```bash
modal run competition/lean_eval/train.py --run epoch1
modal run competition/lean_eval/train.py --run epoch2 --resume checkpoints/epoch1/checkpoint-1447 --epochs 2
modal run competition/lean_eval/minif2f.py::main --model google/gemma-4-26B-A4B-it --out base.json
modal run competition/lean_eval/minif2f.py::main --model google/gemma-4-26B-A4B-it --adapter ankounabe114/gemma-4-26b-a4b-lean4-lora --out tuned.json
```

`competition/lean_eval/training_data.py` rebuilds the training rows.

The checker also builds as a Docker image of its own, for checking proofs with no GPU and no Halo image.
`competition/lean_eval/Dockerfile.checker` pins Lean v4.9.0-rc1 and Mathlib `2f65ba7` by unpacking the same
archive at a fixed revision and checking its SHA-256. The path above, which needs no Docker, stays as it is.

```bash
cd competition/lean_eval
docker build --platform linux/amd64 -f Dockerfile.checker -t lean-minif2f-checker .
docker run --rm --platform linux/amd64 lean-minif2f-checker
docker run --rm --platform linux/amd64 -v "$PWD/results:/results:ro" lean-minif2f-checker python3 recheck.py --results /results/lora-epoch2-test.json --out /tmp/recheck.json
```

The second command runs five proofs whose verdict is known: a correct one, a wrong one, one with `sorry`, one
with `native_decide`, and one that hides `sorry` behind a second theorem of the same name. The third checks
the proofs of a result file again. On an Apple Silicon laptop, where Docker emulates amd64, the build took
3 min 45 s and the five cases 3 s (14 s with container start). Checking the first 20 rows of each seed of the
test result again took 96 s and gave every one of the 60 verdicts the file records. The image was not built
on an x86 host, and the whole result file was not checked again in it.

## Third-party materials

- Model: `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, Apache-2.0.
- Training proofs: `Goedel-LM/Lean-workbook-proofs`, revision `b731852af8d8ab11498fda27bce9020738c01c59`. Its
  card states no license. Its authors release it through the Goedel-Prover repository, which is MIT, and the
  statements come from Lean Workbook, which is Apache-2.0. The filtered rows, with their chat wrapping, are
  published under Apache-2.0; the source proofs keep the MIT notice of their authors' repository, and the
  dataset card credits the source.
- Eval problems: the miniF2F file of DeepSeek-Prover-V1.5, commit `2c4ba9119eef74d0d611f494261b2c5bae98c69a`.
- Checker: Lean v4.9.0-rc1 and Mathlib at commit `2f65ba7f1a9144b20c8e7358513548e317d26de1`.
- Serving: vLLM 0.32.0 in Halo's image `halo:vllm-0.32.0-1.3.0`. Training: `halo:hopper-1.3.0`.

## Platforms used

Modal ran everything: both training runs on one H100, every generation job with vLLM on one H100, and the
Lean checks in CPU containers (732 checks per eval). A Modal Volume holds the model weights, the training
rows and the checkpoints. The whole project, trial runs and evals included, cost about $22.40 at Modal's
metered rates: about $22.20 came out of Modal credits, and $0.20 of storage and network egress fell under
Modal's free allowances. Modal revises its billing summary for some minutes after a run, so the figures are
rounded to ten cents.

## Limits

- One training run and one training seed.
- Whole-proof pass@1 with no search, no retries and no feedback from Lean.
- The duplicate filter compares statements as text, so a reworded miniF2F problem would pass it.
- The second epoch is a warm restart, which differs from an uninterrupted two-epoch run.
- The Modal-free scoring script ran on 20 problems only. The full splits were scored through Modal.
- Sampling is not bit-reproducible across runs: the same seeds on the same 20 problems gave 7, 7, 7 and 6, 9, 6.
- The checker is the 2024 Lean and Mathlib that earlier provers report on, chosen so the numbers compare with
  theirs. Nothing was scored on a current Mathlib, and moving to it is future work.

## Agents

Claude Code (claude-fable-5-2) wrote the code and ran the jobs under the participant's direction.

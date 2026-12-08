---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
datasets:
- ankounabe114/lean-workbook-proofs-minif2f-filtered
tags:
- base_model:adapter:google/gemma-4-26B-A4B-it
- lora
- lean4
- theorem-proving
- halo
---

# Gemma 4 26B-A4B, Lean 4 whole-proof LoRA

A LoRA adapter that teaches [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
to write a whole Lean 4 proof for a given theorem statement. It was made for the WhiteCircle Halo competition,
trained with [Halo](https://github.com/whitecircle/halo) (track `ft-gemma`). The writeup is at
https://huggingface.co/spaces/ankounabe114/gemma4-lean4-halo-writeup. The adapter follows the base model's license, Apache-2.0.

## Results

miniF2F, one proof per problem, mean pass@1 over sampling seeds 0, 1 and 2. A proof passes when Lean accepts it.

| Model | valid (244) | test (244) |
|---|---|---|
| Base model | 0.0833 (22, 23, 16) | 0.0792 (20, 20, 18 proofs) |
| One epoch | 0.2322 (58, 56, 56) | 0.2309 (59, 58, 52) |
| Two epochs, this adapter | 0.2500 (58, 63, 62) | 0.2322 (59, 55, 56) |

The two-epoch checkpoint was chosen on valid. On test the two checkpoints are one proof apart in 732.

Eval settings, the same for every row: temperature 1.0, top_p 0.95, max_tokens 4096, vLLM 0.32.0 on one H100.
The checker is Lean v4.9.0-rc1 with Mathlib at commit `2f65ba7f1a9144b20c8e7358513548e317d26de1`, a 300 s limit
per proof, and a proof counts only if its theorem depends on `propext`, `Classical.choice` and `Quot.sound`
alone, so `sorry` and `native_decide` fail. The problems are the miniF2F file of DeepSeek-Prover-V1.5 at commit
`2c4ba9119eef74d0d611f494261b2c5bae98c69a`. The statement checked is always the problem file's own, whatever the
model writes.

## Prompt

The user turn is the text below followed by the Lean file up to the theorem's `:= by` in a `lean4` block. The
model answers with the complete file in one `lean4` block.

```text
Complete the following Lean 4 code. It is checked with Lean 4.9.0 and Mathlib. Answer with Lean code only: the complete file in one ```lean4 block, with no explanation before or after it.
```

## Training

- Data: 29,681 proofs, [ankounabe114/lean-workbook-proofs-minif2f-filtered](https://huggingface.co/datasets/ankounabe114/lean-workbook-proofs-minif2f-filtered),
  built from Goedel-LM/Lean-workbook-proofs with the proofs that match a miniF2F problem left out.
- Base model revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- LoRA on `q_proj`, `k_proj`, `v_proj` and `o_proj` of the language model: rank 64, alpha 128, dropout 0.05.
- Learning rate 1e-4, cosine schedule, 20 warm-up steps; batch size 1 with 4 accumulation steps; rows packed
  to 4,096 tokens; seed 42; 2,894 steps over two epochs.
- One H100 on Modal, image `halo:hopper-1.3.0`: 3,445 s for the first epoch and 2,905 s for the second.
- The second epoch is a warm restart from the first epoch's last checkpoint. That checkpoint holds the adapter
  and the LR schedule but no optimizer state, so the optimizer starts fresh and the learning rate follows the
  two-epoch cosine from 5e-5 down.

The recipe is `examples/sft/gemma4/gemma4-26b-a4b-lean-workbook-lora.yaml` and the data, training and eval code
is in `competition/lean_eval/` of the submission's repository.

## Use with vLLM

```python
from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

engine = LLM(model="google/gemma-4-26B-A4B-it", max_model_len=8192, enable_lora=True, max_lora_rank=64)
adapter = LoRARequest("lean", 1, snapshot_download("ankounabe114/gemma-4-26b-a4b-lean4-lora"))
sampling = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)
outputs = engine.chat([[{"role": "user", "content": prompt}]], sampling, lora_request=adapter)
```

## Limits

- One training run and one training seed. Sampling seeds differ by up to 7 proofs in 244.
- Whole-proof pass@1 only: no search, no retries and no feedback from Lean.
- About three quarters of miniF2F stays unsolved, and almost every failure is a Lean error in the proof.
- The second epoch raised valid by 13 proofs in 732 and test by 1, so its gain is within seed noise on test.
- The proofs it learned from are short tactic proofs of competition-style statements. Nothing here measures
  research mathematics, other Lean or Mathlib versions, or a prompt other than the one above.
- Of the training proofs, 50 sampled ones were rechecked in the eval's Lean environment (49 passed, 1 timed
  out). The rest were not rechecked.

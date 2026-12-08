---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- lean4
- theorem-proving
- mathlib
size_categories:
- 10K<n<100K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
---

# Lean Workbook proofs as chats, without the proofs that match miniF2F

29,681 Lean 4 proofs from [Goedel-LM/Lean-workbook-proofs](https://huggingface.co/datasets/Goedel-LM/Lean-workbook-proofs)
(revision `b731852af8d8ab11498fda27bce9020738c01c59`, 29,750 proofs), each written as one chat: the user turn
holds the Lean file up to the theorem's `:= by`, and the assistant turn holds the complete file. It is the
training set of [ankounabe114/gemma-4-26b-a4b-lean4-lora](https://huggingface.co/ankounabe114/gemma-4-26b-a4b-lean4-lora),
made for the WhiteCircle Halo competition, trained with Halo. The writeup is at
https://huggingface.co/spaces/ankounabe114/gemma4-lean4-halo-writeup.

## Source and license

These rows, with the chat wrapping and the filtering, are released under Apache-2.0. The source proofs carry
the MIT License of their authors' repository: the source dataset's own card states no license. Its authors release it through the [Goedel-Prover repository](https://github.com/Goedel-LM/Goedel-Prover),
which is under the MIT License and lists the dataset among its releases. The theorem statements come from Lean
Workbook, which is Apache-2.0. If you reuse the rows, credit Goedel-LM/Lean-workbook-proofs.

The proofs were found by Goedel-Prover-SFT (Lin et al., 2025, [arXiv:2502.07640](https://arxiv.org/abs/2502.07640)),
for statements of [Lean Workbook](https://huggingface.co/datasets/internlm/Lean-Workbook). Nothing in a proof
is changed here: the rows differ from the source only in the chat wrapping and in the 69 proofs left out.

## Files

- `train.jsonl`: one row per proof, `{"problem_id": ..., "messages": [user, assistant]}`.
- `removed.json`: every proof left out, with the miniF2F problem it matched and the similarity, or its token count.

## What is left out, and how

A proof is left out when its theorem statement matches a miniF2F problem of either split, valid or test (488
problems, the miniF2F file of DeepSeek-Prover-V1.5 at commit `2c4ba9119eef74d0d611f494261b2c5bae98c69a`). A
statement is first reduced to its claim: comments, the theorem's name and the trailing `:= by` are dropped.

- Exact match: the two claims are equal once all whitespace is removed. 3 proofs.
- Near match: the claims are split into tokens (identifiers, numbers, single symbols), and the Jaccard
  similarity of their sets of token 3-grams is 0.5 or more. 65 proofs.
- Length: a chat over 4,096 tokens under the Gemma 4 chat template is left out whole, never cut. 1 proof (4,209 tokens).

The code is `competition/lean_eval/training_data.py` and `competition/lean_eval/proof_text.py` in the
submission's repository.

## Limits

- The filter compares statements as text. A problem restated with other variable names, another order of
  hypotheses or an equivalent form passes it, so the set may still hold problems close to miniF2F ones.
- The 0.5 threshold was set once and not tuned. Statements were not compared with any benchmark but miniF2F.
- Of these proofs, 50 sampled ones were rechecked with Lean v4.9.0-rc1 and Mathlib `2f65ba7` (49 passed, 1
  timed out at 300 s). The rest were not rechecked.
- The proofs are machine-found and lean on automation such as `nlinarith`. They are not written for a reader.

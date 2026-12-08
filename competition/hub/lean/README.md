---
license: apache-2.0
tags:
- lean4
- mathlib
---

# Prebuilt Lean v4.9.0-rc1 and Mathlib for checking miniF2F proofs

One archive, `lean4-mathlib.tar.gz` (1.5 GB), made for the WhiteCircle Halo competition. It holds the Lean
toolchain `leanprover/lean4:v4.9.0-rc1` as elan installs it and
[Mathlib](https://github.com/leanprover-community/mathlib4) at commit
`2f65ba7f1a9144b20c8e7358513548e317d26de1`, built from source with `lake build`, without its `.git` folder.
This is the Lean environment DeepSeek-Prover-V1.5 pins for miniF2F. Mathlib's cache server no longer holds the
build of this commit, so it has to be built from source. Unpacking this archive in the Halo image took 38 s.

The archive is for x86_64 Linux and unpacks from `/`, to `/root/.elan` and `/lean/mathlib4`, the paths Mathlib
was built at:

```bash
tar -xzf lean4-mathlib.tar.gz -C /
export PATH=/root/.elan/bin:$PATH
export LEAN_PATH=$(ls -d /lean/mathlib4/.lake/build/lib /lean/mathlib4/.lake/packages/*/.lake/build/lib | paste -sd:)
cd /lean/mathlib4 && lean /path/to/file.lean
```

Run `lean` directly, as above. `lake` would clone Mathlib's dependencies again, because the archive leaves
out their git history.

`competition/lean_eval/evaluate.py` of the submission
[ankounabe114/gemma-4-26b-a4b-lean4-lora](https://huggingface.co/ankounabe114/gemma-4-26b-a4b-lean4-lora)
downloads and unpacks it on first use. The archive is built by `archive_lean` in
`competition/lean_eval/minif2f.py`. SHA-256: `3aeff1539bc61fcc6bedd0c5921830e5d95e7f97de0d3da5b537d91f20c90c6b`.

Lean 4 and Mathlib are Apache-2.0, and so are Mathlib's dependencies in `.lake/packages`.

"""Builds the SFT rows from Goedel-LM/Lean-workbook-proofs, without the proofs whose statement matches a
miniF2F problem of either split exactly or nearly.

`python competition/lean_eval/training_data.py --out <dir>` writes `train.jsonl`, one chat per proof, and
`removed.json`, each proof left out with the problem it matched or its token count: a chat longer than
`--max-tokens` under the model's chat template is left out whole, never cut. Needs `pyarrow` and `transformers`.
"""

import argparse
import io
import json
import logging
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from proof_text import (
    NEAR_DUPLICATE_JACCARD,
    build_answer,
    build_prompt,
    jaccard,
    normalize_statement,
    split_at_proof,
    statement_ngrams,
)
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

PROOFS_URL = (
    "https://huggingface.co/datasets/Goedel-LM/Lean-workbook-proofs/resolve/"
    "b731852af8d8ab11498fda27bce9020738c01c59/data/train-00000-of-00001.parquet"
)
PROBLEMS_URL = (
    "https://raw.githubusercontent.com/deepseek-ai/DeepSeek-Prover-V1.5/"
    "2c4ba9119eef74d0d611f494261b2c5bae98c69a/datasets/minif2f.jsonl"
)


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def find_eval_match(statement: str, problems: list[dict]) -> dict | None:
    """The eval problem `statement` duplicates, with the kind of match, or None."""
    normalized = normalize_statement(statement)
    ngrams = statement_ngrams(statement)
    nearest = max(problems, key=lambda problem: jaccard(ngrams, problem["ngrams"]))
    similarity = jaccard(ngrams, nearest["ngrams"])
    exact = next((problem for problem in problems if problem["normalized"] == normalized), None)
    if exact:
        return {"match": "exact", "problem": exact["name"], "jaccard": 1.0}
    if similarity >= NEAR_DUPLICATE_JACCARD:
        return {"match": "near", "problem": nearest["name"], "jaccard": round(similarity, 3)}
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    problems = [json.loads(line) for line in fetch(PROBLEMS_URL).decode().splitlines() if line.strip()]
    for problem in problems:
        problem["normalized"] = normalize_statement(problem["formal_statement"])
        problem["ngrams"] = statement_ngrams(problem["formal_statement"])

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows, removed, too_long, unparsed = [], [], [], []
    for proof in pq.read_table(io.BytesIO(fetch(PROOFS_URL))).to_pylist():
        parts = split_at_proof(proof["full_proof"], proof["problem_id"])
        if parts is None:
            unparsed.append(proof["problem_id"])
            continue
        preamble, statement, tactics = parts
        match = find_eval_match(statement, problems)
        if match:
            removed.append({"problem_id": proof["problem_id"], **match})
            continue
        code = preamble + statement
        messages = [
            {"role": "user", "content": build_prompt(code)},
            {"role": "assistant", "content": build_answer(code, tactics)},
        ]
        tokens = len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"])
        if tokens > args.max_tokens:
            too_long.append({"problem_id": proof["problem_id"], "tokens": tokens})
            continue
        rows.append({"problem_id": proof["problem_id"], "messages": messages})

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (args.out / "removed.json").write_text(
        json.dumps({"removed": removed, "too_long": too_long, "unparsed": unparsed}, indent=1)
    )
    exact = sum(entry["match"] == "exact" for entry in removed)
    logger.info(
        "kept %d, removed %d exact and %d near (jaccard >= %.2f), %d over %d tokens, unparsed %d -> %s",
        len(rows),
        exact,
        len(removed) - exact,
        NEAR_DUPLICATE_JACCARD,
        len(too_long),
        args.max_tokens,
        len(unparsed),
        args.out,
    )


if __name__ == "__main__":
    main()

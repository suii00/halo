"""Checks the proofs of a result file again, with no model and no GPU:
`python3 competition/lean_eval/recheck.py --results <file from evaluate.py> --out <file>`.

Takes each row's proof as the result file holds it, asks the Lean on this machine for a verdict, and reports
pass@1 per seed beside the file's own. The problems are the split's, downloaded as the scoring run did.
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import scoring

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="check only the first rows of each seed")
    parser.add_argument("--check-workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    report = json.loads(Path(args.results).read_text())
    problems = {problem["name"]: problem for problem in scoring.load_problems(report["split"], 0)}
    runs = [run["rows"][: args.limit] if args.limit > 0 else run["rows"] for run in report["runs"]]
    checks = [(problems[row["name"]], row["proof"]) for rows in runs for row in rows]
    start = time.monotonic()
    with ThreadPoolExecutor(args.check_workers) as pool:
        verdicts = iter(list(pool.map(lambda check: scoring.check_proof(*check), checks)))
    logger.info("checked %d proofs in %.0f s", len(checks), time.monotonic() - start)
    rechecked = []
    for run, rows in zip(report["runs"], runs, strict=True):
        new_rows = [{**next(verdicts), "proof": row["proof"], "recorded_passed": row["passed"]} for row in rows]
        passed = sum(row["passed"] for row in new_rows)
        recorded = sum(row["recorded_passed"] for row in new_rows)
        changed = [row["name"] for row in new_rows if row["passed"] != row["recorded_passed"]]
        logger.info(
            "seed %d: %d of %d pass, the file records %d; verdicts that differ: %s",
            run["seed"],
            passed,
            len(rows),
            recorded,
            ", ".join(changed) or "none",
        )
        rechecked.append({"seed": run["seed"], "passed": passed, "recorded_passed": recorded, "rows": new_rows})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"results": args.results, "runs": rechecked}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

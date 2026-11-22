"""
One row per evaluation result (the json written by scripts/evaluate.py --output) found in the given directories:
per-subset accuracy in %, the final score and the compute ledger. Other json files are skipped.

    python -m analysis.summarize_results results/sft_sweep_d12_baseline [more directories ...]
"""
import glob
import json
import os
import sys

SUBSETS = [("math/arithmetic", "arith"), ("math/gsm8k_easy", "gsm8k"), ("code/python_math", "pymath"),
           ("code/mbpp_easy", "mbpp")]


def main(dirs):
    print(f"{'result':<36}" + "".join(f"{short:>8}" for _, short in SUBSETS) + f"{'final':>8}{'C_total':>11}{'of B':>8}")
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                with open(path, encoding="utf-8") as f:
                    result = json.load(f)
                subsets, budget, final = result["summary"]["subsets"], result["budget"], result["summary"]["final_score"]
            except (KeyError, TypeError, json.JSONDecodeError):
                continue  # not an evaluation result (e.g. an error-analysis summary)
            accs = "".join(f"{100 * subsets[k]['accuracy']:8.1f}" if k in subsets else f"{'-':>8}" for k, _ in SUBSETS)
            name = os.path.basename(path)[:-len(".json")]
            print(f"{name:<36}{accs}{100 * final:8.2f}{budget['total_flops']:11.3e}{100 * budget['fraction_of_budget']:7.1f}%")


if __name__ == "__main__":
    main(sys.argv[1:] or ["results"])

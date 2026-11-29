"""
Choose the checkpoint to submit: among evaluation results (the json written by scripts/evaluate.py --output), the one
with the highest final score on the validation suite. The validation suite may be used for checkpoint selection
(README §4.3). Prints one row per result on stderr and the model spec of the chosen one on stdout:

    BEST=$(python -m scripts.select_checkpoint results/experiment/sft1.json results/experiment/sft1_calc.json)
    python -m scripts.make_submission --model "$BEST" --runner runs/experiment.sh --out submission/

A result over the compute budget is never chosen. On a tie the first file wins. --summary writes the score of every
candidate and the choice to a json file, for the report.
"""
import argparse
import json
import sys


def load_candidate(path):
    """The fields of one evaluation result that the selection and the report need. Accuracies are in %."""
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    summary, budget = result["summary"], result["budget"]
    return {"result": path, "model": result["model"], "final_score": 100 * summary["final_score"],
            "subsets": {name: 100 * subset["accuracy"] for name, subset in summary["subsets"].items()},
            "total_flops": budget["total_flops"], "fraction_of_budget": budget["fraction_of_budget"],
            "within_budget": budget["within_budget"]}


def select(candidates):
    """The candidate within the budget with the highest final score (the first one on a tie), or None."""
    allowed = [c for c in candidates if c["within_budget"]]
    return max(allowed, key=lambda c: c["final_score"]) if allowed else None


def main():
    parser = argparse.ArgumentParser(description="Choose the checkpoint with the best validation score.")
    parser.add_argument("results", nargs="+", metavar="FILE", help="result files written by scripts/evaluate.py --output")
    parser.add_argument("--summary", type=str, default=None, help="write the candidates and the choice here (json)")
    args = parser.parse_args()

    candidates = [load_candidate(path) for path in args.results]
    best = select(candidates)
    width = max(len(c["model"]) for c in candidates)
    for c in candidates:
        note = "<- chosen" if c is best else ("" if c["within_budget"] else "over the budget")
        print(f"{c['model']:<{width}}  {c['final_score']:6.2f}  {100 * c['fraction_of_budget']:5.1f}% of B  {note}", file=sys.stderr)
    if best is None:
        raise SystemExit("no result is within the compute budget")
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump({"chosen": best["model"], "candidates": candidates}, f, indent=2)
    print(best["model"])


if __name__ == "__main__":
    main()

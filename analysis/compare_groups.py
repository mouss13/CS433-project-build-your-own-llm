"""
Compare two groups of evaluation results (the json written by scripts/evaluate.py --output), for example the repeats
of one recipe on two base models. Prints the mean, standard deviation and range of the final score and of every
subset in each group, then the difference of the means with an exact two-sided permutation test: the share of all the
ways to split the runs into two groups of these sizes whose difference is at least as large as the observed one.

    python -m analysis.compare_groups --a E2 experiments/A_sft_sweep/{A10,A21,A25,A27,A29}-*.json \
                                      --b B5 experiments/B_pretrain_mixtures/B5-{A10,A25,A27,A29}-*.json

The first word after --a and after --b names the group. Several files joined by commas count as one run, the mean
of their results (two runs of one recipe on the same checkpoint). Files that are not evaluation results
(error-analysis summaries) are skipped. Accuracies are in %. The test enumerates every split, so it is meant for
small groups.
"""
import argparse
import itertools
import json
import math
import os
import statistics

SUBSETS = [("math/arithmetic", "arith"), ("math/gsm8k_easy", "gsm8k"), ("code/python_math", "pymath"),
           ("code/mbpp_easy", "mbpp")]
MEASURES = ["final"] + [short for _, short in SUBSETS]


def load_group(paths):
    """{result name: {measure: value in %}} for the evaluation results among `paths`."""
    runs = {}
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)["summary"]
            row = {"final": 100 * summary["final_score"]}
            row.update({short: 100 * summary["subsets"][key]["accuracy"] for key, short in SUBSETS})
        except (KeyError, TypeError, json.JSONDecodeError):
            continue  # not an evaluation result
        runs[os.path.basename(path)[:-len(".json")]] = row
    return runs


def load_entries(entries):
    """[(name, {measure: value in %})] for the entries that hold at least one evaluation result. An entry is one
    result file, or several joined by commas: the mean of their results."""
    out = []
    for entry in entries:
        runs = load_group(entry.split(","))
        if runs:
            out.append(("+".join(runs), {m: statistics.mean(r[m] for r in runs.values()) for m in MEASURES}))
    return out


def permutation_p(x, y):
    """Exact two-sided permutation test on the difference of the means. Returns (p-value, number of splits)."""
    observed = abs(statistics.mean(x) - statistics.mean(y))
    values, total, extreme = list(x) + list(y), 0, 0
    for chosen in itertools.combinations(range(len(values)), len(x)):
        a = [values[i] for i in chosen]
        b = [values[i] for i in range(len(values)) if i not in chosen]
        total += 1
        extreme += abs(statistics.mean(a) - statistics.mean(b)) >= observed - 1e-9
    return extreme / total, total


def describe(values):
    """(mean, standard deviation, min, max); the standard deviation of a single run is nan."""
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return statistics.mean(values), sd, min(values), max(values)


def main():
    parser = argparse.ArgumentParser(description="Compare two groups of evaluation results.")
    parser.add_argument("--a", nargs="+", required=True, metavar=("NAME", "FILE"), help="name of group A, then its result files")
    parser.add_argument("--b", nargs="+", required=True, metavar=("NAME", "FILE"), help="name of group B, then its result files")
    args = parser.parse_args()
    (name_a, runs_a), (name_b, runs_b) = [(g[0], dict(load_entries(g[1:]))) for g in (args.a, args.b)]
    for name, runs in ((name_a, runs_a), (name_b, runs_b)):
        print(f"{name}: {len(runs)} runs: {' '.join(runs)}")
    if not runs_a or not runs_b:
        raise SystemExit("each group needs at least one evaluation result")

    diff = f"{name_b} - {name_a}"
    stats = f"{'mean':>7}{'sd':>6}{'min':>7}{'max':>7}"
    print(f"\n{'':<8}{name_a:>27} |{name_b:>27} |{diff:>12}")
    print(f"{'':<8}{stats} |{stats} |{'diff':>8}{'se':>6}{'p':>7}")
    splits = 0
    for m in MEASURES:
        x, y = [r[m] for r in runs_a.values()], [r[m] for r in runs_b.values()]
        (mx, sx, lx, hx), (my, sy, ly, hy) = describe(x), describe(y)
        se = math.sqrt(sx ** 2 / len(x) + sy ** 2 / len(y))
        p, splits = permutation_p(y, x)
        print(f"{m:<8}{mx:7.2f}{sx:6.2f}{lx:7.2f}{hx:7.2f} |{my:7.2f}{sy:6.2f}{ly:7.2f}{hy:7.2f} |{my - mx:+8.2f}{se:6.2f}{p:7.3f}")
    print(f"\nse: standard error of the difference. p: exact two-sided permutation test over {splits} splits.")


if __name__ == "__main__":
    main()

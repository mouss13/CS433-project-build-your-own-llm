"""
Compare a variant with a reference on the same starting points (the json written by scripts/evaluate.py --output),
for example a new second SFT pass against the default one on every first-pass checkpoint. The i-th reference is
paired with the i-th variant. Prints every pair, then for the final score and for every subset the mean of the paired
differences with an exact two-sided sign-flip test: the share of all the ways to flip the signs of the differences
whose mean is at least as far from zero as the observed one.

    python -m analysis.compare_paired \
        --reference experiments/A_sft_sweep/A15-nochat_then_calc.json,experiments/A_sft_sweep/A24-nochat_then_calc_r3.json \
                    experiments/A_sft_sweep/{A22,A26,A28,A30}-*.json \
        --variant experiments/A_sft_sweep/{A31,A32,A33,A34,A35}-*.json

Several files joined by commas count as one entry, the mean of their results (two runs of the reference on one
starting point). Files that are not evaluation results (error-analysis summaries) are skipped before pairing.
Accuracies are in %. The test enumerates every sign pattern, so it is meant for a small number of pairs.
"""
import argparse
import itertools
import statistics

from analysis.compare_groups import MEASURES, load_group


def load_entries(entries):
    """[(name, {measure: value in %})] for the entries that hold at least one evaluation result."""
    out = []
    for entry in entries:
        runs = load_group(entry.split(","))
        if runs:
            out.append(("+".join(runs), {m: statistics.mean(r[m] for r in runs.values()) for m in MEASURES}))
    return out


def sign_flip_p(diffs):
    """Exact two-sided sign-flip test on the mean of paired differences. Returns (p-value, number of sign patterns)."""
    observed = abs(sum(diffs))
    total, extreme = 0, 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        total += 1
        extreme += abs(sum(s * d for s, d in zip(signs, diffs))) >= observed - 1e-9
    return extreme / total, total


def main():
    parser = argparse.ArgumentParser(description="Compare a variant with a reference on the same starting points.")
    parser.add_argument("--reference", nargs="+", required=True, metavar="FILE", help="result files of the reference, one entry per starting point")
    parser.add_argument("--variant", nargs="+", required=True, metavar="FILE", help="result files of the variant, in the same order")
    args = parser.parse_args()
    reference, variant = load_entries(args.reference), load_entries(args.variant)
    if not reference or len(reference) != len(variant):
        raise SystemExit(f"{len(reference)} reference entries and {len(variant)} variant entries: they must match")

    width = max(len(name) for name, _ in reference + variant)
    print(f"{'reference':<{width}}  {'variant':<{width}}  " + "".join(f"{m:>8}" for m in MEASURES) + "   (variant - reference)")
    diffs = {m: [] for m in MEASURES}
    for (ref_name, ref), (var_name, var) in zip(reference, variant):
        for m in MEASURES:
            diffs[m].append(var[m] - ref[m])
        print(f"{ref_name:<{width}}  {var_name:<{width}}  " + "".join(f"{var[m] - ref[m]:+8.2f}" for m in MEASURES))

    print(f"\n{'':<8}{'reference':>10}{'variant':>9}{'diff':>8}{'sd':>6}{'min':>7}{'max':>7}{'up':>6}{'p':>7}")
    patterns = 0
    for m in MEASURES:
        d = diffs[m]
        sd = statistics.stdev(d) if len(d) > 1 else float("nan")
        p, patterns = sign_flip_p(d)
        up = f"{sum(x > 1e-9 for x in d)}/{len(d)}"
        print(f"{m:<8}{statistics.mean(r[m] for _, r in reference):10.2f}{statistics.mean(v[m] for _, v in variant):9.2f}"
              f"{statistics.mean(d):+8.2f}{sd:6.2f}{min(d):+7.2f}{max(d):+7.2f}{up:>6}{p:7.3f}")
    print(f"\nsd: standard deviation of the paired differences. up: pairs where the variant is higher. "
          f"p: exact two-sided sign-flip test over {patterns} sign patterns.")


if __name__ == "__main__":
    main()

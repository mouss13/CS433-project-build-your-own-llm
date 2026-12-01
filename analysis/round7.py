"""
Round 7 of experiments/PLAN.md: prints the measures of its two questions from the evaluation results kept in
experiments/, and applies the two rules that the plan set before the runs.

    python -m analysis.round7

Question 1, the pretraining recipe: for each pretraining run, the mean final score of its first SFT passes, and its
best checkpoint among the first passes and the default second passes. Question 2, the second SFT pass: for each
pretraining run and each variant of the pass, the mean over the lineages of the final score after the variant minus
the final score of the first pass. The unit of both rules is the pretraining run. Scores are in %.
"""
import json
import os
import statistics

EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
ROUND = "B6_C5_round7"
VARIANTS = ["lr02", "lr04", "long_lr02"]
FINEWEB, MIXTURE, D14 = "d12 on FineWeb", "d12 on the mixture of B5", "d14 on FineWeb"
SWEEP_NAMES = {"A10": ("A10-all_no_chat", "A15-nochat_then_calc"), "A21": ("A21-all_no_chat_r2", "A22-nochat_then_calc_r2"),
               "A25": ("A25-all_no_chat_r3", "A26-r3_then_calc"), "A27": ("A27-all_no_chat_r4", "A28-r4_then_calc"),
               "A29": ("A29-all_no_chat_r5", "A30-r5_then_calc")}


def sweep(folder, prefix, lineages=("A10", "A25", "A27", "A29")):
    """Lineages named as in the SFT sweep: (lineage, first pass, [default passes])."""
    return [(i, f"{folder}/{prefix}{SWEEP_NAMES[i][0]}", [f"{folder}/{prefix}{SWEEP_NAMES[i][1]}"]) for i in lineages]


def rehearsal(folder, prefix):
    """Lineages named as in the rehearsals of runs/experiment.sh."""
    return [(f"sft{i}", f"{folder}/{prefix}sft{i}", [f"{folder}/{prefix}sft{i}_calc"]) for i in range(1, 5)]


# pretraining run -> (recipe, lineages). The first four are four pretraining runs of one recipe.
RUNS = {
    "E2": (FINEWEB, sweep("A_sft_sweep", "", ("A10", "A21", "A25", "A27", "A29"))),
    "C2": (FINEWEB, rehearsal("C2_rehearsal", "C2-")),
    "C3": (FINEWEB, rehearsal("C3_rehearsal2", "C3-")),
    "C4": (FINEWEB, rehearsal("C3_rehearsal2", "C4-")),
    "B5": (MIXTURE, sweep("B_pretrain_mixtures", "B5-")),
    "B6": (MIXTURE, sweep(ROUND, "B6-")),
    "C1": (D14, sweep("C1_d14_candidate", "C1-")),
    "C5": (D14, sweep(ROUND, "C5-")),
}
RUNS["E2"][1][0][2].append("A_sft_sweep/A24-nochat_then_calc_r3")  # the default pass was run twice on A10
SECOND_RUN = {MIXTURE: "B6", D14: "C5"}  # the runs that question 1 adds


def final_score(stem):
    """Final score in % of experiments/<stem>.json, or None if the file is missing."""
    path = os.path.join(EXPERIMENTS, stem + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return 100 * json.load(f)["summary"]["final_score"]


def measures(run):
    """First passes, default passes and the changes with every variant, for one pretraining run."""
    firsts, defaults, changes = [], [], {v: [] for v in VARIANTS}
    for lineage, first, passes in RUNS[run][1]:
        firsts.append(final_score(first))
        defaults.append([final_score(p) for p in passes])
        for v in VARIANTS:
            after = final_score(f"{ROUND}/variants/{run}-{lineage}_{v}")
            changes[v].append(None if after is None or firsts[-1] is None else after - firsts[-1])
    return firsts, defaults, changes


def main():
    data = {run: measures(run) for run in RUNS}
    missing = [run for run, (firsts, defaults, _) in data.items() if None in firsts or any(None in d for d in defaults)]
    if missing:
        raise SystemExit(f"results are missing for: {' '.join(missing)}")

    print("Question 1: the pretraining recipe")
    print(f"{'run':<4}{'recipe':<26}{'first passes':<32}{'mean':>6}{'sd':>6} | best checkpoint (first and default passes)")
    mean_first, best = {}, {}
    for run, (firsts, defaults, _) in data.items():
        mean_first[run] = statistics.mean(firsts)
        best[run] = max(firsts + [x for d in defaults for x in d])
        print(f"{run:<4}{RUNS[run][0]:<26}{' '.join(f'{x:.2f}' for x in firsts):<32}{mean_first[run]:6.2f}"
              f"{statistics.stdev(firsts):6.2f} | {best[run]:.2f}")
    bar = max(mean_first[run] for run in RUNS if RUNS[run][0] == FINEWEB)
    qualifies = {recipe: mean_first[run] > bar for recipe, run in SECOND_RUN.items()}
    for recipe, run in SECOND_RUN.items():
        print(f"{recipe}: second run {run} at {mean_first[run]:.2f}, bar {bar:.2f} (the highest of the four d12 on FineWeb): "
              f"{'qualifies' if qualifies[recipe] else 'does not qualify'}")
    if qualifies[MIXTURE] and qualifies[D14]:
        value_mixture = max(best["B5"], best["B6"])
        value_d14 = statistics.mean([best["C1"], best["C5"]])
        kept = D14 if value_d14 >= value_mixture + 1 else MIXTURE
        print(f"both qualify: the mixture script would package {value_mixture:.2f} (the higher of B5 and B6), the d14 script "
              f"{value_d14:.2f} (the mean of C1 and C5); the d14 needs 1 point more")
    else:
        kept = next((recipe for recipe in (MIXTURE, D14) if qualifies[recipe]), FINEWEB)
    print(f"=> recipe kept: {kept}")

    print("\nQuestion 2: the second pass (mean change of the final score against the first pass)")
    print(f"{'run':<4}{'recipe':<26}{'default':>8}" + "".join(f"{v:>11}" for v in VARIANTS) + " | lineages with a higher score")
    change = {}
    for run, (firsts, defaults, changes) in data.items():
        default = statistics.mean(statistics.mean(d) - x for x, d in zip(firsts, defaults))
        if any(None in changes[v] for v in VARIANTS):
            print(f"{run:<4}{RUNS[run][0]:<26}{default:+8.2f}" + f"{'-':>11}" * len(VARIANTS) + " | no variant was run (first passes deleted)")
            continue
        change[run] = {v: statistics.mean(changes[v]) for v in VARIANTS}
        print(f"{run:<4}{RUNS[run][0]:<26}{default:+8.2f}" + "".join(f"{change[run][v]:+11.2f}" for v in VARIANTS) + " | "
              + ", ".join(f"{v} {sum(c > 0 for c in changes[v])}/{len(changes[v])}" for v in VARIANTS))
    runs = [run for run in change if RUNS[run][0] == kept]
    means = {v: statistics.mean(change[run][v] for run in runs) for v in VARIANTS}
    adopted = [v for v in VARIANTS if all(change[run][v] > 0 for run in runs)]
    print(f"on the runs of the recipe kept ({', '.join(runs)}): " + ", ".join(f"{v} {means[v]:+.2f}" for v in VARIANTS)
          + f" | positive on every run: {', '.join(adopted) if adopted else 'none'}")
    if adopted:
        print(f"=> variant adopted: {max(adopted, key=means.get)}, run next to the default pass on every lineage")
    else:
        print("=> no variant adopted: the default pass alone")


if __name__ == "__main__":
    main()

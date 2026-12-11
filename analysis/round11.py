"""
Round 11 of experiments/PLAN.md: prints its measures from the evaluation results kept in experiments/, and applies
the rules (a) and (b) that the plan set before the runs.

    python -m analysis.round11

(a) Weight averages: for each d12 of F3 to F8 and each kind of soup (`s`: its four `s` checkpoints, `st`: its four
`st`, `all`: the eight), the score of the soup minus the mean and minus the best of its components. A kind qualifies
if the soup is above the mean of its components on at least five of the six models and by at least one point on the
mean over the six. (b) The rest of the budget: for L (a d12 pretrained 5,540 steps) and W (a d14 pretrained 3,759
steps), the mean of the four lineages after the first pass, after `s` and after `st`, the best checkpoint and the
validation bpb. A recipe qualifies if the mean of its four `s` lineages is at least 32.17 (one point above the mean
over the three runs of the script of the better `s` mean of their two d12). Scores are in %.
"""
import json
import os
import re
import statistics

EXPERIMENTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments")
R11 = os.path.join(EXPERIMENTS, "F3_F8_round11")        # files of round 11, with the names of runs/round11.sh
MODELS = ["F3", "F4", "F5", "F6", "F7", "F8"]
PAIRS = [("F3", "F4"), ("F5", "F6"), ("F7", "F8")]      # the two d12 of each run of the script
KINDS = {"s": ["s"], "st": ["st"], "all": ["s", "st"]}
THRESHOLD = 32.17
LINEAGES = range(1, 5)


def score(path):
    return 100 * json.load(open(path, encoding="utf-8"))["summary"]["final_score"]


def first(m, i):
    """First pass of lineage i of an earlier d12."""
    for p in (f"F3_F4_round8/{m}-fwd{i}.json", f"F5_final_run3/{m}-sft{i}.json", f"F7_final_run4/{m}-sft{i}.json"):
        if os.path.exists(os.path.join(EXPERIMENTS, p)):
            return os.path.join(EXPERIMENTS, p)
    raise FileNotFoundError(f"first pass {m} {i}")


def second(m, i, p):
    """Second pass p of lineage i of an earlier d12 (the components of the soups)."""
    for q in (f"F3_F6_round9/{m}-fwd{i}_{p}.json", f"F7_final_run4/{m}-sft{i}_{p}.json"):
        if os.path.exists(os.path.join(EXPERIMENTS, q)):
            return os.path.join(EXPERIMENTS, q)
    raise FileNotFoundError(f"second pass {m} {i} {p}")


def bpb(name):
    path = os.path.join(R11, f"{name}.pretrain.txt")
    if not os.path.exists(path):
        return None
    found = re.findall(r"Minimum validation bpb: ([0-9.]+)", open(path, encoding="utf-8", errors="replace").read())
    return float(found[-1]) if found else None


def main():
    # --- the earlier d12: references of both rules
    s_mean = {m: statistics.mean(score(second(m, i, "s")) for i in LINEAGES) for m in MODELS}
    first_mean = {m: statistics.mean(score(first(m, i)) for i in LINEAGES) for m in MODELS}
    reference = statistics.mean(max(s_mean[a], s_mean[b]) for a, b in PAIRS)
    assert f"{reference:.2f}" == "31.17" and f"{reference + 1:.2f}" == f"{THRESHOLD:.2f}", reference
    assert f"{max(first_mean.values()):.2f}" == "22.68"
    print(f"reference of rule (b): {reference:.2f} (better `s` mean of each run of the script: "
          + ", ".join(f"{max(s_mean[a], s_mean[b]):.2f}" for a, b in PAIRS) + f"); threshold {THRESHOLD:.2f}")

    # --- (a) soups of F3 to F8
    print("\n(a) soups: score, minus the mean of the components, minus the best component")
    qualified_kinds = []
    for kind, passes in KINDS.items():
        diffs, ups = [], 0
        for m in MODELS:
            path = os.path.join(R11, f"{m}_soup_{kind}.json")
            if not os.path.exists(path):
                print(f"  {m}_soup_{kind}: no result")
                diffs = None
                break
            comps = [score(second(m, i, p)) for i in LINEAGES for p in passes]
            s = score(path)
            d = s - statistics.mean(comps)
            diffs.append(d)
            ups += d > 0
            print(f"  {m}_soup_{kind:3s} {s:6.2f}  mean of {len(comps)} {statistics.mean(comps):6.2f} ({d:+6.2f})"
                  f"  best {max(comps):6.2f} ({s - max(comps):+6.2f})")
        if diffs is None:
            print(f"  kind {kind}: incomplete")
            continue
        ok = ups >= 5 and statistics.mean(diffs) >= 1.0
        print(f"  kind {kind}: above the mean on {ups} of 6 models, mean difference {statistics.mean(diffs):+.2f}"
              f" -> {'QUALIFIES' if ok else 'does not qualify'}")
        if ok:
            qualified_kinds.append(kind)

    # --- (b) L and W
    print("\n(b) one pretraining run at 74.9% of B")
    qualified = {}
    for name, what in (("L", "d12, 5,540 steps"), ("W", "d14, 3,759 steps")):
        paths = {p: [os.path.join(R11, f"{name}_l{i}{'_' + p if p else ''}.json") for i in LINEAGES]
                 for p in ("", "s", "st")}
        if not all(os.path.exists(q) for qs in paths.values() for q in qs):
            print(f"  {name} ({what}): incomplete")
            continue
        means = {p: statistics.mean(score(q) for q in qs) for p, qs in paths.items()}
        best = max(score(q) for qs in paths.values() for q in qs)
        soups = {k: score(os.path.join(R11, f"{name}_soup_{k}.json")) for k in KINDS
                 if os.path.exists(os.path.join(R11, f"{name}_soup_{k}.json"))}
        b = bpb(name)
        print(f"  {name} ({what}): validation bpb {b if b is not None else '?'}; mean first pass {means['']:.2f}"
              f" (best d12 of 12 tokens per parameter: {max(first_mean.values()):.2f}), `s` {means['s']:.2f},"
              f" `st` {means['st']:.2f}, best checkpoint {best:.2f}; soups "
              + ", ".join(f"{k} {v:.2f}" for k, v in soups.items()))
        print("    lineages: " + " | ".join(
            " / ".join(f"{score(paths[p][i - 1]):.2f}" for p in ("", "s", "st")) for i in LINEAGES))
        if round(means["s"], 2) >= THRESHOLD:
            qualified[name] = means["s"]
        print(f"    rule (b): `s` mean {means['s']:.2f} {'>=' if name in qualified else '<'} {THRESHOLD:.2f}"
              f" -> {'QUALIFIES' if name in qualified else 'does not qualify'}")

    print("\nresult: soups " + (", ".join(qualified_kinds) if qualified_kinds else "none qualify")
          + "; pretraining " + (max(qualified, key=qualified.get) if qualified else "none qualifies")
          + (" (both qualify: the higher `s` mean)" if len(qualified) == 2 else ""))


if __name__ == "__main__":
    main()

"""
Build everything the report takes from the result files: the numbers quoted in the text (generated/numbers.tex), the
tables (generated/tab_*.tex) and the figures (figures/*.pdf). Run from the repository root after adding results:

    uv run --no-project --with matplotlib python report/make_assets.py            # writes report/generated/ and report/figures/
    uv run --no-project --with matplotlib python report/make_assets.py --png DIR  # also PNG previews of the figures in DIR

Every number comes from the evaluation results (experiments/**/<run>.json, written by scripts/evaluate.py --output)
and the error-analysis summaries next to them (<run>.analysis.json). The tests are those of analysis/compare_groups.py
and analysis/compare_paired.py. Numbers that are not in these files (wall-clock times, data-build counts) are typed
in report.tex with their source in a comment.

The statements of the text that depend on the results are asserted here: if new results break one, the script stops
and the sentence has to be rewritten.
"""
import argparse
import glob
import itertools
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.getcwd())
from analysis.compare_groups import permutation_p  # noqa: E402
from analysis.compare_paired import sign_flip_p  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GEN, FIG = os.path.join(HERE, "generated"), os.path.join(HERE, "figures")
SUB = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]
M = ["final", "arith", "gsm8k", "pymath", "mbpp"]
AD, BD, CD, RD = "experiments/A_sft_sweep", "experiments/B_pretrain_mixtures", "experiments/C1_d14_candidate", "experiments/C2_rehearsal"
R2, R7 = "experiments/C3_rehearsal2", "experiments/B6_C5_round7"
F1D, F3D = "experiments/F1_final_run", "experiments/F3_final_run2"   # the first two runs of the final script
F5D, R8D = "experiments/F5_final_run3", "experiments/F3_F4_round8"    # round 8: its third run and the paired test of its SFT settings
F7D = "experiments/F7_final_run4"                                     # round 9: its fourth run, the run of the submission
R9D, R10D = "experiments/F3_F6_round9", "experiments/F3_F6_round10"   # the paired tests of the second passes on short solutions
R11D = "experiments/F3_F8_round11"                                    # round 11: weight averages, and L and W
F9D = "experiments/F9_final_run5"                                     # round 11, rule (c): the fifth run, with the averages
G1D = "experiments/G1_local_sft"                                      # Georgi's runs on one local GPU, before round 8
PAT = {"E2": AD + "/{}-*.{}", "B5": BD + "/B5-{}-*.{}", "C1": CD + "/C1-{}-*.{}", "C2": RD + "/C2-{}.{}",
       "C3": R2 + "/C3-{}.{}", "C4": R2 + "/C4-{}.{}", "B6": R7 + "/B6-{}-*.{}", "C5": R7 + "/C5-{}-*.{}",
       "F1": F1D + "/F1-{}.{}", "F2": F1D + "/F2-{}.{}", "F3": F3D + "/F3-{}.{}", "F4": F3D + "/F4-{}.{}"}
FOUR = [("A10", ["A15"]), ("A25", ["A26"]), ("A27", ["A28"]), ("A29", ["A30"])]
REH = [(f"sft{i}", [f"sft{i}_calc"]) for i in range(1, 5)]
# One lineage = one first SFT pass and the second pass(es) run from it. On E2 the checkpoint of A10 has two default
# passes. The pretrained models (one pretraining run each), by recipe:
WEB = ["E2", "C2", "C3", "C4"]                           # d12 on FineWeb: the cluster baseline, then the three of the rehearsals
MIX = ["B5", "B6", "F1", "F2", "F3", "F4"]               # d12 on FineWeb, FineMath and CodeParrot
BIG = ["C1", "C5"]                                       # d14 on FineWeb
BASES = WEB + MIX + BIG
LIN = {b: REH if b[0] == "F" or b in ("C2", "C3", "C4") else FOUR for b in BASES}
LIN["E2"] = [("A10", ["A15", "A24"]), ("A21", ["A22"])] + FOUR[1:]
RERUN = WEB[1:]
CHOICE = ["E2", "C2", "C3", "C4", "B5", "B6", "C5"]      # round 7: the models on which the variant of the second pass was chosen
FRESH = [b for b in MIX if b[0] == "F"]                  # pretrained by the final script, after that choice
HALF = [b for b in BASES if b in CHOICE or b in FRESH]   # the models with a second pass at half the learning rate
VARIANTS = ["lr02", "lr04", "long_lr02"]                 # a quarter of the learning rate, half of it, a quarter with twice the steps
NAME = {"E2": "FineWeb 1", "C2": "FineWeb 2", "C3": "FineWeb 3", "C4": "FineWeb 4", "C1": "d14 1", "C5": "d14 2"}
NAME.update({b: f"Mixture {i + 1}" for i, b in enumerate(MIX)})
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
B = 3e18


# ---------------------------------------------------------------- loading
def path(base, kid, ext):
    hits = [p for p in glob.glob(PAT[base].format(kid, ext)) if ext != "json" or not p.endswith(".analysis.json")]
    assert len(hits) == 1, (base, kid, ext, hits)
    return hits[0]


def variant_path(base, first, variant, ext):
    """A variant of the second pass run from the first pass `first`: in the folder of round 7 for the models of that
    round, next to the first pass for the models of the final script."""
    p = f"{R7}/variants/{base}-{first}_{variant}.{ext}" if base in CHOICE else PAT[base].format(f"{first}_{variant}", ext)
    assert os.path.exists(p), p
    return p


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def one(pattern):
    """The single evaluation result that matches the pattern (error-analysis summaries left out)."""
    hits = [p for p in glob.glob(pattern) if not p.endswith(".analysis.json")]
    assert len(hits) == 1, (pattern, hits)
    return hits[0]


def scores(result):
    v = {"final": 100 * result["summary"]["final_score"]}
    v.update({m: 100 * result["summary"]["subsets"][k]["accuracy"] for m, k in zip(M[1:], SUB)})
    return v


def run(base, kid):
    r = load_json(path(base, kid, "json"))
    return dict(scores(r), budget=r["budget"])


def variant(base, first, v):
    r = load_json(variant_path(base, first, v, "json"))
    return dict(scores(r), budget=r["budget"])


def analysis(base, kid):
    return load_json(path(base, kid, "analysis.json"))


def ids(base, stage):
    """Run ids of one stage, lineage by lineage: 0 = the first SFT pass, 1 = the default second pass."""
    return [[first] if stage == 0 else passes for first, passes in LIN[base]]


# S: first pass (0) and default second pass (1); V: the variants of the second pass. One value per lineage.
S = {(b, s, m): [st.mean(run(b, k)[m] for k in group) for group in ids(b, s)] for b in BASES for s in (0, 1) for m in M}
V = {(b, v, m): [variant(b, first, v)[m] for first, _ in LIN[b]] for b in HALF for v in (VARIANTS if b in CHOICE else ["lr04"]) for m in M}
mean = lambda b, s, m: st.mean(S[(b, s, m)])
sd = lambda b, s, m: st.stdev(S[(b, s, m)])
GAIN = {(b, m): [y - x for x, y in zip(S[(b, 0, m)], S[(b, 1, m)])] for b in BASES for m in M}
VGAIN = {(b, v, m): [y - x for x, y in zip(S[(b, 0, m)], V[(b, v, m)])] for (b, v, m) in V}
# The best checkpoint of a model: among single checkpoints of its first and default passes (BEST2, the unit of the
# rule of round 7), and with the passes at half the learning rate as well (BEST3, what the final script selects from).
BEST2 = {b: max(run(b, k)["final"] for first, passes in LIN[b] for k in [first] + passes) for b in BASES}
BEST3 = {b: max([BEST2[b]] + V.get((b, "lr04", "final"), [])) for b in BASES}


def rates(base, stage, fam, sub, key):
    """One value in % per run of this stage (two for the default pass on the checkpoint of A10 on E2)."""
    return [100 * analysis(base, k)[fam][sub][key] for group in ids(base, stage) for k in group]


def vrates(base, v, fam, sub, key):
    """One value in % per lineage, for a variant of the second pass."""
    return [100 * load_json(variant_path(base, first, v, "analysis.json"))[fam][sub][key] for first, _ in LIN[base]]


def paired(variant_ids, m):
    """Variant minus default second pass over the nine first-pass checkpoints of E2 and B5 (round 6)."""
    d = []
    for base, kids in variant_ids:
        for (first, passes), kid in zip(LIN[base], kids):
            if kid is not None:
                d.append(run(base, kid)[m] - st.mean(run(base, k)[m] for k in passes))
    return st.mean(d), sign_flip_p(d)[0], sum(x > 1e-9 for x in d), len(d)


LONG = [("E2", ["A31", "A32", "A33", "A34", "A35"]), ("B5", ["A31", "A33", "A34", "A35"])]
GSM = [("E2", ["A36", "A37", "A38", "A39", "A40"]), ("B5", ["A36", "A38", "A39", "A40"])]

# ---------------------------------------------------------------- numbers.tex
NUM = {}


def num(name, text):
    assert name.isalpha() and name not in NUM, name
    NUM[name] = text


f2 = lambda x: f"{x:.2f}"
f1 = lambda x: f"{x:.1f}"
signed = lambda x, d=2: f"\\ensuremath{{{'+' if x >= 0 else '-'}{abs(x):.{d}f}}}"
pval = lambda p: f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"
rng = lambda xs: f"{min(xs):.1f}--{max(xs):.1f}\\%"
rng0 = lambda xs: f"{min(xs):.0f}--{max(xs):.0f}\\%"
span = lambda xs, d=2: f"{min(xs):.{d}f} to {max(xs):.{d}f}"
sspan = lambda xs, d=2: f"{signed(min(xs), d)} to {signed(max(xs), d)}"
drop = lambda xs, d=1: f"{-max(xs):.{d}f} to {-min(xs):.{d}f}"          # falls, largest last, written as positive numbers
listed = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1]


def sci(x, d=2):
    mant, exp = f"{x:.{d}e}".split("e")
    return f"\\ensuremath{{{mant}\\times10^{{{int(exp)}}}}}"


TAG = {"E2": "Etwo", "C2": "Ctwo", "C3": "Cthree", "C4": "Cfour", "B5": "Bfive", "B6": "Bsix", "C1": "Cone", "C5": "Cfive",
       "F1": "Fone", "F2": "Ftwo", "F3": "Fthree", "F4": "Ffour"}
for b in BASES:
    t = TAG[b]
    num(t + "FirstMean", f2(mean(b, 0, "final")))
    num(t + "FirstSd", f2(sd(b, 0, "final")))
    num(t + "PassMean", f2(mean(b, 1, "final")))
    num(t + "PassSd", f2(sd(b, 1, "final")))
    num(t + "Gain", signed(st.mean(GAIN[(b, "final")])))
    for m, label in (("arith", "Arith"), ("gsm8k", "Gsm"), ("pymath", "Py"), ("mbpp", "Mbpp")):
        num(t + "First" + label, f1(mean(b, 0, m)))
        num(t + "Pass" + label, f1(mean(b, 1, m)))
    num(t + "CalcFirst", rng(rates(b, 0, "math", "arithmetic", "calculator_rate")))
    num(t + "CalcPass", rng(rates(b, 1, "math", "arithmetic", "calculator_rate")))
    num(t + "RightPass", rng(rates(b, 1, "math", "arithmetic", "accuracy_when_calculator")))
    num(t + "LoopPass", rng(rates(b, 1, "math", "arithmetic", "looping_rate")))
num("EtwoFirstMin", f2(min(S[("E2", 0, "final")])))
num("EtwoFirstMax", f2(max(S[("E2", 0, "final")])))
num("EtwoGainMin", signed(min(GAIN[("E2", "final")])))
num("EtwoGainMax", signed(max(GAIN[("E2", "final")])))
assert all(g > 0 for g in GAIN[("E2", "final")])                         # "in all five lineages"

# ---- the pretraining run as the unit
gmean = lambda b, m="final": st.mean(GAIN[(b, m)])
vmean = lambda b, v="lr04", m="final": st.mean(VGAIN[(b, v, m)])
first_mean = {b: mean(b, 0, "final") for b in BASES}
group = lambda bases: [first_mean[b] for b in bases]
rmean = lambda bases, m: st.mean(mean(b, 0, m) for b in bases)          # mean over pretraining runs of their first-pass means
num("AllRuns", WORDS[len(BASES)])
num("DtwelveRuns", WORDS[len(WEB) + len(MIX)])
num("MixRuns", WORDS[len(MIX)])
num("FreshRuns", WORDS[len(FRESH)])
num("FirstBaseMin", f2(min(first_mean.values())))
num("FirstBaseMax", f2(max(first_mean.values())))

# The same pretraining command, four times on FineWeb (E2, then C2, C3 and C4 in the two rehearsals).
assert all(g < 0 for b in RERUN for g in GAIN[(b, "final")])            # "in all twelve lineages"
num("RerunLineages", WORDS[sum(len(GAIN[(b, "final")]) for b in RERUN)])
num("RerunDrop", drop([gmean(b) for b in RERUN], 2))
num("RerunCalcPass", rng([x for b in RERUN for x in rates(b, 1, "math", "arithmetic", "calculator_rate")]))
num("RerunLoopPass", rng([x for b in RERUN for x in rates(b, 1, "math", "arithmetic", "looping_rate")]))
num("WebFirst", span(group(WEB)))
num("WebFirstSd", f2(st.stdev(group(WEB))))
first_ps = [permutation_p(S[(x, 0, "final")], S[(y, 0, "final")])[0] for x in WEB for y in WEB if x < y]
num("WebFirstMinP", f"{min(first_ps):.2f}")
assert min(first_ps) > 0.05                                              # no two of the four differ at the first pass

# The mixture against FineWeb, after the first pass: an exact permutation test on the means of the pretraining runs.
assert min(group(MIX)) > max(group(WEB))                                 # "every run of the mixture is above every run on FineWeb"
p_recipe, splits = permutation_p(group(MIX), group(WEB))
num("MixFirst", span(group(MIX)))
num("MixWebDiff", f2(st.mean(group(MIX)) - st.mean(group(WEB))))
num("MixWebP", pval(p_recipe))
num("MixWebSplits", str(splits))
for m, label in (("arith", "Arith"), ("gsm8k", "Gsm"), ("pymath", "Py"), ("mbpp", "Mbpp")):
    num("WebFirstAll" + label, f1(rmean(WEB, m)))
    num("MixFirstAll" + label, f1(rmean(MIX, m)))
assert all(rmean(MIX, m) > rmean(WEB, m) + 1.5 for m in ("gsm8k", "pymath", "mbpp")) and rmean(MIX, "arith") < rmean(WEB, "arith")

# The d14: two runs, and the rule of round 7 (what each script would package: the better of two d12, one d14).
num("BigFirst", " and ".join(f2(x) for x in sorted(group(BIG))))
assert min(group(BIG)) > max(group(WEB)) and st.mean(group(BIG)) < st.mean(group(MIX))
rule_mix, rule_big = max(BEST2["B5"], BEST2["B6"]), st.mean([BEST2["C1"], BEST2["C5"]])
assert rule_big < rule_mix + 1                                           # the d14 is not adopted
num("RuleMix", f2(rule_mix))
num("RuleBig", f2(rule_big))

# The default second pass on every pretrained model.
dgain = {b: gmean(b) for b in BASES}
num("DefaultUpRuns", WORDS[sum(g > 0 for g in dgain.values())])
num("DefaultDownRuns", WORDS[sum(g < 0 for g in dgain.values())])
num("DefaultMin", signed(min(dgain.values())))
num("DefaultMax", signed(max(dgain.values())))
assert max(dgain, key=dgain.get) == "E2"                                 # the model we tuned the pass on
mix_default = [dgain[b] for b in MIX]
num("MixDefault", sspan(mix_default))
assert min(mix_default) < -2 and max(mix_default) > 0                    # the mixture: both signs, with one command

# Round 7: three gentler variants of the pass on the seven models that still had their first-pass checkpoints.
n_variants = len([p for p in glob.glob(f"{R7}/variants/*.json") if not p.endswith(".analysis.json")])
assert n_variants == sum(len(LIN[b]) for b in CHOICE) * len(VARIANTS)
num("VariantRuns", str(n_variants))
num("ChoiceRuns", WORDS[len(CHOICE)])
assert all(vmean(b, v) > 0 for b in CHOICE for v in VARIANTS)            # "all three raise the mean score on all seven models"
rule = {v: st.mean(vmean(b, v) for b in ("B5", "B6")) for v in VARIANTS}
assert max(rule, key=rule.get) == "lr04"
num("RuleHalf", signed(rule["lr04"])), num("RuleLong", signed(rule["long_lr02"])), num("RuleQuarter", signed(rule["lr02"]))
web_rule = {v: st.mean(vmean(b, v) for b in WEB) for v in VARIANTS}
num("WebHalf", signed(web_rule["lr04"])), num("WebLong", signed(web_rule["long_lr02"]))
num("HalfRuns", WORDS[len(HALF)])
num("HalfChoice", sspan([vmean(b) for b in CHOICE]))
assert all(vmean(b) > 0 for b in HALF)                                   # "positive on every model"
# The test of that choice: the four models of the two runs of the final script, pretrained after it.
fresh = [vmean(b) for b in FRESH]
num("HalfFresh", sspan(fresh))
num("HalfFreshAbs", span(fresh))                                         # abstract: "by ... points"
num("HalfAll", sspan([vmean(b) for b in HALF]))
first_run, second_run = [vmean(b) for b in FRESH[:2]], [vmean(b) for b in FRESH[2:]]
num("HalfFirstRun", listed([signed(x) for x in first_run]))
num("HalfSecondRun", listed([signed(x) for x in second_run]))
assert max(first_run) < 1 and min(second_run) > 4                        # "under one point in the first run, over four in the second"
fresh_lineages = [g for b in FRESH for g in VGAIN[(b, "lr04", "final")]]
fresh_up = sum(g > 0 for g in fresh_lineages)
num("HalfFreshUp", f"{fresh_up} of {len(fresh_lineages)}")
num("HalfFreshMean", signed(st.mean(fresh_lineages)))
num("HalfFreshP", pval(sign_flip_p(fresh_lineages)[0]))
num("HalfFreshUnitP", pval(2 / 2 ** len(FRESH)))                         # the smallest p of a sign-flip test on the means of the models
fresh_default = [g for b in FRESH for g in GAIN[(b, "final")]]
fresh_down = sum(g < 0 for g in fresh_default)
num("FreshDefaultDown", f"{fresh_down} of {len(fresh_default)}")
num("FreshDefault", sspan([gmean(b) for b in FRESH]))
assert fresh_down > len(fresh_default) / 2 and fresh_up > 0.8 * len(fresh_lineages)   # "lowers their score in most lineages", "raises it in nearly all"
# What the two passes do where the default one lowers the mean score (DOWN: those of these models that have both).
DOWNALL = [b for b in BASES if dgain[b] < 0]
DOWN = [b for b in DOWNALL if b in HALF]
num("DownRuns", WORDS[len(DOWN)])
loop = lambda b, s: st.mean(rates(b, s, "math", "arithmetic", "looping_rate"))
vloop = lambda b: st.mean(vrates(b, "lr04", "math", "arithmetic", "looping_rate"))
num("DownLoopDefault", rng0([loop(b, 1) for b in DOWNALL]))
num("DownLoopHalf", rng0([vloop(b) for b in DOWN]))
num("DownPyDefault", drop([gmean(b, "pymath") for b in DOWNALL], 0))
num("DownPyHalf", sspan([vmean(b, "lr04", "pymath") for b in DOWN], 1))
assert all(gmean(b, "pymath") < -4 for b in DOWNALL) and all(vmean(b, "lr04", "pymath") > 0 for b in DOWN)
calc = lambda b, s: st.mean(rates(b, s, "math", "arithmetic", "calculator_rate"))
vcalc = lambda b: st.mean(vrates(b, "lr04", "math", "arithmetic", "calculator_rate"))
num("AllCalcFirst", rng0([calc(b, 0) for b in BASES]))
num("AllCalcDefault", rng0([calc(b, 1) for b in BASES]))
num("HalfCalc", rng0([vcalc(b) for b in HALF]))
num("HalfArith", sspan([vmean(b, "lr04", "arith") for b in HALF], 1))
num("HalfGsmDrop", drop([vmean(b, "lr04", "gsm8k") for b in HALF], 1))
assert all(vmean(b, "lr04", "arith") > 0 and vmean(b, "lr04", "gsm8k") < 0 for b in HALF)
# "the smallest value these group sizes allow": the observed split alone, or with its mirror when the groups have one size
smallest = (2 if len(MIX) == len(WEB) else 1) / splits
assert abs(p_recipe - smallest) < 1e-12
num("MixWebExtreme", str(round(p_recipe * splits)))
gsm_falls = sorted(gmean(b, "gsm8k") for b in BASES)
assert gsm_falls[-1] == gmean("E2", "gsm8k") > -2 and gsm_falls[-2] < -3
num("OthersGsmDrop", drop(gsm_falls[:-1], 0))

# Round 6 on E2 and B5 (two other variants of the default pass), and the quarter learning rate on E2.
for name, variant_ids in (("Long", LONG), ("Gsm", GSM)):
    d, p, up, n = paired(variant_ids, "final")
    num("Pass" + name + "Diff", signed(d))
    num("Pass" + name + "P", pval(p))
lowlr = [run("E2", k)["final"] for k in ("A16", "A23")]
num("PassLowLr", f"{lowlr[0]:.2f} and {lowlr[1]:.2f}")
lowlr_default = S[("E2", 1, "final")][:2]                                # the default pass on the same two lineages (A10, A21)
num("PassLowLrDefault", f"{lowlr_default[0]:.2f} and {lowlr_default[1]:.2f}")
assert st.mean(lowlr) < st.mean(lowlr_default)                           # "no change to the pass was better on average"

base_run = scores(load_json("experiments/E2_cluster_baseline/d12_baseline.json"))
num("BaseScore", f2(base_run["final"]))
a8, a9 = run("E2", "A8"), scores(load_json("experiments/A9_rl_test/A9-rl_on_A8.json"))
a17 = scores(load_json("experiments/A17_rl_on_A10/A17-rl_on_A10.json"))
a18 = scores(load_json("experiments/A17_rl_on_A10/A18-rl_math_on_A10.json"))
num("AeightScore", f2(a8["final"]))
num("RlLongScore", f2(a9["final"]))
num("RlShortScore", f2(a17["final"]))
num("RlMathScore", f2(a18["final"]))
num("AtenScore", f2(run("E2", "A10")["final"]))
proxies = {k: scores(load_json(one(f"{BD}/{k}-*.json"))) for k in ("B1", "B2", "B3", "B4")}
for k, name in (("B1", "ProxyWeb"), ("B2", "ProxyMath"), ("B3", "ProxyCode"), ("B4", "ProxyAll")):
    num(name, f2(proxies[k]["final"]))
proxy_budget = load_json(one(f"{BD}/B1-*.json"))["budget"]
num("ProxyShare", f"{100 * proxy_budget['fraction_of_budget']:.1f}\\%")


# ---- the runs of the final script: the best of its 24 checkpoints, and that package evaluated on one GPU
def final_run(folder, bases):
    selection = load_json(folder + "/selection.json")
    chosen = [c for c in selection["candidates"] if c["model"] == selection["chosen"]]
    assert len(selection["candidates"]) == 24 and len(chosen) == 1
    assert chosen[0]["final_score"] == max(c["final_score"] for c in selection["candidates"])
    assert abs(chosen[0]["final_score"] - max(BEST3[b] for b in bases)) < 1e-9
    package = load_json(folder + "/package_eval.json")
    firsts = [x for b in bases for x in S[(b, 0, "final")]]
    halves = [x for b in bases for x in V[(b, "lr04", "final")]]
    return chosen[0], package, st.mean(firsts), st.mean(halves)


KIND = {"calc": "a default second pass", "lr04": "a second pass at half the learning rate"}
kind = lambda model: KIND.get(model.rsplit("_", 1)[-1], "a first pass")
chosen1, package1, firsts1, halves1 = final_run(F1D, ["F1", "F2"])
assert kind(chosen1["model"]) == KIND["lr04"]
num("FirstRunSelected", f2(chosen1["final_score"]))
num("FirstRunPackage", f2(scores(package1)["final"]))
num("FirstRunFirstMean", f2(firsts1))
num("FirstRunHalfMean", f2(halves1))
chosen2, package2, firsts2, halves2 = final_run(F3D, ["F3", "F4"])    # the submission from 2 to 8 Dec, until round 8
assert kind(chosen2["model"]) == KIND["lr04"]
num("SecondRunSelected", f2(chosen2["final_score"]))
num("SecondRunPackage", f2(scores(package2)["final"]))
num("SecondRunFirstMean", f2(firsts2))
num("SecondRunHalfMean", f2(halves2))
assert package2["budget"]["within_budget"]
num("RunsApart", f1(chosen2["final_score"] - chosen1["final_score"]))    # between what the two runs of one script selected
assert chosen2["final_score"] - chosen1["final_score"] > 3 and halves2 - halves1 > 2 and abs(firsts2 - firsts1) < 1

# ---------------------------------------------------------------- round 8: an answer template, a filter, a third run
# After the second run of the final script: the first SFT pass without the backward questions of MetaMathQA ("fwd";
# "all" is the first pass of the rounds before) and 4, 12 or 16 passes over GSM8K in the second pass at half the
# learning rate (0: no second pass). ("all", 4) is the pass lr04 of the second run. The paired test ran on the two
# models of the second run (F3, F4); the third run of the final script pretrained F5 and F6.
PAIRB, NEWB = ["F3", "F4"], ["F5", "F6"]
WORDS.update({13: "thirteen", 14: "fourteen", 16: "sixteen", 18: "eighteen"})
REF8, CELLS8 = ("all", 4), [("all", 4), ("all", 12), ("fwd", 4), ("fwd", 12), ("fwd", 16)]


def stem8(b, first, passes, i):
    if b in NEWB:
        assert first == "fwd"
        return f"{F5D}/{b}-sft{i}" + (f"_g{passes}" if passes else "")
    if first == "fwd":
        return f"{R8D}/{b}-fwd{i}" + (f"_g{passes}" if passes else "")
    return {0: f"{F3D}/{b}-sft{i}", 4: f"{F3D}/{b}-sft{i}_lr04", 12: f"{R8D}/{b}-sft{i}_g12"}[passes]


def r8(b, cell, i):
    r = load_json(stem8(b, cell[0], cell[1], i) + ".json")
    return dict(scores(r), budget=r["budget"])


R8 = {}
for b in PAIRB + NEWB:
    for c in (CELLS8 + [("all", 0), ("fwd", 0)] if b in PAIRB else [("fwd", 0), ("fwd", 12), ("fwd", 16)]):
        lineages8 = [r8(b, c, i) for i in range(1, 5)]
        R8.update({(b, c, m): [r[m] for r in lineages8] for m in M})
m8 = lambda b, c, m="final": st.mean(R8[(b, c, m)])
both8 = lambda c, m="final", bases=PAIRB: st.mean(x for b in bases for x in R8[(b, c, m)])
assert all(abs(x - y) < 1e-9 for b in PAIRB for x, y in zip(R8[(b, REF8, "final")], V[(b, "lr04", "final")]))


def rate8(c, key, bases=PAIRB):
    """Mean in % over the lineages of these models of one rate of the error analysis on the arithmetic subset. A
    checkpoint that never calls the calculator has no share of right calls and is left out of that mean."""
    values = [load_json(stem8(b, c[0], c[1], i) + ".analysis.json")["math"]["arithmetic"][key] for b in bases for i in range(1, 5)]
    return 100 * st.mean(v for v in values if v is not None)


def stratified_p(pairs):
    """Exact two-sided permutation test on the mean, over the models, of the difference of the means of two groups
    of lineages, where lineages are exchanged within a model only. Returns (p-value, number of splits)."""
    observed = abs(st.mean(st.mean(x) - st.mean(y) for x, y in pairs))
    per_model = []
    for x, y in pairs:
        values, diffs = list(x) + list(y), []
        for chosen in itertools.combinations(range(len(values)), len(x)):
            a = [values[i] for i in chosen]
            rest = [values[i] for i in range(len(values)) if i not in chosen]
            diffs.append(st.mean(a) - st.mean(rest))
        per_model.append(diffs)
    total = extreme = 0
    for combo in itertools.product(*per_model):
        total += 1
        extreme += abs(st.mean(combo)) >= observed - 1e-9
    return extreme / total, total


def versus8(c, ref=REF8):
    """Difference of the means over the two models, its p, the number of splits, and [(difference, p)] per model."""
    p, n = stratified_p([(R8[(b, c, "final")], R8[(b, ref, "final")]) for b in PAIRB])
    per = [(m8(b, c) - m8(b, ref), permutation_p(R8[(b, c, "final")], R8[(b, ref, "final")])[0]) for b in PAIRB]
    return both8(c) - both8(ref), p, n, per


VS8 = {c: versus8(c) for c in CELLS8 if c != REF8}
d12, p12, n_strat, per12 = VS8[("fwd", 12)]
d16, p16, _, per16 = VS8[("fwd", 16)]
dfil, pfil, _, perfil = VS8[("fwd", 4)]
dpas, ppas, _, perpas = VS8[("all", 12)]
assert all(d > 0 for d, _ in per12 + per16 + perfil)                     # the filter, alone or with more passes: above on both models
assert perpas[0][0] > 0 > perpas[1][0]                                   # more passes without the filter: up on one model, down on the other
assert max(p12, p16) < 0.01 and pfil > 0.05                              # the filter alone: "not conclusive alone"
more = [versus8(("fwd", n), ref=("fwd", 4))[1] for n in (12, 16)]
assert min(more) > 0.3                                                   # "the test does not separate 4, 12 and 16 passes"
assert dfil > 0.7 * max(d12, d16)                                        # "most of the gain is there with the filter alone"
pair = lambda c: f"{m8('F3', c):.2f} and {m8('F4', c):.2f}"
num("PairOld", pair(REF8)), num("PairTwelve", pair(("fwd", 12))), num("PairSixteen", pair(("fwd", 16)))
num("PairTwelveGain", signed(d12)), num("PairSixteenGain", signed(d16)), num("PairFilterGain", signed(dfil))
num("PairGainAbs", span([d12, d16], 1))
num("PairTwelveP", pval(p12)), num("PairSixteenP", pval(p16)), num("PairFilterP", pval(pfil))
num("PairMorePassesP", pval(min(more)))
num("PairSplits", f"{n_strat:,}")
num("PairTwelveByModel", listed([signed(d) for d, _ in per12])), num("PairTwelveByModelP", listed([pval(p) for _, p in per12]))
num("PairSixteenByModel", listed([signed(d) for d, _ in per16])), num("PairSixteenByModelP", listed([pval(p) for _, p in per16]))
for m, label in (("arith", "Arith"), ("pymath", "Py")):
    num("Pair" + label + "Old", f1(both8(REF8, m)))
    num("Pair" + label + "New", f1(both8(("fwd", 12), m)))
assert both8(("fwd", 12), "arith") - both8(REF8, "arith") > 15 and both8(("fwd", 12), "pymath") - both8(REF8, "pymath") < -4
G1 = {os.path.basename(p)[:-5]: load_json(p) for p in glob.glob(f"{G1D}/*.json")}
assert len(G1) == 63
g1_score = lambda k: 100 * G1[k]["summary"]["final_score"]
g1_old = g1_score("L1_sft1_lr04")                                       # the settings of 2 Dec: all of MetaMathQA, then gsm8k:4 at half the rate
g1_new = st.mean(g1_score(k) for k in ("L6_g12_lr04", "L2b_g12_lr04", "L2c_g12_lr04", "L2d_g12_lr04"))   # filter + gsm8k:12, 4 first passes
g1_gain = g1_new - g1_old
num("GOneOld", f1(g1_old)), num("GOneNew", f1(g1_new)), num("GOneGain", f1(g1_gain)), num("GOneRuns", str(len(G1)))
assert f1(g1_old) == "22.4" and f1(g1_new) == "30.4" and f1(g1_gain) == "8.1"
assert 0.25 < d12 / g1_gain < 0.4 and 0.25 < d16 / g1_gain < 0.4       # "about a third" of the gain on the other machine
num("PairCalcOld", f"{rate8(REF8, 'calculator_rate'):.0f}\\%")
num("PairCalcNew", f"{rate8(('fwd', 12), 'calculator_rate'):.0f}\\%")
right_all = [rate8(c, "accuracy_when_calculator") for c in CELLS8]
assert 45 < min(right_all) and max(right_all) < 57                       # "a call is right about half of the time", whatever the settings

# The answer template, counted in the full completions that the error analysis regenerates (200 arithmetic answers
# per checkpoint): the eight first passes of the second run, their passes at half the learning rate, and the eight
# filtered first passes.
TEMPLATE = load_json(f"{R8D}/template_counts.json")["counts"]
tname = lambda b, c, i: os.path.basename(stem8(b, c[0], c[1], i))


def opens(c, bases=PAIRB):
    names = [tname(b, c, i) for b in bases for i in range(1, 5)]
    return sum(TEMPLATE[n]["opens_with_to_solve_this_problem"] for n in names), sum(TEMPLATE[n]["n"] for n in names)


t_first, t_half, t_fwd = opens(("all", 0)), opens(REF8), opens(("fwd", 0))
assert t_first[1] == 1600 and t_fwd == (0, 1600)                         # "no arithmetic answer opens with it"
num("TemplateFirst", f"{100 * t_first[0] / t_first[1]:.0f}\\%")
num("TemplateHalf", f"{100 * t_half[0] / t_half[1]:.0f}\\%")

# The third run of the final script, with these settings: the submission from 8 to 9 Dec, until round 9.
selection3 = load_json(F5D + "/selection.json")
chosen3 = max(selection3["candidates"], key=lambda c: c["final_score"])
assert len(selection3["candidates"]) == 24 and selection3["chosen"] == chosen3["model"]
package3 = load_json(F5D + "/package_eval.json")
seconds3 = [x for b in NEWB for n in (12, 16) for x in R8[(b, ("fwd", n), "final")]]
assert abs(chosen3["final_score"] - max(seconds3 + [x for b in NEWB for x in R8[(b, ("fwd", 0), "final")]])) < 1e-9
assert chosen3["model"].endswith("b1_sft3_g12") and chosen2["model"].endswith("b1_sft1_lr04")
num("ThirdRunSelected", f2(chosen3["final_score"]))
num("ThirdRunPackage", f2(scores(package3)["final"]))
old_pkg, new_pkg = TEMPLATE["F3-sft1_lr04"], TEMPLATE["F5-sft3_g12"]    # the packages of the second and of the third run
assert new_pkg["opens_with_to_solve_this_problem"] == 0 and old_pkg["n"] == new_pkg["n"] == 200
num("OldPackageTemplate", str(old_pkg["opens_with_to_solve_this_problem"]))
# The rule of round 8: (b) the package scores above that of the second run on one GPU; (c) on both models of the
# paired test, the better of 12 and 16 passes after the filter is above the settings of the second run.
assert package3["budget"]["within_budget"] and scores(package3)["final"] > scores(package2)["final"]
assert all(max(m8(b, ("fwd", 12)), m8(b, ("fwd", 16))) > m8(b, REF8) for b in PAIRB)
assert all(y > x for b in NEWB for n in (12, 16)                         # "each second pass raises the score in all eight lineages"
           for x, y in zip(R8[(b, ("fwd", 0), "final")], R8[(b, ("fwd", n), "final")]))

# Compute of the SFT passes of round 8, and of the paired test (exploration): 8 first passes and 32 second passes.
b8 = lambda b, c: r8(b, c, 1)["budget"]["sft_flops"]
sft_new = b8("F5", ("fwd", 0))
sec4, sec12, sec16 = (b8("F3", ("fwd", n)) - b8("F3", ("fwd", 0)) for n in (4, 12, 16))
assert abs(b8("F3", ("all", 12)) - b8("F3", ("all", 0)) - sec12) < 1e-6 * sec12 and abs(b8("F3", ("fwd", 0)) - sft_new) < 1e-6 * sft_new
assert all(abs(b8(b, ("fwd", n)) - sft_new - s) < 1e-6 * s for b in NEWB for n, s in ((12, sec12), (16, sec16)))
paired_cost = 8 * sft_new + 8 * sec4 + 16 * sec12 + 8 * sec16

# ---------------------------------------------------------------- rounds 9 and 10: second passes on short solutions
# After the third run: the evaluation holds short problems, and most solutions of the SFT sources are longer. Second
# passes with the settings of the one with 12 passes over GSM8K ("g12"), run from the same 16 filtered first passes of
# four models (F3 to F6): "s" reads the GSM8K problems with one or two calculator calls 35 times; "st" is "s" with
# one-operation TinyGSM programs; "s1t", "o58", "o83" and "o100" raise the share of problems with one call (round
# 10 for the last three). The fourth run of the final script, with "s" and "st", pretrained F7 and F8: the run of
# the submission.
TESTB, LASTB = PAIRB + NEWB, ["F7", "F8"]
SHORT, DOSES = ["s", "st", "s1t"], ["o58", "o83", "o100"]


def stem9(b, i, p):
    """Files of lineage i of model b: p is None (the filtered first pass), "g12", or a pass of round 9 or 10."""
    if b in LASTB:
        return f"{F7D}/{b}-sft{i}" + (f"_{p}" if p else "")
    if p in (None, "g12"):
        return stem8(b, "fwd", 12 if p else 0, i)
    return f"{R9D if p in SHORT else R10D}/{b}-fwd{i}_{p}"


def r9(b, i, p):
    r = load_json(stem9(b, i, p) + ".json")
    return dict(scores(r), budget=r["budget"])


R9 = {(b, p, m): [r9(b, i, p)[m] for i in range(1, 5)] for b in TESTB for p in [None, "g12"] + SHORT + DOSES for m in M}
R9.update({(b, p, m): [r9(b, i, p)[m] for i in range(1, 5)] for b in LASTB for p in (None, "s", "st") for m in M})
m9 = lambda b, p, m="final": st.mean(R9[(b, p, m)])
all9 = lambda p, m="final", bases=TESTB: st.mean(x for b in bases for x in R9[(b, p, m)])
# The first pass "one" (one-operation TinyGSM programs in the place of the first 15% of TinyGSM): two lineages per model.
ONE = {(b, p, m): [scores(load_json(f"{R9D}/{b}-one{i}{p}.json"))[m] for i in (1, 2)] for b in TESTB for p in ("", "_st") for m in M}
one9 = lambda p, m="final": st.mean(x for b in TESTB for x in ONE[(b, p, m)])


def pairs9(p, ref, m="final"):
    """Pass p minus pass ref run from the same first-pass checkpoint, over the 16 checkpoints of the four models:
    the mean, the p of the exact sign-flip test and the number of pairs where p is higher."""
    d = [x - y for b in TESTB for x, y in zip(R9[(b, p, m)], R9[(b, ref, m)])]
    assert len(d) == 16
    return st.mean(d), sign_flip_p(d)[0], sum(x > 1e-9 for x in d)


def rate9(key, bases, p=None, first="fwd"):
    """Mean in % over lineages of one rate of the error analysis on the arithmetic subset (as rate8)."""
    if first == "one":
        files = [f"{R9D}/{b}-one{i}{p or ''}" for b in bases for i in (1, 2)]
    else:
        files = [stem9(b, i, p) for b in bases for i in range(1, 5)]
    values = [load_json(f + ".analysis.json")["math"]["arithmetic"][key] for f in files]
    return 100 * st.mean(v for v in values if v is not None)


# The rules. Round 9: a pass qualifies if its mean is above that of g12 on each of the four models and p < 0.05 over
# the 16 pairs, and the script takes the two qualifying passes with the highest mean. Round 10: the same against "s".
qualifies = lambda p, ref: all(m9(b, p) > m9(b, ref) for b in TESTB) and pairs9(p, ref)[1] < 0.05
assert [p for p in SHORT if qualifies(p, "g12")] == ["s", "st"]
assert m9("F4", "s1t") < m9("F4", "g12") and pairs9("s1t", "g12")[1] < 0.05   # "below it on one model"
assert not any(qualifies(p, "s") for p in DOSES)                         # round 10: the script does not change
d_s, p_s, up_s = pairs9("s", "g12")
d_st, p_st, up_st = pairs9("st", "g12")
num("ShortGain", signed(d_s)), num("ShortGainAbs", f2(d_s)), num("ShortUp", f"{up_s} of 16")
num("ShortP", "<0.001" if p_s < 0.001 else "=" + pval(p_s))
num("ShortTinyGain", signed(d_st)), num("ShortTinyP", pval(p_st))
assert p_s < 0.001 and 0.001 < p_st < 0.05
for m, label in (("arith", "Arith"), ("gsm8k", "Gsm"), ("pymath", "Py")):
    d, p, _ = pairs9("s", "g12", m)
    num("Short" + label + "Gain", signed(d)), num("Short" + label + "P", pval(p))
assert max(pairs9("s", "g12", m)[1] for m in ("gsm8k", "pymath")) < 0.05 < pairs9("s", "g12", "arith")[1]
d_tp, p_tp, up_tp = pairs9("st", "g12", "pymath")
d_ta, p_ta, _ = pairs9("st", "s", "arith")
num("ShortTinyPyGain", signed(d_tp)), num("ShortTinyArith", signed(d_ta))
assert up_tp == 16 and d_ta < -3 and pairs9("st", "s", "pymath")[1] > 0.1   # "in all 16 pairs", "not clearly above s there"
dose = {p: pairs9(p, "s") for p in DOSES}
num("DoseHalfGain", signed(dose["o58"][0])), num("DoseHalfP", pval(dose["o58"][1]))
num("DoseMostGain", signed(dose["o83"][0])), num("DoseAllGain", signed(dose["o100"][0]))
assert dose["o58"][1] > 0.3 and max(dose["o83"][1], dose["o100"][1]) < 0.001 and dose["o100"][0] < dose["o83"][0] < 0
# The first pass "one": by the rule it replaces the current one if, followed by "st", it is above the current first
# pass followed by "st" on at least three of the four models. It is on one.
one_up = [b for b in TESTB if st.mean(ONE[(b, "_st", "final")]) > m9(b, "st")]
assert one_up == ["F4"]

# The length of the answers (analysis/answer_length.py): counts over the checkpoints of a stage, on the completions
# that the error analysis regenerates on one GPU (math) and on the programs of the official evaluation (code).
LEN9, LEN10, LEN4 = (load_json(p)["answers"] for p in (f"{R9D}/answer_length_test.json", f"{R10D}/answer_length.json", f"{F7D}/answer_length.json"))
LEN8 = load_json(f"{R9D}/answer_length_g12.json")["answers"]


def merged(parts):
    """The counts of several groups of checkpoints, added."""
    if all(isinstance(x, dict) for x in parts):
        return {k: merged([x[k] for x in parts if k in x]) for x in parts for k in x}
    return sum(parts)


LENGTHS = {"g12": merged([LEN8["fwd+g12"], LEN8["sft+g12"]]), "one": LEN9["one"], "one_st": LEN9["one+st"],
           "run_first": LEN4["sft"], "run_s": LEN4["sft+s"], "run_st": LEN4["sft+st"]}
LENGTHS.update({p: LEN9["fwd+" + p] for p in SHORT})
LENGTHS.update({p: LEN10["fwd+" + p] for p in DOSES})
assert all(LENGTHS[p]["checkpoints"] == 16 and LENGTHS[p]["arithmetic"]["answers"] == 3200 for p in ["g12"] + SHORT + DOSES)
assert all(LENGTHS[p]["checkpoints"] == 8 for p in ("one", "one_st", "run_first", "run_s", "run_st"))


def share9(p, table, key, of="answers"):
    """In %: a count of one table of the answer lengths over its number of answers (or, for a group of answers by
    number of calls, its right answers over its answers)."""
    t = LENGTHS[p][table]
    if isinstance(t.get(key), dict):
        total = sum(v["answers"] for v in LENGTHS[p][table].values())
        return 100 * (t[key]["right"] / t[key]["answers"] if of == "right" else t[key]["answers"] / total)
    return 100 * t[key] / t["answers"]


late = lambda p: share9(p, "arithmetic", "wrong, first call right")
pc0 = lambda x: f"{x:.0f}\\%"
num("LateOld", pc0(late("g12"))), num("LateShort", pc0(late("s"))), num("LateRun", pc0(late("run_s")))
num("LongGsmOld", pc0(share9("g12", "gsm8k_easy_by_calls", "3+"))), num("LongGsmShort", pc0(share9("s", "gsm8k_easy_by_calls", "3+")))
no_call = lambda p: share9(p, "arithmetic_by_calls", "0")
num("NoCallShort", pc0(no_call("s"))), num("NoCallAll", pc0(no_call("o100")))
num("TwoCallsOld", pc0(share9("g12", "arithmetic_by_calls", "2"))), num("TwoCallsShort", pc0(share9("s", "arithmetic_by_calls", "2")))
assert late("s") > late("g12") > 25 and share9("s", "arithmetic_by_calls", "2") > share9("g12", "arithmetic_by_calls", "2") + 10   # "did not shorten the arithmetic answers"
assert share9("g12", "gsm8k_easy_by_calls", "3+") > 2 * share9("s", "gsm8k_easy_by_calls", "3+")
assert no_call("o100") > 3 * no_call("s")                                # "the model stops calling the calculator"
assert 15 < late("run_s") < late("s") < 36                               # "a fifth to a third"

# The fourth run of the final script, with "s" and "st": the run of the submission.
selection4 = load_json(F7D + "/selection.json")
chosen4 = max(selection4["candidates"], key=lambda c: c["final_score"])
assert len(selection4["candidates"]) == 24 and selection4["chosen"] == chosen4["model"]
package4 = load_json(F7D + "/package_eval.json")
firsts4 = [x for b in LASTB for x in R9[(b, None, "final")]]
seconds4 = [x for b in LASTB for p in ("s", "st") for x in R9[(b, p, "final")]]
assert abs(chosen4["final_score"] - max(firsts4 + seconds4)) < 1e-9
assert chosen4["model"].endswith("b2_sft3_s")                           # tab_compute marks the row of the pass "s"
assert abs(chosen4["final_score"] - r9("F8", 3, "s")["final"]) < 1e-9
num("SubSelected", f2(chosen4["final_score"]))
num("SubPackage", f2(scores(package4)["final"]))
num("SubShare", f"{100 * package4['budget']['fraction_of_budget']:.1f}\\%")
num("SubSecondMean", f2(st.mean(seconds4)))
num("SubSecondRuns", str(len(seconds4)))
# Rule (c) of round 9: the package scores above that of the third run on one GPU.
assert package4["budget"]["within_budget"] and scores(package4)["final"] > scores(package3)["final"]
gpu_gap = [chosen4["final_score"] - scores(package4)["final"], chosen3["final_score"] - scores(package3)["final"],
           chosen2["final_score"] - scores(package2)["final"], chosen1["final_score"] - scores(package1)["final"]]
assert 0 <= min(gpu_gap) and 1.2 < max(gpu_gap) < 1.3                   # Section 2: "up to 1.3 points apart on one and on four GPUs"
assert all(y > x for b in LASTB for p in ("s", "st") for x, y in zip(R9[(b, None, "final")], R9[(b, p, "final")]))   # "both passes raise the score in all eight lineages"
num("LastShort", f"{m9('F7', 's'):.2f} and {m9('F8', 's'):.2f}")
num("LastArith", f"{m9('F7', 's', 'arith'):.0f}\\% and {m9('F8', 's', 'arith'):.0f}\\%")
num("LastPy", f"{m9('F7', 's', 'pymath'):.0f}\\% and {m9('F8', 's', 'pymath'):.0f}\\%")
assert m9("F8", "s") - m9("F7", "s") > 4 and m9("F8", "s", "arith") - m9("F7", "s", "arith") > 20 and m9("F7", "s", "pymath") - m9("F8", "s", "pymath") > 5
assert m9("F8", "s") - m9("F7", "s") > d_s                               # "differ by more than the gain of the new pass"
six_short = [m9(b, "s") for b in TESTB + LASTB]
six_arith = sorted(m9(b, "s", "arith") for b in TESTB + LASTB)
num("ShortSix", span(six_short)), num("ShortModels", WORDS[len(six_short)])
assert six_arith[-2] > 55 and six_arith[-3] < 42 and six_arith[0] > 30   # "two of six above 55% on arithmetic, four between 30% and 42%"
assert abs(max(six_short) - m9("F8", "s")) < 1e-9                        # the submission comes from the best of the six
selected = load_json(stem9("F8", 3, "s") + ".analysis.json")["math"]["arithmetic"]
num("SubCalc", pc0(100 * selected["calculator_rate"])), num("SubRight", pc0(100 * selected["accuracy_when_calculator"]))
num("SubArith", f1(scores(package4)["arith"])), num("SubGsm", f1(scores(package4)["gsm8k"]))
num("SubPy", f1(scores(package4)["pymath"])), num("SubMbpp", f1(scores(package4)["mbpp"]))
# Round 11. (a) The weight averages of the six d12 that have the passes "s" and "st".
R11 = lambda n: load_json(f"{R11D}/{n}.json")
SIX = TESTB + LASTB
soup_diff, soup_best = {k: [] for k in ("s", "st", "all")}, 0
for b in SIX:
    for k, passes in (("s", ["s"]), ("st", ["st"]), ("all", ["s", "st"])):
        comps = [x for q in passes for x in R9[(b, q, "final")]]
        v = scores(R11(f"{b}_soup_{k}"))["final"]
        soup_diff[k].append(v - st.mean(comps))
        soup_best += k == "all" and v > max(comps)
soup_ok = lambda k: sum(d > 0 for d in soup_diff[k]) >= 5 and st.mean(soup_diff[k]) >= 1
assert soup_ok("all") and not soup_ok("s") and not soup_ok("st") and min(soup_diff["all"]) > 0   # rule (a): "all", on all six
soup_share = R11("F7_soup_all")["budget"]["fraction_of_budget"]
assert all(abs(R11(f"{b}_soup_all")["budget"]["fraction_of_budget"] - soup_share) < 1e-9 for b in SIX)
assert max(scores(R11(f"{b}_soup_all"))["final"] for b in SIX) < chosen4["final_score"]     # every average is below the submission
num("SoupGain", f2(st.mean(soup_diff["all"]))), num("SoupBest", WORDS[soup_best]), num("SoupShare", f"{100 * soup_share:.1f}\\%")
# (b) L (a d12 pretrained 5,540 steps) and W (a d14), each at 74.9% of B, with four lineages of the script.
bpb_of = lambda f: float(re.search(r"Minimum validation bpb: ([0-9.]+)", open(f, encoding="utf-8").read()).group(1))
LW = {}
for m in ("L", "W"):
    f, s, t2 = ([scores(R11(f"{m}_l{i}{q}")) for i in range(1, 5)] for q in ("", "_s", "_st"))
    LW[m] = dict(first=st.mean(x["final"] for x in f), s=st.mean(x["final"] for x in s), st=st.mean(x["final"] for x in t2),
                 arith=st.mean(x["arith"] for x in s), first_arith=st.mean(x["arith"] for x in f), bpb=bpb_of(f"{R11D}/{m}.pretrain.txt"),
                 soup=scores(R11(f"{m}_soup_all"))["final"] - st.mean(x["final"] for x in s + t2),
                 calc=[100 * load_json(f"{R11D}/{m}_l{i}_s.analysis.json")["math"]["arithmetic"]["calculator_rate"] for i in range(1, 5)])
    assert abs(R11(f"{m}_l1")["budget"]["pretrain_flops"] / B - 0.749) < 0.001
bar = st.mean(max(m9(a, "s"), m9(b, "s")) for a, b in (("F3", "F4"), ("F5", "F6"), ("F7", "F8"))) + 1
assert f"{bar:.2f}" == "32.17" and all(round(LW[m]["s"], 2) < 32.17 for m in LW)   # rule (b): neither qualifies
first_six = [st.mean(R9[(b, None, "final")]) for b in SIX]
# The d12 of the script pretrained on one GPU, as L and W: the validation loss of a run on four GPUs is not
# comparable (0.980 for F7 and F8, and at step 0 already 3.654 against 3.708 on one GPU).
d12_bpb = [bpb_of(f"{F9D}/{n}.pretrain.txt") for n in ("F9-d12_final_b1", "F10-d12_final_b2")]
six_calc = [100 * load_json(stem9(b, i, "s") + ".analysis.json")["math"]["arithmetic"]["calculator_rate"] for b in SIX for i in range(1, 5)]
assert LW["W"]["first"] > max(first_six) > LW["L"]["first"]              # "the d14 is our best model after the first pass"
assert all(LW[m]["bpb"] < min(d12_bpb) for m in LW) and all(LW[m]["s"] < st.mean(six_short) for m in LW)
assert max(LW["W"]["calc"]) < min(six_calc) and LW["L"]["arith"] > LW["W"]["arith"] + 10 and LW["W"]["first_arith"] > LW["L"]["first_arith"]
assert LW["L"]["soup"] < 0 < LW["W"]["soup"] < 0.1                     # out of sample: below, and level
num("LongBpb", f"{LW['L']['bpb']:.3f}"), num("WideBpb", f"{LW['W']['bpb']:.3f}"), num("DtwelveBpb", f"{min(d12_bpb):.3f}")
num("LongFirst", f2(LW["L"]["first"])), num("WideFirst", f2(LW["W"]["first"])), num("SixFirstMax", f2(max(first_six)))
num("LongShort", f2(LW["L"]["s"])), num("WideShort", f2(LW["W"]["s"])), num("ShortBar", f"{bar:.2f}")
num("WideCalc", rng0(LW["W"]["calc"])), num("SixCalc", rng0(six_calc))
num("LongSoup", signed(LW["L"]["soup"])), num("WideSoup", signed(LW["W"]["soup"]))
num("LongArith", f1(LW["L"]["arith"])), num("WideArith", f1(LW["W"]["arith"]))
# (c) The fifth run of the script, with the average of the eight second-pass checkpoints of each model among its 26
# candidates (F9 and F10, on one GPU). Its package replaces the submission only if it scores above it on one GPU.
FIFTH = ["F9", "F10"]
R5 = lambda n: load_json(f"{F9D}/{n}.json")
selection5 = load_json(F9D + "/selection.json")
chosen5 = max(selection5["candidates"], key=lambda c: c["final_score"])
assert len(selection5["candidates"]) == 26 and selection5["chosen"] == chosen5["model"]
package5 = load_json(F9D + "/package_eval.json")
assert package5["budget"]["within_budget"] and abs(scores(package5)["final"] - chosen5["final_score"]) < 1e-9   # one GPU, as the run
assert scores(package5)["final"] < scores(package4)["final"]             # rule (c) of round 11: the submission stays
seconds5 = {b: [scores(R5(f"{b}-sft{i}_{p}"))["final"] for i in range(1, 5) for p in ("s", "st")] for b in FIFTH}
soups5 = {b: scores(R5(f"{b}-soup_all"))["final"] for b in FIFTH}
assert all(st.mean(seconds5[b]) < soups5[b] for b in FIFTH)            # "again above the mean of their checkpoints"
assert not chosen5["model"].endswith("_soup") and chosen5["final_score"] > max(soups5.values())   # "the best was a single checkpoint"
num("FifthPackage", f2(scores(package5)["final"]))
num("FifthSoupGain", " and ".join(signed(soups5[b] - st.mean(seconds5[b]), 1) for b in FIFTH))
WORDS.update({20: "twenty"})
num("TotalRuns", WORDS[len(BASES) + len(NEWB) + len(LASTB) + 2 + len(FIFTH)])

# Compute of the passes of rounds 9 and 10, and of their two tests (exploration).
b9 = lambda b, p: r9(b, 1, p)["budget"]["sft_flops"]
sec_s, sec_st = (b9("F7", p) - b9("F7", None) for p in ("s", "st"))
sec9 = {p: b9("F3", p) - b9("F3", None) for p in SHORT + DOSES}
assert abs(b9("F7", None) - sft_new) < 1e-6 * sft_new and abs(b9("F3", None) - sft_new) < 1e-6 * sft_new
assert all(abs(sec9[p] - x) < 1e-6 * x for p, x in (("s", sec_s), ("st", sec_st)))
assert all(abs(b9(b, p) - b9(b, None) - sec9[p]) < 1e-6 * sec9[p] for b in TESTB for p in SHORT + DOSES)
one_first = load_json(f"{R9D}/F3-one1.json")["budget"]["sft_flops"]
one_second = load_json(f"{R9D}/F3-one1_st.json")["budget"]["sft_flops"] - one_first
assert abs(one_second - sec_st) < 1e-6 * sec_st
short_cost = 16 * sum(sec9[p] for p in SHORT) + 8 * (one_first + one_second)
dose_cost = 16 * sum(sec9[p] for p in DOSES)

# Compute of one lineage of the final script before round 8 (the same for every d12 of this recipe) and of the whole script.
first_b, full_b, half_b = run("F1", "sft1")["budget"], run("F1", "sft1_calc")["budget"], variant("F1", "sft1", "lr04")["budget"]
pre, sft_first, sft_full = first_b["pretrain_flops"], first_b["sft_flops"], full_b["sft_flops"]
second = sft_full - sft_first
assert abs(half_b["sft_flops"] - sft_full) < 1e-6 * sft_full             # the two second passes cost the same
assert abs(pre - run("E2", "A10")["budget"]["pretrain_flops"]) < 1e-6 * pre   # as the d12 of the baseline
PRETRAININGS, LINEAGES, SECOND_PASSES = 2, 4, 2          # as in runs/experiment.sh: BASES=2, LINEAGES=4, two second passes
pipeline = PRETRAININGS * (pre + LINEAGES * (sft_first + SECOND_PASSES * second))
assert pipeline < B
# The script of round 8 (its third run): the filtered first pass, then the passes with 12 and with 16 passes over GSM8K.
pipeline_third = PRETRAININGS * (pre + LINEAGES * (sft_new + sec12 + sec16))
assert abs(r8("F5", ("fwd", 0), 1)["budget"]["pretrain_flops"] - pre) < 1e-6 * pre and pipeline_third < B
assert abs(package3["budget"]["total_flops"] - (pre + sft_new + sec12)) < 1e-6 * pre
# The script since round 9 (its fourth run): the same first pass, then the passes "s" and "st".
pipeline_new = PRETRAININGS * (pre + LINEAGES * (sft_new + sec_s + sec_st))
assert all(abs(r9(b, 1, None)["budget"]["pretrain_flops"] - pre) < 1e-6 * pre for b in LASTB) and pipeline_new < B
assert abs(package4["budget"]["total_flops"] - (pre + sft_new + sec_s)) < 1e-6 * pre
share = lambda x: f"{100 * x / B:.1f}\\%"
num("CPreShare", share(pre))
num("CTotalFirstShare", share(pre + sft_new))
num("CTotalFullShare", share(pre + sft_new + max(sec_s, sec_st)))
num("CPipelineShare", share(pipeline_new))
num("CSftBaseShare", share(load_json("experiments/E2_cluster_baseline/d12_baseline.json")["budget"]["sft_flops"]))
num("CSftFirstShare", share(sft_first))
c1_first = run("C1", "A10")["budget"]
num("BigPreShare", share(c1_first["pretrain_flops"]))
# Size against data after the first SFT pass, and what the budget leaves outside the lineage of a checkpoint.
d12_first = run("E2", "A10")["budget"]
base_sft = load_json("experiments/E2_cluster_baseline/d12_baseline.json")["budget"]["sft_flops"]
assert abs(d12_first["sft_flops"] - sft_first) < 1e-6 * sft_first        # the first pass before round 8, on any d12
size_gain, sft_gain = st.mean(group(BIG)) - proxies["B1"]["final"], first_mean["E2"] - base_run["final"]
best_d12 = [BEST3[b] for b in list(WEB) + list(MIX)]
num("BigPreRatio", f1(c1_first["pretrain_flops"] / pre))
num("DtwelveShare", share(d12_first["total_flops"]))
num("BigTotalShare", share(c1_first["total_flops"]))
num("SizeGain", f1(size_gain))
num("SftGain", f1(sft_gain))
num("SftExtraShare", share(sft_first - base_sft))
num("CRestShare", share(B - (pre + sft_new + max(sec_s, sec_st))))
num("BestSpan", f1(max(best_d12) - min(best_d12)))
# "size gains less than data", "more than any gain from size that we measured", "at no cost"
assert size_gain < sft_gain / 3 and size_gain < max(best_d12) - min(best_d12)
assert c1_first["total_flops"] > 10 * proxy_budget["total_flops"] and sft_first - base_sft < 0.03 * B
assert all(abs(run(b, LIN[b][0][0])["budget"]["pretrain_flops"] - pre) < 1e-6 * pre for b in MIX)


def g1_cost():
    """G1 (experiments/G1_local_sft/): its pretraining once, its 8 first passes, its 52 second passes by their own steps
    (SFT FLOPs minus those of the first pass); the 3 weight averages of a first and a second pass train nothing."""
    sft = {k: v["budget"]["sft_flops"] for k, v in G1.items()}
    firsts = ["L1_sft1", "L2_fwd", "L2b_fwd", "L2c_fwd", "L2d_fwd", "L5_nosv", "L5b_nosv", "L5_exact"]
    def parent(n):
        if n.startswith("L1_"):
            return "L1_sft1"
        for q in ("L2b", "L2c", "L2d"):
            if n.startswith(q + "_"):
                return q + "_fwd"
        for q in ("L5b_nosv", "L5_nosv", "L5_exact"):
            if n.startswith(q + "_"):
                return q
        return "L2_fwd"
    seconds = [k for k in sft if k not in firsts and "blend" not in k]
    assert len(seconds) == 52 and all(sft[k] > sft[parent(k)] for k in seconds)
    pre = {v["budget"]["pretrain_flops"] for v in G1.values()}
    assert len(pre) == 1
    return pre.pop() + sum(sft[k] for k in firsts) + sum(sft[k] - sft[parent(k)] for k in seconds)


def r11_cost(m):
    """L or W of round 11: the pretraining once, four first passes, eight second passes by their own steps."""
    b = lambda n: load_json(f"{R11D}/{n}.json")["budget"]
    first = [b(f"{m}_l{i}")["sft_flops"] for i in range(1, 5)]
    second = [b(f"{m}_l{i}_{p}")["sft_flops"] - first[i - 1] for i in range(1, 5) for p in ("s", "st")]
    assert all(x > 0 for x in second) and len({b(f"{m}_l{i}")["pretrain_flops"] for i in range(1, 5)}) == 1
    return b(f"{m}_l1")["pretrain_flops"] + sum(first) + sum(second)


def fifth_cost(m):
    """F9 or F10 of the fifth run of the script: the pretraining once, four first passes, eight second passes by their
    own steps; the weight average trains nothing."""
    b = lambda n: R5(f"{m}-{n}")["budget"]
    first = [b(f"sft{i}")["sft_flops"] for i in range(1, 5)]
    second = [b(f"sft{i}_{p}")["sft_flops"] - first[i - 1] for i in range(1, 5) for p in ("s", "st")]
    assert all(x > 0 for x in second) and len({b(f"sft{i}")["pretrain_flops"] for i in range(1, 5)}) == 1
    return b("sft1")["pretrain_flops"] + sum(first) + sum(second)


def exploration():
    """Total exploration compute, as in experiments/LOG.md: every training stage that was run, counted once."""
    e = {os.path.basename(p).split("-")[0]: load_json(p)["budget"] for p in glob.glob(f"{AD}/A*.json") if not p.endswith(".analysis.json")}
    b5 = {os.path.basename(p).split("-")[1]: load_json(p)["budget"] for p in glob.glob(f"{BD}/B5-A*.json") if not p.endswith(".analysis.json")}
    c1 = {os.path.basename(p).split("-")[1]: load_json(p)["budget"] for p in glob.glob(f"{CD}/C1-A*.json") if not p.endswith(".analysis.json")}
    a10 = e["A10"]["sft_flops"]
    second_e2 = e["A15"]["sft_flops"] - a10
    lineages = lambda b: run(b, LIN[b][0][0])["budget"]["pretrain_flops"] + sum(run(b, passes[0])["budget"]["sft_flops"] for _, passes in LIN[b])
    variants = sum(variant(b, first, v)["budget"]["sft_flops"] - run(b, first)["budget"]["sft_flops"]
                   for b in CHOICE for first, _ in LIN[b] for v in VARIANTS)
    halves = lambda b: sum(variant(b, first, "lr04")["budget"]["sft_flops"] - run(b, first)["budget"]["sft_flops"] for first, _ in LIN[b])
    parts = {
        "local baseline (E0) and cluster speed test (E1)": 1.057e18 + 1.623e16,     # LOG.md: not in a result file here
        "cluster baseline (E2)": load_json("experiments/E2_cluster_baseline/d12_baseline.json")["budget"]["total_flops"],
        "SFT runs on E2 (A1--A40)": sum(e[f"A{n}"]["sft_flops"] for n in range(1, 9)) + a10 + e["A11"]["sft_flops"]
        + (e["A12"]["sft_flops"] - e["A8"]["sft_flops"]) + e["A13"]["sft_flops"] + e["A14"]["sft_flops"] + 2 * second_e2
        + e["A21"]["sft_flops"] + 5 * second_e2 + sum(e[k]["sft_flops"] for k in ("A26", "A28", "A30"))
        + sum(e[k]["sft_flops"] - a10 for k in ("A31", "A32", "A33", "A34", "A35", "A36", "A37", "A38", "A39", "A40")),
        "RL runs (A9, A17, A18)": sum(load_json(p)["budget"]["rl_flops"] for p in (
            "experiments/A9_rl_test/A9-rl_on_A8.json", "experiments/A17_rl_on_A10/A17-rl_on_A10.json",
            "experiments/A17_rl_on_A10/A18-rl_math_on_A10.json")),
        "d8 proxies (B1--B4)": sum(load_json(p)["budget"]["total_flops"] for p in glob.glob(f"{BD}/B[1-4]-*.json") if not p.endswith(".analysis.json")),
        "d12 on the mixture, first run (B5)": b5["A10"]["total_flops"] + 2 * second_e2
        + sum(b5[k]["sft_flops"] for k in ("A26", "A28", "A30"))
        + sum(b5[k]["sft_flops"] - b5["A10"]["sft_flops"] for k in ("A31", "A33", "A34", "A35", "A36", "A38", "A39", "A40")),
        "d14 on FineWeb, first run (C1)": c1["A10"]["pretrain_flops"] + sum(c1[k]["sft_flops"] for k in ("A15", "A26", "A28", "A30")),
        "first rehearsal of the runner: second d12 on FineWeb (C2)": lineages("C2"),
        "second rehearsal: third and fourth d12 on FineWeb (C3, C4)": lineages("C3") + lineages("C4"),
        "d12 on the mixture, second run (B6)": lineages("B6"),
        "d14 on FineWeb, second run (C5)": lineages("C5"),
        # LOG.md: three runs of the first submission of round 7 trained 21 steps on a d12 and could not save their checkpoint
        f"variants of the second pass on seven models ({n_variants} runs)": variants + 3 * second_e2,
        "first run of the final script (F1, F2)": sum(lineages(b) + halves(b) for b in ("F1", "F2")),
        "second run of the final script (F3, F4)": sum(lineages(b) + halves(b) for b in ("F3", "F4")),
        "paired test of the SFT settings on F3 and F4 (40 runs)": paired_cost,
        "third run of the final script (F5, F6)": pipeline_third,
        "second passes on short solutions on F3 to F6 (64 runs)": short_cost,
        "shares of one-call problems in that pass (48 runs)": dose_cost,
        f"one d12 on a local GPU and its SFT runs (G1, {len(G1)} runs)": g1_cost(),
        "a longer d12 and a d14 on the mixture, with their lineages (L, W)": r11_cost("L") + r11_cost("W"),
        # it did not train the submission, so it counts here, unlike the fourth run (F7, F8)
        "fifth run of the final script, with the weight averages (F9, F10)": fifth_cost("F9") + fifth_cost("F10"),
    }
    return parts


EXPL = exploration()
expl_total = sum(EXPL.values())
assert f"{expl_total:.3e}" == "4.055e+19", expl_total                  # the total of experiments/LOG.md
assert abs(EXPL["first run of the final script (F1, F2)"] - pipeline) < 1e-6 * pipeline
assert abs(EXPL["second run of the final script (F3, F4)"] - pipeline) < 1e-6 * pipeline
assert f"{short_cost:.3e}" == "1.259e+18" and f"{dose_cost:.3e}" == "6.751e+17" and f"{pipeline_new:.3e}" == "2.817e+18"   # as in LOG.md
num("CExploration", sci(expl_total)), num("CExplorationTimes", f"{expl_total / B:.1f}")


# ---------------------------------------------------------------- tables
def row(cells):
    return " & ".join(cells) + " \\\\\n"


def wrap(columns, header, body):
    """A whole tabular environment, so that report.tex reads it with \\input outside of any table row."""
    return (f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n" + row(header) + "\\midrule\n" + body
            + "\\bottomrule\n\\end{tabular}\n")


def tab_sft():
    """Table 1: the SFT data on the base model E2. Single runs unless n is given; then the mean over the lineages."""
    def single(kid, label, steps):
        r, a = run("E2", kid), analysis("E2", kid)
        return row([label, steps] + [f1(r[m]) for m in M[1:]] + [f2(r["final"]), f1(100 * a["math"]["arithmetic"]["calculator_rate"])])

    def group_row(label, steps, stage=None, kids=None):
        if kids is None:
            vals = {m: S[("E2", stage, m)] for m in M}
            calc_rates = rates("E2", stage, "math", "arithmetic", "calculator_rate")
        else:
            vals = {m: [run("E2", k)[m] for k in kids] for m in M}
            calc_rates = [100 * analysis("E2", k)["math"]["arithmetic"]["calculator_rate"] for k in kids]
        n = len(vals["final"])
        return row([f"{label} ($n{{=}}{n}$)", steps] + [f1(st.mean(vals[m])) for m in M[1:]]
                   + [f"{st.mean(vals['final']):.2f}", f"{min(calc_rates):.0f}--{max(calc_rates):.0f}"])

    a1 = analysis("E2", "A1")
    out = row(["Baseline SFT: GSM8K, MBPP, 21K TinyGSM, chat", "84"] + [f1(base_run[m]) for m in M[1:]]
              + [f2(base_run["final"]), f1(100 * a1["math"]["arithmetic"]["calculator_rate"]) + "$^\\dagger$"])
    out += single("A2", "Baseline without chat", "21")
    out += single("A3", "Baseline with a quarter of the chat (ref.)", "37")
    out += single("A5", "\\quad ref. + MetaMathQA", "141")
    out += single("A6", "\\quad ref. + 5$\\times$ TinyGSM", "75")
    out += single("A7", "\\quad ref. + Magicoder", "87")
    out += single("A8", "\\quad ref. + all three, GSM8K $\\times2$", "239")
    out += "\\midrule\n"
    out += group_row("The same without chat", "224", stage=0)
    out += group_row("\\quad + second SFT pass", "+21", stage=1)
    out += group_row("\\quad + pass at a quarter of the learning rate", "+21", kids=["A16", "A23"])
    out += group_row("\\quad + pass twice as long", "+42", kids=LONG[0][1])
    out += group_row("\\quad + pass with 75\\% of GSM8K rows", "+21", kids=GSM[0][1])
    return wrap("lrrrrrrr", ["SFT data", "Steps", "Arithmetic", "GSM8K easy", "Python math", "MBPP easy", "Final", "Calc."], out)


def tab_bases():
    """Table 2: the same post-training on every pretrained model, one row per pretraining run, grouped by recipe."""
    recipe = {"E2": "d12, FineWeb", "B5": "d12, FineWeb + math + code", "C1": "d14, FineWeb"}
    up = lambda gains: f"{sum(g > 0 for g in gains)}/{len(gains)}"
    out = ""
    for b in BASES:
        if b in recipe and out:
            out += "\\midrule\n"
        half = [f"${vmean(b):+.2f}$", up(VGAIN[(b, "lr04", "final")])] if b in HALF else ["--", "--"]
        out += row([recipe.get(b, ""), b, str(len(LIN[b])), f"{mean(b, 0, 'final'):.2f} $\\pm$ {sd(b, 0, 'final'):.2f}",
                    f"${gmean(b):+.2f}$", up(GAIN[(b, "final")])] + half + [f2(BEST3[b])])
    return wrap("llrrrrrrr", ["Pretraining recipe", "Run", "$n$", "First SFT pass", "Default pass", "Up",
                              "Half learning rate", "Up", "Best"], out)


def tab_compute():
    """Table 3: the compute of a checkpoint of the final script since round 9 (before or after a second pass) and of
    the whole script. The steps are those of the SFT logs (experiments/F7_final_run4/*.sft.txt)."""
    pc = lambda x: f"{100 * x / B:.2f}"
    e = lambda x: f"${x / 1e18:.3f}$"
    out = row(["$C_\\text{pretrain}$ (d12, 1.32B tokens)", e(pre), pc(pre)])
    out += row(["$C_\\text{SFT}$, first pass (174 steps)", e(sft_new), pc(sft_new)])
    out += row(["$C_\\text{SFT}$, second pass on short solutions (33 steps)", e(sec_s), pc(sec_s)])
    out += row(["$C_\\text{SFT}$, the same with one-operation programs (31 steps)", e(sec_st), pc(sec_st)])
    out += row(["$C_\\text{RL}$ (no RL tokens)", "$0$", "0.00"])
    out += "\\midrule\n"
    out += row(["$C_\\text{total}$, after a first pass", e(pre + sft_new), pc(pre + sft_new)])
    out += row(["$C_\\text{total}$, after the pass on short solutions (submission)", e(pre + sft_new + sec_s), pc(pre + sft_new + sec_s)])
    out += row(["$C_\\text{total}$, after the pass with one-operation programs", e(pre + sft_new + sec_st), pc(pre + sft_new + sec_st)])
    out += row(["$C_\\text{data}$ (selection filters without a model)", "$0$", "--"])
    out += "\\midrule\n"
    out += row([f"Whole script ({PRETRAININGS} pretraining runs, {PRETRAININGS * LINEAGES * (1 + SECOND_PASSES)} checkpoints)", e(pipeline_new), pc(pipeline_new)])
    out += row(["Exploration, all runs", e(expl_total), pc(expl_total)])
    return wrap("lrr", ["Stage", "FLOPs ($10^{18}$)", "\\% of $B$"], out)


def tab_exploration():
    cap = lambda k: k if k[1].isdigit() else k[0].upper() + k[1:]         # "d8 proxies" keeps its small d
    body = "".join(row([cap(k), f"${v / 1e18:.3f}$", f"{100 * v / B:.1f}"]) for k, v in EXPL.items()) \
        + "\\midrule\n" + row(["Total", f"${expl_total / 1e18:.3f}$", f"{100 * expl_total / B:.1f}"])
    return wrap("lrr", ["Runs", "$10^{18}$ FLOPs", "\\% of $B$"], body)


def tab_variants():
    """Appendix: the final score of every lineage after each variant of the second pass (round 7), with the first and
    the default passes for comparison."""
    label = {"lr02": "quarter learning rate", "lr04": "half learning rate", "long_lr02": "quarter, twice the steps"}
    width = max(len(LIN[b]) for b in CHOICE)
    cells = lambda xs: [f2(x) for x in xs] + [""] * (width - len(xs))
    out = ""
    for b in CHOICE:
        if out:
            out += "\\midrule\n"
        out += row([b, "first pass"] + cells(S[(b, 0, "final")]) + [f2(mean(b, 0, "final")), "--"])
        out += row(["", "default second pass"] + cells(S[(b, 1, "final")]) + [f2(mean(b, 1, "final")), f"${gmean(b):+.2f}$"])
        for v in VARIANTS:
            out += row(["", label[v]] + cells(V[(b, v, "final")]) + [f2(st.mean(V[(b, v, "final")])), f"${vmean(b, v):+.2f}$"])
    return wrap("ll" + "r" * (width + 2), ["Model", "Pass"] + [f"Lineage {i + 1}" for i in range(width)] + ["Mean", "Change"], out)


def tab_short():
    """Table 4: the second passes on short solutions, over the 16 first-pass checkpoints of four models (F3 to F6).
    Change and p: paired, against the pass of the third run. Round 10 (the shares of one-call problems) is in the text."""
    ptab = lambda p: "$<$0.001" if p < 0.001 else pval(p)

    def line(label, p, ref):
        tail = ["--", "--"] if ref is None else [f"${pairs9(p, ref)[0]:+.2f}$", ptab(pairs9(p, ref)[1])]
        return row([label] + [f1(all9(p, m)) for m in ("arith", "gsm8k", "pymath")] + [f2(all9(p))] + tail)

    out = line("All problems, 12 times (third run)", "g12", None)
    out += line("Short solutions, 35 times", "s", "g12")
    out += line("\\quad with one-operation TinyGSM", "st", "g12")
    return wrap("lrrrrrr", ["GSM8K rows of the second pass", "Arith.", "GSM8K", "Py. math", "Final", "Change", "$p$"], out)


def tab_short_detail():
    """Appendix: every stage of the tests of rounds 9 and 10 over the 16 lineages of F3 to F6, and the fourth run of
    the final script model by model. Subsets and rates in %."""
    keys = ("calculator_rate", "accuracy_when_calculator", "looping_rate")

    def cells(vals, calls, right, loop):
        return [f1(vals[m]) for m in M[1:]] + [f2(vals["final"]), f1(calls), f1(right) if calls >= 1 else "--", f1(loop)]

    def line(label, bases, p):
        return row([label] + cells({m: all9(p, m, bases) for m in M}, *(rate9(k, bases, p) for k in keys)))

    def one_line(label, p):
        return row([label] + cells({m: one9(p, m) for m in M}, *(rate9(k, TESTB, p, first="one") for k in keys)))

    out = line("F3 to F6: filtered first pass", TESTB, None)
    out += line("\\quad + all GSM8K problems, 12 times (\\texttt{g12})", TESTB, "g12")
    out += line("\\quad + short solutions (\\texttt{s})", TESTB, "s")
    out += line("\\quad + short solutions, one-operation programs (\\texttt{st})", TESTB, "st")
    out += line("\\quad + \\texttt{st} with 58\\% of one-call problems (\\texttt{s1t})", TESTB, "s1t")
    for p, pc in (("o58", 58), ("o83", 83), ("o100", 100)):
        out += line(f"\\quad + \\texttt{{s}} with {pc}\\% of one-call problems (\\texttt{{{p}}})", TESTB, p)
    out += one_line("F3 to F6: first pass on one-operation programs (\\texttt{one})", "")
    out += one_line("\\quad + \\texttt{st}", "_st")
    for b in LASTB:
        out += "\\midrule\n"
        out += line(f"{b}: filtered first pass", [b], None)
        out += line("\\quad + \\texttt{s}", [b], "s")
        out += line("\\quad + \\texttt{st}", [b], "st")
    return wrap("lrrrrrrrr", ["Models and stage", "Arith.", "GSM8K", "Py. math", "MBPP", "Final", "Calc.", "Right", "Loop"], out)


def tab_lengths():
    """Appendix: the length of the answers after each second pass (analysis/answer_length.py). Shares in % of the
    answers of the subset; in brackets, the share of right answers among these."""
    def line(label, p):
        both = lambda table, key: f"{share9(p, table, key):.1f} ({share9(p, table, key, 'right'):.1f})"
        return row([label, f1(share9(p, "arithmetic", "right")), f1(late(p)), f1(no_call(p)), both("arithmetic_by_calls", "1"),
                    both("arithmetic_by_calls", "2"), f1(share9(p, "gsm8k_easy_by_calls", "3+")), both("gsm8k_easy_by_calls", "2"),
                    both("python_math_by_operations", "1")])

    out = line("F3 to F6: \\texttt{g12} (16)", "g12")
    for p in SHORT + DOSES:
        out += line(f"\\quad \\texttt{{{p}}} (16)", p)
    out += line("\\quad first pass \\texttt{one} (8)", "one")
    out += line("\\quad \\texttt{one}, then \\texttt{st} (8)", "one_st")
    out += "\\midrule\n"
    out += line("F7 and F8: first pass (8)", "run_first")
    out += line("\\quad \\texttt{s} (8)", "run_s")
    out += line("\\quad \\texttt{st} (8)", "run_st")
    return wrap("lrrrrrrrr", ["Checkpoints", "Arith. right", "Late stop", "No call", "1 call (right)", "2 calls (right)",
                              "GSM8K 3+ calls", "GSM8K 2 calls", "Py. 1 op. (right)"], out)


def tab_round8():
    """Appendix: the two changes of the SFT settings on the two models of the paired test (F3, F4). Mean final score
    of four lineages; change and p against the settings of the second run of the final script, over both models."""
    first = {"all": "all rows", "fwd": "filtered"}
    out = ""
    for c in CELLS8:
        tail = ["--", "--"] if c == REF8 else [f"${VS8[c][0]:+.2f}$", pval(VS8[c][1])]
        out += row([first[c[0]], str(c[1])] + [f2(m8(b, c)) for b in PAIRB] + [f2(both8(c))] + tail)
    return wrap("lrrrrrr", ["MetaMathQA", "Passes", "F3", "F4", "Mean", "Change", "$p$"], out)


def tab_round8_detail():
    """Appendix: every stage of the paired test over the eight lineages of F3 and F4, and the third run of the final
    script model by model. Subsets and rates in %, the template as a count of arithmetic answers."""
    def line(label, bases, c):
        got, of = opens(c, bases)
        calls = rate8(c, "calculator_rate", bases)
        right = f1(rate8(c, "accuracy_when_calculator", bases)) if calls >= 1 else "--"   # under 1%: a handful of calls
        return row([label] + [f1(both8(c, m, bases)) for m in M[1:]] + [f2(both8(c, "final", bases)), f"{got:,} of {of:,}"]
                   + [f1(calls), right, f1(rate8(c, "looping_rate", bases))])

    out = line("F3 and F4, all rows: first pass", PAIRB, ("all", 0))
    out += line("\\quad + 4 passes over GSM8K (second run)", PAIRB, ("all", 4))
    out += line("\\quad + 12 passes", PAIRB, ("all", 12))
    out += line("F3 and F4, filtered: first pass", PAIRB, ("fwd", 0))
    for n in (4, 12, 16):
        out += line(f"\\quad + {n} passes", PAIRB, ("fwd", n))
    for b in NEWB:
        out += "\\midrule\n"
        out += line(f"{b}, filtered: first pass", [b], ("fwd", 0))
        for n in (12, 16):
            out += line(f"\\quad + {n} passes", [b], ("fwd", n))
    return wrap("lrrrrrrrrr", ["Models and stage", "Arith.", "GSM8K", "Py. math", "MBPP", "Final", "Template", "Calc.", "Right", "Loop"], out)


LABEL = {
    "A1": "baseline SFT again", "A2": "no chat", "A3": "a quarter of the chat", "A4": "A3, GSM8K $\\times$8",
    "A5": "A3 + MetaMathQA", "A6": "A3 + 5$\\times$ TinyGSM", "A7": "A3 + Magicoder", "A8": "all math and code data, chat",
    "A10": "A8 without chat", "A11": "A8, GSM8K $\\times$16", "A12": "A8, then calculator pass",
    "A13": "A10, TinyGSM share $\\times$2", "A14": "A10, TinyGSM share $\\times$3.3", "A15": "A10, then calculator pass",
    "A16": "pass at learning rate $\\times$0.25", "A19": "pass at learning rate $\\times$0.5", "A20": "pass at learning rate $\\times$0.75",
    "A21": "A10 again", "A22": "pass on A21", "A23": "pass at $\\times$0.25 on A21", "A24": "pass on A10 again",
    "A25": "A10 again", "A26": "pass on A25", "A27": "A10 again", "A28": "pass on A27", "A29": "A10 again", "A30": "pass on A29",
}
for i, first in enumerate(["A10", "A21", "A25", "A27", "A29"]):
    LABEL[f"A{31 + i}"] = f"pass twice as long on {first}"
    LABEL[f"A{36 + i}"] = f"pass with 75\\% GSM8K rows on {first}"


def tab_log():
    """Appendix: every evaluated run but the variants of round 7. Scores in %, C_total in % of B."""
    def line(rid, label, r, budget):
        return row([rid, label] + [f1(r[m]) for m in M[1:]] + [f2(r["final"]), f"{100 * budget['fraction_of_budget']:.1f}"])

    relabel = lambda kid: LABEL[kid].replace("A10 again", "SFT of A10").replace("A8 without chat", "SFT of A10")
    out = ""
    e2 = load_json("experiments/E2_cluster_baseline/d12_baseline.json")
    out += line("E2", "baseline rebuilt on the cluster", scores(e2), e2["budget"])
    order = lambda p: int(os.path.basename(p).split("-")[0][1:])
    for p in sorted((p for p in glob.glob(f"{AD}/A*.json") if not p.endswith(".analysis.json")), key=order):
        rid = os.path.basename(p).split("-")[0]
        r = load_json(p)
        out += line(rid, LABEL[rid], scores(r), r["budget"])
    for p, rid, label in (("experiments/A9_rl_test/A9-rl_on_A8.json", "A9", "RL on A8, $10^7{+}10^7$ tokens"),
                          ("experiments/A17_rl_on_A10/A17-rl_on_A10.json", "A17", "RL on A10, $2{\\cdot}10^6{+}2{\\cdot}10^6$ tokens"),
                          ("experiments/A17_rl_on_A10/A18-rl_math_on_A10.json", "A18", "RL on A10, $2{\\cdot}10^6$ math tokens")):
        r = load_json(p)
        out += line(rid, label, scores(r), r["budget"])
    out += "\\midrule\n"
    mix = {"B1": "d8, FineWeb", "B2": "d8, 70\\% FineWeb, 30\\% FineMath", "B3": "d8, 80\\% FineWeb, 20\\% CodeParrot",
           "B4": "d8, 50\\% FineWeb, 30\\% FineMath, 20\\% CodeParrot"}
    for k in ("B1", "B2", "B3", "B4"):
        r = load_json(one(f"{BD}/{k}-*.json"))
        out += line(k, mix[k] + "; SFT of A10", scores(r), r["budget"])
    order5 = lambda p: int(os.path.basename(p).split("-")[1][1:])
    for folder, b, what in ((BD, "B5", "d12 on the mixture of B4"), (CD, "C1", "d14 on FineWeb"),
                            (R7, "B6", "d12 on the mixture, second run"), (R7, "C5", "d14 on FineWeb, second run")):
        out += "\\midrule\n"
        for p in sorted((p for p in glob.glob(f"{folder}/{b}-A*.json") if not p.endswith(".analysis.json")), key=order5):
            kid = os.path.basename(p).split("-")[1]
            r = load_json(p)
            out += line(f"{b}-" + kid, f"{what}; " + relabel(kid), scores(r), r["budget"])
    out += "\\midrule\n"
    for b, nth in (("C2", "second"), ("C3", "third"), ("C4", "fourth")):
        for i in range(1, 5):
            for kid, label in ((f"sft{i}", "SFT of A10"), (f"sft{i}_calc", f"pass on {b}-sft{i}")):
                r = load_json(path(b, kid, "json"))
                out += line(f"{b}-" + kid.replace("_", "\\_"), f"d12 on FineWeb, {nth} run; " + label, scores(r), r["budget"])
    for b in FRESH:
        if b in ("F1", "F3"):
            out += "\\midrule\n"
        which = "first" if b in ("F1", "F2") else "second"
        for i in range(1, 5):
            for kid, label in ((f"sft{i}", "SFT of A10"), (f"sft{i}_calc", f"pass on {b}-sft{i}"),
                               (f"sft{i}_lr04", f"pass at half the learning rate on {b}-sft{i}")):
                r = load_json(PAT[b].format(kid, "json"))
                out += line(f"{b}-" + kid.replace("_", "\\_"), f"{which} run of the final script; " + label, scores(r), r["budget"])
    out += "\\midrule\n"
    rid8 = lambda b, first, n, i: os.path.basename(stem8(b, first, n, i)).replace("_", "\\_")
    for b in PAIRB:
        for i in range(1, 5):
            for n, label in ((0, "filtered first pass"), (4, f"4 GSM8K passes on {b}-fwd{i}"),
                             (12, f"12 GSM8K passes on {b}-fwd{i}"), (16, f"16 GSM8K passes on {b}-fwd{i}")):
                r = r8(b, ("fwd", n), i)
                out += line(rid8(b, "fwd", n, i), "paired test; " + label, r, r["budget"])
        for i in range(1, 5):
            r = r8(b, ("all", 12), i)
            out += line(rid8(b, "all", 12, i), f"paired test; 12 GSM8K passes on {b}-sft{i}", r, r["budget"])
    out += "\\midrule\n"
    for b in NEWB:
        for i in range(1, 5):
            for n, label in ((0, "filtered first pass"), (12, f"12 GSM8K passes on {b}-sft{i}"), (16, f"16 GSM8K passes on {b}-sft{i}")):
                r = r8(b, ("fwd", n), i)
                out += line(rid8(b, "fwd", n, i), "third run of the final script; " + label, r, r["budget"])
    out += "\\midrule\n"
    rid9 = lambda b, i, p: os.path.basename(stem9(b, i, p)).replace("_", "\\_")
    what9 = {"s": "short solutions", "st": "short solutions, one-operation programs", "s1t": "\\texttt{st}, 58\\% of one-call problems",
             "o58": "\\texttt{s}, 58\\% of one-call problems", "o83": "\\texttt{s}, 83\\% of one-call problems",
             "o100": "\\texttt{s}, 100\\% of one-call problems"}
    for b in TESTB:
        for i in range(1, 5):
            for p in SHORT + DOSES:
                r = r9(b, i, p)
                out += line(rid9(b, i, p), f"pass on {rid9(b, i, None)}; " + what9[p], r, r["budget"])
        for i in (1, 2):
            for p, label in (("", "first pass with one-operation programs"), ("_st", f"pass \\texttt{{st}} on {b}-one{i}")):
                r = load_json(f"{R9D}/{b}-one{i}{p}.json")
                out += line(f"{b}-one{i}{p}".replace("_", "\\_"), label, scores(r), r["budget"])
    out += "\\midrule\n"
    for b in LASTB:
        for i in range(1, 5):
            for p, label in ((None, "filtered first pass"), ("s", f"short solutions on {b}-sft{i}"),
                             ("st", f"short solutions, one-operation programs on {b}-sft{i}")):
                r = r9(b, i, p)
                out += line(rid9(b, i, p), "fourth run of the final script; " + label, r, r["budget"])
    out += "\\midrule\n"
    kinds = (("all", "the eight second passes"), ("s", "the four \\texttt{s}"), ("st", "the four \\texttt{st}"))
    for b in SIX:
        for k, label in kinds:
            r = R11(f"{b}_soup_{k}")
            out += line(f"{b}-soup\\_{k}", f"weight average of {label} of {b}", scores(r), r["budget"])
    for m, what in (("L", "d12 pretrained 5,540 steps"), ("W", "d14 on the mixture")):
        out += "\\midrule\n"
        for i in range(1, 5):
            for q, label in (("", "first pass"), ("_s", f"short solutions on {m}-l{i}"),
                             ("_st", f"short solutions, one-operation programs on {m}-l{i}")):
                r = R11(f"{m}_l{i}{q}")
                out += line(f"{m}-l{i}{q}".replace("_", "\\_"), f"{what}; {label}", scores(r), r["budget"])
        for k, label in kinds:
            r = R11(f"{m}_soup_{k}")
            out += line(f"{m}-soup\\_{k}", f"weight average of {label} of {m}", scores(r), r["budget"])
    out += "\\midrule\n"
    for b in FIFTH:
        for i in range(1, 5):
            for q, label in (("", "filtered first pass"), ("_s", f"short solutions on {b}-sft{i}"),
                             ("_st", f"short solutions, one-operation programs on {b}-sft{i}")):
                r = R5(f"{b}-sft{i}{q}")
                out += line(f"{b}-sft{i}{q}".replace("_", "\\_"), "fifth run of the final script; " + label, scores(r), r["budget"])
        r = R5(f"{b}-soup_all")
        out += line(f"{b}-soup\\_all", f"fifth run; weight average of the eight second passes of {b}", scores(r), r["budget"])
    return out


LOG_ROWS = tab_log()
assert LOG_ROWS.count("\\\\\n") + n_variants + len(G1) == 582        # the evaluated runs of experiments/LOG.md
num("NumRuns", str(LOG_ROWS.count("\\\\\n") + n_variants + len(G1)))
# The appendix table runs over several pages: a whole longtable, whose header is repeated on every page. The
# description column wraps (p{6.4cm}): with a plain l column, the longest descriptions pushed the last columns
# past the right edge of the page.
LOG_TABLE = ("\\begin{longtable}{lp{6.4cm}rrrrrr}\n\\toprule\n"
             + row(["Run", "What it is", "Arith.", "GSM8K", "Py. math", "MBPP", "Final", "$C_\\text{total}$"])
             + "\\midrule\n\\endhead\n" + LOG_ROWS + "\\bottomrule\n\\end{longtable}\n")


# ---------------------------------------------------------------- figures
# Chrome and the first two categorical slots of the palette (blue, orange); the pair is checked for colour-vision
# deficiencies, and the two series also differ by the shape of their markers.
INK, MUTED, GRID, AXIS, BLUE, ORANGE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6", "#f47230"
TEXT = "#52514e"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, length=2, width=0.6, labelsize=7)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_recipe(plt):
    """Final score of every run of four recipes on the d12 base: the path from the baseline to the final recipe."""
    groups = [
        ("Baseline\nSFT", [8.87, 5.95, 5.35, base_run["final"], run("E2", "A1")["final"]]),   # 8.87, 5.95: course README; 5.35: E0
        ("+ math and\ncode data", [a8["final"]]),
        ("$-$ chat", S[("E2", 0, "final")]),
        ("+ second\nSFT pass", S[("E2", 1, "final")]),
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    style(ax)
    for x, (label, values) in enumerate(groups):
        # runs side by side in the order they were made: the horizontal position carries no value
        n = len(values)
        offsets = [0.0] if n == 1 else [0.30 * (i / (n - 1) - 0.5) for i in range(n)]
        ax.scatter([x + o for o in offsets], values, s=16, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        mu = st.mean(values)
        ax.plot([x - 0.27, x + 0.27], [mu, mu], color=INK, linewidth=1.3, zorder=2, solid_capstyle="round")
        ax.annotate(f"{mu:.1f}", (x + 0.32, mu), va="center", ha="left", fontsize=7, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7)
    ax.set_xlim(-0.5, len(groups) - 0.25)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_ylabel("Final score (validation)", fontsize=7, color=TEXT)
    fig.tight_layout(pad=0.3)
    return fig


def fig_pass(plt):
    """Change of the final score with a second SFT pass on every pretrained model: the default pass and the pass at
    half its learning rate. Small marks: lineages. Large marks: their mean."""
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    style(ax)
    xs, x = {}, 0.0
    for recipe in (WEB, MIX, BIG):
        for b in recipe:
            xs[b] = x
            x += 1.0
        x += 0.55                                           # a gap between two recipes
    series = [("Default pass", BLUE, "o", -0.19, lambda b: GAIN[(b, "final")]),
              ("Half learning rate", ORANGE, "s", 0.19, lambda b: VGAIN.get((b, "lr04", "final")))]
    for label, color, marker, dx, values in series:
        for b in BASES:
            v = values(b)
            if v is None:
                continue
            ax.plot([xs[b] + dx] * 2, [min(v), max(v)], color=color, linewidth=0.8, alpha=0.45, zorder=2, solid_capstyle="round")
            ax.scatter([xs[b] + dx] * len(v), v, s=5, color=color, alpha=0.55, linewidth=0, marker=marker, zorder=3)
            ax.scatter([xs[b] + dx], [st.mean(v)], s=24, color=color, edgecolor="white", linewidth=0.7, marker=marker, zorder=4)
    ax.axhline(0, color=INK, linewidth=0.6, zorder=1)
    ax.set_xticks([xs[b] for b in BASES])
    ax.set_xticklabels(BASES, fontsize=6.5)
    ax.set_xlim(-0.6, max(xs.values()) + 0.6)
    ax.set_ylim(-9, 9)
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_yticklabels(["\u22128", "\u22124", "0", "+4", "+8"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Change of the final score", fontsize=7, color=TEXT)
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.2, markeredgecolor="white", markeredgewidth=0.6, linewidth=0)
               for _, color, marker, _, _ in series]
    fig.legend(handles, [s[0] for s in series], loc="lower center", ncol=2, frameon=False, fontsize=7, labelcolor=TEXT,
               handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(0.56, -0.01))
    fig.tight_layout(pad=0.3, rect=(0, 0.075, 1, 0.9))
    # one rule and one label over the pretraining runs of each recipe
    to_fig = lambda xv: fig.transFigure.inverted().transform(ax.transData.transform((xv, 0)))[0]
    top = ax.get_position().y1 + 0.02
    for recipe, label in ((WEB, "d12, FineWeb"), (MIX, "d12, mixture"), (BIG, "d14")):
        x0, x1 = to_fig(xs[recipe[0]] - 0.4), to_fig(xs[recipe[-1]] + 0.4)
        fig.add_artist(Line2D([x0, x1], [top, top], color=AXIS, linewidth=0.6))
        fig.text((x0 + x1) / 2, top + 0.012, label, ha="center", va="bottom", fontsize=7, color=INK)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Build the numbers, tables and figures of the report.")
    parser.add_argument("--png", default=None, help="also write PNG previews of the figures to this directory")
    parser.add_argument("--no-figures", action="store_true", help="numbers and tables only (no matplotlib needed)")
    args = parser.parse_args()
    os.makedirs(GEN, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(GEN, "numbers.tex"), "w", encoding="utf-8") as f:
        f.write("% Written by report/make_assets.py from the result files. Do not edit.\n")
        for name, text in NUM.items():
            f.write(f"\\newcommand{{\\{name}}}{{{text}}}\n")
    tables = (("tab_sft", tab_sft()), ("tab_bases", tab_bases()), ("tab_compute", tab_compute()),
              ("tab_exploration", tab_exploration()), ("tab_variants", tab_variants()), ("tab_round8", tab_round8()),
              ("tab_round8_detail", tab_round8_detail()), ("tab_short", tab_short()), ("tab_short_detail", tab_short_detail()),
              ("tab_lengths", tab_lengths()), ("tab_log", LOG_TABLE))
    for name, body in tables:
        with open(os.path.join(GEN, name + ".tex"), "w", encoding="utf-8") as f:
            f.write("% Written by report/make_assets.py from the result files. Do not edit.\n" + body)
    print(f"{len(NUM)} numbers and {len(tables)} tables written to {GEN}")
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True})
        for name, make in (("fig_recipe", fig_recipe), ("fig_pass", fig_pass)):
            fig = make(plt)
            fig.savefig(os.path.join(FIG, name + ".pdf"), metadata={"CreationDate": None})   # the same file at every build
            if args.png:
                os.makedirs(args.png, exist_ok=True)
                fig.savefig(os.path.join(args.png, name + ".png"), dpi=300)
            plt.close(fig)
        print(f"2 figures written to {FIG}")
    for name in sorted(NUM):
        print(f"  {name} = {NUM[name]}")
    print("exploration:", {k: f"{v:.3e}" for k, v in EXPL.items()}, f"total {expl_total:.4e}")


if __name__ == "__main__":
    main()

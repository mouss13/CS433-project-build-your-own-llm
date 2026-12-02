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
import json
import os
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
F1D, F3D = "experiments/F1_final_run", "experiments/F3_final_run2"   # the two runs of the final script; the second is the submission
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
chosen2, package2, firsts2, halves2 = final_run(F3D, ["F3", "F4"])    # the run of the submission
num("SubSelected", f2(chosen2["final_score"]))
num("SubPackage", f2(scores(package2)["final"]))
num("SubKind", kind(chosen2["model"]))
num("SubFirstMean", f2(firsts2))
num("SubHalfMean", f2(halves2))
num("SubShare", f"{100 * package2['budget']['fraction_of_budget']:.1f}\\%")
assert package2["budget"]["within_budget"]
num("RunsApart", f1(chosen2["final_score"] - chosen1["final_score"]))    # between what the two runs of one script selected
assert chosen2["final_score"] - chosen1["final_score"] > 3 and halves2 - halves1 > 2 and abs(firsts2 - firsts1) < 1

# Compute of one lineage of the final script (the same for every d12 of this recipe) and of the whole script.
first_b, full_b, half_b = run("F1", "sft1")["budget"], run("F1", "sft1_calc")["budget"], variant("F1", "sft1", "lr04")["budget"]
pre, sft_first, sft_full = first_b["pretrain_flops"], first_b["sft_flops"], full_b["sft_flops"]
second = sft_full - sft_first
assert abs(half_b["sft_flops"] - sft_full) < 1e-6 * sft_full             # the two second passes cost the same
assert abs(pre - run("E2", "A10")["budget"]["pretrain_flops"]) < 1e-6 * pre   # as the d12 of the baseline
PRETRAININGS, LINEAGES, SECOND_PASSES = 2, 4, 2          # as in runs/experiment.sh: BASES=2, LINEAGES=4, passes calc and lr04
pipeline = PRETRAININGS * (pre + LINEAGES * (sft_first + SECOND_PASSES * second))
assert pipeline < B
share = lambda x: f"{100 * x / B:.1f}\\%"
num("CPreShare", share(pre))
num("CTotalFirstShare", share(pre + sft_first))
num("CTotalFullShare", share(pre + sft_full))
num("CPipelineShare", share(pipeline))
num("CSftBaseShare", share(load_json("experiments/E2_cluster_baseline/d12_baseline.json")["budget"]["sft_flops"]))
num("CSftFirstShare", share(sft_first))
c1_first = run("C1", "A10")["budget"]
num("BigPreShare", share(c1_first["pretrain_flops"]))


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
    }
    return parts


EXPL = exploration()
expl_total = sum(EXPL.values())
assert abs(expl_total - 2.110e19) < 5e15, expl_total                    # the total of experiments/LOG.md
assert abs(EXPL["first run of the final script (F1, F2)"] - pipeline) < 1e-6 * pipeline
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
    """Table 3: the compute of a checkpoint of the final script (before or after a second pass) and of the whole script."""
    pc = lambda x: f"{100 * x / B:.2f}"
    e = lambda x: f"${x / 1e18:.3f}$"
    out = row(["$C_\\text{pretrain}$ (d12, 1.32B tokens)", e(pre), pc(pre)])
    out += row(["$C_\\text{SFT}$, first pass (224 steps)", e(sft_first), pc(sft_first)])
    out += row(["$C_\\text{SFT}$, one second pass (21 steps)", e(second), pc(second)])
    out += row(["$C_\\text{RL}$ (no RL tokens)", "$0$", "0.00"])
    out += "\\midrule\n"
    out += row(["$C_\\text{total}$, checkpoint of a first pass", e(pre + sft_first), pc(pre + sft_first)])
    out += row(["$C_\\text{total}$, checkpoint of a second pass", e(pre + sft_full), pc(pre + sft_full)])
    out += row(["$C_\\text{data}$ (no model-based selection)", "$0$", "--"])
    out += "\\midrule\n"
    out += row([f"Whole script ({PRETRAININGS} pretraining runs, {PRETRAININGS * LINEAGES * (1 + SECOND_PASSES)} checkpoints)", e(pipeline), pc(pipeline)])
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
    return out


LOG_ROWS = tab_log()
num("NumRuns", str(LOG_ROWS.count("\\\\\n") + n_variants))
# The appendix table runs over several pages: a whole longtable, whose header is repeated on every page.
LOG_TABLE = ("\\begin{longtable}{llrrrrrr}\n\\toprule\n"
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
              ("tab_exploration", tab_exploration()), ("tab_variants", tab_variants()), ("tab_log", LOG_TABLE))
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

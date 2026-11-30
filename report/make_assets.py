"""
Build everything the report takes from the result files: the numbers quoted in the text (generated/numbers.tex), the
tables (generated/tab_*.tex) and the figures (figures/*.pdf). Run from the repository root after adding results:

    uv run --with matplotlib python report/make_assets.py            # writes report/generated/ and report/figures/
    uv run --with matplotlib python report/make_assets.py --png DIR  # also PNG previews of the figures in DIR

Every number comes from the evaluation results (experiments/**/<run>.json, written by scripts/evaluate.py --output)
and the error-analysis summaries next to them (<run>.analysis.json). The tests are those of analysis/compare_groups.py
and analysis/compare_paired.py. Numbers that are not in these files (wall-clock times, data-build counts) are typed
in report.tex with their source in a comment.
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
R2 = "experiments/C3_rehearsal2"
PAT = {"E2": AD + "/{}-*.{}", "B5": BD + "/B5-{}-*.{}", "C1": CD + "/C1-{}-*.{}", "C2": RD + "/C2-{}.{}",
       "C3": R2 + "/C3-{}.{}", "C4": R2 + "/C4-{}.{}"}
FOUR = [("A10", ["A15"]), ("A25", ["A26"]), ("A27", ["A28"]), ("A29", ["A30"])]
REH = [(f"sft{i}", [f"sft{i}_calc"]) for i in range(1, 5)]
# One lineage = one first SFT pass and the calculator pass(es) run from it. On E2 the checkpoint of A10 has two.
# C2, C3 and C4 are three more pretraining runs of the recipe of E2: C2 in the first rehearsal of the final pipeline,
# C3 and C4 in the second, whose script pretrains twice.
LIN = {"E2": [("A10", ["A15", "A24"]), ("A21", ["A22"])] + FOUR[1:], "B5": FOUR, "C1": FOUR, "C2": REH, "C3": REH, "C4": REH}
BASES = ["E2", "C2", "C3", "C4", "B5", "C1"]
D12 = BASES[:4]                                          # four pretraining runs of one recipe
RERUN = BASES[1:4]
B = 3e18


# ---------------------------------------------------------------- loading
def path(base, kid, ext):
    hits = [p for p in glob.glob(PAT[base].format(kid, ext)) if ext != "json" or not p.endswith(".analysis.json")]
    assert len(hits) == 1, (base, kid, ext, hits)
    return hits[0]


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


def analysis(base, kid):
    return load_json(path(base, kid, "analysis.json"))


def ids(base, stage):
    """Run ids of one stage, lineage by lineage: 0 = the first SFT pass, 1 = the calculator pass."""
    return [[first] if stage == 0 else passes for first, passes in LIN[base]]


S = {(b, s, m): [st.mean(run(b, k)[m] for k in group) for group in ids(b, s)] for b in BASES for s in (0, 1) for m in M}
mean = lambda b, s, m: st.mean(S[(b, s, m)])
sd = lambda b, s, m: st.stdev(S[(b, s, m)])
GAIN = {(b, m): [y - x for x, y in zip(S[(b, 0, m)], S[(b, 1, m)])] for b in BASES for m in M}
TEST = {(b, s, m): permutation_p(S[(b, s, m)], S[("E2", s, m)])[0] for b in BASES[1:] for s in (0, 1) for m in M}
BEST = {b: max(S[(b, 0, "final")] + S[(b, 1, "final")]) for b in BASES}


def rates(base, stage, fam, sub, key):
    """One value in % per run of this stage (two for the calculator pass on the checkpoint of A10 on E2)."""
    return [100 * analysis(base, k)[fam][sub][key] for group in ids(base, stage) for k in group]


def paired(variant_ids, m):
    """Variant minus default calculator pass over the nine first-pass checkpoints of E2 and B5 (round 6)."""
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
pval = lambda p: f"{p:.3f}"
rng = lambda xs: f"{min(xs):.1f}--{max(xs):.1f}\\%"


def sci(x, d=2):
    mant, exp = f"{x:.{d}e}".split("e")
    return f"\\ensuremath{{{mant}\\times10^{{{int(exp)}}}}}"


TAG = {"E2": "Etwo", "C2": "Ctwo", "C3": "Cthree", "C4": "Cfour", "B5": "Bfive", "C1": "Cone"}
for b in BASES:
    t = TAG[b]
    num(t + "FirstMean", f2(mean(b, 0, "final")))
    num(t + "FirstSd", f2(sd(b, 0, "final")))
    num(t + "PassMean", f2(mean(b, 1, "final")))
    num(t + "PassSd", f2(sd(b, 1, "final")))
    num(t + "Gain", signed(st.mean(GAIN[(b, "final")])))
    num(t + "GainUp", str(sum(g > 0 for g in GAIN[(b, "final")])))
    num(t + "Runs", str(len(LIN[b])))
    for m, label in (("arith", "Arith"), ("gsm8k", "Gsm"), ("pymath", "Py"), ("mbpp", "Mbpp")):
        num(t + "First" + label, f1(mean(b, 0, m)))
        num(t + "Pass" + label, f1(mean(b, 1, m)))
        num(t + "Gain" + label, signed(st.mean(GAIN[(b, m)]), 1))
    num(t + "CalcFirst", rng(rates(b, 0, "math", "arithmetic", "calculator_rate")))
    num(t + "CalcPass", rng(rates(b, 1, "math", "arithmetic", "calculator_rate")))
    num(t + "RightPass", rng(rates(b, 1, "math", "arithmetic", "accuracy_when_calculator")))
    num(t + "RightPassMean", f"{st.mean(rates(b, 1, 'math', 'arithmetic', 'accuracy_when_calculator')):.0f}\\%")
    num(t + "LoopPass", rng(rates(b, 1, "math", "arithmetic", "looping_rate")))
    num(t + "GsmCalcFirst", rng(rates(b, 0, "math", "gsm8k_easy", "calculator_rate")))
    num(t + "GsmCalcPass", rng(rates(b, 1, "math", "gsm8k_easy", "calculator_rate")))
    num(t + "GsmRightPass", rng(rates(b, 1, "math", "gsm8k_easy", "accuracy_when_calculator")))
for b in BASES[1:]:
    t = TAG[b]
    num(t + "Best", f2(BEST[b]))
    for s, stage in ((0, "First"), (1, "Pass")):
        num(t + stage + "Diff", signed(mean(b, s, "final") - mean("E2", s, "final")))
        num(t + stage + "P", pval(TEST[(b, s, "final")]))
        for m, label in (("arith", "Arith"), ("gsm8k", "Gsm"), ("pymath", "Py")):
            num(t + stage + label + "P", pval(TEST[(b, s, m)]))
num("EtwoPassMin", f2(min(S[("E2", 1, "final")])))
num("EtwoPassMax", f2(max(S[("E2", 1, "final")])))
num("EtwoFirstMin", f2(min(S[("E2", 0, "final")])))
num("EtwoFirstMax", f2(max(S[("E2", 0, "final")])))
num("EtwoGainMin", signed(min(GAIN[("E2", "final")])))
num("EtwoGainMax", signed(max(GAIN[("E2", "final")])))
num("ConeRule", f2(mean("E2", 1, "final") + 1.5))

# The four pretraining runs of the recipe of E2 (E2, then C2, C3 and C4 from the two rehearsals), and the six base
# models together.
gmean = lambda b, m="final": st.mean(GAIN[(b, m)])
rerun = lambda f: [f(b) for b in RERUN]
span = lambda xs, d=2: f"{min(xs):.{d}f} to {max(xs):.{d}f}"
drop = lambda xs, d=1: f"{-max(xs):.{d}f} to {-min(xs):.{d}f}"          # falls, largest last, written as positive numbers
gain_ps = [permutation_p(GAIN[(b, "final")], GAIN[("E2", "final")])[0] for b in RERUN]
assert len({pval(p) for p in gain_ps}) == 1                             # the text gives one p-value for the three
num("RerunGainP", pval(gain_ps[0]))
assert all(g < 0 for b in RERUN for g in GAIN[(b, "final")])
num("RerunLineages", str(sum(len(GAIN[(b, "final")]) for b in RERUN)))
num("RerunDrop", drop(rerun(gmean), 2))
num("RerunPass", span(rerun(lambda b: mean(b, 1, "final"))))
num("RerunBest", span(rerun(lambda b: BEST[b])))
num("RerunGsmDrop", drop(rerun(lambda b: gmean(b, "gsm8k")), 0))
num("RerunPyDrop", drop(rerun(lambda b: gmean(b, "pymath")), 0))
num("RerunCalcPass", rng([x for b in RERUN for x in rates(b, 1, "math", "arithmetic", "calculator_rate")]))
num("RerunLoopPass", rng([x for b in RERUN for x in rates(b, 1, "math", "arithmetic", "looping_rate")]))
num("RerunGsmRightPass", rng([x for b in RERUN for x in rates(b, 1, "math", "gsm8k_easy", "accuracy_when_calculator")]))
num("RerunFirstGsm", f"{min(rerun(lambda b: mean(b, 0, 'gsm8k'))):.1f}--{max(rerun(lambda b: mean(b, 0, 'gsm8k'))):.1f}\\%")
num("PassSpread", span(rerun(lambda b: mean("E2", 1, "final") - mean(b, 1, "final"))))
# The text says that the first run is the exception: after the pass it is above every other model, and no two of
# the three later runs differ at any stage.
assert all(mean("E2", 1, "final") > mean(b, 1, "final") for b in BASES[1:]) and BEST["E2"] == max(BEST.values())
later_ps = [permutation_p(S[(x, s, "final")], S[(y, s, "final")])[0] for s in (0, 1) for x in RERUN for y in RERUN if x < y]
assert min(later_ps) > 0.05, later_ps
first_ps = [permutation_p(S[(x, 0, "final")], S[(y, 0, "final")])[0] for x in D12 for y in D12 if x < y]
num("DtwelveFirstMinP", f"{min(first_ps):.2f}")
d12_means = [mean(b, 0, "final") for b in D12]
num("DtwelveFirst", span(d12_means))
num("DtwelveFirstSd", f2(st.stdev(d12_means)))
assert st.stdev(d12_means) < min(sd(b, 0, "final") for b in D12) + 0.1  # "no more than between the lineages of one model"
# Where a fifth run of the recipe would fall: 95% prediction interval from the four means (Student's t, 3 d.o.f.).
pred = 3.182 * st.stdev(d12_means) * (1 + 1 / 4) ** 0.5
num("DtwelvePred", span([st.mean(d12_means) - pred, st.mean(d12_means) + pred]))
assert max(d12_means) < st.mean(d12_means) + pred < min(mean("B5", 0, "final"), mean("C1", 0, "final"))
all_first = [x for b in BASES for x in S[(b, 0, "final")]]
num("FirstAllRuns", str(len(all_first)))
num("FirstAllMin", f2(min(all_first)))
num("FirstAllMax", f2(max(all_first)))
num("FirstBaseMin", f2(min(mean(b, 0, "final") for b in BASES)))
num("FirstBaseMax", f2(max(mean(b, 0, "final") for b in BASES)))
assert mean("E2", 0, "gsm8k") < min(mean(b, 0, "gsm8k") for b in BASES[1:])
gsm_falls = sorted(gmean(b, "gsm8k") for b in BASES)
assert gsm_falls[-1] == gmean("E2", "gsm8k") > -2 and gsm_falls[-2] < -7
num("OthersGsmDrop", drop(gsm_falls[:-1], 0))
# The script of the second rehearsal: the best of its sixteen checkpoints, and that package on one GPU.
selection = load_json(R2 + "/selection.json")
chosen = [c for c in selection["candidates"] if c["model"] == selection["chosen"]]
assert len(selection["candidates"]) == 16 and len(chosen) == 1
assert chosen[0]["final_score"] == max(c["final_score"] for c in selection["candidates"])
assert chosen[0]["model"].endswith("b2_sft3"), chosen[0]["model"]         # a checkpoint from before the second pass
assert abs(chosen[0]["final_score"] - BEST["C4"]) < 1e-9
num("ScriptSelected", f2(chosen[0]["final_score"]))
num("ScriptSubmission", f2(scores(load_json(R2 + "/package_eval.json"))["final"]))
num("ScriptFirstMean", f2(st.mean(S[("C3", 0, "final")] + S[("C4", 0, "final")])))
for name, variant in (("Long", LONG), ("Gsm", GSM)):
    d, p, up, n = paired(variant, "final")
    num("Pass" + name + "Diff", signed(d))
    num("Pass" + name + "P", pval(p))
    num("Pass" + name + "Up", f"{up} of {n}")
    for m, label in (("arith", "Arith"), ("gsm8k", "GsmK"), ("pymath", "Py")):
        dm, pm, _, _ = paired(variant, m)
        num("Pass" + name + label + "Diff", signed(dm, 1))
        num("Pass" + name + label + "P", pval(pm))
    num("Pass" + name + "EtwoMean", f2(st.mean(run("E2", k)["final"] for k in variant[0][1])))
lowlr = [run("E2", k)["final"] for k in ("A16", "A23")]
num("PassLowLr", f"{lowlr[0]:.2f} and {lowlr[1]:.2f}")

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

# Compute of the submitted lineage (the same for every d12 run of this recipe) and of the whole pipeline.
first_b, full_b = run("E2", "A10")["budget"], run("E2", "A15")["budget"]
pre, sft_first, sft_full = first_b["pretrain_flops"], first_b["sft_flops"], full_b["sft_flops"]
PRETRAININGS, LINEAGES = 2, 4                            # as in runs/experiment.sh: BASES=2, LINEAGES=4
pipeline = PRETRAININGS * (pre + LINEAGES * sft_full)
assert pipeline < B
share = lambda x: f"{100 * x / B:.1f}\\%"
num("CPre", sci(pre)), num("CPreShare", share(pre))
num("CSftFirst", sci(sft_first)), num("CSftFirstShare", share(sft_first))
num("CSftSecond", sci(sft_full - sft_first)), num("CSftSecondShare", share(sft_full - sft_first))
num("CSftFull", sci(sft_full)), num("CSftFullShare", share(sft_full))
num("CTotalFirst", sci(pre + sft_first)), num("CTotalFirstShare", share(pre + sft_first))
num("CTotalFull", sci(pre + sft_full)), num("CTotalFullShare", share(pre + sft_full))
num("CPipeline", sci(pipeline)), num("CPipelineShare", share(pipeline))
num("CUnusedShare", share(B - pre - sft_full))
c1_first, c1_full = run("C1", "A10")["budget"], run("C1", "A15")["budget"]
num("ConePreShare", share(c1_first["pretrain_flops"]))
num("ConeTotalShare", share(c1_full["total_flops"]))


def exploration():
    """Total exploration compute, as in experiments/LOG.md: every training stage that was run, counted once."""
    e = {os.path.basename(p).split("-")[0]: load_json(p)["budget"] for p in glob.glob(f"{AD}/A*.json") if not p.endswith(".analysis.json")}
    b5 = {os.path.basename(p).split("-")[1]: load_json(p)["budget"] for p in glob.glob(f"{BD}/B5-A*.json") if not p.endswith(".analysis.json")}
    c1 = {os.path.basename(p).split("-")[1]: load_json(p)["budget"] for p in glob.glob(f"{CD}/C1-A*.json") if not p.endswith(".analysis.json")}
    a10 = e["A10"]["sft_flops"]
    second = e["A15"]["sft_flops"] - a10
    parts = {
        "local baseline (E0) and cluster speed test (E1)": 1.057e18 + 1.623e16,     # LOG.md: not in a result file here
        "cluster baseline (E2)": load_json("experiments/E2_cluster_baseline/d12_baseline.json")["budget"]["total_flops"],
        "SFT runs on E2 (A1--A40)": sum(e[f"A{n}"]["sft_flops"] for n in range(1, 9)) + a10 + e["A11"]["sft_flops"]
        + (e["A12"]["sft_flops"] - e["A8"]["sft_flops"]) + e["A13"]["sft_flops"] + e["A14"]["sft_flops"] + 2 * second
        + e["A21"]["sft_flops"] + 5 * second + sum(e[k]["sft_flops"] for k in ("A26", "A28", "A30"))
        + sum(e[k]["sft_flops"] - a10 for k in ("A31", "A32", "A33", "A34", "A35", "A36", "A37", "A38", "A39", "A40")),
        "RL runs (A9, A17, A18)": sum(load_json(p)["budget"]["rl_flops"] for p in (
            "experiments/A9_rl_test/A9-rl_on_A8.json", "experiments/A17_rl_on_A10/A17-rl_on_A10.json",
            "experiments/A17_rl_on_A10/A18-rl_math_on_A10.json")),
        "d8 proxies (B1--B4)": sum(load_json(p)["budget"]["total_flops"] for p in glob.glob(f"{BD}/B[1-4]-*.json") if not p.endswith(".analysis.json")),
        "d12 on FineWeb, FineMath and CodeParrot (B5)": b5["A10"]["total_flops"] + 2 * second
        + sum(b5[k]["sft_flops"] for k in ("A26", "A28", "A30"))
        + sum(b5[k]["sft_flops"] - b5["A10"]["sft_flops"] for k in ("A31", "A33", "A34", "A35", "A36", "A38", "A39", "A40")),
        "d14 on FineWeb (C1)": c1["A10"]["pretrain_flops"] + sum(c1[k]["sft_flops"] for k in ("A15", "A26", "A28", "A30")),
        "first rehearsal of the runner: second d12 on FineWeb (C2)": run("C2", "sft1")["budget"]["pretrain_flops"]
        + sum(run("C2", f"sft{i}_calc")["budget"]["sft_flops"] for i in range(1, 5)),
        "second rehearsal: third and fourth d12 on FineWeb (C3, C4)": sum(
            run(b, "sft1")["budget"]["pretrain_flops"] + sum(run(b, f"sft{i}_calc")["budget"]["sft_flops"] for i in range(1, 5))
            for b in ("C3", "C4")),
    }
    return parts


EXPL = exploration()
expl_total = sum(EXPL.values())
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

    def group(label, steps, stage=None, kids=None):
        if kids is None:
            vals = {m: S[("E2", stage, m)] for m in M}
            calc = rates("E2", stage, "math", "arithmetic", "calculator_rate")
        else:
            vals = {m: [run("E2", k)[m] for k in kids] for m in M}
            calc = [100 * analysis("E2", k)["math"]["arithmetic"]["calculator_rate"] for k in kids]
        n = len(vals["final"])
        return row([f"{label} ($n{{=}}{n}$)", steps] + [f1(st.mean(vals[m])) for m in M[1:]]
                   + [f"{st.mean(vals['final']):.2f}", f"{min(calc):.0f}--{max(calc):.0f}"])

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
    out += group("The same without chat", "224", stage=0)
    out += group("\\quad + second SFT pass", "+21", stage=1)
    out += group("\\quad + pass at a quarter of the learning rate", "+21", kids=["A16", "A23"])
    out += group("\\quad + pass twice as long", "+42", kids=LONG[0][1])
    out += group("\\quad + pass with 75\\% of GSM8K rows", "+21", kids=GSM[0][1])
    return wrap("lrrrrrrr", ["SFT data", "Steps", "Arithmetic", "GSM8K easy", "Python math", "MBPP easy", "Final", "Calc."], out)


def tab_bases():
    """Table 2: the same post-training on six base models. The first four are four runs of one pretraining recipe."""
    name = {"E2": "d12, FineWeb, run 1", "C2": "d12, FineWeb, run 2", "C3": "d12, FineWeb, run 3", "C4": "d12, FineWeb, run 4",
            "B5": "d12, FineWeb + math + code", "C1": "d14, FineWeb"}
    out = ""
    for b in BASES:
        share_b = 100 * run(b, LIN[b][0][1][0])["budget"]["fraction_of_budget"]
        p0 = "--" if b == "E2" else pval(TEST[(b, 0, "final")])
        p1 = "--" if b == "E2" else pval(TEST[(b, 1, "final")])
        if b == "B5":
            out += "\\midrule\n"
        out += row([name[b], str(len(LIN[b])), f"{share_b:.1f}",
                    f"{mean(b, 0, 'final'):.2f} $\\pm$ {sd(b, 0, 'final'):.2f}", p0,
                    f"{mean(b, 1, 'final'):.2f} $\\pm$ {sd(b, 1, 'final'):.2f}", p1,
                    f"${st.mean(GAIN[(b, 'final')]):+.2f}$", f"{BEST[b]:.2f}"])
    return wrap("lrrrrrrrr", ["Pretrained model", "$n$", "$C_\\text{total}$", "SFT", "$p$", "SFT + second pass", "$p$",
                              "Gain of the pass", "Best"], out)


def tab_compute():
    """Table 3: the compute table of the submission (a checkpoint from before or after the second pass) and of the
    whole pipeline."""
    pc = lambda x: f"{100 * x / B:.2f}"
    e = lambda x: f"${x / 1e18:.3f}$"
    out = row(["$C_\\text{pretrain}$ (d12, 1.32B tokens)", e(pre), pc(pre)])
    out += row(["$C_\\text{SFT}$, first pass (224 steps)", e(sft_first), pc(sft_first)])
    out += row(["$C_\\text{SFT}$, second pass (21 steps)", e(sft_full - sft_first), pc(sft_full - sft_first)])
    out += row(["$C_\\text{RL}$ (no RL tokens)", "$0$", "0.00"])
    out += "\\midrule\n"
    out += row(["$C_\\text{total}$, checkpoint before the second pass", e(pre + sft_first), pc(pre + sft_first)])
    out += row(["$C_\\text{total}$, checkpoint after the second pass", e(pre + sft_full), pc(pre + sft_full)])
    out += row(["$C_\\text{data}$ (no model-based selection)", "$0$", "--"])
    out += "\\midrule\n"
    out += row([f"Whole pipeline ({PRETRAININGS} pretraining runs, {PRETRAININGS * LINEAGES} lineages)", e(pipeline), pc(pipeline)])
    out += row(["Exploration, all runs", e(expl_total), pc(expl_total)])
    return wrap("lrr", ["Stage", "FLOPs", "\\% of $B$"], out)


def tab_exploration():
    cap = lambda k: k if k[1].isdigit() else k[0].upper() + k[1:]         # "d8 proxies" keeps its small d
    body = "".join(row([cap(k), f"${v / 1e18:.3f}$", f"{100 * v / B:.1f}"]) for k, v in EXPL.items()) \
        + "\\midrule\n" + row(["Total", f"${expl_total / 1e18:.3f}$", f"{100 * expl_total / B:.1f}"])
    return wrap("lrr", ["Runs", "$10^{18}$ FLOPs", "\\% of $B$"], body)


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
    """Appendix: every evaluated run. Scores in %, C_total in % of B."""
    def line(rid, label, r, budget):
        return row([rid, label] + [f1(r[m]) for m in M[1:]] + [f2(r["final"]), f"{100 * budget['fraction_of_budget']:.1f}"])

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
    for p in sorted((p for p in glob.glob(f"{BD}/B5-A*.json") if not p.endswith(".analysis.json")), key=order5):
        kid = os.path.basename(p).split("-")[1]
        r = load_json(p)
        out += line("B5-" + kid, "d12 on the B4 mixture; " + LABEL[kid].replace("A10 again", "SFT of A10").replace("A8 without chat", "SFT of A10"),
                    scores(r), r["budget"])
    out += "\\midrule\n"
    for p in sorted((p for p in glob.glob(f"{CD}/C1-A*.json") if not p.endswith(".analysis.json")), key=order5):
        kid = os.path.basename(p).split("-")[1]
        r = load_json(p)
        out += line("C1-" + kid, "d14 on FineWeb; " + LABEL[kid].replace("A10 again", "SFT of A10").replace("A8 without chat", "SFT of A10"),
                    scores(r), r["budget"])
    out += "\\midrule\n"
    for b, nth in (("C2", "second"), ("C3", "third"), ("C4", "fourth")):
        for i in range(1, 5):
            for kid, label in ((f"sft{i}", "SFT of A10"), (f"sft{i}_calc", f"pass on {b}-sft{i}")):
                r = load_json(path(b, kid, "json"))
                out += line(f"{b}-" + kid.replace("_", "\\_"), f"d12 on FineWeb, {nth} run; " + label, scores(r), r["budget"])
    return out


LOG_ROWS = tab_log()
num("NumRuns", str(LOG_ROWS.count("\\\\\n")))
# The appendix table runs over several pages: a whole longtable, whose header is repeated on every page.
LOG_TABLE = ("\\begin{longtable}{llrrrrrr}\n\\toprule\n"
             + row(["Run", "What it is", "Arith.", "GSM8K", "Py. math", "MBPP", "Final", "$C_\\text{total}$"])
             + "\\midrule\n\\endhead\n" + LOG_ROWS + "\\bottomrule\n\\end{longtable}\n")


# ---------------------------------------------------------------- figures
INK, MUTED, GRID, AXIS, BLUE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor="#52514e", length=2, width=0.6, labelsize=7)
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
    ax.set_ylabel("Final score (validation)", fontsize=7, color="#52514e")
    fig.tight_layout(pad=0.3)
    return fig


def fig_pass(plt):
    """Final score of every lineage after the first and after the second SFT pass, on the six base models. The first
    four panels are the four pretraining runs of one recipe."""
    from matplotlib.lines import Line2D
    titles = {"E2": "run 1", "C2": "run 2", "C3": "run 3", "C4": "run 4", "B5": "math+code", "C1": "d14"}
    fig, axes = plt.subplots(1, len(BASES), figsize=(3.45, 2.15), sharey=True)
    for ax, b in zip(axes, BASES):
        style(ax)
        for before, after in zip(S[(b, 0, "final")], S[(b, 1, "final")]):
            ax.plot([0, 1], [before, after], color=BLUE, linewidth=0.8, alpha=0.75, marker="o", markersize=2.8,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=2)
        m0, m1 = mean(b, 0, "final"), mean(b, 1, "final")
        ax.plot([0, 1], [m0, m1], color=INK, linewidth=1.5, marker="o", markersize=3.2, zorder=3, solid_capstyle="round")
        ax.set_title(titles[b], fontsize=7, color=INK, pad=3)
        ax.text(0.5, 0.02, f"{m1 - m0:+.1f}".replace("-", "\u2212"), transform=ax.transAxes, ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["1", "2"], fontsize=7)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(7.6, 28)                              # room under the lowest gridline for the mean change
        ax.set_yticks([10, 15, 20, 25])
    axes[0].set_ylabel("Final score (validation)", fontsize=7, color="#52514e")
    fig.supxlabel("After SFT pass", fontsize=7, color="#52514e")
    fig.tight_layout(pad=0.3, w_pad=0.25, rect=(0, 0, 1, 0.9))
    # one rule and one label over the four runs of the same recipe
    x0, x1, top = axes[0].get_position().x0, axes[3].get_position().x1, 0.915
    fig.add_artist(Line2D([x0, x1], [top, top], color=AXIS, linewidth=0.6))
    fig.text((x0 + x1) / 2, top + 0.012, "d12, FineWeb: four pretraining runs", ha="center", va="bottom",
             fontsize=7, color=INK)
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
    for name, body in (("tab_sft", tab_sft()), ("tab_bases", tab_bases()), ("tab_compute", tab_compute()),
                       ("tab_exploration", tab_exploration()), ("tab_log", LOG_TABLE)):
        with open(os.path.join(GEN, name + ".tex"), "w", encoding="utf-8") as f:
            f.write("% Written by report/make_assets.py from the result files. Do not edit.\n" + body)
    print(f"{len(NUM)} numbers and 5 tables written to {GEN}")
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True})
        for name, make in (("fig_recipe", fig_recipe), ("fig_pass", fig_pass)):
            fig = make(plt)
            fig.savefig(os.path.join(FIG, name + ".pdf"))
            if args.png:
                os.makedirs(args.png, exist_ok=True)
                fig.savefig(os.path.join(args.png, name + ".png"), dpi=300)
            plt.close(fig)
        print(f"2 figures written to {FIG}")
    for name in ("EtwoFirstMean", "EtwoPassMean", "EtwoGain", "RerunDrop", "RerunGainP", "RerunPass", "RerunBest", "PassSpread",
                 "DtwelveFirst", "DtwelveFirstSd", "DtwelveFirstMinP", "DtwelvePred", "BfiveFirstMean", "ConeFirstMean",
                 "RerunGsmDrop", "RerunPyDrop", "OthersGsmDrop", "RerunCalcPass", "RerunLoopPass", "RerunGsmRightPass",
                 "RerunFirstGsm", "ScriptSelected", "ScriptSubmission", "ScriptFirstMean", "FirstBaseMin", "FirstBaseMax",
                 "CPipelineShare", "CExploration", "CExplorationTimes", "NumRuns"):
        print(f"  {name} = {NUM[name]}")
    print("exploration:", {k: f"{v:.3e}" for k, v in EXPL.items()}, f"total {expl_total:.4e}")


if __name__ == "__main__":
    main()

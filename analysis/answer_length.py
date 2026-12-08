"""
How long the answers of a model are, how often answers of each length are right, and how long the solutions of the
SFT sources are (round 9 of experiments/PLAN.md).

    python -m analysis.answer_length results/final4 --summary answer_length.json
    python -m analysis.answer_length results/short_sft --data /scratch/$USER/round9 --sources gsm8k,gsm8k_short,tinygsm_all

For every evaluated checkpoint <name> of the folder it reads
    <name>.raw_math.jsonl   the math completions with their calculator calls (written by analysis.error_analysis)
    <name>.outputs.jsonl    the saved answers of the official evaluation (the programs of the code family)
and counts, for each group of checkpoints (the first pass, or the first pass + the second pass):
    arithmetic    right answers; wrong answers whose first calculator call returned the reference; calls per answer
    gsm8k_easy    calculator calls per answer
    python_math   arithmetic operations in the program (the count of my_filters.count_operations)
    mbpp_easy     right answers, and programs that Python does not parse
With --data it also counts the calculator calls or the operations in the training rows of the built SFT sources.
Nothing here trains or selects anything: it reads saved answers.
"""
import argparse
import ast
import collections
import glob
import json
import os
import re
import warnings

import my_filters

CALL = re.compile(r"<\|python_start\|>(.*?)<\|python_end\|><\|output_start\|>(.*?)<\|output_end\|>", re.S)
LINEAGE = re.compile(r"^(sft|fwd|one)\d+$")     # the token of a first pass in the name of a checkpoint
KINDS = ["right", "wrong, first call right", "wrong, a later call right", "wrong, no call right", "wrong, no call"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def number(text):
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return None


def same(a, b):
    a, b = number(a), number(b)
    return a is not None and b is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))


def is_right(row):
    return str(row["correct"]) == "True"


def group_of(name):
    """b1_sft3_g12 -> sft+g12, F3_fwd1_s1t -> fwd+s1t, F3_one2 -> one."""
    tokens = name.split("_")
    for k, token in enumerate(tokens):
        if LINEAGE.match(token):
            return "+".join([re.sub(r"\d+$", "", token)] + (["_".join(tokens[k + 1:])] if tokens[k + 1:] else []))
    return name


def arithmetic_kind(row):
    if is_right(row):
        return "right"
    calls = CALL.findall(row["text"])
    if not calls:
        return "wrong, no call"
    if same(calls[0][1], row["answer"]):
        return "wrong, first call right"
    if any(same(result, row["answer"]) for _, result in calls):
        return "wrong, a later call right"
    return "wrong, no call right"


def operations(program):
    block = my_filters._CODE_BLOCK.search(program)
    program = block.group(1) if block else program
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(program)
    except Exception:
        return "not parsed"
    return bucket(my_filters.count_operations(program))


def bucket(n, top=3):
    return str(n) if n < top else f"{top}+"


def table(counter):
    """{(bucket, right): n} -> {bucket: {"answers": n, "right": k}}"""
    out = {}
    for (key, right), n in sorted(counter.items(), key=lambda kv: str(kv[0][0])):
        cell = out.setdefault(key, {"answers": 0, "right": 0})
        cell["answers"] += n
        cell["right"] += n if right else 0
    return out


def line(tab):
    return " | ".join(f"{k}: {v['answers']} ({100 * v['right'] / v['answers']:.1f}% right)" for k, v in tab.items())


def count_answers(folder, pattern):
    stats = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    checkpoints = collections.Counter()
    names = sorted(os.path.basename(p)[:-len(".outputs.jsonl")] for p in glob.glob(os.path.join(folder, pattern + ".outputs.jsonl")))
    for name in names:
        group = group_of(name)
        groups = [group, "second passes" if "+" in group else "first passes", "all"]
        raw = os.path.join(folder, name + ".raw_math.jsonl")
        for g in groups:
            checkpoints[g] += 1
        for row in load(raw) if os.path.exists(raw) else []:
            calls = bucket(len(CALL.findall(row["text"])))
            for g in groups:
                if row["subset"] == "arithmetic":
                    stats[g]["arithmetic"][arithmetic_kind(row)] += 1
                    stats[g]["arithmetic_calls"][(calls, is_right(row))] += 1
                elif row["subset"] == "gsm8k_easy":
                    stats[g]["gsm8k_easy_calls"][(calls, is_right(row))] += 1
        if not os.path.exists(raw):
            print(f"no {raw}: the math answers of {name} are not counted")
        for row in load(os.path.join(folder, name + ".outputs.jsonl")):
            for g in groups:
                if row["subset"] == "python_math":
                    stats[g]["python_math_operations"][(operations(row["output"]), is_right(row))] += 1
                elif row["subset"] == "mbpp_easy":
                    kind = "right" if is_right(row) else "not parsed" if operations(row["output"]) == "not parsed" else "wrong"
                    stats[g]["mbpp_easy"][kind] += 1
    summary = {}
    for g in sorted(stats, key=lambda g: (g in ("first passes", "second passes", "all"), g)):
        s = stats[g]
        n = sum(s["arithmetic"].values())
        m = sum(s["mbpp_easy"].values())
        summary[g] = {
            "checkpoints": checkpoints[g],
            "arithmetic": {"answers": n, **{k: s["arithmetic"][k] for k in KINDS}},
            "arithmetic_by_calls": table(s["arithmetic_calls"]),
            "gsm8k_easy_by_calls": table(s["gsm8k_easy_calls"]),
            "python_math_by_operations": table(s["python_math_operations"]),
            "mbpp_easy": {"answers": m, **{k: s["mbpp_easy"][k] for k in ("right", "wrong", "not parsed")}},
        }
        print(f"\n{g} ({checkpoints[g]} checkpoints)")
        if n:
            print(f"  arithmetic   {n} answers: " + ", ".join(f"{k} {100 * s['arithmetic'][k] / n:.1f}%" for k in KINDS))
            print("    by calls   " + line(summary[g]["arithmetic_by_calls"]))
            print("  gsm8k_easy   by calls: " + line(summary[g]["gsm8k_easy_by_calls"]))
        print("  python_math  by operations: " + line(summary[g]["python_math_by_operations"]))
        if m:
            print(f"  mbpp_easy    {m} answers: right {100 * s['mbpp_easy']['right'] / m:.1f}%, "
                  f"not parsed {100 * s['mbpp_easy']['not parsed'] / m:.1f}%")
    return summary


def count_data(base_dir, sources):
    summary = {}
    for name in sources:
        path = os.path.join(base_dir, "data", "sft", name, "train.jsonl")
        by_calls, by_operations = collections.Counter(), collections.Counter()
        with open(path, encoding="utf-8") as f:
            for text in f:
                row = json.loads(text)
                parts = my_filters._answer_parts(row)
                by_calls[bucket(my_filters._calculator_calls(row))] += 1
                by_operations[operations("".join(part.get("text", "") for part in parts))] += 1
        # a source whose answers call the calculator is counted by its calls, a source of programs by its operations
        calls = set(by_calls) != {"0"}
        counts = by_calls if calls else by_operations
        n = sum(counts.values())
        what = "calculator calls" if calls else "operations in the program"
        summary[name] = {"rows": n, "counted": what, "rows_by_count": dict(sorted(counts.items()))}
        print(f"{name}: {n} train rows, {what}: " + " | ".join(f"{k}: {v} ({100 * v / n:.1f}%)" for k, v in sorted(counts.items())))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="results folder with <name>.outputs.jsonl and <name>.raw_math.jsonl")
    parser.add_argument("--pattern", default="*", help="names of the checkpoints to read (a glob)")
    parser.add_argument("--data", default=None, help="NANOCHAT_BASE_DIR whose built SFT sources are counted too")
    parser.add_argument("--sources", default="gsm8k,tinygsm_all", help="SFT sources to count with --data")
    parser.add_argument("--summary", default=None, help="write the counts to this JSON file")
    args = parser.parse_args()
    out = {"folder": args.folder, "pattern": args.pattern, "answers": count_answers(args.folder, args.pattern)}
    if args.data:
        print()
        out["data"] = count_data(args.data, args.sources.split(","))
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print(f"\ncounts written to {args.summary}")

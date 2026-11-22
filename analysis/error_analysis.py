"""
Error analysis of one checkpoint on the validation suite. Team tool, not part of the official pipeline.

The official evaluation (scripts/evaluate.py --save-outputs) keeps only "#### <answer>" for math problems, so this
script regenerates the raw math completions exactly as the official solver does (same prompts, greedy decoding, at
most 512 new tokens, calculator calls executed by the engine, same seeds) and measures what goes wrong: calculator
use, answers copied from the question, loops, truncation. For code it inspects the programs saved by the official
run: they are parsed with ast, never executed.

    python -m analysis.error_analysis --model sft:d12_baseline:85 --outputs results/d12_baseline_sft85_outputs.jsonl
    python -m analysis.error_analysis --model sft:d12 --outputs out.jsonl --raw out.raw_math.jsonl   # reuse completions
    python -m analysis.error_analysis --model sft:d12 --outputs out.jsonl --skip-math                # code only

Regenerating the math completions needs a GPU (inference only: no training compute, nothing goes into the ledger).
"""
import argparse
import ast
import json
import re

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
CALL = "<|python_start|>"
MAX_NEW_TOKENS = 512  # the official solver's configuration (OFFICIAL_CONFIG in scripts/evaluate.py)


def numbers_in(text):
    return {x.replace(",", "") for x in NUM.findall(text)}


def is_looping(text, width=40, step=20, repeats=4):
    """True when some 40-character window occurs at least 4 times: the degenerate repetition of small models."""
    return any(text.count(text[i:i + width]) >= repeats for i in range(0, max(0, len(text) - width), step))


def regenerate_math(model_spec, suite, batch_size):
    """Raw math completions, generated like the official solver (solvers/default.py) with its single greedy sample.
    Scoring the raw text gives the same verdict as scoring the solver's '#### <answer>' (checked: 347/347 on E0)."""
    import torch
    from nanochat.common import compute_init, autodetect_device_type
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.inference import MeteredLM, item_seed
    from tasks.eval_suite import load_suite, score_item

    _, _, _, _, device = compute_init(autodetect_device_type())
    model, tokenizer, _ = load_model_spec(model_spec, device, phase="eval")
    lm = MeteredLM(model, tokenizer)
    items = load_suite(suite, families=("math",))
    rows = []
    with torch.inference_mode():
        for b in range(0, len(items), batch_size):
            batch = items[b:b + batch_size]
            completions = lm.generate_many(
                [lm.render_chat(it["question"]) for it in batch], keys=[it["id"] for it in batch],
                num_samples=1, max_tokens=MAX_NEW_TOKENS, temperature=0.0, top_k=50,
                seeds=[item_seed(it["id"]) for it in batch])
            for it, comps in zip(batch, completions):
                text = lm.decode(comps[0])
                correct, extracted = score_item(it, text)
                rows.append(dict(id=it["id"], subset=it["subset"], question=it["question"], answer=it["answer"],
                                 text=text, ntok=len(comps[0]), correct=bool(correct), extracted=extracted))
    return rows


def math_metrics(rows):
    metrics = {}
    for subset in sorted({r["subset"] for r in rows}):
        R = [r for r in rows if r["subset"] == subset]
        n = len(R)
        calc = [r for r in R if CALL in r["text"]]
        copied = [r for r in R if r["extracted"] is not None
                  and str(r["extracted"]).replace(",", "") in numbers_in(r["question"])]
        metrics[subset] = {
            "n": n,
            "accuracy": sum(r["correct"] for r in R) / n,
            "calculator_rate": len(calc) / n,
            "accuracy_when_calculator": sum(r["correct"] for r in calc) / len(calc) if calc else None,
            "answer_line_rate": sum("####" in r["text"] for r in R) / n,
            "no_answer_rate": sum(r["extracted"] is None for r in R) / n,
            "copied_from_question_rate": len(copied) / n,
            "truncated_rate": sum(r["ntok"] >= MAX_NEW_TOKENS for r in R) / n,
            "looping_rate": sum(is_looping(r["text"]) for r in R) / n,
            "mean_tokens": sum(r["ntok"] for r in R) / n,
        }
    return metrics


def code_metrics(official, items):
    metrics = {}
    for subset in sorted({r["subset"] for r in official.values() if r["family"] == "code"}):
        R = [r for r in official.values() if r["subset"] == subset]
        n = len(R)
        empty = valid = entry = 0
        for r in R:
            program = r["output"]
            if not program.strip():
                empty += 1
                continue
            try:
                ast.parse(program)
                valid += 1
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                pass
            if re.search(rf"def\s+{re.escape(items[r['id']]['entry_point'])}\s*\(", program):
                entry += 1
        metrics[subset] = {
            "n": n,
            "accuracy": sum(r["correct"] for r in R) / n,
            "empty_rate": empty / n,
            "valid_python_rate": valid / n,
            "defines_entry_point_rate": entry / n,
            "mean_chars": sum(len(r["output"]) for r in R) / n,
        }
    return metrics


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def print_math(metrics, rows, examples):
    for subset, m in metrics.items():
        print(f"{subset}: n={m['n']} | correct {pct(m['accuracy'])} | calculator {pct(m['calculator_rate'])}"
              f" (correct when used {pct(m['accuracy_when_calculator'])}) | '####' {pct(m['answer_line_rate'])}"
              f" | no answer {pct(m['no_answer_rate'])} | copied from question {pct(m['copied_from_question_rate'])}"
              f" | hit {MAX_NEW_TOKENS} tokens {pct(m['truncated_rate'])} | looping {pct(m['looping_rate'])}"
              f" | mean {m['mean_tokens']:.0f} tokens")
        wrong = [r for r in rows if r["subset"] == subset and not r["correct"]]
        for r in wrong[:examples]:
            print(f"  --- wrong [{r['id']}] expected {r['answer']} | extracted {r['extracted']}\n"
                  f"      Q: {r['question'][:240]!r}\n      A: {r['text'][:700]!r}")


def print_code(metrics, official, items, examples):
    for subset, m in metrics.items():
        print(f"{subset}: n={m['n']} | correct {pct(m['accuracy'])} | empty {pct(m['empty_rate'])}"
              f" | valid Python {pct(m['valid_python_rate'])} | defines the required function"
              f" {pct(m['defines_entry_point_rate'])} | mean {m['mean_chars']:.0f} chars")
        wrong = [r for r in official.values() if r["subset"] == subset and not r["correct"]]
        for r in wrong[:examples]:
            it = items[r["id"]]
            print(f"  --- wrong [{r['id']}] entry point {it['entry_point']!r}\n      Q: {it['question'][:400]!r}\n"
                  f"      program: {r['output'][:600]!r}")


def main():
    parser = argparse.ArgumentParser(description="Error analysis of one checkpoint on the validation suite.")
    parser.add_argument("--model", required=True, help="model spec as for scripts/evaluate.py, e.g. sft:d12_baseline:85")
    parser.add_argument("--outputs", required=True, help="per-problem outputs of the official run (evaluate.py --save-outputs)")
    parser.add_argument("--suite", default="data/val", help="directory of the evaluation suite")
    parser.add_argument("--batch-size", type=int, default=64, help="problems generated together")
    parser.add_argument("--raw", default=None, help="reuse math completions saved by an earlier run of this script (jsonl)")
    parser.add_argument("--skip-math", action="store_true", help="analyze only the code programs (no GPU needed)")
    parser.add_argument("--save-raw", default=None, help="where to save regenerated math completions (default: next to --outputs)")
    parser.add_argument("--summary", default=None, help="write the metrics here (json)")
    parser.add_argument("--examples", type=int, default=2, help="wrong answers printed per subset")
    args = parser.parse_args()

    from tasks.eval_suite import load_suite

    with open(args.outputs, encoding="utf-8") as f:
        official = {r["id"]: r for r in map(json.loads, f)}
    summary = {"model": args.model, "outputs": args.outputs}

    if not args.skip_math:
        if args.raw:
            with open(args.raw, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            source = f"completions read from {args.raw}"
        else:
            rows = regenerate_math(args.model, args.suite, args.batch_size)
            raw_path = args.save_raw or re.sub(r"[._]outputs\.jsonl$", "", args.outputs) + ".raw_math.jsonl"
            with open(raw_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            source = f"completions regenerated, saved to {raw_path}"
        agree = sum(official[r["id"]]["correct"] == r["correct"] for r in rows if r["id"] in official)
        summary["math"] = math_metrics(rows)
        summary["math_agreement_with_official"] = agree / len(rows)
        print(f"=== MATH ({source}; same verdict as the official run on {agree}/{len(rows)}) ===")
        print_math(summary["math"], rows, args.examples)

    items = {it["id"]: it for it in load_suite(args.suite, families=("code",))}
    summary["code"] = code_metrics(official, items)
    print("\n=== CODE (programs of the official run, parsed, not executed) ===")
    print_code(summary["code"], official, items, args.examples)

    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()

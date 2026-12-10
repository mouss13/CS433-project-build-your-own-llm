"""
Average the weights of several SFT checkpoints of one pretrained model (a uniform "model soup") and save the result
as a new SFT checkpoint, which the evaluation and the packaging read like any other.

    python -m scripts.soup --models sft:F3_l1_s sft:F3_l2_s sft:F3_l3_s sft:F3_l4_s --output-tag F3_soup_s

Averaging is not training: it adds no FLOPs. The compute ledger of the soup holds every training stage of every
component, each counted once (a stage that several components share, such as the pretraining, has one uid), so its
C_total is the pretraining plus every SFT run that went into it, and its data lineage is the union of theirs. The
components must come from the same pretraining run (the first stage of every ledger is the same) and have the same
architecture.
"""
import argparse
import copy
import os

import torch

from nanochat.checkpoint_manager import checkpoint_dir_of, find_last_step, load_checkpoint, save_checkpoint
from nanochat.compute import ledger_from_meta


def resolve(spec):
    """'sft:<tag>[:step]' or '<dir>[:step]' -> (checkpoint_dir, step)."""
    parts = spec.split(":")
    if parts[0] in ("base", "sft", "rl") and len(parts) >= 2:
        checkpoint_dir = checkpoint_dir_of(parts[0], parts[1])
        return checkpoint_dir, int(parts[2]) if len(parts) > 2 else find_last_step(checkpoint_dir)
    if len(parts) > 1 and parts[-1].isdigit():
        return ":".join(parts[:-1]), int(parts[-1])
    return spec, find_last_step(spec)


def merged_ledger(metas):
    """The stages of all ledgers, in order, each uid once."""
    seen, stages = set(), []
    for meta in metas:
        for stage in ledger_from_meta(meta)["stages"]:
            uid = stage.get("uid") or repr(sorted(stage.items()))
            if uid not in seen:
                seen.add(uid)
                stages.append(stage)
    return {"stages": stages, "train_flops": float(sum(s["flops"] for s in stages))}


def main():
    parser = argparse.ArgumentParser(description="Average the weights of SFT checkpoints of one pretrained model")
    parser.add_argument("--models", nargs="+", required=True, help="checkpoints: sft:<tag>[:step] or directories")
    parser.add_argument("--output-tag", required=True, help="tag of the new SFT checkpoint (chatsft_checkpoints/<tag>)")
    args = parser.parse_args()
    assert len(args.models) >= 2, "a soup needs at least two checkpoints"

    total, metas, reference = None, [], None
    for spec in args.models:
        checkpoint_dir, step = resolve(spec)
        weights, _, meta = load_checkpoint(checkpoint_dir, step, torch.device("cpu"))
        metas.append(meta)
        if reference is None:
            reference = {k: (v.dtype, v.shape) for k, v in weights.items()}
            total = {k: v.double() if v.is_floating_point() else v.clone() for k, v in weights.items()}
            first_meta = meta
        else:
            assert set(weights) == set(reference), f"{spec}: other parameter names than {args.models[0]}"
            assert meta["model_config"] == first_meta["model_config"], f"{spec}: other model config"
            for k, v in weights.items():
                assert v.shape == reference[k][1], f"{spec}: {k} has shape {tuple(v.shape)}"
                if v.is_floating_point():
                    total[k] += v.double()
                else:
                    assert torch.equal(v, total[k]), f"{spec}: integer tensor {k} differs"
        print(f"  {spec}: {checkpoint_dir} step {step}, {ledger_from_meta(meta)['train_flops']:.4e} training FLOPs")
        del weights

    firsts = {ledger_from_meta(m)["stages"][0].get("uid") for m in metas}
    assert len(firsts) == 1, f"the components come from different pretraining runs: {firsts}"
    n = len(args.models)
    soup = {k: (v / n).to(reference[k][0]) if reference[k][0].is_floating_point else v for k, v in total.items()}

    meta = copy.deepcopy(first_meta)
    meta["compute_ledger"] = merged_ledger(metas)
    meta["soup_of"] = list(args.models)
    out_dir = checkpoint_dir_of("sft", args.output_tag)
    assert not os.path.exists(out_dir), f"{out_dir} exists already"
    save_checkpoint(out_dir, 0, soup, None, meta)
    ledger = meta["compute_ledger"]
    print(f"soup of {n} checkpoints -> {out_dir}: {len(ledger['stages'])} ledger stages, "
          f"{ledger['train_flops']:.4e} training FLOPs")


if __name__ == "__main__":
    main()

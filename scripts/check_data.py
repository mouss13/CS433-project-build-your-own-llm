"""
Check that the data built by scripts/prepare_data.py is the data of our experiments, and rebuild a source that is not.

The fingerprint of a source (nanochat/datapipe.py) is a hash of its spec and of its documents, so two builds of the
same source from the same downloads should have the same fingerprint. In our first final run one did not: one
CodeParrot document of 470,278 held text of another document (experiments/PLAN.md, "Result of the final run"). The
pipeline keeps the documents of an input file in a temporary file, empties that file after each input file of a
pretraining source, and reads the documents back through one buffered reader that it keeps. The first document read
back after the file was emptied can then come from the old buffer of the reader. It is rare, and it shows only in the
fingerprint: the counts of the manifest are the same.

This script compares every source of a data config with the record of our builds:

    python -m scripts.check_data --config configs/data/experiment.json --expected configs/data/experiment_fingerprints.json

  same fingerprint                      ok
  other fingerprint, same counts        the same documents were kept and the text of at least one differs: the source
                                        is rebuilt with the standard pipeline (prepare_data --only <name> --force),
                                        at most --max-rebuilds times
  other fingerprint, other counts       other inputs (another evaluation suite, or the dataset changed at its origin):
                                        reported, not rebuilt

The script only reads manifests and calls the standard pipeline: it writes no data itself. It exits with code 0 when
a difference is left, so that a run in another environment goes on, unless --strict is given.

    python -m scripts.check_data --config <config> --expected <file> --write    # record the current builds
"""
import argparse
import json
import subprocess
import sys

from nanochat.datapipe import read_manifest


def record(manifest):
    """What we keep of a build: its fingerprint, and the two fields that tell whether the same documents were kept."""
    return {"fingerprint": manifest["fingerprint"], "counts": manifest["counts"], "train_chars": manifest["train_chars"]}


def compare(manifest, expected):
    """'ok', 'text' (same counts, other documents) or 'inputs' (other counts)."""
    if manifest["fingerprint"] == expected["fingerprint"]:
        return "ok"
    same_counts = manifest["counts"] == expected["counts"] and manifest["train_chars"] == expected["train_chars"]
    return "text" if same_counts else "inputs"


def say(text):
    print(text, flush=True) # a rebuild prints from another process: keep the lines in order


def check_source(kind, name, expected, rebuild, max_rebuilds, log=say):
    """Compare one built source with its record, rebuilding it while only its text differs. Returns the last state."""
    for attempt in range(max_rebuilds + 1):
        manifest = read_manifest(name, kind)
        assert manifest is not None, f"{kind} source '{name}' is not built: run scripts.prepare_data first"
        state = compare(manifest, expected)
        got, want = manifest["fingerprint"][:12], expected["fingerprint"][:12]
        if state == "ok":
            log(f"[check_data] {kind}/{name}: ok, fingerprint {got}" + (f" after {attempt} rebuild(s)" if attempt else ""))
        elif state == "inputs":
            log(f"[check_data] {kind}/{name}: fingerprint {got} instead of {want}, and other counts: {manifest['counts']} "
                f"instead of {expected['counts']}. The inputs differ. Not rebuilt.")
        elif attempt < max_rebuilds:
            log(f"[check_data] {kind}/{name}: fingerprint {got} instead of {want} with the same counts: the text of at "
                f"least one document differs. Rebuilding ({attempt + 1} of {max_rebuilds}).")
            rebuild(name)
            continue
        else:
            log(f"[check_data] {kind}/{name}: fingerprint {got} instead of {want} with the same counts, after {attempt} rebuild(s).")
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the built data with the record of our builds")
    parser.add_argument("--config", type=str, required=True, help="data config (json), as for scripts.prepare_data")
    parser.add_argument("--expected", type=str, required=True, help="record of the builds (json): fingerprint, counts and train_chars of every source")
    parser.add_argument("--max-rebuilds", type=int, default=2, help="rebuilds of a source whose text differs (0: only report)")
    parser.add_argument("--num-workers", type=int, default=None, help="passed to scripts.prepare_data for a rebuild")
    parser.add_argument("--strict", action="store_true", help="exit with code 1 if a source still differs")
    parser.add_argument("--write", action="store_true", help="write the record of the current builds to --expected and stop")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    sources = [(kind, name) for kind in ("pretrain", "sft") for name in config.get(kind, {})]

    if args.write:
        records = {}
        for kind, name in sources:
            manifest = read_manifest(name, kind)
            assert manifest is not None, f"{kind} source '{name}' is not built: run scripts.prepare_data first"
            records[f"{kind}/{name}"] = record(manifest)
        with open(args.expected, "w", encoding="utf-8") as f:
            json.dump({"comment": f"Record of our builds of the sources of {args.config}, written by scripts/check_data.py --write. "
                                  "runs/experiment.sh compares the data it builds with it.",
                       "sources": records}, f, indent=2)
            f.write("\n")
        print(f"[check_data] wrote the record of {len(records)} sources to {args.expected}")
        raise SystemExit(0)

    with open(args.expected, "r", encoding="utf-8") as f:
        expected = json.load(f)["sources"]

    def rebuild(name):
        command = [sys.executable, "-m", "scripts.prepare_data", "--config", args.config, "--only", name, "--force"]
        if args.num_workers is not None:
            command += ["--num-workers", str(args.num_workers)]
        subprocess.run(command, check=True)

    different = []
    for kind, name in sources:
        key = f"{kind}/{name}"
        if key not in expected:
            say(f"[check_data] {key}: no record in {args.expected}, not checked")
            different.append(key)
            continue
        if check_source(kind, name, expected[key], rebuild, args.max_rebuilds) != "ok":
            different.append(key)
    if different:
        say(f"[check_data] WARNING: {len(different)} of {len(sources)} sources differ from the record: {', '.join(different)}")
        raise SystemExit(1 if args.strict else 0)
    say(f"[check_data] the {len(sources)} sources are those of the record")

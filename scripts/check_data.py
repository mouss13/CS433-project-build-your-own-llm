"""
Check that the data built by scripts/prepare_data.py is the data of our experiments, and rebuild a source that is not.

The fingerprint of a source (nanochat/datapipe.py) is a hash of its spec and of its documents, so two builds of the
same source from the same downloads should have the same fingerprint. On the scratch disk of our cluster one does
not: one CodeParrot document of 470,278 holds text of another document (experiments/F1_final_run/). The pipeline
keeps the documents of an input file in a temporary file, empties that file after each input file of a pretraining
source, and reads the documents back through one buffered reader that it keeps. The first document read back after
the file was emptied comes from the old buffer of the reader if it lies inside it. Python sizes that buffer on the
block size of the disk: 4 KiB on a local disk, 2 MiB and 4 MiB on the two shared disks of our cluster. So a build
gives the same documents every time on one disk, and can give others on a disk with larger blocks. Only the
fingerprint shows it: the counts of the manifest are the same.

This script compares every source of a data config with the record of our builds:

    python -m scripts.check_data --config configs/data/experiment.json --expected configs/data/experiment_fingerprints.json

  same fingerprint                      ok
  other fingerprint, same counts        the same documents were kept and the text of at least one differs: the source
                                        is built again with the standard pipeline in a temporary folder (--tmp-dir,
                                        by default the system's, on the local disk), and that build replaces the
                                        other one. At most --max-rebuilds times
  other fingerprint, other counts       other inputs (another evaluation suite, or the dataset changed at its origin):
                                        reported, not rebuilt

The script only reads manifests, calls the standard pipeline and copies what it built: it writes no data of its own.
It exits with code 0 when a difference is left, so that a run in another environment goes on, unless --strict is
given.

    python -m scripts.check_data --config <config> --expected <file> --write    # record the current builds
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

from nanochat.datapipe import read_manifest, source_root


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
            rebuild(kind, name)
            continue
        else:
            log(f"[check_data] {kind}/{name}: fingerprint {got} instead of {want} with the same counts, after {attempt} rebuild(s).")
        return state


def rebuild_elsewhere(kind, name, config_path, tmp_dir=None, num_workers=None, log=say):
    """Build one source again with the standard pipeline in a temporary base folder, and put that build in place of
    the one in the base folder. The downloads of the base folder are used, so nothing is downloaded twice."""
    from nanochat.common import get_base_dir
    base = get_base_dir()
    target = source_root(name, kind)
    tmp = tempfile.mkdtemp(prefix="check_data_", dir=tmp_dir)
    try:
        with open(os.path.join(tmp, "probe"), "wb") as f:
            block = os.fstat(f.fileno()).st_blksize
        log(f"[check_data] building {kind}/{name} again in {tmp}, where the block size of a file is {block:,} bytes")
        for shared in ("raw", "task_data"):
            if os.path.exists(os.path.join(base, shared)):
                os.symlink(os.path.realpath(os.path.join(base, shared)), os.path.join(tmp, shared))
        command = [sys.executable, "-m", "scripts.prepare_data", "--config", config_path, "--only", name]
        if num_workers is not None:
            command += ["--num-workers", str(num_workers)]
        subprocess.run(command, check=True, env=dict(os.environ, NANOCHAT_BASE_DIR=tmp))
        built = os.path.join(tmp, os.path.relpath(target, base))
        with open(os.path.join(built, "manifest.json"), "r", encoding="utf-8") as f:
            outputs = json.load(f)["outputs"]
        aside = target + ".differs"
        if os.path.exists(aside):
            shutil.rmtree(aside)
        os.rename(target, aside)
        shutil.copytree(built, target)
        for o in outputs:
            assert os.path.getsize(os.path.join(target, o["file"])) == o["bytes"], f"{o['file']} was not copied whole"
        shutil.rmtree(aside)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the built data with the record of our builds")
    parser.add_argument("--config", type=str, required=True, help="data config (json), as for scripts.prepare_data")
    parser.add_argument("--expected", type=str, required=True, help="record of the builds (json): fingerprint, counts and train_chars of every source")
    parser.add_argument("--max-rebuilds", type=int, default=2, help="rebuilds of a source whose text differs (0: only report)")
    parser.add_argument("--tmp-dir", type=str, default=None, help="where a source is built again (default: the system's temporary folder)")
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
    rebuild = lambda kind, name: rebuild_elsewhere(kind, name, args.config, args.tmp_dir, args.num_workers)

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

"""
Compare two builds of one pretraining source, document by document: which output files differ, which documents, and
where the text of a differing document comes from.

    python -m analysis.compare_builds --a <base dir A>/data/codeparrot --b <base dir B>/data/codeparrot \
        --log <log of the job that made build B>

Two builds of a source from the same downloads should hold the same documents in the same order
(nanochat/datapipe.py shuffles with a fixed seed). This script was written when one did not: the first final run
rebuilt CodeParrot with another fingerprint than our earlier build. Its output for that case is kept in
experiments/F1_final_run/codeparrot_builds.txt.

--log is optional. The pipeline prints one line per input file ("[name] part 3/10: 46,899 unique documents, 0
contaminated"); with them the script tells in which input file a row lies, and at which position.
"""
import argparse
import io
import json
import os
import re

import pyarrow.parquet as pq


def documents(folder, files):
    """(train row, text) over the given training files of a build, one row group in memory at a time."""
    row = 0
    for name in files:
        pf = pq.ParquetFile(os.path.join(folder, name))
        for g in range(pf.num_row_groups):
            for text in pf.read_row_group(g, columns=["text"]).column(0).to_pylist():
                yield row, text
                row += 1


def part_bounds(log_path, name, n_val):
    """[(input file number, first train row, end)] from the pipeline's lines in a job log. The first input file also gives the validation documents."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", open(log_path, encoding="utf-8", errors="replace").read()).replace("\r", "\n")
    bounds, start = [], 0
    for k, _total, unique, contaminated in re.findall(rf"^\[{re.escape(name)}\] part (\d+)/(\d+): ([0-9,]+) unique documents, ([0-9,]+) contaminated", text, flags=re.M):
        kept = int(unique.replace(",", "")) - int(contaminated.replace(",", "")) - (n_val if int(k) == 1 else 0)
        bounds.append((int(k), start, start + kept))
        start += kept
    return bounds


def where(bounds, row):
    for k, a, b in bounds:
        if a <= row < b:
            return f"input file {k} of {len(bounds)}, position {row - a} of its {b - a:,} training documents"
    return "input file unknown (no --log)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two builds of one pretraining source")
    parser.add_argument("--a", required=True, help="folder of the source in build A (holds manifest.json)")
    parser.add_argument("--b", required=True, help="folder of the source in build B")
    parser.add_argument("--log", default=None, help="log of the job that made build B, for the input file boundaries")
    parser.add_argument("--show", type=int, default=5, help="differing documents to describe")
    args = parser.parse_args()

    A, B = args.a, args.b
    ma, mb = (json.load(open(os.path.join(d, "manifest.json"), encoding="utf-8")) for d in (A, B))
    print(f"source {ma['name']} ({ma['kind']})")
    for label, d, m in (("A", A, ma), ("B", B, mb)):
        print(f"  {label}: {d} | built {m['built_at']} | fingerprint {m['fingerprint']}")
    for key in ("spec", "pipeline_version", "inputs", "counts", "train_chars"):
        print(f"  {key}: {'same' if ma[key] == mb[key] else 'DIFFERENT'}" + (f" ({json.dumps(ma[key])})" if key in ("spec", "counts", "train_chars") and ma[key] == mb[key] else ""))
    print("  block size of the disk (st_blksize), on which Python sizes the buffer of a file opened there: "
          f"{os.stat(A).st_blksize:,} for A, {os.stat(B).st_blksize:,} for B, {os.stat('/tmp').st_blksize:,} for /tmp "
          f"(io.DEFAULT_BUFFER_SIZE is {io.DEFAULT_BUFFER_SIZE:,})")

    assert [o["file"] for o in ma["outputs"]] == [o["file"] for o in mb["outputs"]], "the two builds do not have the same output files"
    print("output files:")
    different = []
    for x, y in zip(ma["outputs"], mb["outputs"]):
        same = x["content_sha256"] == y["content_sha256"]
        print(f"  {x['file']:<26} A {x['bytes']:>13,} bytes {x['content_sha256'][:12]} | B {y['bytes']:>13,} bytes {y['content_sha256'][:12]} | {'same documents' if same else 'DIFFERENT'}")
        if not same:
            different.append(x["file"])
    train_files = sorted(o["file"] for o in ma["outputs"] if o["file"].startswith("train"))
    bounds = part_bounds(args.log, mb["name"], mb["counts"]["val"]) if args.log else []
    if bounds:
        assert bounds[-1][2] == mb["counts"]["train"], (bounds[-1], mb["counts"])
        print(f"input files of build B, from its log: {len(bounds)}, with " + ", ".join(f"{b - a:,}" for _, a, b in bounds) + " training documents")

    # the rows whose text differs, in the files whose content hash differs
    first_row = {}
    row = 0
    for name in train_files:
        first_row[name] = row
        row += pq.ParquetFile(os.path.join(A, name)).metadata.num_rows
    pairs = []                                                   # (train row, file, row in file, row group, text in A, text in B)
    for name in different:
        if name not in first_row:
            print(f"{name}: not a training file, not compared row by row")
            continue
        fa, fb = pq.ParquetFile(os.path.join(A, name)), pq.ParquetFile(os.path.join(B, name))
        assert fa.metadata.num_rows == fb.metadata.num_rows and fa.num_row_groups == fb.num_row_groups, name
        r, n_diff = 0, 0
        for g in range(fa.num_row_groups):
            ta = fa.read_row_group(g, columns=["text"]).column(0).to_pylist()
            tb = fb.read_row_group(g, columns=["text"]).column(0).to_pylist()
            for i, (x, y) in enumerate(zip(ta, tb)):
                if x != y:
                    n_diff += 1
                    pairs.append((first_row[name] + r + i, name, r + i, g, x, y))
            r += len(ta)
        print(f"{name}: {r:,} documents compared, {n_diff} differ")

    for row, name, in_file, g, x, y in pairs[:args.show]:
        print(f"--- train row {row:,} = row {in_file:,} of {name} (row group {g}): {where(bounds, row)}")
        print(f"    A: {len(x):,} characters, {len(x.encode('utf-8')):,} bytes, starts {x[:70]!r}")
        print(f"    B: {len(y):,} characters, {len(y.encode('utf-8')):,} bytes, starts {y[:70]!r}")
        # where does the text of B come from, and is the document of A anywhere else in B?
        probe = y[:200]
        for r2, t in documents(A, train_files):
            j = t.find(probe)
            if j >= 0 and r2 != row:
                whole = t.find(y)
                print(f"    the text of B is in build A: train row {r2:,} ({where(bounds, r2)}), "
                      + (f"all of it, from character {whole:,} of {len(t):,}" if whole >= 0 else f"its first 200 characters at {j:,} of {len(t):,}, not all of it"))
        found = [r2 for r2, t in documents(B, train_files) if t == x]
        print(f"    the document of A is {'at train rows ' + str(found) if found else 'nowhere'} in build B")
    if len(pairs) > args.show:
        print(f"... and {len(pairs) - args.show} more differing documents")

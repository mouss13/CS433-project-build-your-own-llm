"""
Replay how the standard pipeline (nanochat/datapipe.py, build_source) passes the documents of a pretraining source
through its temporary file, with the pipeline's own _Spill class, and hash what comes out. No decontamination and no
parquet output: for a source with no contaminated document, the hashes are the content hashes of the manifest.

    python -m analysis.replay_spill <folder of the raw parquet files> <column> <manifest A> <manifest B> <dir>[:<reader buffer>] ...

One _Spill per <dir>: its temporary file is created there. With ":<n>" the reader is opened with a buffer of n bytes
instead of Python's default for that disk. All spills receive the same documents and the same reads.
"""
import glob
import hashlib
import json
import os
import random
import sys

import pyarrow.parquet as pq

from nanochat.datapipe import TRAIN_PART_DOCS, _doc_digest, _Spill, doc_text

raw_dir, column, man_a, man_b = sys.argv[1:5]
variants = sys.argv[5:]
A, B = (json.load(open(p, encoding="utf-8")) for p in (man_a, man_b))
assert A["counts"]["contaminated"] == 0 and A["spec"] == B["spec"]
seed, n_val_spec = int(A["spec"].get("seed", 1337)), int(A["spec"].get("val_docs", 2000))
paths = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))
assert len(paths) == len(A["inputs"]), (len(paths), len(A["inputs"]))

spills, label = [], []
for v in variants:
    d, _, buf = v.partition(":")
    s = _Spill(os.path.join(d, f"kept_replay_{os.getpid()}_{len(spills)}"))
    blk = os.fstat(s.writer.fileno()).st_blksize
    if buf:
        s.reader = open(s.path, "rb", buffering=int(buf))      # the pipeline opens it with the default buffer
    spills.append(s)
    label.append(f"{d}, block size {blk:,}, reader buffer {'default' if not buf else format(int(buf), ',')}")
train_hash = [[] for _ in spills]
val_hash = [hashlib.sha256() for _ in spills]
written = [0 for _ in spills]
stale = [[] for _ in spills]

seen, val_done, raw = set(), False, 0
for part_idx, path in enumerate(paths):
    true = []                                                    # sha1 of every kept document of this input file, by index
    for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=[column]):
        for record in batch.to_pylist():
            raw += 1
            doc = record[column]
            if doc is None or not doc_text(doc).strip():
                continue
            key = _doc_digest(doc)
            if key in seen:
                continue
            seen.add(key)
            for s in spills:
                s.add(doc, len(doc))
            true.append(hashlib.sha1(doc.encode("utf-8")).digest())
    kept = list(range(len(true)))
    random.Random(seed + part_idx).shuffle(kept)
    n_val = 0
    if not val_done:
        n_val = min(n_val_spec, len(kept) // 10)
        for k, s in enumerate(spills):
            for i in kept[:n_val]:
                val_hash[k].update(s.get(i).encode("utf-8")); val_hash[k].update(b"\x00")
        kept, val_done = kept[n_val:], True
    for pos, i in enumerate(kept):
        for k, s in enumerate(spills):
            data = s.get(i).encode("utf-8")
            if written[k] % TRAIN_PART_DOCS == 0:
                train_hash[k].append(hashlib.sha256())
            train_hash[k][-1].update(data); train_hash[k][-1].update(b"\x00")
            if hashlib.sha1(data).digest() != true[i]:
                stale[k].append((written[k], part_idx + 1, pos, len(data)))
            written[k] += 1
    for s in spills:
        s.clear()
    print(f"input file {part_idx + 1}/{len(paths)}: {len(true):,} kept, {sum(len(x) for x in stale)} stale reads so far", flush=True)
for s in spills:
    s.close()
    os.remove(s.path)

print(f"raw rows {raw:,} (manifest {A['counts']['raw']:,}) | training documents {written[0]:,} (manifest {A['counts']['train']:,})")
ha = {o["file"]: o["content_sha256"] for o in A["outputs"]}
hb = {o["file"]: o["content_sha256"] for o in B["outputs"]}
for k, name in enumerate(label):
    print(f"--- spill on {name}")
    got = {f"train/part_{j:05d}.parquet": h.hexdigest() for j, h in enumerate(train_hash[k])}
    got["val/part_00000.parquet"] = val_hash[k].hexdigest()
    for f in sorted(got):
        same = [n for n, h in (("A", ha), ("B", hb)) if h.get(f) == got[f]]
        print(f"    {f:<26} {got[f][:12]} = build {' and '.join(same) if same else 'NEITHER'}")
    print(f"    all files as build A: {all(ha.get(f) == h for f, h in got.items())} | as build B: {all(hb.get(f) == h for f, h in got.items())}")
    print(f"    documents read back with another text: {len(stale[k])}" + "".join(
        f"\n      train row {r:,}: input file {p}, position {pos}, {n:,} bytes" for r, p, pos, n in stale[k][:10]))

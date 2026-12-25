"""Freeze an independently reviewed ID list as a deterministic training manifest.

Raw feature NPZ arrays have keys id, a, b_desc, b_motion, b_phys and c. The
separate decision CSV carries id,event,rig,view,phase,split,category for the
included rows, in the desired fixed order. No identity is inferred from scores.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from dw014.contract import STR_KEYS, NUM_KEYS, validate_arrays
from dw014.pipeline import assign_folds, shuffle_donors


def assemble(src, csv_file, dst):
    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    with np.load(src, allow_pickle=False) as f:
        ids = list(f["id"])
        assert len(set(ids)) == len(ids)
        ix = [ids.index(row["id"]) for row in labels]
        assert len(set(ix)) == len(ix)
        out = {key: np.asarray([r[key] for r in labels], dtype=str) for key in STR_KEYS}
        for k in NUM_KEYS:
            assert f[k].dtype == np.float32
            out[k] = np.ascontiguousarray(f[k][ix])
            assert len({hashlib.sha256(x.tobytes()).digest() for x in out[k]}) == len(ix), k
    cache = validate_arrays(out)
    assert (cache.T,cache.K,cache.D,cache.H) == (3,15,1408,5120)
    assert len(set(out["event"])) == len(set(out["rig"])) == cache.N
    tr, te = cache.mask("train"), cache.mask("test")
    assert (out["phase"][te] == "pre").all()
    assert set(out["category"][te]) <= set(out["category"][tr])
    assert not any(np.any(np.all(out[k] == out[j], axis=1))
                   for k,j in (("b_desc","b_motion"),("b_motion","b_phys"),("b_desc","b_phys")))
    print("rows",len(labels),"train",int(tr.sum()),"test",int(te.sum()))
    print("fold assignment",assign_folds(cache.meta["event"][tr],17))
    print("permutation modes",shuffle_donors(cache.meta,17,"error")[2])
    with dst.open("xb") as f:
        np.savez(f, **out)
    print("manifest", hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assemble(args.input, args.labels, args.output)

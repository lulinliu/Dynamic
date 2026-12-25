"""Recompute the DW-015 comparison numbers from vectors.npz alone (numpy only, CPU, seconds).

  python recompute_tables.py <job_dir>/vectors.npz [<job_dir>/comparisons.csv]

Prints, per comparison type and layer, min / median / max relative L2 (||x - y|| / ||x||) and the number of bitwise-equal
pairs.  With the job's comparisons.csv it also checks that every row is reproduced (|delta rel_l2| < 1e-9).
Vector names: qwen__<clip>__<instr>__<condition>__<post|pre|l50>, wrap__<clip>__phys__<condition>__l50_last,
vjepa__<clip>__<A|C|A_independent|C_independent>.
"""
import csv
import sys
from collections import defaultdict

import numpy as np


def rel(x, y):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    return float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-12)), bool(np.array_equal(x, y))


def main(npz, csv_path=None):
    z = np.load(npz, allow_pickle=False)
    V = {k: z[k] for k in z.files}
    q = {}
    for k, v in V.items():
        p = k.split("__")
        if p[0] == "qwen":
            q[tuple(p[1:])] = v  # (clip, instr, cond, layer)
    clips = sorted({k[0] for k in q if k[0] != "none"})
    instrs = sorted({k[1] for k in q})
    out = []
    for layer in ("post", "pre", "l50"):
        for c in clips:
            for i in instrs:
                b = q.get((c, i, "real", layer))
                if b is None:
                    continue
                for cond in ("repeat", "reversed", "static_f0", "image_f16", "future_swapped"):
                    o = q.get((c, i, cond, layer))
                    if o is not None:
                        out.append((layer, c, i, f"real_vs_{cond}", *rel(b, o)))
                o = q.get(("none", i, "text_only", layer))
                if o is not None:
                    out.append((layer, c, i, "real_vs_text_only", *rel(b, o)))
                for d in clips:
                    if d > c and (d, i, "real", layer) in q:
                        out.append((layer, f"{c}~{d}", i, "video_A_vs_video_B", *rel(b, q[(d, i, "real", layer)])))
                for j in instrs:
                    if j > i and (c, j, "real", layer) in q:
                        out.append((layer, c, f"{i}~{j}", "instr_A_vs_instr_B", *rel(b, q[(c, j, "real", layer)])))
    agg = defaultdict(list)
    for r in out:
        agg[(r[0], r[3])].append(r)
    print(f"{'layer':5s} {'comparison':28s} {'n':>3s} {'rel_l2 min':>11s} {'median':>9s} {'max':>9s} bitwise")
    for (layer, cmpn), rows in sorted(agg.items()):
        v = np.array([r[4] for r in rows])
        print(f"{layer:5s} {cmpn:28s} {len(rows):3d} {v.min():11.4g} {np.median(v):9.4g} {v.max():9.4g} "
              f"{sum(r[5] for r in rows)}/{len(rows)}")
    for k in sorted(V):
        if k.startswith("wrap__"):
            print("wrapper vector", k, V[k].shape)
    if csv_path:
        ref = {(r["layer"], r["clip"], r["instr"], r["compare"]): float(r["rel_l2"])
               for r in csv.DictReader(open(csv_path)) if r["layer"] in ("post", "pre", "l50")}
        mine = {(r[0], r[1], r[2], r[3]): r[4] for r in out}
        bad = [k for k in ref if k not in mine or abs(ref[k] - mine[k]) > 1e-9]
        print(f"checked {len(ref)} csv rows against recomputation: {len(bad)} mismatches")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

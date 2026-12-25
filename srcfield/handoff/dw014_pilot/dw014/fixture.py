"""Reproducible SYNTHETIC fixture in the DW-014 contract.  For code tests and smoke runs only; carries no science.

Generative story per event: position p0, velocity v, a contact time t_c and an interaction vector s; after t_c the
velocity becomes v + W s.  Each row is one view (fixed per-view projection M_view into the D-dim feature space):
a = features of the history windows, c = features of K future windows.  b_phys encodes (s, t_c), b_motion encodes v,
b_desc encodes p0 only, each through a fixed random projection plus noise.  phase follows t_c relative to the prefix
end.  Rigs are held out whole; categories cycle inside each rig so every category has several events per split.
"""
from __future__ import annotations

import numpy as np


def make_fixture(seed: int = 0, n_rigs: int = 8, test_rigs: int = 2, events_per_rig: int = 6,
                 views_per_event: int = 3, n_categories: int = 3, T: int = 4, D: int = 12, K: int = 3, H: int = 16,
                 noise: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    L = 3  # latent position dim
    M = rng.standard_normal((views_per_event, D, L)) / np.sqrt(L)
    W = rng.standard_normal((L, 2))
    Qp = rng.standard_normal((H, 3))
    Qm = rng.standard_normal((H, L))
    Qd = rng.standard_normal((H, L))
    prefix, future = 17.0, 90.0
    th = (-prefix + (np.arange(T) + 0.5) * prefix / T) / future       # history window centres (future units)
    tf = ((np.arange(K) + 0.5) * future / K) / future                  # future segment centres

    cols = {k: [] for k in ("id", "event", "rig", "view", "phase", "split", "category")}
    A, C, BD, BM, BP = [], [], [], [], []
    for r in range(n_rigs):
        split = "test" if r >= n_rigs - test_rigs else "train"
        for e in range(events_per_rig):
            p0 = rng.standard_normal(L)
            v = rng.standard_normal(L)
            s = rng.standard_normal(2)
            tc = rng.uniform(-0.25, 1.0)
            phase = "post" if tc < -0.05 else ("near" if tc < 0.1 else "pre")
            v2 = v + W @ s

            def x(t):
                t = np.asarray(t)[:, None]
                return np.where(t < tc, p0 + v * t, p0 + v * tc + v2 * (t - tc))

            xh, xf = x(th), x(tf)
            ev = f"r{r:02d}_e{e:02d}"
            for w in range(views_per_event):
                cols["id"].append(f"{ev}_v{w}")
                cols["event"].append(ev)
                cols["rig"].append(f"rig{r:02d}")
                cols["view"].append(f"view{w}")
                cols["phase"].append(phase)
                cols["split"].append(split)
                cols["category"].append(f"cat{e % n_categories}")
                A.append(xh @ M[w].T + noise * rng.standard_normal((T, D)))
                C.append(xf @ M[w].T + noise * rng.standard_normal((K, D)))
                BP.append(Qp @ np.r_[s, tc] + noise * rng.standard_normal(H))
                BM.append(Qm @ v + noise * rng.standard_normal(H))
                BD.append(Qd @ p0 + noise * rng.standard_normal(H))
    out = {k: np.array(v, dtype=str) for k, v in cols.items()}
    f32 = lambda z: np.asarray(z, dtype=np.float32)
    out.update(a=f32(A), c=f32(C), b_desc=f32(BD), b_motion=f32(BM), b_phys=f32(BP))
    return out


def save_fixture(path: str, **kw) -> dict:
    arr = make_fixture(**kw)
    np.savez(path, **arr)
    return arr

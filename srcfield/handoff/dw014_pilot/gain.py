"""Event-level paired gains for the frozen pre-event protocol. CPU / NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ARMS = ("last","cv","A","vis","desc","motion","phys","phys_shuf")


def summarize(cache, directories, nboot=5000):
    with np.load(cache, allow_pickle=False) as f:
        data = dict(f)
    mask = (data["phase"] == "pre") & (data["split"] == "test")
    ev, group = np.unique(data["event"][mask], return_inverse=True)
    if not len(ev):
        raise ValueError("no pre-event test rows")
    fingerprint = hashlib.sha256(cache.read_bytes()).hexdigest()
    params, seeds, tables, decomposition = None, [], [], []
    for d in directories:
        cfg = json.loads((d/"config.json").read_text())
        if cfg["cache"]["sha256"] != fingerprint:
            raise ValueError("do not combine different manifests")
        opts = cfg["config"].copy()
        seed = opts.pop("seed")
        if seed in seeds or params is not None and opts != params:
            raise ValueError("expected unique seeds and otherwise identical configuration")
        params = opts
        seeds.append(seed)
        with np.load(d/"predictions.npz", allow_pickle=False) as pred:
            if not np.array_equal(pred["id"], data["id"]):
                raise ValueError("prediction rows out of order")
            y = data["c"][mask].astype(np.float64)
            all_preds = [pred["pred_"+k][mask].astype(np.float64) for k in ARMS]
            loss = np.stack([np.square(y - z).mean(axis=(1,2)) for z in all_preds], axis=1)
            if not np.isfinite(loss).all():
                raise ValueError("incomplete matched predictions, audit before scoring")
            m,p = all_preds[5:7]
            benefit = 2*((y-m)*(p-m)).mean(axis=(1,2))
            cost = ((p-m)**2).mean(axis=(1,2))
            np.testing.assert_allclose(benefit-cost, loss[:,5]-loss[:,6], atol=1e-12)
            total = np.column_stack([loss,benefit,cost])
            tables.append(np.stack([total[group == i].mean(axis=0) for i in range(len(ev))]))
    # Repeated estimates on a given event count as one event throughout.
    table = np.mean(tables, axis=0)
    rng = np.random.default_rng(42321)
    ix = rng.integers(0, len(ev), size=(nboot,len(ev)))
    def interval(x):
        return np.percentile(x, [2.5,97.5]).tolist() if len(ev)>1 and np.isfinite(x).all() else None
    def compare(control, candidate):
        i, j = ARMS.index(control), ARMS.index(candidate)
        z = table[:, i]
        g = z - table[:, j]
        r = g[ix].mean(axis=1)
        denom = z[ix].mean(axis=1)
        return dict(reference=control,candidate=candidate,gain=float(g.mean()),
                    paired_ci95=interval(r), gain_pct=float(100*g.mean()/z.mean()) if z.mean()>0 else None,
                    relative_ci95=interval(100*r/denom) if np.all(denom>0) else None,
                    better=int((g>0).sum()),worse=int((g<0).sum()),tied=int((g==0).sum()),
                    by_seed=[float((t[:,i]-t[:,j]).mean()) for t in tables])
    return dict(scope="pre / held out only", protocol=params, cache_sha256=fingerprint,
                rows=int(mask.sum()), events=len(ev), groups=len(set(data["rig"][mask])),
                seeds=seeds, bootstrap_draws=nboot, bootstrap_seed=42321,
                event_mse={arm:float(table[:,i].mean()) for i,arm in enumerate(ARMS)},
                gains=[compare(a,"phys") for a in ("motion","vis","A","desc","phys_shuf")]+
                      [compare(a,"A") for a in ("last","cv")],
                motion_to_phys=dict(alignment=float(table[:,-2].mean()), cost=float(table[:,-1].mean())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("results", type=Path, nargs="+")
    args = ap.parse_args()
    print(json.dumps(summarize(args.cache, args.results), indent=2, allow_nan=False))

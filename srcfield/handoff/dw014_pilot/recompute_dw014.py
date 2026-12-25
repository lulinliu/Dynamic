"""Independent replay of complete-donor DW-014 outputs. No imports from the training code."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def check(cache, result):
    with np.load(cache, allow_pickle=False) as f, np.load(result / "predictions.npz", allow_pickle=False) as g:
        data, pred = dict(f), dict(g)
    config = json.loads((result / "config.json").read_text())
    assert hashlib.sha256(cache.read_bytes()).hexdigest() == config["cache"]["sha256"]
    cfg = config["config"]
    ids, split, events, category = (data[k] for k in ("id", "split", "event", "category"))
    assert np.array_equal(ids, pred["id"]) and np.array_equal(split, pred["split"])
    assert len(ids) == len(set(ids))
    tr, te = split == "train", split == "test"
    for group in (events, data["rig"]):
        assert set(group[tr]).isdisjoint(group[te])
    assert set(pred["fold"][te]) == {-1}
    assert len(config["A_folds"]) == 3
    for info in config["A_folds"]:
        hold = tr & (pred["fold"] == info["fold"])
        assert set(events[hold]) == set(info["oof_events"])
        assert set(events[tr & ~hold]) == set(info["train_events"])
        assert set(info["train_events"]).isdisjoint(info["oof_events"])
        assert info["all_params_changed"] and info["steps"] == cfg["a_steps"] > 0
    info = list(config["correctors"].values())
    assert len(info) == 5
    for k in ("n_params", "init_sha256", "seed_batches", "steps", "n_train_rows"):
        assert len({v[k] for v in info}) == 1
    assert all(v["all_params_changed"] and v["steps"] == cfg["corr_steps"] > 0 for v in info)
    arms = {"A", "last", "cv", "vis", "desc", "motion", "phys", "phys_shuf"}
    assert set(pred["arms"]) == arms
    a, c = data["a"], data["c"]
    K = c.shape[1]
    if K == 15 and a.shape[1] == 3:
        ff = np.arange(1, 16, dtype=np.float32)
        np.testing.assert_allclose(pred["pred_cv"], a[:, -1:] + ff[None, :, None]*(a[:, -1:] - a[:, -2:-1]))
    np.testing.assert_array_equal(pred["pred_last"], np.repeat(a[:, -1:], K, axis=1))
    mse = {k: np.square(pred["pred_"+k] - c).mean(axis=-1) for k in arms}
    for k in arms:
        assert np.isfinite(mse[k][te]).all()
    def read(name):
        with (result / name).open() as f:
            return list(csv.DictReader(f))
    def same(x, y):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True)
    rows = read("per_row_errors.csv")
    assert [r["id"] for r in rows] == list(ids)
    for i, row in enumerate(rows):
        j = list(ids).index(row["shuffle_donor_id"])
        assert events[i] != events[j] and category[i] == category[j] and split[i] == split[j]
        assert int(row["fold"]) == pred["fold"][i]
    for arm in arms:
        values = np.array([[r[f"mse_{arm}_k{k}"] for k in range(K)] for r in rows], float)
        same(values, mse[arm])
        same(np.array([r[f"mse_{arm}_mean"] for r in rows], float), mse[arm].mean(1))
    def pooled(r, key, train=False):
        phase = r.get("phase", "all")
        sel = (tr if train else te) & ((data["phase"] == phase) | (phase == "all"))
        seg = r.get("segment", "all")
        def select(k):
            return mse[k].mean(1) if seg == "all" else mse[k][:, int(seg[1:])]
        values = select(r[key])
        if key == "control":
            values = values - select("phys")
        d = np.array([values[sel & (events == e)].astype(float).mean() for e in sorted(set(events[sel]))])
        assert int(r["n_rows"]) == int(sel.sum()) and int(r["n_events"]) == len(d)
        return d
    summaries = read("summary_arms.csv")
    tables = read("comparisons_bootstrap.csv")
    assert len(summaries) == len(arms)*4*(K+1) and len(tables) == 20*(K+1)
    for r in summaries + read("train_oof_A.csv"):
        d = pooled(r, "arm", "scope" in r)
        same(float(r["mse_event_equal"]), d.mean() if d.size else np.nan)
    for r in tables:
        d = pooled(r, "control")
        same(float(r["mean"]), d.mean() if d.size else np.nan)
        ci = [np.nan, np.nan]
        if len(d) > 1:
            rng = np.random.default_rng(cfg["seed"] + 4242)
            boot = rng.choice(d, (int(r["n_boot"]), len(d)), replace=True).mean(axis=1)
            ci = np.quantile(boot, [.025, .975])
        same([float(r["ci_lo"]), float(r["ci_hi"])], ci)
    print("PASS", result.name, "rows", len(ids), "test events", len(set(events[te])),
          "arms", len(arms), "targets", K, "summary", len(summaries), "paired tables", len(tables),
          "bootstrap", cfg["n_boot"], "steps per fold/arm", cfg["a_steps"], cfg["corr_steps"])


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))

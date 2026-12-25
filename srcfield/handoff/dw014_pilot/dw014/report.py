"""Write per-row errors, predictions, summaries, bootstrap comparisons, config and a short report."""
from __future__ import annotations

import csv
import json
import os
import platform

import numpy as np
import torch

from .pipeline import ALL_ARMS, CORR_ARMS


def _csv(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def write_outputs(outdir: str, cache, res: dict, err: dict, arm_rows, cmp_rows, oof_rows, extra_cfg: dict):
    os.makedirs(outdir, exist_ok=False)
    meta, K, N = cache.meta, cache.K, cache.N
    cfg = res["cfg"]
    seedA = ";".join(str(i["seed"]) for i in res["a_info"])
    seedC = res["c_info"]["phys"]["seed_init"]

    rows = []
    for i in range(N):
        r = {k: meta[k][i] for k in ("id", "event", "rig", "view", "phase", "split", "category")}
        r.update(fold=int(res["fold"][i]), config_seed=cfg["seed"], seed_A_folds=seedA, seed_corrector=seedC,
                 shuffle_donor_id=(meta["id"][res["donor"][i]] if res["donor"][i] >= 0 else ""),
                 shuffle_valid=bool(res["shuffle_valid"][i]))
        for arm in ALL_ARMS:
            for k in range(K):
                r[f"mse_{arm}_k{k}"] = float(err[arm][i, k])
            r[f"mse_{arm}_mean"] = float(err[arm][i].mean())
        rows.append(r)
    _csv(os.path.join(outdir, "per_row_errors.csv"), rows)

    np.savez_compressed(os.path.join(outdir, "predictions.npz"), id=meta["id"], split=meta["split"],
                        fold=res["fold"], arms=np.array(ALL_ARMS, dtype=str),
                        **{f"pred_{a}": res["preds"][a].astype(np.float32) for a in ALL_ARMS})
    _csv(os.path.join(outdir, "summary_arms.csv"), arm_rows)
    _csv(os.path.join(outdir, "comparisons_bootstrap.csv"), cmp_rows)
    _csv(os.path.join(outdir, "train_oof_A.csv"), oof_rows)

    config = {"config": cfg, **extra_cfg,
              "cache": {"sha256": cache.sha256, "N": N, "T": cache.T, "D": cache.D, "K": K, "H": cache.H,
                        "n_train": int(cache.mask("train").sum()), "n_test": int(cache.mask("test").sum()),
                        "warnings": cache.warnings},
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "A_folds": res["a_info"], "correctors": res["c_info"], "fold_of_group": res["fold_of_group"],
              "shuffle_modes": res["shuffle_modes"], "n_shuffle_invalid": int((~res["shuffle_valid"]).sum()),
              "notes": {"corrector_on_train_rows": "not reported (in-sample); NaN in per_row_errors",
                        "A_on_train_rows": "out-of-fold prediction of the model that did not see the row's group",
                        "A_on_test_rows": "mean of the 3 fold models (same base for every corrector arm)",
                        "mse": "mean over D, per segment k; summaries average rows within event, then events equally",
                        "diff": "control minus phys; > 0 means phys has lower error"}}
    with open(os.path.join(outdir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)

    lab = cfg.get("label") or ""
    L = []
    if "synthetic" in lab:
        L += ["**SYNTHETIC SMOKE — code check only; these numbers are not a scientific result.**", ""]
    L += [f"# DW-014 pilot report ({lab or 'unlabelled'})", "",
          f"cache sha256 `{cache.sha256}`; N={N} T={cache.T} D={cache.D} K={K} H={cache.H}; seed {cfg['seed']}", "",
          "## Test MSE (event-equal), all segments", "", "| phase | " + " | ".join(ALL_ARMS) + " |",
          "|---|" + "---|" * len(ALL_ARMS)]
    for ph in ("pre", "near", "post", "all"):
        vals = {r["arm"]: r for r in arm_rows if r["phase"] == ph and r["segment"] == "all"}
        ne = vals["A"]["n_events"]
        L.append(f"| {ph}{' (primary)' if ph == 'pre' else ''} [{ne} ev] | " +
                 " | ".join(f"{vals[a]['mse_event_equal']:.4g}" for a in ALL_ARMS) + " |")
    L += ["", "## control − phys (event-equal paired bootstrap, 95% percentile CI), all segments", "",
          "| phase | control | diff | 95% CI | events | rows |", "|---|---|---|---|---|---|"]
    for r in cmp_rows:
        if r["segment"] == "all":
            L.append(f"| {r['phase']} | {r['control']} | {r['mean']:.4g} | [{r['ci_lo']:.4g}, {r['ci_hi']:.4g}] | "
                     f"{r['n_events']} | {r['n_rows']} |")
    L += ["", "## Training-row A (out-of-fold) vs baselines", ""]
    L += [f"- {r['arm']}: {r['mse_event_equal']:.4g} ({r['n_events']} events)" for r in oof_rows]
    L += ["", f"corrector arms {list(CORR_ARMS)}: identical init sha256 "
          f"{res['c_info']['phys']['init_sha256'][:16]}…, {res['c_info']['phys']['n_params']} params each, "
          f"{cfg['corr_steps']} steps each"]
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")

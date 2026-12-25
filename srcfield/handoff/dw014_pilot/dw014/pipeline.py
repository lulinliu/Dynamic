"""DW-014 pilot pipeline: A (3-fold OOF on training event groups) -> shared residual corrector arms -> evaluation.

Leakage rules enforced here
  * every scaler / projection statistic is fitted on training rows only (A: on the fold's training rows);
  * test c is read only by the evaluation step (errors); no prediction depends on it;
  * metadata strings are used only for grouping (folds, shuffled-control donors) and reporting.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .contract import PHASES, Cache, ContractError
from .models import Corrector, Predictor, Scaler, cv_baseline, fit, last_baseline, n_params

N_FOLDS = 3
CORR_ARMS = ("vis", "desc", "motion", "phys", "phys_shuf")
ALL_ARMS = ("last", "cv", "A") + CORR_ARMS
CONTROLS = ("A", "vis", "desc", "motion", "phys_shuf")  # each compared as control - phys


@dataclass
class Config:
    seed: int = 0
    threads: int = 1
    oof_group: str = "event"          # 'event' (task spec) or 'rig'
    a_hidden: int = 64
    a_steps: int = 800
    a_batch: int = 256
    a_lr: float = 2e-3
    corr_width: int = 64
    corr_bottleneck: int = 8
    corr_steps: int = 800
    corr_batch: int = 256
    corr_lr: float = 1e-3
    weight_decay: float = 1e-4
    prefix_frames: float = 17.0
    future_frames: float = 90.0
    n_boot: int = 2000
    shuffle_policy: str = "error"     # 'error' or 'mark'
    label: str = ""


class ShuffleError(ContractError):
    pass


def setup_torch(threads: int):
    if threads not in (1, 2):
        raise ValueError("DW-014 pilot runs on 1 or 2 CPU threads only")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already initialised in this process
    torch.use_deterministic_algorithms(True)


def assign_folds(groups_train: np.ndarray, seed: int) -> dict:
    uniq = np.array(sorted(set(groups_train.tolist())))
    if len(uniq) < N_FOLDS:
        raise ContractError(f"need >= {N_FOLDS} training groups for OOF, got {len(uniq)}")
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return {str(uniq[p]): int(i % N_FOLDS) for i, p in enumerate(perm)}


def shuffle_donors(meta: dict, seed: int, policy: str):
    """Donor row for each row: same split, same category, different event. Returns (donor, valid, modes)."""
    N = meta["id"].shape[0]
    donor = np.full(N, -1, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    rng = np.random.default_rng(seed + 7919)
    ev = meta["event"]
    modes = {}
    keys = sorted(set(zip(meta["split"].tolist(), meta["category"].tolist())))
    for sp, cat in keys:
        idx = np.where((meta["split"] == sp) & (meta["category"] == cat))[0]
        found = None
        for _ in range(200):
            p = idx[rng.permutation(len(idx))]
            if np.all(ev[p] != ev[idx]):
                found = p
                break
        if found is not None:
            donor[idx] = found
            valid[idx] = True
            modes[f"{sp}|{cat}"] = "permutation"
            continue
        modes[f"{sp}|{cat}"] = "with_replacement"
        for i in idx:
            cand = idx[ev[idx] != ev[i]]
            if len(cand):
                donor[i] = int(cand[rng.integers(len(cand))])
                valid[i] = True
    n_bad = int((~valid).sum())
    if n_bad and policy == "error":
        bad = meta["id"][~valid][:5].tolist()
        raise ShuffleError(f"phys_shuf: {n_bad} row(s) have no donor with the same split and category from a "
                           f"different event, e.g. {bad}; rerun with --shuffle-policy mark to flag them invalid")
    return donor, valid, modes


def _t(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def _state_hash(m: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run(cache: Cache, cfg: Config, log=print) -> dict:
    setup_torch(cfg.threads)
    meta, a, c = cache.meta, cache.a, cache.c
    N, T, D, K, H = cache.N, cache.T, cache.D, cache.K, cache.H
    tr = cache.mask("train")
    te = ~tr
    log(f"cache N={N} (train {int(tr.sum())}, test {int(te.sum())}) T={T} D={D} K={K} H={H}")

    # ---- baselines (no fitting) ----
    preds = {"last": last_baseline(a, K), "cv": cv_baseline(a, K, cfg.prefix_frames, cfg.future_frames)}

    # ---- A: 3-fold OOF over training groups; test base = mean of the 3 fold models ----
    gkey = meta[cfg.oof_group]
    fold_of = assign_folds(gkey[tr], cfg.seed)
    fold = np.full(N, -1, dtype=np.int64)
    fold[tr] = [fold_of[g] for g in gkey[tr].tolist()]
    base = np.full((N, K, D), np.nan, dtype=np.float32)
    test_preds, a_info = [], []
    for f in range(N_FOLDS):
        trn = tr & (fold != f)
        hold = tr & (fold == f)
        sc = Scaler(np.concatenate([a[trn].reshape(-1, D), c[trn].reshape(-1, D)]))
        seed_f = cfg.seed * 1000 + f
        torch.manual_seed(seed_f)
        model = Predictor(T, D, K, cfg.a_hidden)
        init_hash = _state_hash(model)
        init_params = [p.detach().clone() for p in model.parameters()]
        tr_info = fit(model, (_t(sc.fwd(a[trn])),), _t(sc.fwd(c[trn])), cfg.a_steps, cfg.a_batch, cfg.a_lr,
                      cfg.weight_decay, seed_f + 500)
        changed = all(not torch.equal(p0, p1.detach()) for p0, p1 in zip(init_params, model.parameters()))
        with torch.no_grad():
            p = sc.inv(model(_t(sc.fwd(a))).numpy())
        base[hold] = p[hold]
        test_preds.append(p[te])
        info = {"fold": f, "seed": seed_f, "n_train_rows": int(trn.sum()), "n_oof_rows": int(hold.sum()),
                "train_groups": sorted(set(gkey[trn].tolist())), "oof_groups": sorted(set(gkey[hold].tolist())),
                "train_events": sorted(set(meta["event"][trn].tolist())),
                "oof_events": sorted(set(meta["event"][hold].tolist())),
                "n_params": n_params(model), "init_sha256": init_hash, "final_sha256": _state_hash(model),
                "scaler_sha256": hashlib.sha256(sc.mu.tobytes() + sc.sd.tobytes()).hexdigest(),
                "all_params_changed": bool(changed),
                **tr_info}
        if set(info["train_events"]) & set(info["oof_events"]):
            raise ContractError(f"fold {f}: an OOF event was in A's training rows")
        a_info.append(info)
        log(f"A fold {f}: train rows {info['n_train_rows']} oof rows {info['n_oof_rows']} "
            f"loss {tr_info['loss_first10_mean']:.4f} -> {tr_info['loss_last10_mean']:.4f} params_changed={changed}")
    base[te] = np.mean(np.stack(test_preds), axis=0)
    preds["A"] = base

    # ---- corrector inputs, all statistics from training rows ----
    sc_c = Scaler(np.concatenate([a[tr].reshape(-1, D), c[tr].reshape(-1, D)]))
    a_flat = a.reshape(N, T * D)
    sc_af = Scaler(a_flat[tr])
    af = sc_af.fwd(a_flat)
    proj = np.random.default_rng(cfg.seed + 31337).standard_normal((T * D, H)).astype(np.float32) / np.sqrt(T * D)
    donor, valid, shuf_modes = shuffle_donors(meta, cfg.seed, cfg.shuffle_policy)
    # A direct contraction avoids spurious macOS NumPy BLAS floating-point warnings.
    projected = np.einsum("ij,jk->ik", af, proj, optimize=False)
    if not np.isfinite(projected).all():
        raise ContractError("nonfinite equal-capacity visual control")
    raw_aux = {"vis": projected, "desc": cache.b["b_desc"], "motion": cache.b["b_motion"],
               "phys": cache.b["b_phys"]}
    ps = np.zeros_like(cache.b["b_phys"])
    ps[valid] = cache.b["b_phys"][donor[valid]]
    raw_aux["phys_shuf"] = ps
    resid = np.zeros_like(c)
    resid[tr] = (c[tr] - base[tr]) / sc_c.sd

    corr_seed = cfg.seed * 1000 + 100
    c_info = {}
    for arm in CORR_ARMS:
        rows = tr & (valid if arm == "phys_shuf" else True)
        sc_x = Scaler(raw_aux[arm][rows])
        x = sc_x.fwd(raw_aux[arm])
        torch.manual_seed(corr_seed)
        m = Corrector(T, D, K, H, cfg.corr_width, cfg.corr_bottleneck)
        init_hash = _state_hash(m)
        init_params = [p.detach().clone() for p in m.parameters()]
        tr_info = fit(m, (_t(af[rows]), _t(x[rows])), _t(resid[rows]), cfg.corr_steps, cfg.corr_batch, cfg.corr_lr,
                      cfg.weight_decay, corr_seed + 1)
        changed = all(not torch.equal(p0, p1.detach()) for p0, p1 in zip(init_params, m.parameters()))
        with torch.no_grad():
            delta = m(_t(af), _t(x)).numpy()
        out = np.full((N, K, D), np.nan, dtype=np.float32)
        ok = te & (valid if arm == "phys_shuf" else True)
        out[ok] = base[ok] + delta[ok] * sc_c.sd
        preds[arm] = out
        c_info[arm] = {"seed_init": corr_seed, "seed_batches": corr_seed + 1, "n_params": n_params(m),
                       "init_sha256": init_hash, "final_sha256": _state_hash(m),
                       "scaler_sha256": hashlib.sha256(sc_x.mu.tobytes() + sc_x.sd.tobytes() + sc_af.mu.tobytes()
                                                       + sc_af.sd.tobytes() + sc_c.mu.tobytes()
                                                       + sc_c.sd.tobytes()).hexdigest(),
                       "n_train_rows": int(rows.sum()), "all_params_changed": bool(changed),
                       **tr_info}
        log(f"corrector {arm:9s}: rows {int(rows.sum())} params {n_params(m)} loss "
            f"{tr_info['loss_first10_mean']:.4f} -> {tr_info['loss_last10_mean']:.4f} params_changed={changed}")
    if len({v["init_sha256"] for v in c_info.values()}) != 1 or len({v["n_params"] for v in c_info.values()}) != 1:
        raise RuntimeError("corrector arms differ in initialisation or parameter count")

    return {"preds": preds, "fold": fold, "donor": donor, "shuffle_valid": valid, "shuffle_modes": shuf_modes,
            "a_info": a_info, "c_info": c_info, "fold_of_group": fold_of, "cfg": asdict(cfg)}


# ------------------------------------------------------------------ evaluation
def errors(preds: dict, c: np.ndarray) -> dict:
    return {k: np.mean((v - c) ** 2, axis=2) for k, v in preds.items()}  # [N, K], NaN where no prediction


def event_mean(vals: np.ndarray, events: np.ndarray):
    ev, inv = np.unique(events, return_inverse=True)
    s = np.bincount(inv, weights=vals, minlength=len(ev))
    n = np.bincount(inv, minlength=len(ev))
    return s / n, ev


def paired_bootstrap(d: np.ndarray, events: np.ndarray, n_boot: int, seed: int) -> dict:
    if len(d) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_events": 0, "n_rows": 0}
    de, ev = event_mean(d, events)
    E = len(de)
    idx = np.random.default_rng(seed).integers(0, E, size=(n_boot, E))
    boot = de[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5]) if E >= 2 else (float("nan"), float("nan"))  # 1 event: no CI
    return {"mean": float(de.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "n_events": int(E), "n_rows": int(len(d))}


def evaluate(cache: Cache, res: dict, n_boot: int, seed: int):
    err = errors(res["preds"], cache.c)
    meta = cache.meta
    te = cache.mask("test")
    K = cache.K
    segs = [("all", slice(None))] + [(f"k{k}", k) for k in range(K)]
    arm_rows, cmp_rows = [], []
    for phase in PHASES + ("all",):
        pm = te & ((meta["phase"] == phase) if phase != "all" else True)
        for seg, sl in segs:
            for arm in ALL_ARMS:
                e = err[arm][:, sl]
                e = e.mean(1) if e.ndim == 2 else e
                ok = pm & np.isfinite(e)
                if ok.any():
                    de, _ = event_mean(e[ok], meta["event"][ok])
                    val, ne = float(de.mean()), len(de)
                else:
                    val, ne = float("nan"), 0
                arm_rows.append({"phase": phase, "arm": arm, "segment": seg, "n_rows": int(ok.sum()), "n_events": ne,
                                 "mse_event_equal": val})
            ep = err["phys"][:, sl]
            ep = ep.mean(1) if ep.ndim == 2 else ep
            for ctl in CONTROLS:
                ec = err[ctl][:, sl]
                ec = ec.mean(1) if ec.ndim == 2 else ec
                ok = pm & np.isfinite(ec) & np.isfinite(ep)
                r = paired_bootstrap((ec - ep)[ok], meta["event"][ok], n_boot, seed + 4242)
                cmp_rows.append({"phase": phase, "control": ctl, "segment": seg, "diff": "control_minus_phys",
                                 **r, "n_boot": n_boot, "primary": phase == "pre"})
    # A's out-of-fold error on training rows (descriptive)
    trm = cache.mask("train")
    oof_rows = []
    for arm in ("last", "cv", "A"):
        e = err[arm].mean(1)
        de, _ = event_mean(e[trm], meta["event"][trm])
        oof_rows.append({"arm": arm, "scope": "train_oof", "n_rows": int(trm.sum()), "n_events": len(de),
                         "mse_event_equal": float(de.mean())})
    return err, arm_rows, cmp_rows, oof_rows

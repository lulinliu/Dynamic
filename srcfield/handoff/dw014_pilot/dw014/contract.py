"""DW-014 cache contract: one NPZ (allow_pickle=False), one row per segment.

Required keys
  id, event, rig, view, phase, split, category : 1-D Unicode arrays, length N
  a        float32 [N, T, D]   17-frame visual history only; a[:, -1] lives in the target space; T >= 2
  b_desc   float32 [N, H]      frozen-MLLM hidden state, general-future instruction (same 17 frames)
  b_motion float32 [N, H]      same MLLM, motion-future instruction
  b_phys   float32 [N, H]      same MLLM, physical-interaction-future instruction
  c        float32 [N, K, D]   K time-segment features of the real following 90 frames (supervision only)

T, D, K, H are inferred.  Rejected: missing / extra keys, wrong dtype or rank, non-finite values, empty strings,
duplicate ids, phase not in {pre, near, post} (unknown allowed on train only), split not in {train, test}, an event or a rig present in both
splits, fewer than 3 training events, no test rows.  Metadata strings are never model inputs; they are used only
for grouping (folds, held-out check, shuffled-control donors) and for reporting.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

STR_KEYS = ("id", "event", "rig", "view", "phase", "split", "category")
NUM_KEYS = ("a", "b_desc", "b_motion", "b_phys", "c")
B_KEYS = ("b_desc", "b_motion", "b_phys")
PHASES = ("pre", "near", "post")
SPLITS = ("train", "test")


class ContractError(ValueError):
    """The cache violates the DW-014 contract."""


@dataclass
class Cache:
    meta: dict            # str key -> np.ndarray[str]
    a: np.ndarray
    b: dict               # b key -> np.ndarray
    c: np.ndarray
    T: int
    D: int
    K: int
    H: int
    sha256: str = ""
    warnings: list = field(default_factory=list)

    @property
    def N(self) -> int:
        return int(self.a.shape[0])

    def mask(self, split: str) -> np.ndarray:
        return self.meta["split"] == split


def _fail(msg: str):
    raise ContractError(msg)


def validate_arrays(arr: dict, sha256: str = "") -> Cache:
    keys = set(arr.keys())
    missing = [k for k in STR_KEYS + NUM_KEYS if k not in keys]
    if missing:
        _fail(f"missing keys: {missing}")
    extra = sorted(keys - set(STR_KEYS + NUM_KEYS))
    if extra:
        _fail(f"unexpected keys (contract is fixed): {extra}")

    a = arr["a"]
    if not isinstance(a, np.ndarray) or a.ndim != 3:
        _fail("a must be a 3-D array [N, T, D]")
    N, T, D = a.shape
    if N < 1:
        _fail("empty cache")
    if T < 2:
        _fail(f"a needs T >= 2, got T={T}")

    meta = {}
    for k in STR_KEYS:
        v = arr[k]
        if not isinstance(v, np.ndarray) or v.dtype.kind != "U" or v.ndim != 1:
            _fail(f"{k} must be a 1-D Unicode array, got dtype={getattr(v, 'dtype', type(v))} "
                  f"ndim={getattr(v, 'ndim', '?')}")
        if v.shape[0] != N:
            _fail(f"{k} has length {v.shape[0]}, expected N={N}")
        if np.any(np.char.str_len(v) == 0):
            _fail(f"{k} contains empty strings")
        meta[k] = v

    for k in NUM_KEYS:
        v = arr[k]
        if not isinstance(v, np.ndarray) or v.dtype != np.float32:
            _fail(f"{k} must be float32, got {getattr(v, 'dtype', type(v))}")
        if v.shape[0] != N:
            _fail(f"{k} has first dimension {v.shape[0]}, expected N={N}")
        if not np.all(np.isfinite(v)):
            _fail(f"{k} contains non-finite values ({int((~np.isfinite(v)).sum())} entries)")

    c = arr["c"]
    if c.ndim != 3 or c.shape[2] != D:
        _fail(f"c must be [N, K, D={D}], got {c.shape}")
    K = c.shape[1]
    if K < 1:
        _fail("c needs K >= 1")
    H = None
    for k in B_KEYS:
        v = arr[k]
        if v.ndim != 2:
            _fail(f"{k} must be [N, H], got {v.shape}")
        if H is None:
            H = v.shape[1]
        elif v.shape[1] != H:
            _fail(f"{k} has H={v.shape[1]}, expected the common H={H}")
    if H < 1:
        _fail("H must be >= 1")

    ids = meta["id"]
    u, cnt = np.unique(ids, return_counts=True)
    if np.any(cnt > 1):
        _fail(f"duplicate ids: {u[cnt > 1][:5].tolist()} ({int((cnt > 1).sum())} duplicated)")
    labelled = ~((meta["phase"] == "unknown") & (meta["split"] == "train"))
    bad = sorted(set(meta["phase"][labelled].tolist()) - set(PHASES))
    if bad:
        _fail(f"phase values outside {PHASES}: {bad[:5]}")
    bad = sorted(set(meta["split"].tolist()) - set(SPLITS))
    if bad:
        _fail(f"split values outside {SPLITS}: {bad[:5]}")

    tr = meta["split"] == "train"
    te = ~tr
    if not te.any():
        _fail("no test rows")
    for g in ("event", "rig"):
        both = sorted(set(meta[g][tr].tolist()) & set(meta[g][te].tolist()))
        if both:
            _fail(f"leakage: {len(both)} {g}(s) present in both splits, e.g. {both[:3]}")
    if len(set(meta["event"][tr].tolist())) < 3:
        _fail("need at least 3 training events for the 3-fold OOF")

    warnings = []
    ev_rig = {}
    for e, r in zip(meta["event"].tolist(), meta["rig"].tolist()):
        ev_rig.setdefault(e, set()).add(r)
    multi = [e for e, s in ev_rig.items() if len(s) > 1]
    if multi:
        warnings.append(f"{len(multi)} event(s) span more than one rig (allowed, same split), e.g. {multi[:3]}")

    return Cache(meta=meta, a=a, b={k: arr[k] for k in B_KEYS}, c=c, T=T, D=D, K=K, H=H,
                 sha256=sha256, warnings=warnings)


def load_npz(path: str) -> Cache:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    try:
        with np.load(path, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
    except ValueError as e:  # object arrays need pickle
        raise ContractError(f"cannot load without pickle: {e}") from e
    return validate_arrays(arr, sha256=h.hexdigest())

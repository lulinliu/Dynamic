"""Train one cross-fitted DW-014 estimator. Record updates and a non-pickle checkpoint."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from dw014 import pipeline as p
from dw014.contract import load_npz
from dw014.report import write_outputs

NAMES = ("A0", "A1", "A2", *p.CORR_ARMS)
FIELDS = "job stage code manifest_sha256 updated_steps event exit_code checkpoint_sha256 member member_step".split()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash():
    root = Path(__file__).resolve().parent
    files = [Path(__file__).resolve(), *sorted((root/"dw014").glob("*.py"))]
    return hashlib.sha256("".join(f.name + sha(f) for f in files).encode()).hexdigest()


def run(args):
    cfg = p.Config(seed=args.seed, threads=args.threads, prefix_frames=18.0, future_frames=90.0,
                   n_boot=args.bootstrap, a_steps=args.steps, corr_steps=args.steps,
                   label="synthetic_check" if args.dry else "wisa_prefix_pilot")
    code = code_hash()
    if args.code is not None and args.code != code:
        raise ValueError("code fingerprint changed")
    # Manifest is the exact NPZ including row metadata and frozen feature values.
    cache = load_npz(args.cache)
    if cache.T != 3 or cache.K != 15 or cache.sha256 != args.digest:
        raise ValueError("expected locked 3+15 bin cache")
    p.assign_folds(cache.meta["event"][cache.mask("train")], cfg.seed)
    p.shuffle_donors(cache.meta, cfg.seed, "error")
    if not args.dry:
        if (cache.D,cache.H) != (1408,5120) or len(set(cache.meta["event"])) != cache.N:
            raise ValueError("one row per event, expected V-JEPA 2 and H3 feature widths")
        if len(set(cache.meta["rig"])) != cache.N:
            raise ValueError("select at most one row per source group")
        if not np.all(cache.meta["phase"][cache.mask("test")] == "pre"):
            raise ValueError("reserve only confirmed pre-event clips for this pilot")
    if args.steps < 2 or args.bootstrap < 1 or not args.job:
        raise ValueError("invalid fixed budget or job")
    if not args.dry and not args.code:
        raise ValueError("pin --code before the real run")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    job = (args.job, "check" if args.dry else "formal", code, cache.sha256)
    original = p.fit
    start = time.monotonic()
    with (root/"updates.csv").open("x", newline="", buffering=1) as stream:
        csvout = csv.writer(stream)
        csvout.writerow(FIELDS)
        states, counts = {}, {}
        def train(model, *pos, **kwargs):
            name = NAMES[len(counts)]
            counts[name] = 0
            def step(opt, _a, _k):
                counts[name] += 1
                csvout.writerow([*job, sum(counts.values()), "update", "", "", name, counts[name]])
            handle = register_optimizer_step_post_hook(step)
            try:
                info = original(model, *pos, **kwargs)
            finally:
                handle.remove()
            if counts[name] != info["steps"] or counts[name] != args.steps:
                raise RuntimeError("actual optimizer count mismatch")
            for k, t in model.state_dict().items():
                v = t.detach().cpu().numpy().copy()
                if not np.isfinite(v).all():
                    raise ValueError("invalid final weights")
                states[name + "/" + k] = v
            print("member", name, counts[name], "updates, elapsed", round(time.monotonic()-start, 3),
                  flush=True)
            return info
        p.fit = train
        try:
            res = p.run(cache, cfg)
        finally:
            p.fit = original
        if tuple(counts) != NAMES:
            raise RuntimeError("missing output model")
        te = cache.mask("test")
        if any(not np.isfinite(y[te]).all() for y in res["preds"].values()):
            raise ValueError("missing or invalid prediction")
        data = p.evaluate(cache, res, cfg.n_boot, cfg.seed)
        write_outputs(str(root/"prediction"), cache, res, *data,
                      {"program": code, "job": args.job, "updates": counts,
                       "observed_frames": 17, "bin_stride": 6, "left_pad": 1})
        checkpoint = root/"last.npz"
        np.savez(checkpoint, **states)
        print("checkpoint", sha(checkpoint), "updates", counts, flush=True)
        csvout.writerow([*job, sum(counts.values()), "finished", 0, sha(checkpoint), "system", 0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", action="version", version=code_hash())
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--job", default=os.getenv("SLURM_JOB_ID"))
    ap.add_argument("--code")
    ap.add_argument("--digest", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--threads", type=int, choices=(1, 2), default=2)
    ap.add_argument("--dry", action="store_true")
    run(ap.parse_args())

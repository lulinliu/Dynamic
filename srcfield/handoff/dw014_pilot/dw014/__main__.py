"""DW-014 pilot CLI.

  python -m dw014 make-fixture --out fixture.npz [--seed 0]
  python -m dw014 validate --npz cache.npz
  python -m dw014 run --npz cache.npz --out OUTDIR [--threads 1|2] [--seed 0] [--preset smoke|default] [...]
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _threads_from_argv() -> str:
    t = "1"
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            t = sys.argv[i + 1]
        elif a.startswith("--threads="):
            t = a.split("=", 1)[1]
    return t if t in ("1", "2") else "1"


# cap BLAS / OpenMP threads before numpy / torch are imported
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _threads_from_argv()

from dataclasses import fields  # noqa: E402

from .contract import ContractError, load_npz  # noqa: E402

PRESETS = {
    "smoke": dict(a_steps=150, corr_steps=150, a_hidden=32, corr_width=32, n_boot=500),
    "default": {},
}


def main(argv=None):
    from .pipeline import Config

    p = argparse.ArgumentParser(prog="dw014")
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("make-fixture", help="write the reproducible SYNTHETIC fixture NPZ")
    f.add_argument("--out", required=True)
    f.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("validate", help="check an NPZ against the contract")
    v.add_argument("--npz", required=True)
    r = sub.add_parser("run", help="train A + correctors, evaluate, write outputs")
    r.add_argument("--npz", required=True)
    r.add_argument("--out", required=True, help="new output directory (must not exist)")
    r.add_argument("--preset", choices=sorted(PRESETS), default="default")
    for fl in fields(Config):
        typ = type(fl.default)
        kw = dict(type=typ, default=None)
        if fl.name == "threads":
            kw["choices"] = [1, 2]
        if fl.name == "oof_group":
            kw["choices"] = ["event", "rig"]
        if fl.name == "shuffle_policy":
            kw["choices"] = ["error", "mark"]
        r.add_argument("--" + fl.name.replace("_", "-"), **kw)
    args = p.parse_args(argv)

    if args.cmd == "make-fixture":
        from .fixture import save_fixture
        arr = save_fixture(args.out, seed=args.seed)
        print(f"wrote SYNTHETIC fixture {args.out}: N={arr['a'].shape[0]} a{arr['a'].shape} c{arr['c'].shape} "
              f"H={arr['b_phys'].shape[1]}")
        return 0
    if args.cmd == "validate":
        try:
            cache = load_npz(args.npz)
        except ContractError as e:
            print(f"CONTRACT_FAIL: {e}")
            return 3
        print(f"CONTRACT_OK sha256={cache.sha256} N={cache.N} T={cache.T} D={cache.D} K={cache.K} H={cache.H} "
              f"train={int(cache.mask('train').sum())} test={int(cache.mask('test').sum())}")
        for w in cache.warnings:
            print("WARNING:", w)
        return 0

    # run
    if os.path.exists(args.out):
        print(f"refusing to overwrite existing {args.out}")
        return 2
    kw = dict(PRESETS[args.preset])
    for fl in fields(Config):
        val = getattr(args, fl.name)
        if val is not None:
            kw[fl.name] = val
    cfg = Config(**kw)
    from .pipeline import evaluate, run
    from .report import write_outputs

    t0 = time.time()
    try:
        cache = load_npz(args.npz)
    except ContractError as e:
        print(f"CONTRACT_FAIL: {e}")
        return 3
    print(f"DW014_RUN start {time.strftime('%Y-%m-%d %H:%M:%S %Z')} preset={args.preset} cfg={cfg}")
    print(f"input sha256 {cache.sha256}")
    for w in cache.warnings:
        print("WARNING:", w)
    try:
        res = run(cache, cfg)
    except ContractError as e:
        print(f"CONTRACT_FAIL: {e}")
        return 3
    err, arm_rows, cmp_rows, oof_rows = evaluate(cache, res, cfg.n_boot, cfg.seed)
    write_outputs(args.out, cache, res, err, arm_rows, cmp_rows, oof_rows,
                  {"preset": args.preset, "input_basename": os.path.basename(args.npz)})
    with open(os.path.join(args.out, "report.md")) as fh:
        print(fh.read())
    print(f"DW014_RUN end {time.strftime('%Y-%m-%d %H:%M:%S %Z')} elapsed {time.time() - t0:.1f}s out={args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Cache-specific DW-014 runner. Enforce the exact three-bin history timing."""
import argparse
import hashlib
import json
from pathlib import Path
from dw014.__main__ import main as run
from dw014.contract import load_npz


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--preset", choices=["smoke", "default"], default="default")
    p.add_argument("--oof-group", choices=["event", "rig"], default="event")
    opts = p.parse_args()
    meta = json.loads(opts.cache.with_suffix(".json").read_text())
    cache = load_npz(opts.cache)
    if cache.sha256 != meta["cache_sha256"]:
        raise ValueError("cache digest does not match its sidecar")
    if (cache.T, cache.K) != (3, 15) or [r["id"] for r in meta["records"]] != cache.meta["id"].tolist():
        raise ValueError("expected native extract_abc.py layout and row order")
    fake = meta["meta"].get("kind") == "synthetic_random_engineering_only"
    label = "synthetic_bridge" if fake else "abc_pilot"
    # Last two A centres are 7.5,13.5 and first future centre is 19.5.
    # Thus the velocity stride is 6 = 18/3. No 18th observed frame is read.
    argv = ["run", "--npz", str(opts.cache), "--out", str(opts.output), "--label", label,
            "--seed", str(opts.seed), "--preset", opts.preset, "--oof-group", opts.oof_group,
            "--prefix-frames", "18", "--future-frames", "90"]
    status = run(argv)
    if status == 0:
        names = [Path(__file__), *(Path(__file__).parent / "dw014").glob("*.py")]
        provenance = {"observed_frames": 17, "left_pad": 1, "bin_stride": 6,
                      "future_frames": 90, "sidecar_sha256": hashlib.sha256(
                          opts.cache.with_suffix(".json").read_bytes()).hexdigest(),
                      "program_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in names}}
        with (opts.output / "input_layout.json").open("x") as f:
            json.dump(provenance, f, indent=2)
    return status


if __name__ == "__main__":
    raise SystemExit(main())

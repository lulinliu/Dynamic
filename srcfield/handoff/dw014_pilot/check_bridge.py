"""Create a tiny heterogeneous cache from random RGB arrays for an end-to-end check."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from check_extraction import tiny_models
from extract_abc import FrozenABC, build
from make_windows import make_windows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("processor", type=Path, help="local Qwen VL processor including config.json")
    cli.add_argument("out", type=Path, help="new NPZ filename")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(174)
    gen = np.random.default_rng(514)
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        encoder = FrozenABC(*tiny_models(args.processor, tmp))
        lines = ["id,event,rig,view,split,category,path,fps,frames,onset_lo,onset_hi"]
        for i in range(18):
            split = "train" if i < 12 else "test"
            for view in range(2 if i % 3 == 0 else 1):
                name = f"w{i:02}-{view}"
                x = gen.integers(0, 256, (124, 40, 56, 3), dtype=np.uint8)
                np.save(tmp / (name + ".npy"), x)
                lines.append(f"{name},ev{i:02},family{i//3},v{view},{split},class{i%2},{name}.npy,24,124,25,25")
        (tmp / "index.csv").write_text("\n".join(lines))
        rows = make_windows(tmp / "index.csv", tmp / "windows.csv", paired=True)
        build(rows, encoder, args.out, {"kind": "synthetic_random_engineering_only"})
        with np.load(args.out, allow_pickle=False) as n:
            mask = n["split"] == "test"
            assert len(n["id"]) == 72 and int(mask.sum()) == 24
            assert len(set(n["event"][mask])) == 6
            print("Synthetic only. Rows", len(n["id"]), "test events", len(set(n["event"][mask])))
            print({k: v.shape for k, v in n.items()})


if __name__ == "__main__":
    main()

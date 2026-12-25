"""Offline CPU integration test with tiny random models. Requires a local Qwen processor."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch
from transformers import (AutoConfig, Qwen2_5_VLModel, Qwen3VLModel,
                          VJEPA2Config, VJEPA2Model)

from extract_abc import ARMS, KEYS, FrozenABC, build, load_weights, manifest, sha


def tiny_models(processor_dir, tmp):
    # Keep the authentic token ids, patch layout, chat template and vision processor.
    cfg = AutoConfig.from_pretrained(processor_dir, local_files_only=True)
    third = cfg.model_type == "qwen3_vl"
    cfg.text_config.update(dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                                layer_types=["full_attention"] * 2))
    cfg.text_config.rope_scaling["mrope_section"] = [2, 3, 3]
    cfg.vision_config.update(dict(depth=1, hidden_size=32, num_heads=2, out_hidden_size=32,
                                  intermediate_size=64, fullatt_block_indexes=[0],
                                  deepstack_visual_indexes=[0], num_position_embeddings=16))
    cls = Qwen3VLModel if third else Qwen2_5_VLModel
    cls(cfg).save_pretrained(tmp / "b")
    vis = VJEPA2Config(crop_size=64, patch_size=16, frames_per_clip=6,
                       hidden_size=32, num_attention_heads=2, num_hidden_layers=1,
                       pred_hidden_size=32, pred_num_attention_heads=2, pred_num_hidden_layers=1)
    VJEPA2Model(vis).save_pretrained(tmp / "a")
    return load_weights(tmp / "a", tmp / "b", processor_dir, "cpu")


def check(proc, tmp):
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    models = tiny_models(proc, tmp)
    raw = rng.integers(0, 256, size=(109, 56, 96, 3), dtype=np.uint8)
    csv_path = tmp / "manifest.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*KEYS, "path", "start", "fps"])
        w.writerow(["i", "e", "r", "v", "pre", "test", "release", "scene.npy", 2, 24])
    np.save(tmp / "scene.npy", raw)
    rows = manifest(csv_path)
    for template in range(2):
        grid = template + 1
        enc = FrozenABC(*models, template=template, grid=grid)
        records = []
        for i in range(3):
            x = raw.copy()
            if i == 1:
                x[19:] = 0  # all 90 targets changed
            if i == 2:
                x[18] = 0   # only the 17th observed frame changed
            np.save(tmp / "scene.npy", x)
            out = tmp / f"test{template}_{i}.npz"
            build(rows, enc, out, {"test": True})
            assert json.loads(out.with_suffix(".json").read_text())["cache_sha256"] == sha(out)
            with np.load(out, allow_pickle=False) as z:
                records.append(dict(z))
        base, y, x = records
        d = 32 * grid * grid
        assert base["a"].shape == (1, 3, d) and base["c"].shape == (1, 15, d)
        for k in ("a", *ARMS):
            np.testing.assert_array_equal(base[k], y[k])
            assert not np.array_equal(base[k], x[k]), f"{k} ignores last observation"
        np.testing.assert_array_equal(base["c"], x["c"])
        assert not np.array_equal(base["c"], y["c"])
        assert not np.array_equal(base["b_phys"], base["b_motion"])
        print("random CPU", type(models[1].config).model_type, "template", template, "grid", grid,
              enc.lengths, "prefix and future isolation PASS")
    raw = raw[:108]
    np.save(tmp / "scene.npy", raw)
    try:
        build(rows, enc, tmp / "short.npz", {})
    except ValueError as err:
        assert "107" in str(err)
    else:
        raise AssertionError("short video accepted")
    print("short video refused PASS")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) < 2:
        raise SystemExit("pass an offline Qwen processor directory including config.json")
    for p in sys.argv[1:]:
        with TemporaryDirectory() as d:
            check(Path(p), Path(d))

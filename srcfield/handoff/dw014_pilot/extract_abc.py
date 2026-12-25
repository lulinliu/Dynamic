"""Make a DW-014 cache from ordinary fixed-rate RGB videos and local HF weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

KEYS = ("id", "event", "rig", "view", "phase", "split", "category")
FOCI = (("scene context", "object motion", "physical interactions"),
        ("scene appearance", "motion patterns", "physical constraints"))
ARMS = ("b_desc", "b_motion", "b_phys")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = (*KEYS, "path", "start", "fps")
    if not rows or any(not (r.get(k) or "").strip() for r in rows for k in required):
        raise ValueError(f"nonempty CSV required with fields {required}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate id")
    if len({float(r["fps"]) for r in rows}) != 1 or not 0 < float(rows[0]["fps"]) < 1000:
        raise ValueError("use one fixed frame rate per run")
    groups = {}
    for r in rows:
        if any(r[k] != r[k].strip() for k in required):
            raise ValueError("surrounding whitespace in manifest")
        if r["phase"] not in ("pre", "near", "post") or r["split"] not in ("train", "test"):
            raise ValueError("invalid phase or split")
        if int(r["start"]) < 0:
            raise ValueError("negative start")
        r["path"] = (path.parent / r["path"]).resolve(strict=True)
        for k in ("event", "rig", "path"):
            if groups.setdefault((k, r[k]), r["split"]) != r["split"]:
                raise ValueError(f"{k} overlaps train/test")
    return rows


def frames(row):
    """Zero-based, contiguous, RGB. No seek to a possibly earlier keyframe."""
    path, start = row["path"], int(row["start"])
    if path.suffix == ".npy":
        clip = np.load(path, mmap_mode="r", allow_pickle=False)[start:start+107]
    else:
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), float(row["fps"]), atol=1e-3):
                raise ValueError(f'{row["id"]}: bad video or fps mismatch')
            for _ in range(start):
                if not cap.grab():
                    raise ValueError("invalid start")
            clip = []
            for _ in range(107):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f'{row["id"]}: need 17+90 frames')
                clip.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            clip = np.stack(clip)
        finally:
            cap.release()
    if clip.dtype != np.uint8 or clip.ndim != 4 or clip.shape[0] != 107 or clip.shape[3] != 3:
        raise ValueError("expected 107 contiguous RGB uint8 frames")
    return clip[:17].copy(), clip[17:].copy()


def square(rgb, size):
    """Preserve the entire field of view for both teachers."""
    n, h, w, _ = rgb.shape
    ratio = size / max(h, w)
    hh, ww = max(1, round(h * ratio)), max(1, round(w * ratio))
    y, x = (size - hh) // 2, (size - ww) // 2
    result = np.full((n, size, size, 3), 127, dtype=np.uint8)
    for i, f in enumerate(rgb):
        result[i, y:y+hh, x:x+ww] = cv2.resize(f, (ww, hh), interpolation=cv2.INTER_AREA)
    return result


class FrozenABC:
    def __init__(self, visual, teacher, processor, template=0, grid=1):
        self.visual = visual.requires_grad_(False).eval()
        self.teacher = teacher.requires_grad_(False).eval()
        self.processor = processor
        self.edge = int(visual.config.crop_size)
        self.grid = grid
        self.q3 = type(teacher.config).model_type == "qwen3_vl"
        unit = 32 if self.q3 else 28
        self.b_edge = max(2 * unit, round(self.edge / unit) * unit)
        self.prompts = dict(zip(ARMS, [
            f"Predict what happens next using {focus}. Focus on the likely outcome."
            for focus in FOCI[template]]))
        self.lengths = {}

    @torch.inference_mode()
    def visual_bins(self, rgb):
        # Independent six-frame bins, no temporal attention across targets.
        seq = square(rgb, self.edge)
        feats = []
        for chunk in np.split(seq, len(rgb) // 6):
            x = torch.from_numpy(chunk).to(self.visual.device).permute(0, 3, 1, 2).float() / 255
            x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]
            z = self.visual.get_vision_features(x.unsqueeze(0).to(self.visual.dtype))
            side = self.edge // int(self.visual.config.patch_size)
            # Independent target bins. Grid 2 retains coarse location in A and C.
            z = z[0].float().reshape(-1, side, side, z.shape[-1]).mean(0)
            pooled = torch.nn.functional.adaptive_avg_pool2d(z.permute(2, 0, 1), self.grid)
            feats.append(pooled.flatten().cpu().numpy())
        return np.stack(feats)

    @torch.inference_mode()
    def observe(self, x, fps):
        if len(x) != 17:
            raise ValueError("observe() accepts exactly 17 frames")
        # Left padding keeps the last two six-frame bins on the target cadence.
        out = {"a": self.visual_bins(np.concatenate([x[:1], x]))}
        video = square(x, self.b_edge)
        args = {"fps": fps}
        if self.q3:
            from transformers.video_utils import VideoMetadata
            args = {"video_metadata": [VideoMetadata(total_num_frames=17, fps=fps,
                                                       frames_indices=list(range(17)))]}
        suffix, lengths = None, {}
        for name, prompt in self.prompts.items():
            messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch = self.processor(text=[text], videos=[video], do_sample_frames=False,
                                   do_resize=False, return_tensors="pt", **args)
            ids = batch.input_ids[0]
            lengths[name] = int(len(ids))
            vid = self.teacher.config.video_token_id
            if int(batch.video_grid_thw[0, 0]) != 9 or not (ids == vid).any() or (ids[-4:] == vid).any():
                raise ValueError("unexpected video sampling or missing post-video query")
            if suffix is not None and not torch.equal(ids[-4:], suffix):
                raise ValueError("query suffix differs")
            suffix = ids[-4:].clone()
            # Base model only. No LM head, generated answer, or cached K/V.
            batch = batch.to(self.teacher.device)
            z = self.teacher(**batch, return_dict=True, use_cache=False).last_hidden_state
            out[name] = z[0, -1].float().cpu().numpy()
        if len(set(lengths.values())) != 1:
            raise ValueError(f"prompt lengths differ: {lengths}")
        self.lengths = lengths
        return out

    def target(self, y):
        if len(y) != 90:
            raise ValueError("expected 90 future frames")
        return self.visual_bins(y)


def build(rows, enc, out, meta):
    report = out.with_suffix(".json")
    if out.suffix != ".npz" or out.exists() or report.exists():
        raise ValueError("choose a new .npz output path")
    data = {k: np.array([r[k] for r in rows], dtype=str) for k in KEYS}
    records, seen, fingerprints = [], {}, {}
    for r in rows:
        source = r["path"]
        if source not in fingerprints:
            fingerprints[source] = sha(source)
        digest = fingerprints[source]
        if r.get("sha256") and r["sha256"] != digest:
            raise ValueError("source hash mismatch")
        x, y = frames(r)
        prefix = hashlib.sha256(x.tobytes()).hexdigest()
        for k in (digest, prefix):
            if seen.setdefault(k, r["split"]) != r["split"]:
                raise ValueError("identical source or prefix in train and test")
        result = enc.observe(x, float(r["fps"]))
        result["c"] = enc.target(y)
        if any(f.dtype != np.float32 or not np.isfinite(f).all() for f in result.values()):
            raise ValueError(f'{r["id"]}: invalid feature')
        for key, f in result.items():
            data.setdefault(key, []).append(f)
        records.append(dict(id=r["id"], source_sha256=digest, prefix_sha256=prefix,
                            start=int(r["start"]), fps=float(r["fps"]), tokens=enc.lengths))
    with out.open("xb") as f:
        np.savez(f, **data)
    with report.open("x") as f:
        json.dump(dict(meta=meta, prompts=enc.prompts, records=records, cache_sha256=sha(out)), f, indent=2)


def load_weights(visual, teacher, processor_dir, device):
    from transformers import (AutoConfig, AutoProcessor, Qwen2_5_VLModel,
                              Qwen3VLModel, VJEPA2Model)
    kwargs = dict(local_files_only=True, trust_remote_code=False)
    # Some 2.5-VL configs forward instance.model_type to the nested text config.
    family = type(AutoConfig.from_pretrained(teacher, **kwargs)).model_type
    cls = {"qwen3_vl": Qwen3VLModel, "qwen2_5_vl": Qwen2_5_VLModel}.get(family)
    if cls is None:
        raise ValueError(f"need Qwen3-VL or Qwen2.5-VL with the vision tower, got {family}")
    proc = AutoProcessor.from_pretrained(processor_dir, **kwargs)
    dtype = torch.bfloat16 if str(device).startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32

    def read(model, folder):
        model, info = model.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                            dtype=dtype, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"incomplete checkpoint: {model.__class__.__name__} {str(info)[:300]}")
        return model.to(device)
    return read(VJEPA2Model, visual), read(cls, teacher), proc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--visual", type=Path, required=True)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--processor", type=Path)
    p.add_argument("--template", type=int, choices=(0, 1), default=0)
    p.add_argument("--grid", type=int, choices=(1, 2), default=1)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    import transformers
    rows = manifest(args.manifest)
    proc = args.processor or args.teacher
    models = load_weights(args.visual, args.teacher, proc, args.device)
    encoder = FrozenABC(*models, template=args.template, grid=args.grid)
    versions = {k: {f.name: sha(f) for f in folder.iterdir()
                    if f.suffix in (".json", ".safetensors", ".jinja", ".txt") and f.is_file()}
                for k, folder in (("visual", args.visual), ("teacher", args.teacher), ("processor", proc))}
    build(rows, encoder, args.output,
          dict(manifest=sha(args.manifest), code=sha(__file__), torch=torch.__version__,
               transformers=transformers.__version__, models=versions, device=args.device,
               dtype=str(encoder.teacher.dtype), template=args.template, grid=args.grid))


if __name__ == "__main__":
    main()

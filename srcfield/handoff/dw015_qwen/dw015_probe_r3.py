"""DW-015 PROBE r3 (= dw015_probe.py + torch.no_grad on the H3 ref2va wrapper call, which failed in job 1837345) (session 1, 2026-12-24): forward-only check of MiniMax-H3's own Qwen3-VL conditioner on real 17-frame
WISA training-candidate prefixes, plus V-JEPA 2 ViT-g/384 A/C segment encoding.  No training, no generation, no download.

Writes only runs/dw015_qwen/<job>/ (output cap DW015_OUT_CAP, default 30 MB).  Clip identities stay in
PRIVATE_clip_map.json (never packaged); everything else uses anonymous ids c01..cNN.
Every branch is wrapped: a failure is recorded with its traceback and the remaining checks continue.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import torch

T_START = time.time()
DW = os.environ["DW015_ROOT"]
H3 = os.path.join(DW, "models/MiniMaxAI__MiniMax-H3")
TE = os.path.join(H3, "text_encoder")
PROC = os.path.join(H3, "processor")
TOK = os.path.join(H3, "tokenizer")
VJ = os.path.join(DW, "models/facebook__vjepa2-vitg-fpc64-384")
ELIG = os.path.join(DW, "runs/mix21/eligible_export/wisa_20261221_120653/ELIGIBLE_wisa.jsonl")
JOB = os.environ.get("SLURM_JOB_ID", "nojob")
OUT = os.path.join(DW, "runs/dw015_qwen", f"job_{JOB}")
N_CLIPS = int(os.environ.get("DW015_N_CLIPS", "4"))
OUT_CAP = int(os.environ.get("DW015_OUT_CAP", str(30_000_000)))
PREFIX, FUTURE, SEG = 17, 90, 6
INSTR = {
    "scene": "Predict what happens next using scene context. Focus on the likely outcome.",
    "motion": "Predict what happens next using object motion. Focus on the likely outcome.",
    "phys": "Predict what happens next using physical interactions. Focus on the likely outcome.",
}
REPORT: dict = {"job": JOB, "branches": {}, "errors": {}}
VEC: dict = {}      # name -> float32 vector (hidden states / pooled features)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T_START:7.1f}s]", *a, flush=True)


def gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def sha_file(p, limit=None):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def branch(name):
    def deco(fn):
        def wrapped(*a, **k):
            log(f"=== branch {name} start")
            t = time.time()
            try:
                r = fn(*a, **k)
                REPORT["branches"][name] = {"ok": True, "sec": round(time.time() - t, 2)}
                log(f"=== branch {name} OK {time.time() - t:.1f}s")
                return r
            except Exception as e:  # keep going with the other checks
                REPORT["branches"][name] = {"ok": False, "sec": round(time.time() - t, 2), "error": repr(e)}
                REPORT["errors"][name] = traceback.format_exc()
                log(f"=== branch {name} FAILED: {e!r}")
                traceback.print_exc()
                return None
        return wrapped
    return deco


def cmp(x, y):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    d = x - y
    nx = float(np.linalg.norm(x))
    return {"l2": float(np.linalg.norm(d)), "rel_l2": float(np.linalg.norm(d) / max(nx, 1e-12)),
            "max_abs": float(np.abs(d).max()), "cos": float(x @ y / max(nx * np.linalg.norm(y), 1e-12)),
            "bitwise_equal": bool(np.array_equal(x, y))}


# ---------------------------------------------------------------------------------------------------- clips
def decode(path):
    import av
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else None
        fr = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    return np.stack(fr), fps


@branch("clips")
def pick_clips():
    rows = [json.loads(l) for l in open(ELIG)]
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
    chosen, private, skipped = [], [], []
    for r in rows:
        if len(chosen) >= N_CLIPS:
            break
        p = os.path.join(DW, r["clip"])
        if not os.path.isfile(p):
            skipped.append("missing")
            continue
        if sha_file(p) != r["clip_sha256"]:
            skipped.append("sha_mismatch")
            continue
        t = time.time()
        fr, fps = decode(p)
        dt = time.time() - t
        if fr.shape[0] < PREFIX + FUTURE:
            skipped.append(f"frames_{fr.shape[0]}")
            continue
        anon = f"c{len(chosen) + 1:02d}"
        chosen.append({"anon": anon, "frames": fr[:PREFIX + FUTURE], "fps": fps, "n_frames_file": int(fr.shape[0]),
                       "hw": list(fr.shape[1:3]), "decode_sec": round(dt, 3)})
        private.append({"anon": anon, "id": r["id"], "key": r["key"], "clip": r["clip"],
                        "clip_sha256": r["clip_sha256"]})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "PRIVATE_clip_map.json"), "w") as f:
        json.dump(private, f, indent=1)
    REPORT["clips"] = {"source": "mix21 ELIGIBLE_wisa (training-side eligible list), order sha256(id)",
                       "skipped": skipped,
                       "clips": [{k: v for k, v in c.items() if k != "frames"} for c in chosen]}
    for c in chosen:
        log(f"clip {c['anon']}: frames in file {c['n_frames_file']} fps {c['fps']} hw {c['hw']}")
    if len(chosen) < 2:
        raise RuntimeError(f"only {len(chosen)} usable clips")
    return chosen


# ---------------------------------------------------------------------------------------------------- Qwen3-VL load
@branch("qwen_load")
def load_qwen():
    from safetensors import safe_open
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    model, info = Qwen3VLForConditionalGeneration.from_pretrained(
        TE, dtype=torch.bfloat16, device_map="cuda", output_loading_info=True)
    model.eval()
    sync()
    t_load = time.time() - t
    proc = AutoProcessor.from_pretrained(PROC)
    idx = json.load(open(os.path.join(TE, "model.safetensors.index.json")))["weight_map"]
    vis_keys = sorted(k for k in idx if ".visual." in k or k.startswith("visual.") or k.startswith("model.visual."))
    params = dict(model.named_parameters())
    vis_params = [n for n in params if "visual" in n]
    # direct byte check of chosen tensors against the safetensors shards
    probe = [vis_keys[0], vis_keys[len(vis_keys) // 2], vis_keys[-1]]
    lm = [k for k in idx if "language_model.layers.63." in k][:1] + [k for k in idx if "language_model.layers.0." in k][:1]
    checks = []
    for k in probe + lm:
        with safe_open(os.path.join(TE, idx[k]), framework="pt") as f:
            ft = f.get_tensor(k)
        cands = [n for n in params if n == k or n.endswith(k.split("model.", 1)[-1])]
        mp = params[cands[0]].detach().to("cpu") if cands else None
        checks.append({"file_key": k, "model_param": cands[0] if cands else None,
                       "shape": list(ft.shape), "equal": bool(mp is not None and torch.equal(mp, ft.to(mp.dtype))),
                       "file_dtype": str(ft.dtype)})
    ev = {"load_sec": round(t_load, 1), "peak_gib_after_load": round(gib(), 2),
          "class": type(model).__name__, "processor_class": type(proc).__name__,
          "video_processor_class": type(proc.video_processor).__name__,
          "missing_keys": list(info.get("missing_keys", [])), "unexpected_keys": list(info.get("unexpected_keys", [])),
          "mismatched_keys": [list(map(str, m)) for m in info.get("mismatched_keys", [])],
          "error_msgs": list(map(str, info.get("error_msgs", []))),
          "n_index_keys": len(idx), "n_visual_index_keys": len(vis_keys), "n_visual_params_in_model": len(vis_params),
          "n_visual_param_elems": int(sum(params[n].numel() for n in vis_params)),
          "tensor_byte_checks": checks,
          "config": {"text_layers": model.config.text_config.num_hidden_layers,
                     "hidden": model.config.text_config.hidden_size,
                     "vision_depth": getattr(model.config.vision_config, "depth", None)},
          "video_processor": {k: getattr(proc.video_processor, k, None) for k in
                              ("patch_size", "temporal_patch_size", "merge_size", "size", "fps", "do_sample_frames",
                               "min_frames", "max_frames")},
          "sha256": {"processor/chat_template.json": sha_file(os.path.join(PROC, "chat_template.json")),
                     "text_encoder/chat_template.json": sha_file(os.path.join(TE, "chat_template.json")),
                     "processor/video_preprocessor_config.json": sha_file(os.path.join(PROC, "video_preprocessor_config.json")),
                     "text_encoder/model.safetensors.index.json": sha_file(os.path.join(TE, "model.safetensors.index.json")),
                     "text_encoder/config.json": sha_file(os.path.join(TE, "config.json"))}}
    ev["vision_weights_loaded"] = (not [k for k in ev["missing_keys"] if "visual" in k]
                                   and all(c["equal"] for c in checks) and len(vis_params) > 0)
    REPORT["qwen_loading"] = ev
    log(f"qwen loaded {t_load:.1f}s peak {gib():.1f} GiB; missing {len(ev['missing_keys'])} unexpected "
        f"{len(ev['unexpected_keys'])}; visual params {len(vis_params)}; byte checks "
        f"{[c['equal'] for c in checks]}")
    return model, proc


# ---------------------------------------------------------------------------------------------------- direct path
class Taps:
    def __init__(self, model):
        self.visual_calls = 0
        self.visual_out = None
        self.pre_norm = None
        lm = model.model.language_model
        self.h1 = model.model.visual.register_forward_hook(self._vis)
        self.h2 = lm.layers[-1].register_forward_hook(self._last)

    def _vis(self, m, i, o):
        self.visual_calls += 1
        x = o[0] if isinstance(o, (tuple, list)) else getattr(o, "last_hidden_state", o)
        self.visual_out = list(x.shape) if hasattr(x, "shape") else str(type(o))

    def _last(self, m, i, o):
        self.pre_norm = (o[0] if isinstance(o, (tuple, list)) else o).detach()

    def reset(self):
        self.visual_calls, self.visual_out, self.pre_norm = 0, None, None


def video_metadata(n, fps):
    try:
        from transformers.video_utils import VideoMetadata
        return VideoMetadata(total_num_frames=n, fps=fps, frames_indices=list(range(n)))
    except Exception:
        return {"total_num_frames": n, "fps": fps, "frames_indices": list(range(n))}


def direct_forward(model, proc, taps, instr, frames=None, image=None, fps=24.0):
    content = []
    if frames is not None:
        content.append({"type": "video"})
    if image is not None:
        content.append({"type": "image"})
    content.append({"type": "text", "text": instr})
    text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                    add_generation_prompt=True)
    kw = {}
    if frames is not None:
        kw.update(videos=[np.ascontiguousarray(frames)], video_metadata=[video_metadata(len(frames), fps)],
                  do_sample_frames=False)
    if image is not None:
        from PIL import Image
        kw.update(images=[Image.fromarray(image)])
    meta_mode = "video_metadata"
    try:
        inputs = proc(text=[text], return_tensors="pt", **kw)
    except TypeError:
        if "video_metadata" not in kw:
            raise
        kw.pop("video_metadata")
        meta_mode = "no_metadata_fallback"
        inputs = proc(text=[text], return_tensors="pt", **kw)
    sig = set(inspect.signature(model.model.forward).parameters)
    feed = {k: (v.to("cuda", torch.bfloat16) if k.startswith("pixel_") else v.to("cuda"))
            for k, v in inputs.items() if k in sig}
    taps.reset()
    with torch.no_grad():
        out = model.model(**feed, output_hidden_states=True, use_cache=False)
    ids = inputs["input_ids"][0]
    pos = ids.shape[0] - 1
    vid_id = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    img_id = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    dec = proc.tokenizer.decode(ids)
    hs = out.hidden_states
    rec = {"n_tokens": int(ids.shape[0]), "n_video_tokens": int((ids == vid_id).sum()),
           "n_image_tokens": int((ids == img_id).sum()), "read_pos": int(pos),
           "tail_tokens": proc.tokenizer.convert_ids_to_tokens(ids[-6:].tolist()),
           "timestamps": re.findall(r"<[0-9.]+ seconds>", dec),
           "video_grid_thw": inputs["video_grid_thw"].tolist() if "video_grid_thw" in inputs else None,
           "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
           "pixel_values_videos_shape": list(inputs["pixel_values_videos"].shape) if "pixel_values_videos" in inputs else None,
           "visual_calls": taps.visual_calls, "visual_out": taps.visual_out,
           "n_hidden_states": len(hs), "hidden_shape": list(out.last_hidden_state.shape),
           "fed_keys": sorted(feed), "metadata_mode": meta_mode if frames is not None else None}
    v_post = out.last_hidden_state[0, pos].float().cpu().numpy()
    v_pre = taps.pre_norm[0, pos].float().cpu().numpy()
    v_l50 = hs[50][0, pos].float().cpu().numpy()
    rec["hs_last_equals_post_norm"] = bool(torch.equal(hs[-1], out.last_hidden_state))
    rec["finite"] = bool(np.isfinite(v_post).all() and np.isfinite(v_pre).all() and np.isfinite(v_l50).all())
    rec["norm_post"] = float(np.linalg.norm(v_post))
    if frames is not None:
        g = rec["video_grid_thw"][0]
        rec["video_tokens_match_grid"] = rec["n_video_tokens"] == g[0] * g[1] * g[2] // 4
    return rec, {"post": v_post, "pre": v_pre, "l50": v_l50}, text


@branch("qwen_direct")
def qwen_direct(model, proc, clips):
    taps = Taps(model)
    recs = {}

    def run(name, instr_key, **kw):
        sync()
        t = time.time()
        rec, v, text = direct_forward(model, proc, taps, INSTR[instr_key], **kw)
        sync()
        rec["sec"] = round(time.time() - t, 3)
        recs[name] = rec
        for layer, x in v.items():
            VEC[f"qwen|{name}|{layer}"] = x
        return rec, text

    torch.cuda.reset_peak_memory_stats()
    # instruction token lengths
    REPORT["instructions"] = {k: {"text": s, "n_tokens": len(proc.tokenizer(s, add_special_tokens=False)["input_ids"])}
                              for k, s in INSTR.items()}
    first = True
    for c in clips:
        pre = c["frames"][:PREFIX]
        fps = c["fps"] or 24.0
        for ik in INSTR:
            rec, text = run(f"{c['anon']}|{ik}|real", ik, frames=pre, fps=fps)
            if first:
                REPORT["chat_text_example"] = text.replace("<|video_pad|>" * 1, "<|video_pad|>")
                REPORT["first_forward_sec_incl_warmup"] = rec["sec"]
                first = False
            run(f"{c['anon']}|{ik}|repeat", ik, frames=pre, fps=fps)
            run(f"{c['anon']}|{ik}|reversed", ik, frames=pre[::-1].copy(), fps=fps)
            run(f"{c['anon']}|{ik}|static_f0", ik, frames=np.repeat(pre[:1], PREFIX, 0), fps=fps)
            run(f"{c['anon']}|{ik}|image_f16", ik, image=pre[-1])
        log(f"direct {c['anon']} done; peak {gib():.1f} GiB")
    for ik in INSTR:
        run(f"none|{ik}|text_only", ik)
    # fixed prefix, swapped future: the feature path takes a full 107-frame clip and must slice frames 0..16 only
    a, b = clips[0], clips[1]
    swapped = np.concatenate([a["frames"][:PREFIX], b["frames"][PREFIX:PREFIX + FUTURE]])
    for ik in INSTR:
        run(f"{a['anon']}|{ik}|future_swapped", ik, frames=swapped[:PREFIX], fps=a["fps"] or 24.0)
    REPORT["qwen_direct"] = recs
    REPORT["qwen_direct_peak_gib"] = round(gib(), 2)
    taps.h1.remove()
    taps.h2.remove()


# ---------------------------------------------------------------------------------------------------- H3 wrappers
@branch("h3_wrapper")
def h3_wrapper(model, proc, clips):
    from transformers import AutoTokenizer
    from diffusers.modular_pipelines.minimax_h3 import encoders as E
    from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3VideoReference
    tok = AutoTokenizer.from_pretrained(TOK)
    def names(cls):
        try:
            return [p.name for p in cls().inputs]
        except Exception as e:
            return f"unavailable: {e!r}"
    out = {"t2va_inputs": names(E.MiniMaxH3TextEncoderStep), "fl2va_inputs": names(E.MiniMaxH3FL2VATextEncoderStep),
           "ref2va_inputs": names(E.MiniMaxH3Ref2VATextEncoderStep),
           "encoders_py_sha256": sha_file(E.__file__), "runs": {}}
    step = E.MiniMaxH3Ref2VATextEncoderStep()  # default video_sample_fps = 2.0

    @torch.no_grad()  # r3: the wrapper's __call__ is @torch.no_grad(); calling its helpers directly needs the same
    def enc(name, frames, instr):
        ref = MiniMaxH3VideoReference(frames=np.ascontiguousarray(frames), fps=24.0)
        stride = 24.0 / step.video_sample_fps
        idx, cur = [], 0.0
        while round(cur) < frames.shape[0]:
            if not idx or round(cur) > idx[-1]:
                idx.append(round(cur))
            cur += stride
        sync()
        t = time.time()
        vis, ic, vc, vt = step._gather_vision_features(proc, [ref], 24.0)
        ids, tags = step._build_presentation(tok, instr, [ref], ic, vc, vt)
        emb = E.get_qwen3vl_prompt_embeds(model, proc, ids, vis, text_encoder_layer=50, device=torch.device("cuda"),
                                          dtype=torch.float32)
        sync()
        v = emb[0, -1].cpu().numpy()
        VEC[f"wrap|{name}|l50_last"] = v
        out["runs"][name] = {"sampled_indices": idx, "video_grid_thw": vis["video_grid_thw"].tolist(),
                             "block_timestamps": vt, "n_tokens": len(ids), "n_video_tokens": int(sum(1 for i in ids if i == tok.convert_tokens_to_ids("<|video_pad|>"))),
                             "embeds_shape": list(emb.shape), "finite": bool(torch.isfinite(emb).all()),
                             "read": "hidden_states[50], last token (no chat template, no assistant turn)",
                             "sec": round(time.time() - t, 3)}

    ik = "phys"
    for c in clips[:2]:
        pre = c["frames"][:PREFIX]
        enc(f"{c['anon']}|{ik}|real", pre, INSTR[ik])
        alt = pre.copy()
        keep = set(out["runs"][f"{c['anon']}|{ik}|real"]["sampled_indices"])
        for j in range(PREFIX):
            if j not in keep:
                alt[j] = 255 - alt[j]   # change only frames the 2 fps reader should skip
        enc(f"{c['anon']}|{ik}|unsampled_frames_inverted", alt, INSTR[ik])
    REPORT["h3_wrapper"] = out


# ---------------------------------------------------------------------------------------------------- V-JEPA 2
@branch("vjepa")
def vjepa(clips):
    from transformers import AutoVideoProcessor, VJEPA2Model
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    vm, info = VJEPA2Model.from_pretrained(VJ, dtype=torch.bfloat16, output_loading_info=True)
    vm = vm.to("cuda").eval()
    vp = AutoVideoProcessor.from_pretrained(VJ)
    sync()
    rep = {"load_sec": round(time.time() - t, 1), "dtype": "bfloat16",
           "missing_keys": list(info.get("missing_keys", [])), "unexpected_keys": list(info.get("unexpected_keys", [])),
           "n_params": int(sum(p.numel() for p in vm.parameters())),
           "config_sha256": sha_file(os.path.join(VJ, "config.json")),
           "processor_class": type(vp).__name__, "clips": {}}

    def encode(frames):
        x = vp(videos=[np.ascontiguousarray(frames)], return_tensors="pt")["pixel_values_videos"]
        x = x.to("cuda", torch.bfloat16)
        with torch.no_grad():
            h = vm(pixel_values_videos=x, skip_predictor=True).last_hidden_state[0].float()
        return h, list(x.shape)

    def segments(frames):
        T = frames.shape[0]
        h, xs = encode(frames)
        tt = T // 2
        sp = h.shape[0] // tt
        hh = h.view(tt, sp, -1)
        per = SEG // 2
        seg = hh.view(tt // per, per * sp, -1).mean(1).cpu().numpy()
        return seg, {"input_shape": xs, "tokens": list(h.shape), "spatial_tokens_per_t": sp,
                     "finite": bool(torch.isfinite(h).all())}

    def segments_independent(frames):
        segs = []
        for s in range(0, frames.shape[0], SEG):
            h, _ = encode(frames[s:s + SEG])
            segs.append(h.mean(0).cpu().numpy())
        return np.stack(segs)

    times = []
    for n, c in enumerate(clips):
        fr = c["frames"]
        a_in = np.concatenate([fr[:1], fr[:PREFIX]])          # left-copy frame 0 -> 18 frames -> 3 segments
        c_in = fr[PREFIX:PREFIX + FUTURE]                       # 90 future frames -> 15 segments
        sync()
        t = time.time()
        A, ia = segments(a_in)
        C, ic = segments(c_in)
        sync()
        dt = time.time() - t
        times.append(dt)
        A_ind = segments_independent(a_in)
        C_ind = segments_independent(c_in)
        VEC[f"vjepa|{c['anon']}|A"] = A
        VEC[f"vjepa|{c['anon']}|C"] = C
        VEC[f"vjepa|{c['anon']}|A_independent"] = A_ind
        VEC[f"vjepa|{c['anon']}|C_independent"] = C_ind
        rep["clips"][c["anon"]] = {"A_shape": list(A.shape), "C_shape": list(C.shape), "A_info": ia, "C_info": ic,
                                   "sec_A_plus_C": round(dt, 3),
                                   "A_vs_independent_cos": [float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
                                                            for x, y in zip(A, A_ind)],
                                   "C_vs_independent_cos_first3": [float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))
                                                                   for x, y in zip(C[:3], C_ind[:3])]}
        log(f"vjepa {c['anon']}: A {A.shape} C {C.shape} {dt:.2f}s peak {gib():.1f} GiB")
    a, b = clips[0], clips[1]
    sw = np.concatenate([a["frames"][:PREFIX], b["frames"][PREFIX:PREFIX + FUTURE]])
    A2, _ = segments(np.concatenate([sw[:1], sw[:PREFIX]]))
    C2, _ = segments(sw[PREFIX:PREFIX + FUTURE])
    rep["future_swap"] = {"A_bitwise_equal": bool(np.array_equal(A2, VEC[f"vjepa|{a['anon']}|A"])),
                          "C_equal_to_donor_C": bool(np.array_equal(C2, VEC[f"vjepa|{b['anon']}|C"])),
                          "C_vs_original_rel_l2": cmp(VEC[f"vjepa|{a['anon']}|C"].ravel(), C2.ravel())["rel_l2"]}
    rep["peak_gib"] = round(gib(), 2)
    rep["warm_sec_A_plus_C"] = times[1:] if len(times) > 1 else times
    REPORT["vjepa"] = rep
    return vm


# ---------------------------------------------------------------------------------------------------- comparisons
def comparisons(clips):
    rows = []
    q = lambda n, layer="post": VEC.get(f"qwen|{n}|{layer}")
    for layer in ("post", "pre", "l50"):
        for c in clips:
            for ik in INSTR:
                base = q(f"{c['anon']}|{ik}|real", layer)
                if base is None:
                    continue
                for cond in ("repeat", "reversed", "static_f0", "image_f16", "future_swapped"):
                    o = q(f"{c['anon']}|{ik}|{cond}", layer)
                    if o is not None:
                        rows.append({"layer": layer, "clip": c["anon"], "instr": ik, "compare": f"real_vs_{cond}",
                                     **cmp(base, o)})
                o = q(f"none|{ik}|text_only", layer)
                if o is not None:
                    rows.append({"layer": layer, "clip": c["anon"], "instr": ik, "compare": "real_vs_text_only",
                                 **cmp(base, o)})
                for d in clips:
                    if d["anon"] > c["anon"]:
                        o = q(f"{d['anon']}|{ik}|real", layer)
                        if o is not None:
                            rows.append({"layer": layer, "clip": f"{c['anon']}~{d['anon']}", "instr": ik,
                                         "compare": "video_A_vs_video_B", **cmp(base, o)})
                for jk in INSTR:
                    if jk > ik:
                        o = q(f"{c['anon']}|{jk}|real", layer)
                        if o is not None:
                            rows.append({"layer": layer, "clip": c["anon"], "instr": f"{ik}~{jk}",
                                         "compare": "instr_A_vs_instr_B", **cmp(base, o)})
    for c in clips[:2]:
        x, y = VEC.get(f"wrap|{c['anon']}|phys|real|l50_last"), VEC.get(f"wrap|{c['anon']}|phys|unsampled_frames_inverted|l50_last")
        if x is not None and y is not None:
            rows.append({"layer": "wrap_l50_last", "clip": c["anon"], "instr": "phys",
                         "compare": "wrapper_real_vs_unsampled_frames_inverted", **cmp(x, y)})
    x, y = VEC.get(f"wrap|{clips[0]['anon']}|phys|real|l50_last"), VEC.get(f"wrap|{clips[1]['anon']}|phys|real|l50_last")
    if x is not None and y is not None:
        rows.append({"layer": "wrap_l50_last", "clip": f"{clips[0]['anon']}~{clips[1]['anon']}", "instr": "phys",
                     "compare": "wrapper_video_A_vs_video_B", **cmp(x, y)})
    return rows


# ---------------------------------------------------------------------------------------------------- timing
@branch("timing")
def timing(model, proc, vm, clips):
    taps = Taps(model)
    per = []
    for c in clips:
        pre = c["frames"][:PREFIX]
        sync()
        t = time.time()
        for ik in INSTR:
            direct_forward(model, proc, taps, INSTR[ik], frames=pre, fps=c["fps"] or 24.0)
        sync()
        tq = time.time() - t
        per.append({"clip": c["anon"], "qwen_3instr_sec": round(tq, 3), "decode_sec": c["decode_sec"]})
    taps.h1.remove()
    taps.h2.remove()
    vj = REPORT.get("vjepa", {}).get("warm_sec_A_plus_C", [])
    q = float(np.mean([p["qwen_3instr_sec"] for p in per]))
    v = float(np.mean(vj)) if vj else float("nan")
    d = float(np.mean([c["decode_sec"] for c in clips]))
    cold = REPORT.get("qwen_loading", {}).get("load_sec", 0) + REPORT.get("vjepa", {}).get("load_sec", 0)
    per_clip = q + (v if v == v else 0) + d
    REPORT["timing"] = {"per_clip_warm": per, "mean_qwen_3instr_sec": q, "mean_vjepa_A_C_sec": v,
                        "mean_decode_sec": d, "cold_start_load_sec": cold, "per_clip_total_sec": per_clip,
                        "eta_sec": {str(n): round(cold + n * per_clip, 1) for n in (64, 192, 320)},
                        "eta_note": "one GPU, serial, one process: cold load + N x (decode + 3 Qwen forwards + V-JEPA A+C)"}
    log(f"timing: qwen 3 instr {q:.2f}s, vjepa {v:.2f}s, decode {d:.2f}s per clip; ETA "
        f"{REPORT['timing']['eta_sec']}")


def write_outputs(clips):
    rows = comparisons(clips) if clips else []
    REPORT["comparisons"] = rows
    REPORT["total_sec"] = round(time.time() - T_START, 1)
    REPORT["peak_gib_overall"] = round(gib(), 2)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "vectors.npz"), **{k.replace("|", "__"): np.asarray(v, np.float32) for k, v in VEC.items()})
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump(REPORT, f, indent=1, default=str)
    import csv
    if rows:
        with open(os.path.join(OUT, "comparisons.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    tot = sum(os.path.getsize(os.path.join(OUT, x)) for x in os.listdir(OUT))
    log(f"outputs {tot} bytes in {OUT}")
    if tot > OUT_CAP:
        log(f"OUTPUT_CAP_EXCEEDED {tot} > {OUT_CAP}")
        return 5
    return 0


def main():
    log(f"DW015 start job {JOB}; torch {torch.__version__}; cuda {torch.cuda.is_available()} "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
    import transformers, diffusers
    REPORT["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                          "transformers": transformers.__version__, "diffusers": diffusers.__version__,
                          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    torch.backends.cuda.matmul.allow_tf32 = False
    clips = pick_clips() or []
    model_proc = load_qwen()
    if model_proc and clips:
        model, proc = model_proc
        qwen_direct(model, proc, clips)
        h3_wrapper(model, proc, clips)
    vm = vjepa(clips) if clips else None
    if model_proc and clips:
        timing(model_proc[0], model_proc[1], vm, clips)
    rc = write_outputs(clips)
    failed = [k for k, v in REPORT["branches"].items() if not v["ok"]]
    log(f"DW015 end rc {rc}; failed branches {failed}")
    return rc if rc else (4 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())

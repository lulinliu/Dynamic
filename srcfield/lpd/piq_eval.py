#!/usr/bin/env python3
"""piq_eval.py -- Physics-IQ Verified as a VIDEO evaluation of the LPD rig (user 2026-12-07: "不只是 metrics 还有 visual；可以使用 Physics IQ verified 去 eval").

What is scored: the 198 take-1 views (66 scenarios x 3 views). The rig (h3rig.Rig: 384 x 672, 17 context frames + 90 generated, the
empty-prompt layout every LPD arm was trained in) continues the clip whose frame 16 is the benchmark's switch frame; the generated frames
are mapped to the benchmark's layout (16 FPS, frame k at t = k / 16 s after the switch frame, 324 x 576, H.264 crf 12: the mapping of
h3eval_ctx/protocol.py) and scored with the benchmark's own four metrics and its Verified formula.

  time base  p24: data/physiq/clips (24 fps, clip frame k = the 30 fps source frame nearest to 89 / 30 + (k - 16) / 24 s: the form of the
                  NVIDIA clips the LoRAs were trained on). 90 generated frames = 3.75 s -> protocol frames k = 1..60.
             nat: data/physiq/nat/clips (107 CONSECUTIVE 30 fps source frames; the clips the real-video state model sees). 90 frames = 3.0 s
                  -> k = 1..48.
  metrics    ported line by line from the benchmark (data/physiq/physics-IQ-benchmark/physiq/calculate_and_write_metrics_to_csv.py,
             binary_mask_generator.py, calculate_iq_score_stable.py; the env has no pandas, so the module itself cannot be imported):
             masks of the generated video = running-average background subtraction on the encoded protocol video (threshold 10, 5 x 5 open /
             close, written with mp4v and read back, as the benchmark does); real masks = the benchmark's video-masks; everything at a quarter
             of the real video's size. Per view: spatial IoU, weighted spatial IoU, spatiotemporal IoU (mean over frames), MSE (mean over
             frames), each against take-1, and the same four between take-1 and take-2 (the physical variance).
             score = mean of clip(IoU / variance, 0, 1) x 3 and clip(variance_mse / mse, 0, 1); x 100; mean over the 198 views
             (= h3eval_ctx/p1eval_piqscore.py, the number 49.92 of the base H3 in h3eval-v1).
  DEVIATIONS from the official protocol / h3eval-v1 (so the numbers are comparable between LPD arms, NOT with 49.92):
             only the first 60 (p24) or 48 (nat) of the 80 protocol frames exist; ALL terms, the physical variance included, are computed on
             that horizon. 384 x 672 instead of 512 x 896. No text prompt and no keyframe (the rig's empty-prompt t2va layout). p24 context:
             nearest source frame, INTER_AREA, crf 10 clip instead of the linear-blend 24 fps frames.
  references (mode ref, the same measurement): real2 = the real take-2 video as 'generated' (what a second real run of the experiment scores),
             vae = the rig's VAE round trip of the real take-1 clip (the ceiling of the rig), static = the switch frame repeated (nothing moves).

Modes
  sample --name RUN --time p24|nat [--lora CKPT | --carry CKPT [--fields NPZ] [--state true|none|x0]] [--shard i/n] [--limit K] [--steps 30]
         -> runs/lpd-piq/RUN/{samples.s<i>of<n>.npy (rows of the shard: 32 x 252 x 96 float32), rec.s<i>of<n>.jsonl (one line per view)}
         --lora: a lora_render.py checkpoint of arm ctrl.  --carry: a dit_carry.py checkpoint + an npz with one token field per stem
         ('<stem>': (90, 252, 2) float32 tokens, '<stem>__valid': (90, 252) bool, '__fps__'; lpd/piq_fields.py writes the tracked = oracle
         field; a real-video state model can write the same form). --state none: the carrier LoRA without carriers, x0: the tokens told to stay.
         The time bases of the clips, the fields and the set the carrier LoRA was trained on must be the same (asserted).
  ref    --name RUN --time p24|nat [--limit K]      -> runs/lpd-piq/RUN/rec.<arm>.jsonl for arm in real2 / vae / static
  viz    --name OUT --time p24|nat --runs RUN=label[,RUN=label...] [--nviz 8]
         -> runs/lpd-piq/OUT/{<sid>_<scenario>.mp4 (real | arms, 24 fps), <sid>_<scenario>.jpg (rows = real + arms, columns = frames 16 / 40 / 64 / 88 / 106)}
Aggregation: lpd/piq_agg.py (standard library)."""
import os, sys, csv, json, glob, time, math, shutil, argparse, tempfile
import numpy as np, torch, cv2, av
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, cache_lat as CL
from h3rig import NC, NL, P, NF, H, W, log
sys.path.insert(0, CL.R + '/h3eval_ctx'); import protocol as PR
DW = H3.DW; PQ = DW + '/data/physiq'; VER = PQ + '/physics-IQ-benchmark-verified'; DESC = PQ + '/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv'
OUT = DW + '/runs/lpd-piq'; TIME = dict(p24=(PQ + '/clips', 24.0), nat=(PQ + '/nat/clips', 30.0)); EPS = 1e-8; KEYS = ('spatial', 'weighted_spatial', 'spatiotemporal', 'mse')


def items():
    out = []
    for r in csv.DictReader(open(DESC)):
        sid = int(r['scenario'][:4])
        if sid > 198: continue
        a = r['scenario'].split('_'); assert len(a) == 4 and a[2] == 'take-1', r['scenario']
        out.append(dict(sid=sid, view=a[1], scen=a[3], cat=r['category'], stem='piq_%04d_t1' % sid))
    assert len(out) == 198 and len({o['sid'] for o in out}) == 198, len(out); return out


def one(pat):
    f = sorted(glob.glob(pat)); assert len(f) == 1, (pat, f); return f[0]


def real_paths(it):
    v, s = it['view'], it['scen']
    return dict(v1=one('%s/split-videos/testing/16FPS/%04d_testing-videos_16FPS_%s_take-1_%s' % (VER, it['sid'], v, s)), v2=one('%s/split-videos/testing/16FPS/*_testing-videos_16FPS_%s_take-2_%s' % (VER, v, s)),
                m1=one('%s/video-masks/real/16FPS/%04d_video-masks_16FPS_%s_take-1_%s' % (VER, it['sid'], v, s)), m2=one('%s/video-masks/real/16FPS/*_video-masks_16FPS_%s_take-2_%s' % (VER, v, s)))


def read_clip(path):
    c = av.open(path); fr = np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)]); c.close(); assert fr.shape == (NF, H, W, 3), (path, fr.shape); return fr


# ---------------- the benchmark's layout
def proto_idx(fps):
    """native index of protocol frame k = 1.. (t = k / 16 s after the switch frame = clip frame 16), nearest native frame, while it exists"""
    idx = []
    for k in range(1, 81):
        x = k / 16.0 * fps + 16.0
        if x > NF - 1 + 0.5 + 1e-9: break
        idx.append(min(NF - 1, max(17, math.floor(x + 0.5 + 1e-9))))
    return idx


def to_proto(frames, fps):
    """(107, 384, 672, 3) uint8 native -> (n, 324, 576, 3) uint8 at 16 FPS: protocol.to_protocol's space rule for 'piq', on the frames that exist"""
    p = PR.PROTO['piq']; h0, w0 = PR.PIQ_ORIG_HW; hm, wm = frames.shape[1:3]; r = max(p['H'] / h0, p['W'] / w0) / max(hm / h0, wm / w0)
    x = PR._crop_or_pad(PR._resize(frames[proto_idx(fps)], (round(hm * r), round(wm * r))), p['H'], p['W'])
    return np.pad(x, ((0, 0), (p['pad_rows'], p['pad_rows']), (0, 0), (0, 0)), mode='edge')


# ---------------- the benchmark's measurement (ported)
def load_cv(path, n, size=None, norm=True):
    """the first n frames as cv2 decodes them (BGR), resized with cv2.resize (benchmark: load_and_resize_video)"""
    cap = cv2.VideoCapture(path); fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok: break
        if size: f = cv2.resize(f, size)
        fr.append(f.astype(np.float32) / 255.0 if norm else f)
    cap.release(); assert len(fr) == n, '%s has %d frames, %d are needed' % (path, len(fr), n); return np.stack(fr)


def gen_mask(in_path, out_path, thr=10):
    """benchmark: binary_mask_generator.generate_mask (the mask video is written with mp4v and read back, as there)"""
    cap = cv2.VideoCapture(in_path); assert cap.isOpened(), in_path; fps = round(cap.get(cv2.CAP_PROP_FPS)); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); w, h = w - w % 2, h - h % 2
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h), isColor=False); assert out.isOpened(), 'cv2 cannot write mp4v: %s' % out_path
    ok, prev = cap.read(); assert ok; g = cv2.GaussianBlur(cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY), (5, 5), 0); avg = g.astype('float'); out.write(np.zeros_like(g, dtype=np.uint8)); ker = np.ones((5, 5), np.uint8); n = 1
    while True:
        ok, f = cap.read()
        if not ok: break
        g = cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0); cv2.accumulateWeighted(g, avg, 0.3); d = cv2.absdiff(g, cv2.convertScaleAbs(avg))
        _, b = cv2.threshold(d, thr, 255, cv2.THRESH_BINARY); b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker); out.write(b); n += 1
    cap.release(); out.release(); return n


def st_iou(a, b):
    ax = tuple(range(1, a.ndim)); i = np.logical_and(a, b).sum(axis=ax); u = np.logical_or(a, b).sum(axis=ax); return np.where(u == 0, 1.0, i / np.maximum(u, 1))
def w_iou(a, b):
    i = np.minimum(a, b); u = np.maximum(a, b); v = u > 0; return 1.0 if v.sum() == 0 else float(i[v].sum() / u[v].sum())
def wmask(m): return np.sum(m, axis=0, dtype=np.uint16) / len(m)
def mse(a, b): return ((a - b) ** 2).mean(axis=(1, 2, 3))


class Scorer:
    """score(it, proto frames (n, 324, 576, 3) RGB uint8) -> dict: the raw metrics against take-1 / take-2, the physical variance, the four scores and their mean"""
    def __init__(self, tmp): self.tmp = tmp; self.cache = (None, None)

    def real(self, it, n):
        if self.cache[0] == (it['sid'], n): return self.cache[1]
        rp = real_paths(it); f0 = load_cv(rp['v1'], 1, norm=False)[0]; size = (f0.shape[1] // 4, f0.shape[0] // 4)
        R = dict(size=size, v1=load_cv(rp['v1'], n, size), v2=load_cv(rp['v2'], n, size), m1=load_cv(rp['m1'], n, size, False)[..., 0] > 127, m2=load_cv(rp['m2'], n, size, False)[..., 0] > 127, src_hw=list(f0.shape[:2]), paths=rp)
        self.cache = ((it['sid'], n), R); return R

    def score(self, it, proto):
        n = len(proto); R = self.real(it, n); gv, gm = self.tmp + '/gen.mp4', self.tmp + '/mask.mp4'; PR.write_video(gv, proto, 16); assert gen_mask(gv, gm) == n
        g = load_cv(gv, n, R['size']); mg = load_cv(gm, n, R['size'], False)[..., 0] > 127; m1, m2 = R['m1'], R['m2']; o = dict(n_frames=n)
        for tk, m, v in (('v1', m1, R['v1']), ('v2', m2, R['v2'])):
            o['spatial_' + tk] = float(st_iou(m.any(0)[None], mg.any(0)[None])[0]); o['weighted_spatial_' + tk] = w_iou(wmask(m), wmask(mg)); o['spatiotemporal_' + tk] = float(st_iou(m, mg).mean()); o['mse_' + tk] = float(mse(v, g).mean())
        o['var_spatial'] = float(st_iou(m1.any(0)[None], m2.any(0)[None])[0]); o['var_weighted_spatial'] = w_iou(wmask(m1), wmask(m2)); o['var_spatiotemporal'] = float(st_iou(m1, m2).mean()); o['var_mse'] = float(mse(R['v1'], R['v2']).mean())
        for k in KEYS[:3]: o['score_' + k] = float(np.clip(o[k + '_v1'] / (o['var_' + k] + EPS), 0, 1))
        o['score_mse'] = float(np.clip(1.0 / (o['mse_v1'] / (o['var_mse'] + EPS)), 0, 1)) if o['mse_v1'] > 0 else 1.0
        o['score'] = float(np.mean([o['score_' + k] for k in KEYS])); o['mask_gen'] = float(mg.mean()); o['mask_real1'] = float(m1.mean()); o['mask_real2'] = float(m2.mean()); return o


def psnr(a, b): return float(10 * np.log10(255.0 ** 2 / max(1e-9, ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())))


def done_sids(f): return {json.loads(l)['sid'] for l in open(f)} if os.path.exists(f) else set()


# ---------------- modes
@torch.no_grad()
def mode_sample(a):
    dev = torch.device('cuda'); cdir, fps = TIME[a.time]; si, sn = [int(x) for x in a.shard.split('/')]; its = items(); its = its[:a.limit] if a.limit else its; mine = its[si::sn]
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); fr_ = '%s/rec.s%dof%d.jsonl' % (out, si, sn); fs = '%s/samples.s%dof%d.npy' % (out, si, sn); have = done_sids(fr_)
    if len(have) == len(mine): log('done already:', fr_); return
    assert a.carry or (a.state == 'true' and not a.fields), '--fields / --state are for --carry'
    rig = H3.Rig(a.model, dev, act_ckpt=False); rig.smp = CL.load_sampler(rig.model, dev); kind = 'base'; cr = fields = None
    if a.lora:
        import lora_render as LR
        ck = LR.load(rig.T, a.lora); assert ck['args']['arm'] == 'ctrl', 'only a ctrl LoRA can be sampled without a preview (got %s)' % ck['args']['arm']; kind = 'lora:%s step %d' % (ck['args']['name'], ck['step'])
    if a.carry:
        import dit_carry as DC
        import piq_fields as PF
        assert not a.lora, '--carry takes no --lora (the checkpoint holds its own)'; cr, ck = DC.load(rig, a.carry); kind = 'carry:%s step %d, state %s' % (ck['args']['name'], ck['step'], a.state)
        cfps = 30.0 if os.path.basename(os.path.dirname(ck['args']['cache'].rstrip('/'))).endswith('30') else 24.0      # the set the carrier LoRA was trained on: mt3sub (24 fps) or mt3sub30 / nvx30 (native 30 fps)
        assert cfps == fps, 'time base: the carrier checkpoint was trained at %g fps (%s), the clips of --time %s are %g fps' % (cfps, ck['args']['cache'], a.time, fps)
        if a.state != 'none':
            assert a.fields, '--carry with --state %s needs --fields (token fields per stem, lpd/piq_fields.py)' % a.state; fields = np.load(a.fields); ffps = float(fields['__fps__'])
            assert ffps == fps, 'time base: the fields are at %g fps, the clips of --time %s at %g fps' % (ffps, a.time, fps); kind += ' <- ' + a.fields
    shp = (len(mine), NL, P, 96); mm = np.lib.format.open_memmap(fs, mode='r+') if os.path.exists(fs) else np.lib.format.open_memmap(fs, mode='w+', dtype=np.float32, shape=shp); assert mm.shape == shp, (mm.shape, shp)
    tmp = tempfile.mkdtemp(prefix='piq_'); sc = Scorer(tmp); rf = open(fr_, 'a'); log('run %s (%s), time base %s (%g fps -> %d protocol frames), shard %d/%d: %d views, %d done' % (a.name, kind, a.time, fps, len(proto_idx(fps)), si, sn, len(mine), len(have)))
    try:
        for i, it in enumerate(mine):
            if it['sid'] in have: continue
            t0 = time.time(); clip = read_clip('%s/%s.mp4' % (cdir, it['stem'])); rows = rig.smp.patchify(rig.smp.encode_clip(clip)); rows = rows.reshape(-1, rows.shape[-1]).float(); assert rows.shape == (NL * P, 96), rows.shape
            cinfo = {}
            if fields is not None:
                src, pos, nm, lost = PF.rows(cr, fields[it['stem']], fields[it['stem'] + '__valid'], 'x0' if a.state == 'x0' else 'true'); cr.set(src, pos); cinfo = dict(carried=nm, carrier_rows=len(src), lost_rows=lost)
            gen = torch.Generator(device=dev); gen.manual_seed(1000 + it['sid'])
            try: x = rig.sample(rows[:NC * P], gen, a.steps)
            finally:
                if cr is not None: cr.clear()
            fr = rig.decode(x); mm[i] = x.view(NL, P, 96).cpu().numpy(); ts = time.time() - t0; o = sc.score(it, to_proto(fr, fps))
            d = np.abs(fr[1:].astype(np.float32) - fr[:-1].astype(np.float32)).mean((1, 2, 3))                      # frame steps: the seam at 16 -> 17 against the generated steps
            o.update(sid=it['sid'], stem=it['stem'], scen=it['scen'][8:-4], view=it['view'], cat=it['cat'], seed=1000 + it['sid'], row=i, psnr=psnr(fr[17:], clip[17:]), psnr_ctx=psnr(fr[:17], clip[:17]),
                     seam=float(d[16] / max(1e-6, np.median(d[17:]))), sec_sample=round(ts, 1), sec=round(time.time() - t0, 1), **cinfo)
            rf.write(json.dumps(o) + '\n'); rf.flush()
            if i < 3 or (i + 1) % 10 == 0: log('%d/%d sid %d %s: score %.3f (sp %.2f wsp %.2f st %.2f mse %.2f) psnr %.2f, %.0f s' % (i + 1, len(mine), it['sid'], o['scen'], o['score'], o['score_spatial'], o['score_weighted_spatial'], o['score_spatiotemporal'], o['score_mse'], o['psnr'], o['sec']))
    finally: shutil.rmtree(tmp, ignore_errors=True)
    mm.flush(); recs = [json.loads(l) for l in open(fr_)]; assert len(recs) == len(mine), (len(recs), len(mine))
    log('RESULT %s shard %d/%d: n %d, Physics-IQ score (first %d protocol frames) %.2f, PSNR %.2f, peak %.1f GB' % (a.name, si, sn, len(recs), recs[0]['n_frames'], 100 * np.mean([r['score'] for r in recs]), np.mean([r['psnr'] for r in recs]), torch.cuda.max_memory_allocated() / 2 ** 30)); log('RUN_DONE', a.name)


@torch.no_grad()
def mode_ref(a):
    dev = torch.device('cuda'); cdir, fps = TIME[a.time]; its = items(); its = its[:a.limit] if a.limit else its; out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); n = len(proto_idx(fps))
    smp = CL.load_sampler(a.model, dev); tmp = tempfile.mkdtemp(prefix='piq_'); sc = Scorer(tmp); F = {k: '%s/rec.%s.jsonl' % (out, k) for k in ('real2', 'vae', 'static')}; have = {k: done_sids(f) for k, f in F.items()}; fh = {k: open(f, 'a') for k, f in F.items()}
    try:
        for i, it in enumerate(its):
            if all(it['sid'] in have[k] for k in F): continue
            clip = read_clip('%s/%s.mp4' % (cdir, it['stem'])); base = dict(sid=it['sid'], stem=it['stem'], scen=it['scen'][8:-4], view=it['view'], cat=it['cat'])
            if i == 0:                                                                      # the layout: the real take-1 video against the clip mapped to the benchmark's layout (same instants -> must look alike)
                R = sc.real(it, n); pr = to_proto(clip, fps); a_ = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), R['size']) for f in pr]).astype(np.float32) / 255.0
                e0 = float(mse(R['v1'], a_).mean()); log('check: real testing video %s, %s -> metrics at %s; clip mapped to the layout vs the testing video: mse %.5f (take-1 vs take-2 %.5f)' % (R['src_hw'], os.path.basename(R['paths']['v1']), R['size'], e0, float(mse(R['v1'], R['v2']).mean())))
            if it['sid'] not in have['real2']:
                rp = real_paths(it); r2 = load_cv(rp['v2'], n, None, False); g = np.stack([cv2.cvtColor(cv2.resize(f, (576, 324), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in r2])
                fh['real2'].write(json.dumps(dict(sc.score(it, g), **base)) + '\n'); fh['real2'].flush()
            if it['sid'] not in have['static']:
                st = clip.copy(); st[17:] = clip[16]; fh['static'].write(json.dumps(dict(sc.score(it, to_proto(st, fps)), **base)) + '\n'); fh['static'].flush()
            if it['sid'] not in have['vae']:
                lat = smp.encode_clip(clip); fr = smp.decode(lat); assert fr.shape == (NF, H, W, 3), fr.shape; o = dict(sc.score(it, to_proto(fr, fps)), psnr=psnr(fr[17:], clip[17:]), **base); fh['vae'].write(json.dumps(o) + '\n'); fh['vae'].flush()
            if i < 2 or (i + 1) % 20 == 0: log('%d/%d sid %d' % (i + 1, len(its), it['sid']))
    finally: shutil.rmtree(tmp, ignore_errors=True)
    for k, f in F.items():
        r = [json.loads(l) for l in open(f)]; assert len(r) == len(its), (k, len(r)); log('RESULT %s %s: n %d, Physics-IQ score (first %d protocol frames) %.2f | sub %s' % (a.name, k, len(r), n, 100 * np.mean([x['score'] for x in r]), ' '.join('%s %.1f' % (q, 100 * np.mean([x['score_' + q] for x in r])) for q in KEYS)))
    log('RUN_DONE', a.name)


def label(im, text, sub=''):
    cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1); cv2.putText(im, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if sub: cv2.putText(im, sub, (im.shape[1] - 6 - cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0], 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 60), 1, cv2.LINE_AA)


@torch.no_grad()
def mode_viz(a):
    dev = torch.device('cuda'); cdir, fps = TIME[a.time]; runs = [(x.split('=', 1)[0], x.split('=', 1)[1].replace('_', ' ')) for x in a.runs.split(',')]; out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); its = {it['sid']: it for it in items()}
    REC = {}; LOC = {}
    for r, _ in runs:
        REC[r] = {}; LOC[r] = {}
        for f in sorted(glob.glob('%s/%s/rec.s*of*.jsonl' % (a.out, r))):
            for l in open(f):
                o = json.loads(l); REC[r][o['sid']] = o; LOC[r][o['sid']] = (f.replace('/rec.', '/samples.').replace('.jsonl', '.npy'), o['row'])
    r0 = runs[0][0]; common = sorted(set.intersection(*[set(REC[r]) for r, _ in runs])); assert common, 'no view sampled by every run'
    cats = sorted({its[s]['cat'] for s in common if not a.cat or its[s]['cat'].replace(' ', '_') == a.cat}); assert cats, a.cat; pick = []; per = {c: sorted([s for s in common if its[s]['cat'] == c and its[s]['view'] == 'perspective-center'], key=lambda s: -REC[r0][s]['mask_real1']) for c in cats}
    while len(pick) < a.nviz and any(per.values()):                                           # round robin over the categories, the scenario with the most real motion first (centre view)
        for c in cats:
            if per[c] and len(pick) < a.nviz: pick.append(per[c].pop(0))
    smp = CL.load_sampler(a.model, dev); cols = [16, 40, 64, 88, 106]; meta = []
    for sid in pick:
        it = its[sid]; clip = read_clip('%s/%s.mp4' % (cdir, it['stem'])); pan = [('real video', clip.copy())]
        for r, lab in runs:
            f, row = LOC[r][sid]; rws = torch.from_numpy(np.array(np.load(f, mmap_mode='r')[row])).to(dev).view(1, NL * P, 96).float(); assert bool(torch.isfinite(rws).all()) and float(rws.abs().max()) > 0, 'empty sample row'
            pan.append((lab, np.ascontiguousarray(smp.decode(smp.unpatchify(rws, NL, H3.LH, H3.LW)))))
        name = '%04d_%s' % (sid, it['scen'][8:-4]); sheet = np.concatenate([np.concatenate([fr[t] for t in cols], 1) for _, fr in pan], 0).copy()
        for j, (lab, _) in enumerate(pan):
            for q, t in enumerate(cols): label(sheet[j * H:(j + 1) * H, q * W:(q + 1) * W], lab if q == 0 else '', 'frame %d%s' % (t, ' (given)' if t <= 16 else ''))
        cv2.imwrite('%s/%s.jpg' % (out, name), cv2.cvtColor(cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        canvas = np.zeros((NF, H, W * len(pan), 3), np.uint8)
        for j, (lab, fr) in enumerate(pan):
            for t in range(NF): label(fr[t], lab, 'frame %d%s' % (t, ' (given)' if t <= 16 else ''))
            canvas[:, :, j * W:(j + 1) * W] = fr
        tmp = '%s/%s.tmp.mp4' % (out, name); o = av.open(tmp, 'w'); s = o.add_stream('libx264', rate=24); s.width, s.height, s.pix_fmt = canvas.shape[2], canvas.shape[1], 'yuv420p'; s.options = {'crf': '21', 'preset': 'slow', 'movflags': '+faststart'}
        for im in canvas:
            for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format='rgb24')): o.mux(pk)
        for pk in s.encode(): o.mux(pk)
        o.close(); os.replace(tmp, '%s/%s.mp4' % (out, name))
        meta.append(dict(file=name, sid=sid, scen=it['scen'][8:-4], cat=it['cat'], view=it['view'], real_motion=REC[r0][sid]['mask_real1'], arms=[dict(run=r, label=lab, score=REC[r][sid]['score'], psnr=REC[r][sid]['psnr'], mask_gen=REC[r][sid]['mask_gen']) for r, lab in runs]))
        log('wrote', name, it['cat'], ' '.join('%s %.2f' % (lab, REC[r][sid]['score']) for r, lab in runs))
    json.dump(dict(time=a.time, panels=['real video'] + [lab for _, lab in runs], frames=cols, videos=meta), open(out + '/viz.json', 'w'), indent=1); log('VIZ_DONE', out, len(meta))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['sample', 'ref', 'viz']); ap.add_argument('--name', required=True); ap.add_argument('--time', required=True, choices=['p24', 'nat'])
    ap.add_argument('--lora', default=''); ap.add_argument('--carry', default=''); ap.add_argument('--fields', default=''); ap.add_argument('--state', default='true', choices=['true', 'none', 'x0'], help='with --carry: carriers at the field (true), no carriers = the carrier LoRA alone (none), the same tokens told to stay (x0)'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--runs', default=''); ap.add_argument('--cat', default='', help="viz: only this category ('_' for a space), e.g. Solid_Mechanics"); ap.add_argument('--nviz', type=int, default=8); ap.add_argument('--out', default=OUT); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    a = ap.parse_args(); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dict(sample=mode_sample, ref=mode_ref, viz=mode_viz)[a.mode](a)


if __name__ == '__main__': main()

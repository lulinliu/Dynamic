#!/usr/bin/env python3
"""mix21_align/align_targets.py -- session 8 (2026-12-20): the FIXED, FROZEN, non-collapsing alignment TARGET of arm fmalign (TRAIN_CONTRACT_ADD2
row 'fmalign'): per future latent k = 5..31 and per H3 token, the LOCAL DYNAMICS of the real clip, computed once from the clip's own frames
(loss side only; never a condition; only ids of a mix21 training snapshot / whitelist; no PIQ / Verified, no val / test / held-out list).

Why this target (design page srcfield/handoff/mix21_align/DESIGN.md):
  * fixed data, not a learned or EMA teacher -> it cannot collapse (M62 / M64: learned teachers and h-consistency collapsed: eff. rank 18 -> 5,
    object states 0.004 x the reference spread);
  * motion only (flow, change, warp residual): a static frame copy or a token-position code cannot reproduce it;
  * per latent and per token, on H3's own clock (one clip frame = one H3 frame; no per-second alignment claimed).

Time base: H3's VAE encodes independent 17-frame chunks into 5 latents (1, 4, 4, 4, 4 frames); future latent k ENDS at clip frame
tf(k) = 17 (k // 5) + [0, 4, 8, 12, 16][k % 5] (srcfield/lpd/h3rig.py, render.py). For every k the window is the same 4 frames:
a = tf(k) - 4 -> b = tf(k) (= the latent's own span for k % 5 != 0; the chunk-start latents k % 5 == 0 cover one frame, their window is the
same 4 frames for a uniform velocity scale, as srcfield/ovf/type_maps.py).

Per (k, token), 12 channels (D = 12), float16 on disk:
  0..7   local motion: v = -DIS(b -> a) (displacement a -> b of the material seen at each pixel of frame b, px per 4 frames), minus the
         frame's median v (camera / global part), averaged over the 2 x 2 cells of 16 px of the token (cells row-major, then x, y),
         as asinh(v / 8 px) (linear below ~0.25 token per 4 frames, logarithmic above; sign kept)
  8..9   global motion: asinh(median v / 8 px), the same for all tokens of latent k
  10     log1p(E / 3), E = mean |I_b - I_a| over the token's 32 x 32 px and RGB (grey levels)
  11     log1p(R / 3), R = the same after warping I_a with the flow (what a pixel-exact motion copy leaves: entering / disoccluded / deformed)
  type   (uint8) 0 static E < 3; 1 displacement E >= 3 and R <= 0.5 E; 2 appear E >= 3 and R > 0.5 E (B7 rule, srcfield/ovf/type_maps.py)
DIS = OpenCV DISOpticalFlow PRESET_MEDIUM on grey frames, cv2.setNumThreads(1) (as srcfield/handoff/mix21/prefix_dis.py). Decoding = PyAV
rgb24, all 107 frames (as srcfield/handoff/mix21/latent_encode.py full_decode). No statistic is fitted: the scales (8 px, 3 grey levels) are
fixed constants, so nothing depends on any data split.

Identity checks per id (refuse on any failure): sha256 of the clip file = the snapshot's clip_sha256; decoded shape (107, 384, 672, 3);
sha256 of frames 0..16 = the snapshot's prefix_sha256 (the same pixels H3's context and session 1's latents came from); every 16th id is
computed twice and must repeat bitwise.

Modes (compute nodes only, Slurm):
  selftest                                   CPU synthetic (translation, camera pan, static, refusals, shard round trip) -> ALIGNTGT_SELFTEST_OK <n>
  build <snapshot.json | whitelist.jsonl> <name> <k> <n>   part k of n -> <ALIGN_ROOT>/targets_v1/<name>/part_<k>_{z,typ}.npy + part_<k>.json
  index <snapshot.json> <name>               -> runs/mix21/align/targets_v1/<name>/INDEX.json (prints its sha256; the plugin pins it)
  layout <name> <INDEX sha256> <rows.npz>    spatial / temporal registration of the targets against session 1's latent rows of the same ids
                                             (independent physical consequence: token change energy vs latent temporal difference)"""
import os, sys, json, time, hashlib, argparse, traceback
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 'mix21_align_targets_v1'
SELF = 'srcfield/handoff/mix21_align/align_targets.py'
NC, NL, P, GH, GW, H, W, NF, DT = 5, 32, 252, 12, 21, 384, 672, 107, 4
NFU = NL - NC
OFF = (0, 4, 8, 12, 16)
D = 12
CH = ('loc00x', 'loc00y', 'loc01x', 'loc01y', 'loc10x', 'loc10y', 'loc11x', 'loc11y', 'glob_x', 'glob_y', 'lnE', 'lnR')
FLOW_S, EN_S = 8.0, 3.0
ALIGN_ROOT = os.environ.get('ALIGN_ROOT') or DW + '/runs/mix21/align'          # tests: runs/mix21/align/test_v1b (never the real READY namespace)
OUT_ROOT = os.path.join(ALIGN_ROOT if ALIGN_ROOT.startswith('/') else os.path.join(DW, ALIGN_ROOT), 'targets_v1')


def tf(k): return 17 * (k // 5) + OFF[k % 5]


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()


class Refused(Exception):
    pass


def _cv2():
    import cv2
    cv2.setNumThreads(1)
    return cv2


def decode(path):
    """all frames of the clip as (NF, H, W, 3) uint8 RGB (PyAV rgb24, as latent_encode.full_decode)"""
    import av
    fr = []
    with av.open(path) as c:
        for f in c.decode(video=0): fr.append(f.to_ndarray(format='rgb24'))
    fr = np.stack(fr)
    if fr.shape != (NF, H, W, 3) or fr.dtype != np.uint8: raise Refused('decoded %s %s, want (%d, %d, %d, 3) uint8' % (fr.shape, fr.dtype, NF, H, W))
    return fr


def tok_mean(img):
    """(H, W) or (H, W, C) -> per token mean (P,), tokens row-major over the 12 x 21 grid (q = gy * 21 + gx)"""
    a = img if img.ndim == 2 else img.mean(-1)
    return a.reshape(GH, 32, GW, 32).mean((1, 3)).reshape(P)


def local_cells(v):
    """(H, W, 2) -> (P, 8): the 2 x 2 cells of 16 px of each token, cells row-major (cy, cx), each (x, y)"""
    c = v.reshape(GH * 2, 16, GW * 2, 16, 2).mean((1, 3))                           # (24, 42, 2)
    return c.reshape(GH, 2, GW, 2, 2).transpose(0, 2, 1, 3, 4).reshape(P, 8)


def frame_targets(fr):
    """fr (NF, H, W, 3) uint8 -> z (NFU, P, D) float32, typ (NFU, P) uint8, aux (per k: global median v, mean E, mean R)"""
    cv2 = _cv2()
    if fr.shape != (NF, H, W, 3) or fr.dtype != np.uint8: raise Refused('frames %s %s' % (fr.shape, fr.dtype))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    gray = {}
    def g(i):
        if i not in gray: gray[i] = cv2.cvtColor(np.ascontiguousarray(fr[i]), cv2.COLOR_RGB2GRAY)
        return gray[i]
    z = np.zeros((NFU, P, D), np.float32); typ = np.zeros((NFU, P), np.uint8); aux = dict(gmed=[], E=[], R=[])
    for j, k in enumerate(range(NC, NL)):
        b = tf(k); a = b - DT
        f = dis.calc(g(b), g(a), None)                                               # flow b -> a: pixel x of b matches x + f(x) in a
        v = -f                                                                       # displacement a -> b of the material at x in frame b
        gm = np.median(v.reshape(-1, 2), axis=0).astype(np.float32)
        Ib, Ia = fr[b].astype(np.float32), fr[a].astype(np.float32)
        Wa = cv2.remap(Ia, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        E = tok_mean(np.abs(Ib - Ia)); R = tok_mean(np.abs(Ib - Wa))
        z[j, :, 0:8] = np.arcsinh(local_cells(v - gm) / FLOW_S); z[j, :, 8:10] = np.arcsinh(gm / FLOW_S)[None]
        z[j, :, 10] = np.log1p(E / EN_S); z[j, :, 11] = np.log1p(R / EN_S)
        typ[j] = np.where(E < EN_S, 0, np.where(R <= 0.5 * E, 1, 2)).astype(np.uint8)
        aux['gmed'].append(gm.tolist()); aux['E'].append(float(E.mean())); aux['R'].append(float(R.mean()))
    if not np.isfinite(z).all(): raise Refused('non-finite target')
    return z, typ, aux


def clip_targets(item, check_twice=False):
    """one snapshot item -> (z float16 (NFU, P, D), typ uint8 (NFU, P), record); every identity check refuses on failure"""
    path = os.path.join(DW, item['clip'])
    if sha256_file(path) != item['clip_sha256']: raise Refused('clip sha256 differs: %s' % item['id'])
    fr = decode(path)
    if sha256_bytes(np.ascontiguousarray(fr[:17]).tobytes()) != item['prefix_sha256']: raise Refused('frames 0..16 differ from prefix_sha256: %s' % item['id'])
    t0 = time.time(); z, typ, aux = frame_targets(fr); sec = time.time() - t0
    z16 = z.astype(np.float16)
    rec = dict(id=item['id'], domain=item['domain'], clip=item['clip'], clip_sha256=item['clip_sha256'], prefix_sha256=item['prefix_sha256'],
               frames107_sha256=sha256_bytes(np.ascontiguousarray(fr).tobytes()), z_sha256=sha256_bytes(z16.tobytes()), typ_sha256=sha256_bytes(typ.tobytes()),
               type_share=[round(float((typ == t).mean()), 4) for t in range(3)], gmed_abs_max_px=round(float(np.abs(np.array(aux['gmed'])).max()), 3),
               E_mean=round(float(np.mean(aux['E'])), 3), R_mean=round(float(np.mean(aux['R'])), 3), sec=round(sec, 2), repeat_bitwise=None)
    if check_twice:
        z2, typ2, _ = frame_targets(fr); rec['repeat_bitwise'] = bool(np.array_equal(z2, z) and np.array_equal(typ2, typ))
        if not rec['repeat_bitwise']: raise Refused('target not bitwise repeatable: %s' % item['id'])
    return z16, typ, rec


def load_snapshot(path):
    """a snapshot json ({'items': [...]}) or a formal whitelist .jsonl (one ledger row per line: id, domain, clip, clip_sha256, prefix_sha256, ...)"""
    raw = open(path, 'rb').read()
    if path.endswith('.jsonl'): S = dict(items=[json.loads(l) for l in raw.decode().splitlines() if l.strip()])
    else: S = json.loads(raw)
    items = S['items']
    ids = [r['id'] for r in items]
    if len(set(ids)) != len(ids): raise Refused('duplicate ids in snapshot')
    for r in items:
        for k_ in ('id', 'domain', 'clip', 'clip_sha256', 'prefix_sha256'):
            if not r.get(k_): raise Refused('snapshot item without %s' % k_)
    return S, items, sha256_bytes(raw)


def part_paths(name, k):
    d = os.path.join(OUT_ROOT, name); return d, os.path.join(d, 'part_%03d_z.npy' % k), os.path.join(d, 'part_%03d_typ.npy' % k), os.path.join(d, 'part_%03d.json' % k)


def build(snap, name, k, n, out_root=None):
    global OUT_ROOT
    if out_root: OUT_ROOT = out_root
    k, n = int(k), int(n); S, items, ssha = load_snapshot(snap); mine = items[k::n]
    d, pz, pt, pj = part_paths(name, k)
    for p in (pz, pt, pj):
        if os.path.lexists(p): raise Refused('exists %s' % p)
    need = int(len(mine) * (NFU * P * D * 2 + NFU * P) * 1.05) + 10 ** 6
    if out_root is None:
        sys.path.insert(0, DW + '/srcfield/handoff/mix21'); import prefix_pack as PK   # session 1's storage rule (mix21 < 1e12 B, project >= 700 GB free)
        print('ALIGNTGT_GUARD', json.dumps(PK.guard(need)), flush=True)
    os.makedirs(d, exist_ok=True); Z = np.zeros((len(mine), NFU, P, D), np.float16); T = np.zeros((len(mine), NFU, P), np.uint8); recs = []; t0 = time.time()
    for j, it in enumerate(mine):
        z16, typ, rec = clip_targets(it, check_twice=(j % 16 == 0)); Z[j], T[j] = z16, typ; rec['row'] = j; recs.append(rec)
        print('ALIGNTGT %d/%d %s %s types %s E %.2f R %.2f |g| %.2f %.1fs%s' % (j + 1, len(mine), it['id'], it['domain'], rec['type_share'], rec['E_mean'], rec['R_mean'],
                                                                         rec['gmed_abs_max_px'], rec['sec'], ' repeat-bitwise' if rec['repeat_bitwise'] else ''), flush=True)
    for arr, p in ((Z, pz), (T, pt)):
        np.save(p + '.tmp.npy', arr); os.replace(p + '.tmp.npy', p)
    meta = dict(version=VERSION, self=SELF, self_sha256=sha256_file(os.path.abspath(__file__)), snapshot=os.path.relpath(snap, DW) if snap.startswith(DW) else snap,
                snapshot_sha256=ssha, part=k, n_parts=n, z_file=os.path.basename(pz), typ_file=os.path.basename(pt), z_sha256=sha256_file(pz), typ_sha256=sha256_file(pt),
                shape=list(Z.shape), channels=list(CH), scales=dict(flow_px=FLOW_S, energy=EN_S, dt_frames=DT), items=recs, sec=round(time.time() - t0, 1),
                job=os.environ.get('SLURM_JOB_ID'), host=os.uname().nodename)
    json.dump(meta, open(pj + '.tmp', 'w'), indent=1); os.replace(pj + '.tmp', pj)
    print('ALIGNTGT_PART_DONE %s part %d/%d %d ids %.0fs' % (name, k, n, len(mine), time.time() - t0), flush=True)
    return meta


def index(snap, name, out_root=None):
    """gather every part of <name> -> INDEX.json; refuses missing / extra ids, hash mismatches or a different snapshot"""
    global OUT_ROOT
    if out_root: OUT_ROOT = out_root
    S, items, ssha = load_snapshot(snap); d = os.path.join(OUT_ROOT, name)
    parts = sorted(f for f in os.listdir(d) if f.startswith('part_') and f.endswith('.json'))
    if not parts: raise Refused('no parts in %s' % d)
    idx, files, nparts = {}, {}, None
    for f in parts:
        m = json.load(open(os.path.join(d, f)))
        if m['snapshot_sha256'] != ssha or m['version'] != VERSION: raise Refused('part %s: snapshot / version differs' % f)
        nparts = m['n_parts'] if nparts is None else nparts
        if m['n_parts'] != nparts: raise Refused('parts disagree on n_parts')
        for key in ('z', 'typ'):
            p = os.path.join(d, m[key + '_file'])
            if sha256_file(p) != m[key + '_sha256']: raise Refused('part file hash differs: %s' % p)
            files[m[key + '_file']] = m[key + '_sha256']
        Z = np.load(os.path.join(d, m['z_file']), mmap_mode='r'); T = np.load(os.path.join(d, m['typ_file']), mmap_mode='r')
        for r in m['items']:
            if r['id'] in idx: raise Refused('id twice: %s' % r['id'])
            if sha256_bytes(np.ascontiguousarray(Z[r['row']]).tobytes()) != r['z_sha256'] or sha256_bytes(np.ascontiguousarray(T[r['row']]).tobytes()) != r['typ_sha256']: raise Refused('row hash differs: %s' % r['id'])
            idx[r['id']] = dict(z_file=m['z_file'], typ_file=m['typ_file'], row=r['row'], domain=r['domain'], z_sha256=r['z_sha256'], typ_sha256=r['typ_sha256'], clip_sha256=r['clip_sha256'])
    if len(parts) != nparts: raise Refused('%d parts present, %d expected' % (len(parts), nparts))
    want = {r['id'] for r in items}
    if set(idx) != want: raise Refused('ids differ from the snapshot: missing %d, extra %d' % (len(want - set(idx)), len(set(idx) - want)))
    out = dict(version=VERSION, name=name, snapshot_sha256=ssha, n=len(idx), shape_per_id=[NFU, P, D], channels=list(CH), scales=dict(flow_px=FLOW_S, energy=EN_S, dt_frames=DT),
               files=files, items={i: idx[i] for i in sorted(idx)}, self_sha256=sha256_file(os.path.abspath(__file__)))
    p = os.path.join(d, 'INDEX.json'); raw = json.dumps(out, indent=1, sort_keys=True).encode()
    if os.path.lexists(p):
        if open(p, 'rb').read() != raw: raise Refused('INDEX.json exists with different content')
    else:
        open(p + '.tmp', 'wb').write(raw); os.replace(p + '.tmp', p)
    print('ALIGNTGT_INDEX %s n %d sha256 %s' % (p, len(idx), sha256_bytes(raw)), flush=True)
    return p, sha256_bytes(raw)


class TargetStore:
    """read side (used by the plugin): INDEX.json pinned by sha256; per id the (NFU, P, D) float32 target and (NFU, P) type map, each row checked
    against its sha256 at every read (refuses a changed file)"""
    def __init__(self, index_path, sha256):
        raw = open(index_path, 'rb').read()
        if sha256_bytes(raw) != sha256: raise Refused('target INDEX sha256 differs: %s' % index_path)
        self.I = json.loads(raw); self.d = os.path.dirname(index_path); self.sha = sha256; self._mm = {}
        if self.I['version'] != VERSION or list(self.I['shape_per_id']) != [NFU, P, D] or list(self.I['channels']) != list(CH): raise Refused('target index version / layout differs')
        self.by_dom = {}
        for i, r in sorted(self.I['items'].items()): self.by_dom.setdefault(r['domain'], []).append(i)

    def _arr(self, f):
        if f not in self._mm: self._mm[f] = np.load(os.path.join(self.d, f), mmap_mode='r')
        return self._mm[f]

    def has(self, i): return i in self.I['items']

    def ids(self, domain=None): return list(self.by_dom.get(domain, [])) if domain is not None else sorted(self.I['items'])

    def get(self, i):
        r = self.I['items'].get(i)
        if r is None: raise Refused('no alignment target for id %s (index %s)' % (i, self.sha[:12]))
        z = np.ascontiguousarray(self._arr(r['z_file'])[r['row']]); t = np.ascontiguousarray(self._arr(r['typ_file'])[r['row']])
        if sha256_bytes(z.tobytes()) != r['z_sha256'] or sha256_bytes(t.tobytes()) != r['typ_sha256']: raise Refused('target row hash differs for %s' % i)
        return z.astype(np.float32), t


def layout(name, sha, rows_npz):
    """registration check of the targets against session 1's latent rows (same ids): per id, correlation over tokens and latents of the
    target's change energy (channel 10) with |x0[k] - x0[k-1]| of the latent rows (k % 5 != 0: the same 4-frame window), for
    (a) the claimed token order q = gy * 21 + gx vs the transposed order and (b) latent shifts -2..+2. Pass = order (a) and shift 0 win for
    every id. Reads only the latent rows of ids that are in the target index (training snapshot)."""
    St = TargetStore(os.path.join(OUT_ROOT, name, 'INDEX.json'), sha); zz = np.load(rows_npz, allow_pickle=False)
    ids = [str(i) for i in zz['ids']]; res = []; ok = True
    perm_T = np.arange(P).reshape(GW, GH).T.reshape(-1)                              # hypothesis 'x-major' (q = gx * 12 + gy) read at y-major positions
    for j, i in enumerate(ids):
        if not St.has(i): continue
        z, _ = St.get(i); x = np.concatenate([zz['prefix_rows'][j], zz['future_rows'][j]], 0).reshape(NL, P, 96).astype(np.float64)
        dlat = np.abs(x[1:] - x[:-1]).mean(-1)                                       # dlat[k - 1] = |x0[k] - x0[k-1]| per token
        E = z[:, :, 10].astype(np.float64)                                           # (NFU, P), future latent k = NC + j
        ks = [k for k in range(NC, NL) if k % 5 != 0]
        def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))
        c_ord = corr(np.stack([E[k - NC] for k in ks]), np.stack([dlat[k - 1] for k in ks]))
        c_tr = corr(np.stack([E[k - NC] for k in ks]), np.stack([dlat[k - 1][perm_T] for k in ks]))
        sh = {}
        for s in (-2, -1, 0, 1, 2):
            kk = [k for k in ks if 1 <= k + s <= NL - 1]
            sh[s] = corr(np.stack([E[k - NC] for k in kk]), np.stack([dlat[k + s - 1] for k in kk]))
        good = c_ord > c_tr and max(sh, key=sh.get) == 0; ok &= good
        res.append(dict(id=i, corr_order=round(c_ord, 4), corr_transposed=round(c_tr, 4), corr_shift={str(s): round(v, 4) for s, v in sh.items()}, ok=bool(good)))
        print('ALIGNTGT_LAYOUT %s order %.3f transposed %.3f shifts %s %s' % (i, c_ord, c_tr, {s: round(v, 3) for s, v in sh.items()}, 'ok' if good else 'FAIL'), flush=True)
    if not res: raise Refused('no common ids between the latent rows and the target index')
    print('ALIGNTGT_LAYOUT_%s %d ids' % ('OK' if ok else 'FAIL', len(res)), flush=True)
    return ok, res


# ------------------------------------------------------------------ CPU self-test (synthetic)
def _texture(rng, h, w, blur=1.5):
    cv2 = _cv2(); return cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3)).astype(np.uint8), (0, 0), blur)


def synth(kind, rng, d=(3, -2), pan=(2, 1)):
    """NF frames: 'static' textured background; 'square' + a 64 px textured square moving d px per frame; 'pan' whole frame shifting pan px/frame"""
    bg = _texture(rng, H + 400, W + 400); obj = _texture(rng, 64, 64, 1.0); fr = np.zeros((NF, H, W, 3), np.uint8)
    for t in range(NF):
        if kind == 'pan': oy, ox = 100 + pan[1] * t, 100 + pan[0] * t; fr[t] = bg[oy:oy + H, ox:ox + W]
        else:
            fr[t] = bg[150:150 + H, 150:150 + W]
            if kind == 'square':
                y, x = 100 + d[1] * t // 1, 120 + d[0] * t
                y = int(np.clip(y, 0, H - 64)); x = int(np.clip(x, 0, W - 64)); fr[t, y:y + 64, x:x + 64] = obj
    return fr


def selftest():
    import tempfile
    ok = []
    def case(n, g, info=''):
        ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    def run(n, fn):
        try: fn()
        except Exception: case(n, False, traceback.format_exc()[-600:])
    rng = np.random.default_rng(0)
    case('tf_map', [tf(k) for k in (5, 6, 9, 10, 30, 31)] == [17, 21, 33, 34, 102, 106] and min(tf(k) - DT for k in range(NC, NL)) == 13, str([tf(k) for k in range(NC, NL)]))
    case('token_order', tok_mean(np.arange(H * W, dtype=np.float64).reshape(H, W) * 0 + np.repeat(np.repeat(np.arange(P).reshape(GH, GW), 32, 0), 32, 1)).tolist() == list(range(P)))
    v = np.zeros((H, W, 2), np.float32); v[:16, 16:32, 0] = 1.0; v[16:32, :16, 1] = 2.0
    lc = local_cells(v); case('cell_order', lc[0].tolist() == [0, 0, 1, 0, 0, 2, 0, 0], str(lc[0].tolist()))
    def t_static():
        fr = synth('static', rng); z, typ, aux = frame_targets(fr)
        case('static_zero_flow', float(np.abs(z[:, :, :10]).max()) < 1e-3 and float(z[:, :, 10].max()) == 0.0 and float(z[:, :, 11].max()) < 1e-2 and int(typ.max()) == 0, 'max|z| %.2e' % float(np.abs(z).max()))
    run('static', t_static)
    def t_square():
        fr = synth('square', rng, d=(3, -2)); z, typ, aux = frame_targets(fr)
        k = 12; j = k - NC; b = tf(k); y0, x0 = int(np.clip(100 - 2 * b, 0, H - 64)), int(np.clip(120 + 3 * b, 0, W - 64))
        inner = [(gy * GW + gx) for gy in range(GH) for gx in range(GW) if y0 + 16 <= gy * 32 and gy * 32 + 32 <= y0 + 48 and x0 + 16 <= gx * 32 and gx * 32 + 32 <= x0 + 48]
        inner = inner or [((y0 + 32) // 32) * GW + (x0 + 32) // 32]
        vx = np.sinh(z[j, inner][:, 0:8:2]) * FLOW_S; vy = np.sinh(z[j, inner][:, 1:8:2]) * FLOW_S
        far = [q for q in range(P) if abs(q // GW * 32 - y0) > 128 and abs(q % GW * 32 - x0) > 160]
        case('square_flow', abs(float(np.median(vx)) - 12.0) < 1.5 and abs(float(np.median(vy)) + 8.0) < 1.5, 'median v %.2f %.2f (want 12, -8 px / 4 frames), tokens %s' % (float(np.median(vx)), float(np.median(vy)), inner))
        case('square_background_still', float(np.abs(z[j, far, :8]).max()) < 0.05 and int((typ[j, far] > 0).sum()) == 0, 'far tokens %d' % len(far))
        case('square_moving_typed', int((typ[j] > 0).sum()) > 0 and float(z[j, inner, 10].mean()) > 0.5)
        z2, typ2, _ = frame_targets(fr); case('repeat_bitwise', np.array_equal(z, z2) and np.array_equal(typ, typ2))
    run('square', t_square)
    def t_pan():
        fr = synth('pan', rng, pan=(2, 1)); z, typ, aux = frame_targets(fr); g = np.sinh(z[:, 0, 8:10]) * FLOW_S
        case('pan_global', float(np.abs(g[:, 0] + 8.0).max()) < 1.0 and float(np.abs(g[:, 1] + 4.0).max()) < 1.0, 'global v x %.2f y %.2f (want -8, -4: the content moves opposite to the window)' % (float(g[:, 0].mean()), float(g[:, 1].mean())))
        case('pan_local_small', float(np.median(np.abs(np.sinh(z[:, :, :8]) * FLOW_S))) < 0.5, 'median |local| %.3f px' % float(np.median(np.abs(np.sinh(z[:, :, :8]) * FLOW_S))))
        case('pan_residual_small', float(np.median(z[:, :, 11])) < float(np.median(z[:, :, 10])), 'lnR %.3f < lnE %.3f' % (float(np.median(z[:, :, 11])), float(np.median(z[:, :, 10]))))
    run('pan', t_pan)
    def t_refuse():
        bad = 0
        for f in (lambda: frame_targets(np.zeros((NF - 1, H, W, 3), np.uint8)), lambda: frame_targets(np.zeros((NF, H, W, 3), np.float32))):
            try: f()
            except Refused: bad += 1
        case('refuse_bad_frames', bad == 2)
    run('refuse', t_refuse)
    def t_shards():
        import av
        td = tempfile.mkdtemp(prefix='aligntgt_'); clips = []
        for c, kind in enumerate(('square', 'pan', 'static')):
            fr = synth(kind, np.random.default_rng(10 + c)); p = os.path.join(td, 'c%d.mp4' % c)
            with av.open(p, 'w') as o:
                s = o.add_stream('libx264', rate=30); s.width, s.height, s.pix_fmt = W, H, 'yuv420p'; s.options = {'crf': '10'}
                for t in range(NF):
                    for pk in s.encode(av.VideoFrame.from_ndarray(fr[t], format='rgb24')): o.mux(pk)
                for pk in s.encode(): o.mux(pk)
            dec = decode(p)
            clips.append(dict(id='m21_x_%d' % c, domain='nv' if c < 2 else 'wisa', clip=p, clip_sha256=sha256_file(p), prefix_sha256=sha256_bytes(np.ascontiguousarray(dec[:17]).tobytes())))
        sp = os.path.join(td, 'snap.json'); json.dump(dict(version='test', items=clips), open(sp, 'w'))
        spl = os.path.join(td, 'wl.jsonl'); open(spl, 'w').writelines(json.dumps(c) + '\n' for c in clips)          # appended: whitelist .jsonl input
        _, it_l, sh_l = load_snapshot(spl); _, it_j, _ = load_snapshot(sp)
        case('jsonl_whitelist_input', [r['id'] for r in it_l] == [r['id'] for r in it_j] and sh_l == sha256_file(spl))
        root = os.path.join(td, 'out')
        for k in range(2): build(sp, 'test', k, 2, out_root=root)
        pi, sh = index(sp, 'test', out_root=root); St = TargetStore(pi, sh)
        z, t = St.get('m21_x_1'); z_ref, t_ref, _ = frame_targets(decode(clips[1]['clip']))
        case('store_roundtrip', np.array_equal(z, z_ref.astype(np.float16).astype(np.float32)) and np.array_equal(t, t_ref))
        case('store_domains', St.ids('nv') == ['m21_x_0', 'm21_x_1'] and St.ids('wisa') == ['m21_x_2'])
        r = 0
        try: TargetStore(pi, '0' * 64)
        except Refused: r += 1
        try: St.get('m21_x_9')
        except Refused: r += 1
        try: build(sp, 'test', 0, 2, out_root=root)
        except Refused: r += 1
        bad = dict(clips[0], clip_sha256='0' * 64); json.dump(dict(version='test', items=[bad]), open(sp + '2', 'w'))
        try: build(sp + '2', 'test2', 0, 1, out_root=root)
        except Refused: r += 1
        bad = dict(clips[0], prefix_sha256='0' * 64); json.dump(dict(version='test', items=[bad]), open(sp + '3', 'w'))
        try: build(sp + '3', 'test3', 0, 1, out_root=root)
        except Refused: r += 1
        case('refusals', r == 5, '%d of 5' % r)
        Zf = os.path.join(root, 'test', 'part_000_z.npy'); a = np.load(Zf); a[0, 0, 0, 0] += np.float16(1.0); np.save(Zf, a)
        try: TargetStore(pi, sh).get('m21_x_0'); case('tamper_detected', False)
        except Refused: case('tamper_detected', True)
    run('shards', t_shards)
    bad = [n for n, g in ok if not g]
    print('ALIGNTGT_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if not a: print(__doc__); return 2
    assert os.environ.get('SLURM_JOB_ID'), 'compute nodes only (Slurm)'
    if a[0] == 'selftest': return 0 if selftest() else 8
    if a[0] == 'build': build(a[1], a[2], a[3], a[4]); return 0
    if a[0] == 'index': index(a[1], a[2]); return 0
    if a[0] == 'layout': ok, _ = layout(a[1], a[2], a[3]); return 0 if ok else 8
    print(__doc__); return 2


if __name__ == '__main__':
    sys.exit(main())

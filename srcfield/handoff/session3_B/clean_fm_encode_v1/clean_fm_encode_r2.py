#!/usr/bin/env python3
"""clean_fm_encode_r2.py -- session 3, r2 (NOTE_clean_fm_encode_r2.md; v1 clean_fm_encode.py kept, never run). Changed as clean_video_prefix_gpu_r2:
one warm-up whole-clip encode before any guard (lazy imports, cuDNN); every failure -> STOP.json (Refused, h_prefix_r2_core.Refused, any other exception
incl. OOM with a traceback tail) with the records already written listed as partial / NOT consumable; env with diffusers / av versions; the index
records each segment's npz AND json sha256; run() takes an injectable sampler / device / root / declared mapping and the self-test drives it end to end
under the real guards (the 9 v1 cases verbatim + group G). Flags 'A' as the prefix job. Reading: the model receives the decoded frames 0..16
(NOTE_clean_video_prefix_v1_lookahead_scope.md). v1 (NOTE_clean_fm_encode_v1.md; clean_fm_target_v1 NOTE section 3): the minimal executable path to the REAL 27 P
flow-matching targets of the 72 locked segments, on the supervision side and apart from the prefix. Frozen files are imported, never edited.
  lock     clean_video_prefix.lock_split (trusted split / smoke hashes passed in) + manifest_check
  prefix   the ACCEPTED prefix index of clean_video_prefix_gpu.py (index.json; its sha256 passed in, refused when absent): status OK, the same lock and
           identity list, one entry per segment; every prefix record read through clean_fm_target.load_prefix_rows (npz sha in the index = in the record)
  decode   an independent full decode of the original video: h_prefix_r2_core.decode_traced(n = 107) (30 fps, consecutive) and an exact count of 107
           frames (clean_video_prefix.full_decode_count); video sha256 and the sha256 of frames 0..16 must equal the prefix record's
  encode   the same frozen base VAE (cache_lat.load_sampler, flags 'A', encoder identity = the prefix index's): encode_clip(107 frames) ->
           (1, 24, 32, 24, 42) -> patchify -> (8064, 96) float32; encoded twice and bitwise equal; finite
  keep     future_rows = rows[1260:] (latent frames 5..31) only. rows[:1260] serve ONLY a diagnostic: max |rows[:1260] - prefix rows| <= 0.05 (the bound of
           xapp_x1b phase1 N2) and below the value at a one-latent shift (layout, scale, time offset); never stored, never used as a prefix
  write    clean_fm_target-compatible records (npz 'future_rows' + json), never overwritten, read back through clean_fm_target.load_future_target;
           index.json only when all 72 passed, otherwise STOP.json with the evidence; consume() refuses anything without a legal index
Modes: --selftest (CPU, synthetic) | --encode (single GPU; clean_fm_encode.sbatch). Exit 0 / 1 self-test failed / 2 bad argument or output exists / 7 STOP."""
import os, sys, json, time, argparse

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); HERE = os.path.dirname(os.path.abspath(__file__)); B3 = os.path.dirname(HERE)
for _p in (os.path.join(B3, 'clean_video_prefix_v1'), os.path.join(B3, 'clean_fm_target_v1'), DW + '/srcfield/lpd'):
    if _p not in sys.path: sys.path.insert(0, _p)
import clean_video_prefix as CVP                                                    # frozen (4fc33915...)
import clean_fm_target as CFT                                                       # frozen (2dfc692d...)
Refused = CVP.Refused
NC, NL, P = CFT.NC, CFT.NL, CFT.P
MODEL = DW + '/models/MiniMaxAI__MiniMax-H3'
ENC_CODE = (DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py', DW + '/srcfield/lpd/cache_lat.py')
DIAG_BOUND = 0.05                                                                   # xapp_x1b phase1: max |enc_ctx - whole-clip rows[:NC P]| > 0.05 is a failure


def identity_of(segs): return [dict(label=s['label'], dataset=s['dataset'], run=s['run'], camera=s['camera'], stem=s['stem']) for s in segs]


def check_prefix_index(path, sha, segs, lock=None):
    """the accepted prefix index -> (index, {stem: entry}, prefix record folder); refused: no / wrong trusted hash, status, identity or lock mismatch"""
    CVP.trusted(sha, 'prefix index')
    if CVP.sha256_file(path) != sha: raise Refused('prefix index sha256 is not the trusted one')
    with open(path) as f: I = json.load(f)
    if I.get('status') != 'OK': raise Refused('prefix index status %r' % I.get('status'))
    if I.get('identity') != identity_of(segs): raise Refused('prefix index identity list differs from the lock (keys, labels or order)')
    if lock is not None and any((I.get('lock') or {}).get(k) != lock[k] for k in ('split_sha256', 'smoke_sha256', 'content_sha256')): raise Refused('prefix index was made from another lock')
    ent = I.get('segments') or []
    if [tuple(e.get('key') or ()) for e in ent] != [CVP.segment_key(s) for s in segs] or [e.get('label') for e in ent] != [s['label'] for s in segs]: raise Refused('prefix index segments differ from the lock')
    if not CVP.HEX64.match(str(I.get('encoder_identity_sha256', ''))): raise Refused('prefix index has no encoder identity')
    return I, {s['stem']: e for s, e in zip(segs, ent)}, os.path.join(os.path.dirname(os.path.realpath(path)), 'prefix_rows')


def prefix_record(pdir, seg, entry, enc_sha, torch):
    base = os.path.join(pdir, '%s__%s' % (seg['dataset'], seg['stem'])); rows, meta = CFT.load_prefix_rows(base + '.npz', base + '.json', seg, torch)
    if meta.get('npz_sha256') != entry.get('npz_sha256'): raise Refused('%s: prefix record sha256 differs from the prefix index' % seg['stem'])
    if meta.get('encoder_identity_sha256') != enc_sha: raise Refused('%s: prefix record encoder identity differs' % seg['stem'])
    return rows, meta


def read_full_clip(path):
    """an independent full decode of one original video -> (frames (107, H, W, 3) uint8, meta: sha256 of all frames and of frames 0..16)"""
    import hashlib, numpy as np, av
    if any(h in path for h in CVP.FORBIDDEN_HINTS) or not path.endswith('.mp4') or '/clips/' not in path: raise Refused('not an original clip: %s' % path)
    R2 = CVP._module('h_prefix_r2_core'); c = av.open(path)
    try: fr, tr = R2.decode_traced(c, CFT_NF, CVP.FPS)
    except R2.Refused as e: raise Refused('%s: %s' % (path, e))
    finally: c.close()
    fd = CVP.full_decode_count(path)
    if fd['frames'] != CFT_NF or fr.shape != (CFT_NF, CVP.H, CVP.W, 3) or fr.dtype != np.uint8: raise Refused('%s: %d frames / %s (exactly 107 x 384 x 672 x 3 uint8 required)' % (path, fd['frames'], fr.shape))
    s17 = hashlib.sha256(np.ascontiguousarray(fr[:CVP.NPRE]).tobytes()).hexdigest()
    if s17 != fd['first17_sha256']: raise Refused('%s: two decodes of frames 0..16 differ' % path)
    return fr, dict(frames107_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), first17_sha256=s17)


CFT_NF = 107


def encode_full(smp, frames, torch):
    """the whole clip through the frozen VAE: encode_clip -> (1, 24, 32, 24, 42) -> patchify -> (8064, 96) float32 on the CPU, no gradient"""
    R2B = CVP._module('h_prefix_r2b_core')
    def fn(s, f):
        lat = s.encode_clip(f)
        if tuple(lat.shape) != (1, 24, NL, CVP.H // 16, CVP.W // 16): raise Refused('whole-clip latent shape %s' % (tuple(lat.shape),))
        r = s.patchify(lat); r = r.reshape(-1, r.shape[-1])
        if tuple(r.shape) != CFT.X0_SHAPE: raise Refused('whole-clip rows %s' % (tuple(r.shape),))
        return r.float().cpu()
    try: return R2B.encode_nograd(torch, fn, smp, frames)
    except R2B.R2.Refused as e: raise Refused(str(e))


def check_segment(r1, r2, prefix_rows, torch):
    """bitwise repeat, finite, and the diagnostic against the independent prefix: d0 = max |rows[:5P] - prefix| <= 0.05 and d0 < d at a one-latent shift"""
    if not torch.equal(r1, r2): raise Refused('the clip encoded twice differs')
    if not bool(torch.isfinite(r1).all()): raise Refused('non-finite whole-clip rows')
    d0 = float((r1[:NC * P] - prefix_rows).abs().max()); d1 = float((r1[P:(NC + 1) * P] - prefix_rows).abs().max())
    f = r1[NC * P:]; stats = dict(d0=d0, d_shift1=d1, future_mean=float(f.mean()), future_std=float(f.std()), future_absmax=float(f.abs().max()), prefix_std=float(prefix_rows.std()))
    if not d0 <= DIAG_BOUND: raise Refused('whole-clip rows 0..5P differ from the independent prefix by %.4g (> %.2g): layout / scale / identity' % (d0, DIAG_BOUND))
    if not d0 < d1: raise Refused('no time alignment: d0 %.4g is not below the one-latent-shift value %.4g' % (d0, d1))
    return stats


def write_future_target(out_dir, seg, fut, meta):
    """one clean_fm_target record: npz with ONLY 'future_rows' (6804, 96) float32 + json; never overwritten -> npz sha256"""
    import numpy as np
    if not isinstance(fut, np.ndarray) or fut.shape != CFT.FUTURE_SHAPE or fut.dtype != np.float32 or not np.isfinite(fut).all(): raise Refused('future rows must be finite (6804, 96) float32')
    if meta.get('source') != CFT.TARGET_SOURCE or list(meta.get('latent_frames') or []) != list(range(NC, NL)): raise Refused('target meta: source / latent frames')
    for k in ('encoder_identity_sha256', 'video_sha256', 'frames107_sha256'):
        if not CVP.HEX64.match(str(meta.get(k, ''))): raise Refused('target meta lacks %s' % k)
    base = os.path.join(out_dir, '%s__%s' % (seg['dataset'], seg['stem'])); p, pj = base + '.npz', base + '.json'
    if os.path.lexists(p) or os.path.lexists(pj): raise Refused('exists (never overwritten): %s' % p)
    tmp = base + '.tmp%d.npz' % os.getpid(); np.savez(tmp, future_rows=fut); os.replace(tmp, p); h = CVP.sha256_file(p)
    tj = pj + '.tmp%d' % os.getpid()
    with open(tj, 'w') as f: json.dump(dict(meta, key=list(CVP.segment_key(seg)), label=seg['label'], npz=os.path.basename(p), npz_sha256=h), f, indent=1, sort_keys=True)
    os.replace(tj, pj); return h


def consume(index_path, index_sha, segs):
    """the only way to the targets: a legal index (trusted sha256, status OK, the lock's identity list, one entry per segment) -> [(seg, npz, json)]"""
    CVP.trusted(index_sha, 'target index')
    if not os.path.isfile(index_path) or os.path.basename(index_path) != 'index.json': raise Refused('no legal target index: %s' % index_path)
    if CVP.sha256_file(index_path) != index_sha: raise Refused('target index sha256 is not the trusted one')
    with open(index_path) as f: I = json.load(f)
    if I.get('status') != 'OK' or I.get('identity') != identity_of(segs) or len(I.get('segments') or []) != len(segs): raise Refused('target index not OK or not this lock')
    d = os.path.join(os.path.dirname(os.path.realpath(index_path)), 'future_rows'); out = []
    for s, e in zip(segs, I['segments']):
        if tuple(e.get('key') or ()) != CVP.segment_key(s): raise Refused('target index entry order / key differs at %s' % s['stem'])
        b = os.path.join(d, '%s__%s' % (s['dataset'], s['stem']))
        if CVP.sha256_file(b + '.npz') != e.get('npz_sha256'): raise Refused('%s: target npz differs from the index' % s['stem'])
        out.append((s, b + '.npz', b + '.json'))
    return out


# ---------------------------------------------------------------- the GPU job ---------------------------------------------------------------------
def run(a, dw=DW, load_sampler=None, device='cuda', declared=None):
    if not os.path.isabs(a.out) or os.path.lexists(a.out): print('CFE_REFUSED output must be a new absolute folder:', a.out); return 2
    import traceback, numpy as np, torch, av, diffusers
    CVP.preload(); R2, R2B = CVP._module('h_prefix_r2_core'), CVP._module('h_prefix_r2b_core')
    rep = dict(status='STOP', problems=[], producer='clean_fm_encode_r2.py', script_sha256=CVP.sha256_file(os.path.abspath(__file__))); t0 = time.time(); per, fails, written = [], [], []; cuda = device == 'cuda'
    try:
        if cuda and not torch.cuda.is_available(): raise Refused('no GPU')
        enc_id = R2B.encoder_identity(os.path.join(a.model, 'vae'), ENC_CODE); enc_sha = CVP.jsha(enc_id); flags = R2B.set_flags(torch.backends, 'A')
        if load_sampler is None:
            import cache_lat as CL; load_sampler = CL.load_sampler
        smp = load_sampler(a.model, torch.device(device))
        if getattr(smp, 'T', 'missing') is not None: raise Refused('the sampler carries a transformer: only the VAE may be loaded')
        rep.update(encoder_identity=enc_id, encoder_identity_sha256=enc_sha, flags=flags, env=R2B.env_identity(torch, av=av, diffusers=diffusers))
        w = encode_full(smp, np.zeros((CFT_NF, CVP.H, CVP.W, 3), np.uint8), torch); rep['warmup'] = dict(done=True, rows_shape=list(w.shape))   # r2: before any guard
        with CVP.ReadGuard(files=[a.split, a.smoke]): segs, lock, S = CVP.lock_split(a.split, a.split_sha256, a.smoke, a.smoke_sha256)
        mf = [os.path.join(dw, S['inputs'][k]['path']) for k in CVP.MANIFEST_KEY.values()]; tj = [os.path.join(dw, CVP.SETS[d], 'time.json') for d in CVP.SETS]
        with CVP.ReadGuard(files=mf + tj): CVP.manifest_check(dw, segs, S, declared)
        with CVP.ReadGuard(files=[a.prefix_index]): I, pent, pdir = check_prefix_index(a.prefix_index, a.prefix_index_sha256, segs, lock)
        if I['encoder_identity_sha256'] != enc_sha: raise Refused('the encoder identity differs from the prefix index (another VAE or encoder code)')
        rep.update(lock=lock, prefix_index_sha256=a.prefix_index_sha256)
        os.makedirs(a.out); tdir = os.path.join(a.out, 'future_rows'); os.makedirs(tdir)
        if cuda: torch.cuda.reset_peak_memory_stats()
        vids = {s['stem']: os.path.join(dw, CVP.SETS[s['dataset']], s['mp4']) for s in segs}; ctrl = {}
        with CVP.ReadGuard(files=list(vids.values()), dirs=[pdir, tdir], out=a.out):                  # tdir: the read-back of what was just written
            for s in segs:
                ts = time.time()
                try:
                    prows, pmeta = prefix_record(pdir, s, pent[s['stem']], enc_sha, torch); fr, fm = read_full_clip(vids[s['stem']])
                    if CVP.sha256_file(vids[s['stem']]) != pmeta['video_sha256']: raise Refused('video sha256 differs from the prefix record')
                    if fm['first17_sha256'] != pmeta['frames_sha256']: raise Refused('frames 0..16 of the full decode differ from the prefix record (frame order / source)')
                    R2B.check_flags(torch.backends, 'A'); r1 = encode_full(smp, fr, torch); r2 = encode_full(smp, fr, torch); st = check_segment(r1, r2, prows, torch)
                    fut = r1[NC * P:].clone()
                    meta = dict(source=CFT.TARGET_SOURCE, encoder_identity_sha256=enc_sha, video_sha256=pmeta['video_sha256'], frames107_sha256=fm['frames107_sha256'],
                                prefix_frames_sha256=pmeta['frames_sha256'], latent_frames=list(range(NC, NL)), rows_layout='latent frame major: row = (f - 5) * 252 + token, f = 5..31',
                                scale='normalised posterior mode, as the prefix record', diag=st, repeat_equal=True, flags=flags,
                                reading='targets only; the model receives the decoded frames 0..16 from the prefix record (lookahead scope note)')
                    h = write_future_target(tdir, s, fut.numpy(), meta); b = os.path.join(tdir, '%s__%s' % (s['dataset'], s['stem']))
                    js = CVP.sha256_file(b + '.json'); written.append(dict(npz=b + '.npz', npz_sha256=h, json=b + '.json', json_sha256=js))
                    back, _ = CFT.load_future_target(b + '.npz', b + '.json', s, pmeta, torch)
                    if not torch.equal(back, fut): raise Refused('the record does not read back bit-identical through clean_fm_target')
                    per.append(dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h, json_sha256=js, diag=st, seconds=round(time.time() - ts, 2)))
                except (Refused, R2.Refused) as e: fails.append(dict(key=list(CVP.segment_key(s)), label=s['label'], reason='%s: %s' % (type(e).__name__, e), seconds=round(time.time() - ts, 2)))
            for name, p in (('latent_cache', os.path.join(dw, CVP.SETS['nvx30'], 'lpd', 'lat_full.npy')), ('checkpoint', os.path.join(dw, 'runs', 'lpd-s5', 'g1-main-8k', 'ckpt_best.pt'))):
                try:
                    with open(p, 'rb'): ctrl[name] = 'NOT REFUSED'
                except Refused: ctrl[name] = 'refused before reading'
        bad = [k for k, v in ctrl.items() if v != 'refused before reading']
        rep.update(status='OK' if not fails and not bad and len(per) == len(segs) == CVP.N_TRAIN + CVP.N_VAL else 'STOP', problems=(['controls not refused: %s' % bad] if bad else []) + ['%d segment(s) failed' % len(fails)] * bool(fails),
                   identity=identity_of(segs), controls=ctrl, note='future_rows only (latent frames 5..31); rows 0..5P of the whole-clip encode were used only for the diagnostic and never stored')
    except (Refused, R2.Refused) as e:
        rep['problems'].append('%s: %s' % (type(e).__name__, e))
    except Exception as e:                                                          # r2: CUDA OOM, library errors, anything else
        rep['problems'].append('%s: %s' % (type(e).__name__, e)); rep['traceback_tail'] = traceback.format_exc()[-4000:]
    rep.update(segments=per, failures=fails, peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda and torch.cuda.is_available() else None, seconds=round(time.time() - t0, 1))
    if rep['status'] != 'OK': rep['partial_records'] = [dict(x, status='partial: NOT consumable (no index.json; consume() requires index.json with status OK)') for x in written]
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, 'index.json' if rep['status'] == 'OK' else 'STOP.json')
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w') as f: json.dump(rep, f, indent=1, sort_keys=True, default=str)
    print('CFE_DONE %s | %d written, %d failed, %d partial | %s' % (rep['status'], len(per), len(fails), len(rep.get('partial_records', [])), p), flush=True)
    return 0 if rep['status'] == 'OK' else 7


# ---------------------------------------------------------------- self-test (CPU, synthetic) -------------------------------------------------------
def selftest():
    import shutil, tempfile, numpy as np, torch
    import selftest_clean_video_prefix_cpu as SV                                    # frozen: synth_frames, write_mp4
    sys.path.insert(0, SV.H3E_DIR); import h3e_core as H3E
    R = []
    def case(name, ok, info=''):
        R.append(bool(ok)); print('%s %-84s %s' % ('PASS' if ok else 'FAIL', name, str(info)[:100]), flush=True)
    def refused(f):
        try: f(); return False
        except Refused: return True
    class MockSmp:                                                                  # chunk-faithful mock VAE (17-frame chunks: 1, 4, 4, 4, 4 frames; tail 1, 4)
        def encode_clip(s, frames):
            fr = np.asarray(frames); T = len(fr); groups, i = [], 0
            for _ in range((T - 5) // 17): groups += [[i], list(range(i + 1, i + 5)), list(range(i + 5, i + 9)), list(range(i + 9, i + 13)), list(range(i + 13, i + 17))]; i += 17
            groups += [[i], list(range(i + 1, i + 5))]; lat = np.zeros((1, 24, len(groups), CVP.H // 16, CVP.W // 16), np.float32)
            for g, ix in enumerate(groups):
                m = fr[ix].astype(np.float32).mean(0).reshape(CVP.H // 16, 16, CVP.W // 16, 16, 3).mean((1, 3))
                for ch in range(24): lat[0, ch, g] = m[..., ch % 3] / 255.0 * (1 + ch / 8.0)
            return torch.from_numpy(lat)
        def encode_ctx(s, frames): return H3E.Sampler.encode_ctx(s, frames)
        patchify = staticmethod(H3E.Sampler.patchify)
    CVP.preload(); smp = MockSmp(); tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None)
    try:
        segs = [dict(label='train' if i < 64 else 'val', dataset='nvx30', run='towers_%08x_%d' % (i, i), camera='CamB', stem='nv_towers_%08x_%d' % (i, i)) for i in range(72)]
        vd = os.path.join(tmp, 'v', 'nvx30', 'clips'); A = SV.synth_frames(107, 5); B = SV.synth_frames(107, 5, alt_from=17); p0, p1 = os.path.join(vd, segs[0]['stem'] + '.mp4'), os.path.join(vd, 'nv_alt.mp4')
        SV.write_mp4(p0, A); SV.write_mp4(p1, B)
        fr, fm = read_full_clip(p0); pf = CVP.read_prefix_frames(p0)
        case('F1 independent full decode: 107 frames; frames 0..16 equal the prefix reader\'s (sha256)', fr.shape[0] == 107 and fm['first17_sha256'] == pf.meta['frames_sha256'])
        SV.write_mp4(os.path.join(vd, 'nv_106.mp4'), A[:106]); SV.write_mp4(os.path.join(vd, 'nv_f25.mp4'), A, fps=25)
        case('F2 a 106-frame clip and a 25 fps clip are refused', refused(lambda: read_full_clip(os.path.join(vd, 'nv_106.mp4'))) and refused(lambda: read_full_clip(os.path.join(vd, 'nv_f25.mp4'))))
        prows = CVP.encode_prefix(smp, pf, torch); r1 = encode_full(smp, fr, torch); r2 = encode_full(smp, fr, torch); st = check_segment(r1, r2, prows, torch)
        case('F3 whole-clip rows (8064, 96); repeat bitwise equal; d0 vs the independent prefix within 0.05 and below the one-latent shift', tuple(r1.shape) == (8064, 96) and st['d0'] <= DIAG_BOUND and st['d0'] < st['d_shift1'], st)
        frb, _ = read_full_clip(p1); rb = encode_full(smp, frb, torch)
        case('F4 frames 17..106 changed: future rows change, rows 0..5P do not (the prefix side never sees the future)', torch.equal(rb[:NC * P], r1[:NC * P]) and not torch.equal(rb[NC * P:], r1[NC * P:]))
        case('F5 another clip\'s prefix, a one-latent shift, a non-repeat: each refused', refused(lambda: check_segment(r1, r1, torch.roll(prows, P, 0), torch)) and refused(lambda: check_segment(r1, r1, prows + 0.5, torch))
             and refused(lambda: check_segment(r1, r1 + 1e-3, prows, torch)))
        enc, vid = 'a' * 64, CVP.sha256_file(p0); pdir = os.path.join(tmp, 'pidx', 'prefix_rows'); os.makedirs(pdir); ent = []
        for s in segs:
            h = CVP.write_prefix_cache(pdir, s, {'rows': prows.numpy()}, dict(source='base_vae', encoder_identity_sha256=enc, frames_sha256=pf.meta['frames_sha256'], video_sha256=vid))
            ent.append(dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h))
        ip = os.path.join(tmp, 'pidx', 'index.json')
        with open(ip, 'w') as f: json.dump(dict(status='OK', identity=identity_of(segs), segments=ent, encoder_identity_sha256=enc), f)
        I, pent, pd = check_prefix_index(ip, CVP.sha256_file(ip), segs); pr0, pm0 = prefix_record(pd, segs[0], pent[segs[0]['stem']], enc, torch)
        sw = identity_of(segs); sw[0], sw[1] = sw[1], sw[0]; ip2 = os.path.join(tmp, 'pidx', 'index_sw.json')
        with open(ip2, 'w') as f: json.dump(dict(status='OK', identity=sw, segments=ent, encoder_identity_sha256=enc), f)
        case('F6 the prefix index: accepted with its trusted hash; no hash, a wrong hash, a swapped identity order, another encoder: each refused', torch.equal(pr0, prows) and all(refused(f) for f in (
            lambda: check_prefix_index(ip, None, segs), lambda: check_prefix_index(ip, '0' * 64, segs), lambda: check_prefix_index(ip2, CVP.sha256_file(ip2), segs), lambda: prefix_record(pd, segs[0], pent[segs[0]['stem']], 'b' * 64, torch))))
        out = os.path.join(tmp, 'out'); td = os.path.join(out, 'future_rows'); os.makedirs(td); fut = r1[NC * P:].clone()
        meta = dict(source=CFT.TARGET_SOURCE, encoder_identity_sha256=enc, video_sha256=vid, frames107_sha256=fm['frames107_sha256'], latent_frames=list(range(NC, NL)))
        hs = [write_future_target(td, s, fut.numpy(), meta) for s in segs]; b0 = os.path.join(td, 'nvx30__' + segs[0]['stem'])
        back, _ = CFT.load_future_target(b0 + '.npz', b0 + '.json', segs[0], pm0, torch)
        case('F7 written records read back bit-identical through clean_fm_target; only future_rows stored', torch.equal(back, fut) and list(np.load(b0 + '.npz').files) == ['future_rows'])
        case('F8 refused: an overwrite, non-finite rows, a whole-clip array, another segment\'s record (identity)', all(refused(f) for f in (
            lambda: write_future_target(td, segs[0], fut.numpy(), meta), lambda: write_future_target(os.path.join(tmp, 'x'), segs[0], np.full(CFT.FUTURE_SHAPE, np.nan, np.float32), meta),
            lambda: write_future_target(os.path.join(tmp, 'x'), segs[0], r1.numpy(), meta), lambda: CFT.load_future_target(b0 + '.npz', b0 + '.json', segs[1], pm0, torch))))
        with open(os.path.join(out, 'STOP.json'), 'w') as f: json.dump(dict(status='STOP'), f)
        ix = os.path.join(out, 'index.json'); refused_before = refused(lambda: consume(ix, '0' * 64, segs)) and refused(lambda: consume(os.path.join(out, 'STOP.json'), CVP.sha256_file(os.path.join(out, 'STOP.json')), segs))
        with open(ix, 'w') as f: json.dump(dict(status='OK', identity=identity_of(segs), segments=[dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h) for s, h in zip(segs, hs)]), f)
        got = consume(ix, CVP.sha256_file(ix), segs)
        case('F9 consume: no index / only STOP.json refused; a legal index gives 72 records in lock order; a wrong hash refused', refused_before and len(got) == 72 and os.path.realpath(got[0][1]) == os.path.realpath(b0 + '.npz') and refused(lambda: consume(ix, 'f' * 64, segs)))
        # ---- G (r2): run() end to end on CPU under the REAL guards with the mock sampler; its prefix index is made by clean_video_prefix_gpu_r2.run itself
        import argparse as AP, clean_video_prefix_gpu_r2 as G2
        R2B = CVP._module('h_prefix_r2b_core'); root = os.path.join(tmp, 'tree'); os.makedirs(root); spl, smk = SV.make_split_tree(root); hsp, hsm = CVP.sha256_file(spl), CVP.sha256_file(smk)
        L, _, _ = CVP.lock_split(spl, hsp, smk, hsm)
        for k, s_ in enumerate(L): SV.write_mp4(os.path.join(root, CVP.SETS[s_['dataset']], s_['mp4']), SV.synth_frames(107, 200 + k))
        mdir = os.path.join(tmp, 'model'); os.makedirs(os.path.join(mdir, 'vae'))
        with open(os.path.join(mdir, 'vae', 'config.json'), 'w') as f: f.write('{}')
        ms = MockSmp(); ms.T = None; CVP.SECTION.clear(); pout = os.path.join(tmp, 'prefix_out')
        rcp = G2.run(AP.Namespace(split=spl, split_sha256=hsp, smoke=smk, smoke_sha256=hsm, out=pout, model=mdir), dw=root, load_sampler=lambda m, d: ms, device='cpu', declared=SV.DECL)
        pix = os.path.join(pout, 'index.json'); hpi = CVP.sha256_file(pix) if os.path.exists(pix) else None
        def cfe(tag, smp_, **kw):
            out = os.path.join(tmp, 'cfe_' + tag)
            ns = AP.Namespace(split=spl, split_sha256=hsp, smoke=smk, smoke_sha256=hsm, prefix_index=pix, prefix_index_sha256=kw.get('hpi', hpi), out=out, model=mdir)
            rc = run(ns, dw=root, load_sampler=lambda m, d: smp_, device='cpu', declared=SV.DECL); fn = os.path.join(out, 'index.json' if rc == 0 else 'STOP.json')
            if not os.path.exists(fn): return rc, None, out
            with open(fn) as f: return rc, json.load(f), out
        rc, ixr, o1 = cfe('ok', ms); tg = lambda o, s_, e: os.path.join(o, 'future_rows', '%s__%s.%s' % (s_['dataset'], s_['stem'], e))
        okg = rc == 0 and rcp == 0 and ixr is not None and len(ixr['segments']) == 72 and all(CVP.sha256_file(tg(o1, s_, 'npz')) == e['npz_sha256'] and CVP.sha256_file(tg(o1, s_, 'json')) == e['json_sha256'] for s_, e in zip(L, ixr['segments']))
        case('G1 run() under the real guards, prefix index from gpu_r2: index.json, 72 records with npz / json sha256, warm-up, flags A, env versions, controls refused, d0 within bound',
             okg and ixr['warmup']['done'] and ixr['flags'] == R2B.STAGE_FLAGS['A'] and 'diffusers' in ixr['env'] and 'pyav' in ixr['env'] and set(ixr['controls'].values()) == {'refused before reading'}
             and all(e['diag']['d0'] <= DIAG_BOUND for e in ixr['segments']), (rcp, rc, (ixr or {}).get('problems')))
        pr0 = os.path.join(pout, 'prefix_rows', '%s__%s' % (L[0]['dataset'], L[0]['stem'])); prw, pmt = CFT.load_prefix_rows(pr0 + '.npz', pr0 + '.json', L[0], torch)
        got2 = consume(os.path.join(o1, 'index.json'), CVP.sha256_file(os.path.join(o1, 'index.json')), L); ftr, _ = CFT.load_future_target(got2[0][1], got2[0][2], L[0], pmt, torch)
        case('G2 consume + the real adapter: prefix rows from the prefix record, future rows (6804, 96) from the target record (which holds only future_rows)', len(got2) == 72 and tuple(prw.shape) == (1260, 96)
             and tuple(ftr.shape) == (6804, 96) and list(np.load(got2[0][1]).files) == ['future_rows'])
        SV.write_mp4(os.path.join(root, CVP.SETS[L[4]['dataset']], L[4]['mp4']), SV.synth_frames(106, 204)); rc, st, o3 = cfe('short', ms)
        case('G3 a 106-frame clip at segment 5: STOP.json (exit 7), no index.json, the stem among the failures, the other 71 records listed as partial / NOT consumable',
             rc == 7 and st is not None and not os.path.exists(os.path.join(o3, 'index.json')) and any(L[4]['stem'] in str(x['key']) for x in st['failures']) and len(st['partial_records']) == 71
             and all('NOT consumable' in x['status'] for x in st['partial_records']), (rc, (st or {}).get('problems')))
        class OomSmp(MockSmp):
            n = 0
            def encode_clip(s_, frames):
                OomSmp.n += 1
                if OomSmp.n == 4: raise RuntimeError('CUDA out of memory (mock)')
                return MockSmp.encode_clip(s_, frames)
        om = OomSmp(); om.T = None; rc, st, o4 = cfe('oom', om)
        case('G4 an exception that is not Refused (mock CUDA OOM at segment 2): STOP.json with its type and a traceback tail, 1 record listed as partial',
             rc == 7 and st is not None and any(p_.startswith('RuntimeError') for p_ in st['problems']) and 'traceback_tail' in st and len(st['partial_records']) == 1, (rc, (st or {}).get('problems')))
        hb = CVP.sha256_file(os.path.join(o1, 'index.json'))
        rc5 = run(AP.Namespace(split=spl, split_sha256=hsp, smoke=smk, smoke_sha256=hsm, prefix_index=pix, prefix_index_sha256=hpi, out=o1, model=mdir), dw=root, load_sampler=lambda m, d: ms, device='cpu', declared=SV.DECL)
        case('G5 an existing output folder -> exit 2, nothing touched', rc5 == 2 and CVP.sha256_file(os.path.join(o1, 'index.json')) == hb)
        rc, st, o6 = cfe('nohash', ms, hpi=None)
        case('G6 no trusted prefix-index hash -> STOP.json (exit 7) before any record is written', rc == 7 and st is not None and st['partial_records'] == [] and not os.path.isdir(os.path.join(o6, 'future_rows')))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('CFE_SELFTEST %s: %d cases, %d failed' % ('OK' if all(R) else 'FAILED', len(R), R.count(False)), flush=True); return 0 if all(R) else 1


def main():
    if sys.argv[1:] == ['--selftest']: return selftest()
    ap = argparse.ArgumentParser()
    for k in ('--split', '--split-sha256', '--smoke', '--smoke-sha256', '--prefix-index', '--prefix-index-sha256', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--encode', action='store_true', required=True); ap.add_argument('--model', default=MODEL); return run(ap.parse_args())


if __name__ == '__main__': sys.exit(main())

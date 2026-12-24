#!/usr/bin/env python3
"""selftest_clean_video_prefix_cpu.py -- session 3: CPU synthetic self-test of clean_video_prefix.py (DESIGN_clean_video_prefix.md section 6). Seeds fixed;
only temporary files under $TMPDIR; no real data, no VAE, no GPU.
  split    split.json / smoke_inputs.json are made by clean_split's OWN run() on synthetic manifests (the producer's round trip), then tampered
  video    clips written with PyAV (mpeg4, no B-frames) and read back by the two production readers; a fake container drives decode_traced's read-ahead
  encode   the real h3e_core.Sampler.encode_ctx padding and the real diffusers patchify around a chunk-faithful mock VAE
  verify72 end to end on a synthetic 72-segment tree
Prints 'CVP_SELFTEST OK: <n> cases, 0 failed' as its last line."""
import os, sys, json, types, shutil, fractions, tempfile, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clean_video_prefix as CVP
H3E_DIR = CVP.DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx'; CS_DIR = CVP.S5 + '/clean_split_v1'
DECL = {'mt3sub30': list(range(13, 30)), 'nvx30': list(range(13, 30))}


def synth_frames(n, seed, h=CVP.H, w=CVP.W, alt_from=None):
    """smooth synthetic frames (survive lossy coding): a gradient plus a moving square; from frame alt_from on the square follows another path"""
    rng = np.random.RandomState(seed); yy, xx = np.mgrid[0:h, 0:w]; base = np.zeros((h, w, 3), np.uint8)
    base[..., 0] = (xx * 255 // w).astype(np.uint8); base[..., 1] = (yy * 255 // h).astype(np.uint8); base[..., 2] = rng.randint(40, 200)
    out = np.repeat(base[None], n, 0)
    for t in range(n):
        s = t if alt_from is None or t < alt_from else t + 50
        x0 = (20 + 15 * s) % (w - 80); y0 = (30 + 7 * s) % (h - 80); out[t, y0:y0 + 64, x0:x0 + 64] = ((37 * s) % 255, 255 - (11 * s) % 255, 128)
    return out


def write_mp4(path, frames, fps=30):
    import av
    os.makedirs(os.path.dirname(path), exist_ok=True)
    c = av.open(path, 'w'); s = c.add_stream('mpeg4', rate=fps); s.width, s.height, s.pix_fmt = int(frames.shape[2]), int(frames.shape[1]), 'yuv420p'
    for f in frames:
        for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format='rgb24')): c.mux(pk)
    for pk in s.encode(): c.mux(pk)
    c.close()


def wjson(path, obj):
    with open(path, 'w') as f: json.dump(obj, f, indent=1, sort_keys=True)
    return path


def make_split_tree(root):
    """synthetic manifests + lists in clean_split's layout, then clean_split.run() itself -> (split.json, smoke_inputs.json)"""
    sys.path.insert(0, CS_DIR); import clean_split as CS
    mt, nv, i = [], [], 0
    while len(mt) < 120 or sum(1 for r in mt if CS.bucket(r['stem']) == 1) < 14:
        sc = ('billiards', 'towers')[i % 2]; run = '%s_%08x_%d' % (sc, 0xabc00000 + i, 1000 + i)
        mt.append(dict(stem='nv_' + run, scene=sc, run=run, camera='CamA', src_set='mt3sub', mp4='clips/nv_%s.mp4' % run, fps=30, time_mode='seq30', src_frames=list(range(13, 120)))); i += 1
    for j in range(150):
        sc = ('dominoes', 'towers')[j % 2]; run = '%s_%08x_%d' % (sc, 0xdef00000 + j, 5000 + j)
        nv.append(dict(stem='nv_' + run, scene=sc, run=run, camera='CamB', src_set='nvx', mp4='clips/nv_%s.mp4' % run, shard=6, in_mt3=True, fps=30, time_mode='seq30', src_frames=list(range(13, 120))))
    for ds, rows in (('mt3sub30', mt), ('nvx30', nv)):
        d = os.path.join(root, 'data/nvsynth', ds); os.makedirs(os.path.join(d, 'lists'), exist_ok=True)
        with open(os.path.join(d, 'manifest.jsonl'), 'w') as f: f.write(''.join(json.dumps(r) + '\n' for r in rows))
    test = [r['stem'] for r in mt if CS.bucket(r['stem']) != 1][:5]; ho1 = [r['stem'] for r in nv if CS.bucket(r['stem']) == 0]
    with open(os.path.join(root, 'data/nvsynth/mt3sub30/lists/heldout_sub_nv.txt'), 'w') as f: f.write(''.join(s + '\n' for s in test))
    os.makedirs(os.path.join(root, 'data/nvsynth/nvx/lists'), exist_ok=True)
    with open(os.path.join(root, 'data/nvsynth/nvx/lists/md5_heldout_nv.txt'), 'w') as f: f.write(''.join(s + '\n' for s in ho1))
    out = os.path.join(root, 'split_out'); CS.run(root, out)
    return os.path.join(out, 'split.json'), os.path.join(out, 'smoke_inputs.json')


def resign(S, M):
    """recompute every digest clean_split derives from the content (an adversary who rewrites consistently)"""
    S['split_sha256'] = {l: CVP.jsha(S['splits'][l]) for l in CVP.LABELS}; S['assignment_sha256'] = CVP.jsha(sorted([r, l] for l in CVP.LABELS for r in S['splits'][l]))
    S['content_sha256'] = CVP.jsha({k: S[k] for k in CVP.CONTENT_KEYS}); M['content_sha256'] = S['content_sha256']


class _FF:
    def __init__(s, arr, pts): s.arr, s.pts, s.pict_type = arr, pts, 'P'
    def to_ndarray(s, format=None): return s.arr


class _FP:
    def __init__(s, pts, out): s.pts, s._out = pts, out
    def decode(s): return s._out


class _FC:
    """a container with the interface decode_traced uses; its decoder outputs each frame one packet late (a reordering read-ahead)"""
    def __init__(s, frames, skip=None):
        s.streams = types.SimpleNamespace(video=[types.SimpleNamespace(average_rate=30, time_base=fractions.Fraction(1, 30))]); s.frames, s.skip = frames, skip
    def demux(s, stream):
        idx = [i for i in range(len(s.frames)) if i != s.skip]
        for j, i in enumerate(idx): yield _FP(i, [] if j == 0 else [_FF(s.frames[idx[j - 1]], idx[j - 1])])
    def close(s): pass


def main():
    import torch
    R = []
    def case(name, ok, info=''):
        R.append(bool(ok)); print('%s %-86s %s' % ('PASS' if ok else 'FAIL', name, str(info)[:110]), flush=True)
    def tech(name, f):
        try: f(); case(name, False, 'no refusal')
        except CVP.Refused as e: case(name, True, str(e)[:100])
    def refused(f):
        try: f(); return False
        except CVP.Refused: return True
    CVP.preload(); R2 = CVP._module('h_prefix_r2_core')
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None)
    try:
        # ---- L: the lock, on clean_split's own output
        sp, sm = make_split_tree(tmp); hs, hm = CVP.sha256_file(sp), CVP.sha256_file(sm)
        segs, lock, S = CVP.lock_split(sp, hs, sm, hm)
        case('L1 the producer\'s own split: 64 train then 8 val segments, keys unique, identity digest recorded', len(segs) == 72 and [s['label'] for s in segs] == ['train'] * 64 + ['val'] * 8
             and len({CVP.segment_key(s) for s in segs}) == 72 and CVP.HEX64.match(lock['identity_sha256']) is not None)
        tech('L2 a split.json hash that is not the trusted one -> refused', lambda: CVP.lock_split(sp, '0' * 64, sm, hm))
        tech('L3 no valid trusted hash passed in (taken from nowhere) -> refused', lambda: CVP.lock_split(sp, hs, sm, 'abc'))
        with open(sp) as f: S0 = json.load(f)
        with open(sm) as f: M0 = json.load(f)
        def tampered(name, fS=None, fM=None, re_sign=False):
            Sx, Mx = json.loads(json.dumps(S0)), json.loads(json.dumps(M0))
            if fS: fS(Sx)
            if fM: fM(Mx)
            if re_sign: resign(Sx, Mx)
            a, b = wjson(os.path.join(tmp, name + '_split.json'), Sx), wjson(os.path.join(tmp, name + '_smoke.json'), Mx)
            return lambda: CVP.lock_split(a, CVP.sha256_file(a), b, CVP.sha256_file(b))
        tech('L4 smoke content_sha256 not the split\'s (files re-hashed, so only the content check can catch it) -> refused', tampered('l4', fM=lambda M: M.update(content_sha256='0' * 64)))
        tech('L5 a row whose stem is not nv_ + run -> refused', tampered('l5', fM=lambda M: M['runs'][0]['rows'][0].update(stem='nv_other')))
        tech('L6 a run with two rows -> refused', tampered('l6', fM=lambda M: M['runs'][0]['rows'].append(dict(M['runs'][0]['rows'][0], camera='Cam2'))))
        def to_test(Sx):
            r0 = Sx['smoke']['train'][0]; Sx['splits']['train'].remove(r0); Sx['splits']['test'] = sorted(Sx['splits']['test'] + [r0])
        tech('L7 a smoke run moved into test, every digest consistently re-signed -> refused', tampered('l7', fS=to_test, re_sign=True))
        tech('L8 two smoke runs swapped in order -> refused', tampered('l8', fM=lambda M: M['runs'].__setitem__(slice(0, 2), [M['runs'][1], M['runs'][0]])))
        # ---- A: the identity list against session 2's
        ident = [dict(label=s['label'], dataset=s['dataset'], run=s['run'], camera=s['camera'], stem=s['stem']) for s in segs]
        case('A1 the same 72 keys in the same order align; reversed: only the order differs (ignored when ordered=False)', CVP.align_keys(segs, ident) == [] and CVP.align_keys(segs, ident[::-1]) == ['same keys in a different order']
             and CVP.align_keys(segs, ident[::-1], ordered=False) == [])
        case('A2 a missing key, a changed camera, a repeated key, a changed label: each reported', all(CVP.align_keys(segs, x) for x in (ident[1:], [dict(ident[0], camera='X')] + ident[1:], ident + ident[:1], [dict(ident[0], label='val')] + ident[1:])))
        # ---- M: the manifest rows
        man = CVP.manifest_check(tmp, segs, S, DECL)
        case('M1 manifest rows of all 72 stems: fps 30, seq30, source frames 0..16 = 13..29', len(man) == 72 and all(v['src17'] == list(range(13, 30)) and v['n_src_frames'] == 107 for v in man.values()))
        t2 = os.path.join(tmp, 'tree2');
        for ds in CVP.SETS:
            os.makedirs(os.path.join(t2, CVP.SETS[ds]), exist_ok=True); shutil.copy(os.path.join(tmp, CVP.SETS[ds], 'manifest.jsonl'), os.path.join(t2, CVP.SETS[ds], 'manifest.jsonl'))
        with open(os.path.join(t2, CVP.SETS['mt3sub30'], 'manifest.jsonl'), 'a') as f: f.write('\n')
        tech('M2 a manifest that is not the one split.json was built from -> refused', lambda: CVP.manifest_check(t2, segs, S, DECL))
        s0 = segs[0]; r0 = dict(s0['row'], fps=30, time_mode='seq30', src_frames=list(range(13, 120)))
        bad = [dict(r0, fps=25), dict(r0, fps=True), dict(r0, time_mode='near24'), dict(r0, src_frames=list(range(13, 113))), dict(r0, src_frames=[13] + list(range(13, 119))),
               dict(r0, src_frames=list(range(12, 119))), dict(r0, camera='Other')]
        case('M3 a good row passes; fps 25, fps True, another time mode, 100 frames, not increasing, shifted prefix, another camera: each refused',
             CVP.check_manifest_row(r0, s0, DECL['mt3sub30'])['src17'] == list(range(13, 30)) and all(refused(lambda r=r: CVP.check_manifest_row(r, s0, DECL['mt3sub30'])) for r in bad))
        # ---- V: frames 0..16 from original videos
        vd = os.path.join(tmp, 'vid', 'mt3sub30', 'clips'); A = synth_frames(30, 1); B = synth_frames(30, 1, alt_from=17); Cb = A.copy(); Cb[16] = np.clip(Cb[16].astype(np.int16) + 40, 0, 255).astype(np.uint8)
        pa, pb, pc = (os.path.join(vd, 'nv_%s.mp4' % n) for n in ('a', 'b', 'c')); write_mp4(pa, A); write_mp4(pb, B); write_mp4(pc, Cb)
        fa, fb_, fc = CVP.read_prefix_frames(pa), CVP.read_prefix_frames(pb), CVP.read_prefix_frames(pc); fd = CVP.full_decode_count(pa)
        case('V1 two readers agree on an original clip: frames 0..16 returned; the full decode has 30 frames and the same first 17', len(fa) == 17 and fa.meta['returned_frames'] == list(range(17)) and fa.meta['readers_equal']
             and fd['frames'] == 30 and fd['first17_sha256'] == fa.meta['frames_sha256'], fa.meta['packets_beyond_prefix'])
        write_mp4(os.path.join(vd, 'nv_f25.mp4'), A, fps=25); tech('V2 a 25 fps clip -> refused', lambda: CVP.read_prefix_frames(os.path.join(vd, 'nv_f25.mp4')))
        write_mp4(os.path.join(vd, 'nv_short.mp4'), A[:10]); tech('V3 a clip of 10 frames -> refused', lambda: CVP.read_prefix_frames(os.path.join(vd, 'nv_short.mp4')))
        write_mp4(os.path.join(vd, 'nv_small.mp4'), synth_frames(20, 2, h=368, w=640)); tech('V4 a 368 x 640 clip -> refused', lambda: CVP.read_prefix_frames(os.path.join(vd, 'nv_small.mp4')))
        case('V5 frame 17, frames 0:18, frame -1, a request for 18 frames and a cache path: each refused', all(refused(f) for f in (lambda: fa[17], lambda: fa[0:18], lambda: fa[-1], lambda: CVP.read_prefix_frames(pa, n=18),
             lambda: CVP.read_prefix_frames(os.path.join(tmp, 'lpd', 'lat_full.mp4')))) and fa[16].shape == (CVP.H, CVP.W, 3) and fa[0:17].shape[0] == 17)
        case('V6 future frames changed (17..29), prefix the same: the decoded prefixes are bit-identical', np.array_equal(fa.array(), fb_.array()) and fa.meta['frames_sha256'] == fb_.meta['frames_sha256'])
        case('V7 frame 16 changed: the decoded prefix changes', fc.meta['frames_sha256'] != fa.meta['frames_sha256'])
        Fz = synth_frames(25, 3); Fz2 = Fz.copy(); Fz2[17:] = 0
        fr1, tr1 = R2.decode_traced(_FC(Fz), 17, 30); fr2, tr2 = R2.decode_traced(_FC(Fz2), 17, 30)
        case('V8 a decoder that reads one packet ahead: packet 17 fed (read-ahead recorded), only frames 0..16 returned, unchanged when frames 17.. change',
             tr1['packets_beyond_prefix'] == [17] and np.array_equal(fr1, Fz[:17]) and np.array_equal(fr1, fr2), tr1['packets_beyond_prefix'])
        try: R2.decode_traced(_FC(Fz, skip=5), 17, 30); ok9 = False
        except R2.Refused: ok9 = True
        case('V9 a decoded sequence with a missing frame (not consecutive) -> refused', ok9)
        # ---- E: the encode interface (real padding and patchify, mock VAE)
        sys.path.insert(0, H3E_DIR); import h3e_core as H3E
        class MockSmp:
            def __init__(s): s.calls = []
            def encode_clip(s, frames):
                fr = np.asarray(frames); T = len(fr); s.calls.append(fr.copy()); groups, i = [], 0
                for _ in range((T - 5) // 17): groups += [[i], list(range(i + 1, i + 5)), list(range(i + 5, i + 9)), list(range(i + 9, i + 13)), list(range(i + 13, i + 17))]; i += 17
                groups += [[i], list(range(i + 1, i + 5))]; lat = np.zeros((1, 24, len(groups), CVP.H // 16, CVP.W // 16), np.float32)
                for g, ix in enumerate(groups):
                    m = fr[ix].astype(np.float32).mean(0).reshape(CVP.H // 16, 16, CVP.W // 16, 16, 3).mean((1, 3))
                    for ch in range(24): lat[0, ch, g] = m[..., ch % 3] / 255.0 * (1 + ch / 8.0)
                return torch.from_numpy(lat)
            def encode_ctx(s, frames): return H3E.Sampler.encode_ctx(s, frames)
            patchify = staticmethod(H3E.Sampler.patchify)
        smp = MockSmp(); ra = CVP.encode_prefix(smp, fa, torch); last = smp.calls[-1]
        case('E1 the real encode_ctx pads the 17 frames with 5 copies of frame 16 (22 frames reach the encoder; nothing after frame 16)', last.shape[0] == 22 and np.array_equal(last[:17], fa.array())
             and all(np.array_equal(last[17 + k], fa.array()[16]) for k in range(5)))
        case('E2 rows (1260, 96) float32, finite, without a gradient graph; enc_ctx taken from xapp_x1b\'s source', tuple(ra.shape) == (1260, 96) and ra.dtype == torch.float32 and not ra.requires_grad
             and bool(torch.isfinite(ra).all()) and CVP.HEX64.match(CVP.SECTION['enc_ctx_source_sha256']) is not None)
        case('E3 the same prefix encoded twice: identical rows', torch.equal(ra, CVP.encode_prefix(smp, fa, torch)))
        fbr = fa.array().copy(); fbr[16] = np.clip(fbr[16].astype(np.int16) + 40, 0, 255).astype(np.uint8); rbr = CVP.encode_prefix(smp, CVP.PrefixFrames(fbr, {}), torch)
        case('E4 frame 16 brightened: rows of latent frames 0..3 unchanged, latent frame 4 (rows 1008..1259) changed (frame-major, chunk-local)', torch.equal(ra[:1008], rbr[:1008]) and not torch.equal(ra[1008:], rbr[1008:]))
        case('E5 two clips that differ only after frame 16: identical rows (reader + encoder)', torch.equal(ra, CVP.encode_prefix(smp, fb_, torch)))
        tech('E6 a raw frame array (not PrefixFrames) -> refused', lambda: CVP.encode_prefix(smp, fa.array(), torch))
        # ---- G: read guard and cache
        gdir = os.path.join(tmp, 'g'); os.makedirs(os.path.join(gdir, 'lpd')); os.makedirs(os.path.join(gdir, 'out')); ok_f = wjson(os.path.join(gdir, 'ok.json'), {'a': 1})
        lat_f = os.path.join(gdir, 'lpd', 'lat_full.npy'); np.save(lat_f, np.zeros(3, np.float32)); ck = os.path.join(gdir, 'w.pt'); wjson(ck, {})
        g = CVP.ReadGuard(files=[ok_f, lat_f, ck], out=os.path.join(gdir, 'out'))
        with g:
            got = json.load(open(ok_f)); w_ok = not refused(lambda: open(os.path.join(gdir, 'out', 'x.txt'), 'w').close())
            r_lat = refused(lambda: open(lat_f, 'rb')); r_np = refused(lambda: np.load(lat_f)); r_ck = refused(lambda: open(ck, 'rb')); r_w = refused(lambda: open(os.path.join(gdir, 'y.txt'), 'w'))
        case('G1 guard: a declared file reads and a write under the output folder works', got == {'a': 1} and w_ok)
        case('G2 guard: a latent cache (open and np.load), a checkpoint (even if declared) and a write outside the output folder: each refused before reading', r_lat and r_np and r_ck and r_w, (r_lat, r_np, r_ck, r_w))
        cdir = os.path.join(tmp, 'cache'); os.makedirs(cdir); meta = dict(source='base_vae', encoder_identity_sha256='1' * 64, frames_sha256=fa.meta['frames_sha256'])
        h1 = CVP.write_prefix_cache(cdir, segs[0], {'rows': ra.numpy()}, meta)
        case('G3 cache: clean base-VAE rows written (npz + json record, its sha256 returned)', CVP.HEX64.match(h1) is not None and os.path.exists(os.path.join(cdir, '%s__%s.json' % (segs[0]['dataset'], segs[0]['stem']))))
        case('G4 cache: overwrite, an extra key (h), float16 rows, a trainable source, no frames digest: each refused', all(refused(f) for f in (
            lambda: CVP.write_prefix_cache(cdir, segs[0], {'rows': ra.numpy()}, meta), lambda: CVP.write_prefix_cache(cdir, segs[1], {'rows': ra.numpy(), 'h': ra.numpy()}, meta),
            lambda: CVP.write_prefix_cache(cdir, segs[1], {'rows': ra.numpy().astype(np.float16)}, meta), lambda: CVP.write_prefix_cache(cdir, segs[1], {'rows': ra.numpy()}, dict(meta, source='g1_lora')),
            lambda: CVP.write_prefix_cache(cdir, segs[1], {'rows': ra.numpy()}, dict(meta, frames_sha256=None)))))
        # ---- X: verify72 end to end on a synthetic 72-segment tree
        for k, s in enumerate(segs): write_mp4(os.path.join(tmp, CVP.SETS[s['dataset']], s['mp4']), synth_frames(107, 100 + k))
        def v72(tag):
            out = os.path.join(tmp, 'v72_%s.json' % tag); rc = CVP.verify72(argparse.Namespace(split=sp, split_sha256=hs, smoke=sm, smoke_sha256=hm, out=out), declared=DECL, dw=tmp)
            with open(out) as f: return rc, json.load(f)
        rc, o = v72('ok')
        case('X1 verify72: 72 segments OK (exit 0), identity in lock order, both controls refused before reading', rc == 0 and o['status'] == 'OK' and len(o['segments']) == 72
             and [x['stem'] for x in o['identity']] == [s['stem'] for s in segs] and set(o['controls'].values()) == {'refused before reading'}, o.get('problems'))
        write_mp4(os.path.join(tmp, CVP.SETS[segs[3]['dataset']], segs[3]['mp4']), synth_frames(50, 7))
        rc, o = v72('short')
        case('X2 verify72: one clip of 50 frames -> REFUSED (exit 7), the problem names that stem', rc == 7 and o['status'] == 'REFUSED' and any(segs[3]['stem'] in p and '50 frames' in p for p in o['problems']), o.get('problems'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('CVP_SELFTEST %s: %d cases, %d failed' % ('OK' if all(R) else 'FAILED', len(R), R.count(False)), flush=True); return 0 if all(R) else 1


if __name__ == '__main__': sys.exit(main())

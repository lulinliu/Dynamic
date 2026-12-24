#!/usr/bin/env python3
"""clean_fm_target.py -- session 3 (NOTE_clean_fm_target_v1.md): the flow-matching TARGET adapter of the clean training round, kept apart from the prefix
reader. What train_p.PS.fm did with the whole-clip cache (x0 = D['lat'](ci); eps, na = rig.draw(gen); sa = rig.audio_sigma(sig);
video = rig.noised(x0, eps, sig); target = (x0 - eps)[NC P:]) is rebuilt here from TWO separately identified sources:
  prefix   the 5 P rows of the 17-frame re-encode only (clean_video_prefix_v1 record: key 'rows', source base_vae)
  future   the 27 P rows (latent frames 5..31) of an identity-checked target record (key 'future_rows', source 'base_vae_full_clip_reencode', same
           encoder identity and same video sha256 as the prefix record). The old lat_full caches (gt.npz clip index, old splits, no recorded VAE /
           video / code identity) are refused by default; NOTE section 3 gives the minimal re-encode path
  output   fm_batch -> dict(video, aud, sig, sa, x0, eps, target): exactly the loss-side arguments of session 5's clean_arms_v1.step_losses / fm_err.
           Nothing here feeds the state path: memory, mirror, carriers and inference take the prefix rows only (assert_state_input refuses anything else)
Narrow interface: no function takes a whole-clip (NL P, 96) tensor as a source. Real formulas: h3rig.Rig.draw / audio_sigma / noised, called unchanged.
Modes: --selftest (CPU, synthetic; temporary files under $TMPDIR). Exit 0 / 1 self-test failed."""
import os, sys, json, hashlib, tempfile

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (DW + '/srcfield/lpd', os.path.join(os.path.dirname(HERE), 'clean_video_prefix_v1')):
    if _p not in sys.path: sys.path.insert(0, _p)
import clean_video_prefix as CVP                                                    # frozen v1: Refused, HEX64, sha256_file, segment_key, align_keys
NC, NL, P, D = 5, 32, 252, 96
PREFIX_SHAPE, FUTURE_SHAPE, X0_SHAPE = (NC * P, D), ((NL - NC) * P, D), (NL * P, D)
TARGET_SOURCE = 'base_vae_full_clip_reencode'
Refused = CVP.Refused


def _rows(t, shape, what, torch):
    if not torch.is_tensor(t) or tuple(t.shape) != shape or t.dtype != torch.float32: raise Refused('%s must be a float32 tensor %s (got %s %s)' % (what, shape, tuple(getattr(t, 'shape', ())), getattr(t, 'dtype', None)))
    if not bool(torch.isfinite(t).all()): raise Refused('%s holds non-finite values' % what)
    return t


def _record(npz, js, key_name, shape, seg):
    """one npz + json record: exactly one array key, its shape / dtype, the npz sha256 named in the json, the segment key and label"""
    import numpy as np
    for p in (npz, js):
        if any(h in p for h in CVP.FORBIDDEN_HINTS): raise Refused('not an accepted record (cache / weight path): %s' % p)
    with open(js) as f: meta = json.load(f)
    if CVP.sha256_file(npz) != meta.get('npz_sha256'): raise Refused('%s: sha256 differs from its record' % npz)
    z = np.load(npz, allow_pickle=False)
    if list(z.files) != [key_name]: raise Refused('%s: keys %s (only %s accepted)' % (npz, list(z.files), key_name))
    a = z[key_name]
    if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all(): raise Refused('%s: %s %s (finite float32 %s required)' % (npz, a.shape, a.dtype, shape))
    if tuple(meta.get('key') or ()) != tuple(CVP.segment_key(seg)) or meta.get('label') != seg['label']: raise Refused('%s: identity %s / %s is not %s / %s' % (npz, meta.get('key'), meta.get('label'), list(CVP.segment_key(seg)), seg['label']))
    return a, meta


def load_prefix_rows(npz, js, seg, torch):
    """the 17-frame re-encode of one segment (clean_video_prefix_v1.write_prefix_cache record) -> (rows (1260, 96) float32 tensor, meta)"""
    a, meta = _record(npz, js, 'rows', PREFIX_SHAPE, seg)
    if meta.get('source') != 'base_vae' or not CVP.HEX64.match(str(meta.get('encoder_identity_sha256', ''))) or not CVP.HEX64.match(str(meta.get('video_sha256', ''))):
        raise Refused('%s: not a clean base-VAE prefix record with encoder identity and video sha256' % npz)
    return torch.from_numpy(a.copy()), meta


def load_future_target(npz, js, seg, prefix_meta, torch):
    """the 27 P future rows of one segment from a re-encode record -> (rows (6804, 96) float32 tensor, meta); refused unless its source, encoder
    identity and video sha256 match the prefix record of the SAME segment (old caches: default refused)"""
    a, meta = _record(npz, js, 'future_rows', FUTURE_SHAPE, seg)
    if meta.get('source') != TARGET_SOURCE: raise Refused('%s: source %r is not %s (unproven caches are refused)' % (npz, meta.get('source'), TARGET_SOURCE))
    for k in ('encoder_identity_sha256', 'video_sha256'):
        if not CVP.HEX64.match(str(meta.get(k, ''))) or meta.get(k) != prefix_meta.get(k): raise Refused('%s: %s differs from the prefix record' % (npz, k))
    if list(meta.get('latent_frames') or []) != list(range(NC, NL)): raise Refused('%s: latent frames %s (5..31 required)' % (npz, meta.get('latent_frames')))
    return torch.from_numpy(a.copy()), meta


def check_batch_identity(segs, records):
    """records = [dict(key=[dataset, run, camera, stem], label)] of the targets in hand vs the 72 locked segments: same keys, labels, order"""
    prob = CVP.align_keys(segs, [dict(zip(('dataset', 'run', 'camera', 'stem'), r['key']), label=r['label']) for r in records])
    if prob: raise Refused('target identity: %s' % '; '.join(prob))
    return True


def assemble_x0(prefix_rows, future_rows, torch):
    """x0 = [prefix rows of the 17-frame re-encode | future target rows]; nothing else is accepted (no whole-clip tensor)"""
    return torch.cat([_rows(prefix_rows, PREFIX_SHAPE, 'prefix rows', torch), _rows(future_rows, FUTURE_SHAPE, 'future rows', torch)], 0)


def fm_batch(rig, prefix_rows, future_rows, gen, sig, torch):
    """the loss-side inputs of one flow-matching step with the frozen formulas (h3rig.Rig.draw / audio_sigma / noised, train_p.PS.fm's order):
    -> dict(video, aud, sig, sa, x0, eps, target); target = (x0 - eps)[NC P:] is the velocity the render must predict on the future rows"""
    s = float(sig)
    if not (s == s) or not 0.0 < s <= 1.0: raise Refused('sigma %r outside (0, 1]' % (sig,))
    x0 = assemble_x0(prefix_rows.to(rig.dev), future_rows.to(rig.dev), torch)
    eps, na = rig.draw(gen); sa = rig.audio_sigma(s); video = rig.noised(x0, eps, s)
    return dict(video=video, aud=sa * na, sig=s, sa=sa, x0=x0, eps=eps, target=(x0 - eps)[NC * P:])


def assert_state_input(t, torch):
    """what may enter the state path (memory / mirror / carriers / inference): the 5 P prefix rows and nothing else"""
    return _rows(t, PREFIX_SHAPE, 'state-path input', torch)


# ---------------------------------------------------------------- self-test (CPU, synthetic) -------------------------------------------------------
def selftest():
    import types, shutil, numpy as np, torch
    import h3rig as H3
    R = []
    def case(name, ok, info=''):
        R.append(bool(ok)); print('%s %-84s %s' % ('PASS' if ok else 'FAIL', name, str(info)[:100]), flush=True)
    def refused(f):
        try: f(); return False
        except Refused: return True
    rig = types.SimpleNamespace(dev=torch.device('cpu'), na_rows=8)
    rig.draw = lambda gen: H3.Rig.draw(rig, gen); rig.audio_sigma = lambda s: H3.Rig.audio_sigma(rig, s); rig.noised = lambda x0, eps, s: H3.Rig.noised(rig, x0, eps, s)
    g = torch.Generator().manual_seed(7); full = torch.randn(X0_SHAPE, generator=g); pre = torch.randn(PREFIX_SHAPE, generator=g); fut = full[NC * P:].clone()
    b = fm_batch(rig, pre, fut, torch.Generator().manual_seed(11), 0.6, torch)
    sr = torch.full((NL * P, 1), 0.6); sr[:NC * P] = 1.0 - H3.CTX_T
    case('C1 real Rig.noised / draw / audio_sigma: shapes, video = (1 - sr) x0 + sr eps (context rows at 1 - 0.999), target = (x0 - eps)[5P:]',
         tuple(b['video'].shape) == X0_SHAPE and tuple(b['aud'].shape) == (8, 32) and tuple(b['target'].shape) == FUTURE_SHAPE and torch.equal(b['x0'][:NC * P], pre)
         and torch.allclose(b['video'], (1 - sr) * b['x0'] + sr * b['eps'], rtol=0, atol=0) and torch.equal(b['target'], (b['x0'] - b['eps'])[NC * P:]) and b['sa'] == H3.sig_of_u(H3.u_of_sig(0.6, 12.0), 3.0))
    b2, b3 = fm_batch(rig, pre, fut, torch.Generator().manual_seed(11), 0.6, torch), fm_batch(rig, pre, fut, torch.Generator().manual_seed(12), 0.6, torch)
    case('C2 fixed noise: the same seed gives a bit-identical batch, another seed other noise', all(torch.equal(b[k], b2[k]) for k in ('video', 'aud', 'eps', 'target')) and not torch.equal(b['eps'], b3['eps']))
    fut2 = fut.clone(); fut2[100] += 1.0; bf = fm_batch(rig, pre, fut2, torch.Generator().manual_seed(11), 0.6, torch)
    case('C3 a future row changed: future noised input and target change; context noised rows and the state input (prefix rows) do not',
         torch.equal(bf['video'][:NC * P], b['video'][:NC * P]) and not torch.equal(bf['video'][NC * P:], b['video'][NC * P:]) and not torch.equal(bf['target'], b['target'])
         and torch.equal(assert_state_input(pre, torch), pre))
    full2 = full.clone(); full2[:NC * P] = 123.0; bc = fm_batch(rig, pre, full2[NC * P:].clone(), torch.Generator().manual_seed(11), 0.6, torch)
    case('C4 the whole-clip cache with its prefix rows replaced: the batch is bit-identical (the prefix comes only from the 17-frame re-encode)', all(torch.equal(b[k], bc[k]) for k in ('video', 'x0', 'eps', 'target')))
    nanf = fut.clone(); nanf[3, 4] = float('nan'); nanp = pre.clone(); nanp[0, 0] = float('inf')
    case('C5 refused: a whole-clip tensor as future, a whole-clip tensor as prefix, float16 rows, NaN future, inf prefix', all(refused(f) for f in (
        lambda: assemble_x0(pre, full, torch), lambda: assemble_x0(full, fut, torch), lambda: assemble_x0(pre.half(), fut, torch), lambda: assemble_x0(pre, nanf, torch), lambda: assemble_x0(nanp, fut, torch))))
    case('C6 state-path input: the prefix rows pass; x0, the noised video, eps and the future rows are refused', torch.equal(assert_state_input(pre, torch), pre)
         and all(refused(lambda t=t: assert_state_input(t, torch)) for t in (b['x0'], b['video'], b['eps'], fut)))
    case('C7 sigma 0, 1.5 and NaN refused; 1.0 accepted', all(refused(lambda s=s: fm_batch(rig, pre, fut, torch.Generator().manual_seed(1), s, torch)) for s in (0.0, 1.5, float('nan')))
         and not refused(lambda: fm_batch(rig, pre, fut, torch.Generator().manual_seed(1), 1.0, torch)))
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None)
    try:
        segs = [dict(label='train' if i < 64 else 'val', dataset='nvx30', run='towers_%08x_%d' % (i, i), camera='CamB', stem='nv_towers_%08x_%d' % (i, i)) for i in range(72)]
        enc, vid = 'a' * 64, 'b' * 64; pm = dict(source='base_vae', encoder_identity_sha256=enc, frames_sha256='c' * 64, video_sha256=vid)
        os.makedirs(os.path.join(tmp, 'pre')); CVP.write_prefix_cache(os.path.join(tmp, 'pre'), segs[0], {'rows': pre.numpy()}, pm)
        bp = os.path.join(tmp, 'pre', 'nvx30__%s' % segs[0]['stem']); rows, pmeta = load_prefix_rows(bp + '.npz', bp + '.json', segs[0], torch)
        case('C8 the prefix record written by clean_video_prefix_v1.write_prefix_cache reads back bit-identical (producer round trip)', torch.equal(rows, pre) and pmeta['video_sha256'] == vid)
        def tgt(name, arr=None, **kw):
            d = os.path.join(tmp, name); os.makedirs(d); p = os.path.join(d, 't.npz'); np.savez(p, **({'future_rows': fut.numpy()} if arr is None else arr))
            m = dict(dict(key=list(CVP.segment_key(segs[0])), label='train', source=TARGET_SOURCE, encoder_identity_sha256=enc, video_sha256=vid, latent_frames=list(range(NC, NL)), npz_sha256=CVP.sha256_file(p)), **kw)
            with open(os.path.join(d, 't.json'), 'w') as f: json.dump(m, f)
            return p, os.path.join(d, 't.json')
        ft, fmeta = load_future_target(*tgt('ok'), segs[0], pmeta, torch)
        case('C9 a matching re-encode target record (same segment, encoder identity, video) loads bit-identical', torch.equal(ft, fut))
        bad = [tgt('k', key=list(CVP.segment_key(segs[1]))), tgt('l', label='val'), tgt('e', encoder_identity_sha256='d' * 64), tgt('v', video_sha256='e' * 64), tgt('s', npz_sha256='f' * 64),
               tgt('x', arr={'future_rows': fut.numpy(), 'rows': pre.numpy()}), tgt('o', source='lat_full_cache'), tgt('f', latent_frames=list(range(0, 27))), tgt('w', arr={'future_rows': full.numpy()})]
        case('C10 refused: another segment, another label, another encoder, another video, a wrong npz sha, an extra key, an old-cache source, other latent frames, a whole clip',
             all(refused(lambda pj=pj: load_future_target(pj[0], pj[1], segs[0], pmeta, torch)) for pj in bad))
        lp = os.path.join(tmp, 'lpd'); os.makedirs(lp); np.save(os.path.join(lp, 'lat_full.npy'), np.zeros(3, np.float32))
        case('C11 an old lat_full cache path is refused before it is read', refused(lambda: load_future_target(os.path.join(lp, 'lat_full.npy'), os.path.join(lp, 'x.json'), segs[0], pmeta, torch)))
        recs = [dict(key=list(CVP.segment_key(s)), label=s['label']) for s in segs]
        case('C12 batch identity: the 72 locked keys pass; one missing, one repeated, one foreign, one relabelled: each refused', check_batch_identity(segs, recs) and all(refused(lambda r=r: check_batch_identity(segs, r)) for r in (
            recs[1:], recs + recs[:1], recs[:-1] + [dict(key=['nvx30', 'x', 'CamB', 'nv_x'], label='val')], [dict(recs[0], label='val')] + recs[1:])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('CFT_SELFTEST %s: %d cases, %d failed' % ('OK' if all(R) else 'FAILED', len(R), R.count(False)), flush=True); return 0 if all(R) else 1


if __name__ == '__main__':
    if sys.argv[1:] != ['--selftest']: print('usage: clean_fm_target.py --selftest (the adapter itself is imported by the trainer)'); sys.exit(2)
    sys.exit(selftest())

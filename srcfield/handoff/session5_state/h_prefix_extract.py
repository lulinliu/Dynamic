#!/usr/bin/env python3
"""h_prefix_extract.py -- session 5: PURE-PREFIX extraction of the frozen state h for the probe of PREREG_h_interaction_probe.md. GPU, read-only on
models and data; writes only a new output folder. NOT to be run before session 1's review and the lead's approval.
Isolation (every point is also a runtime assertion):
  * frames: only the first 17 frames (0..16) of each clip are DECODED from disk (read_prefix); nothing after frame 16 is read
  * latents: the 17 frames are encoded ALONE (xapp_x1b.enc_ctx, the path the E1 / E2 / E3 views use); the whole-clip latent cache
    lat_full.npy is NOT used -- G.D['lat'] is replaced by a function that raises, so any accidental use stops the job
  * state inputs: q, kin_raw (frames 12 / 8 / 4 / 0 and q) and the mirror base at frame 16, computed by prefix_inputs WITHOUT the targets
    that G1.inputs also builds; on the first clip prefix_inputs is checked bitwise against G1.inputs' q / kin / base
  * no labels, no future arrays, no cls / dmax / S fields in any output (h_prefix_core.no_label_keys); outputs never overwritten
  * test clips: eval_guard.check on the clip list and the tripwire on G.mem (a test index raises before any forward)
  * splits: --split train reads a FROZEN sample file (stems + sha256 from h_prefix_sample_dedup.py; every clip a training clip, none in
    validation or test); --split val = the 83 validation clips minus the runs the dedup audit flagged or could not check
Models (pinned sha256): G1 = the selected checkpoint (main), B = runs/lpd-s5/xhc-r3-B, Cproj = runs/lpd-s5/xhc-r3-Cproj. Views: E0 (the clip's
own prefix) and, for --split val only, E3 (train_xapp_hcons_r1.e3 on the same 17 frames). Encode flags as the evaluations' E3 encode (matmul TF32
off, cuDNN TF32 on, deterministic); model flags as the evaluations (TF32 on).
Output <out>/h_<model>_<view>.npz (key 'c<clip>' -> (B, NK, dh) float16, rows = the clip's valid bodies in slot order) + <out>/index.json.
Exit 0 / 3 budget / 6 non-finite or identity check failed / 7 refused (provenance, split, isolation).
  python h_prefix_extract.py --split train --sample <train_sample.json> --out <new dir>     |   --split val --dedup <dedup.json> --out <new dir>"""
import os, sys, json, time, argparse, hashlib
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import h_prefix_core as HC

NPRE = 17
ROOTS = (DW + '/data/nvsynth/mt3sub30', DW + '/data/nvsynth/nvx30')
CACHE, EXTRA, MODEL = DW + '/data/nvsynth/mt3sub30/lpd', DW + '/data/nvsynth/nvx30/lpd', DW + '/models/MiniMaxAI__MiniMax-H3'
REF = DW + '/runs/lpd-s5/g1-main-8k/ckpt_best.pt'; PIN_REF = '8ee09cd99d33e6df66a9b65ab609fc8a061c4e9301295a0aa3fd49a4a21340c2'
SPS = {'B': (DW + '/runs/lpd-s5/xhc-r3-B/sp_final.pt', 'b4c35276ad8cb0eb22c695cea8c2b05a1ab7175fc423d2081d5fbf99f91fd640'),
       'Cproj': (DW + '/runs/lpd-s5/xhc-r3-Cproj/sp_final.pt', '2a92ffc9b912504a76f4fa401f013c2216d67a97710e5e40b9741a819dc948c3')}


class Refused(Exception):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


def _decode_first(path, n):
    import av
    c = av.open(path); s = c.streams.video[0]
    if s.average_rate != 30: c.close(); raise Refused('not 30 fps: %s (%s)' % (path, s.average_rate))
    fr = []
    for f_ in c.decode(video=0):
        fr.append(f_.to_ndarray(format='rgb24'))
        if len(fr) == n: break
    c.close(); return np.stack(fr)


def read_prefix(root, stem, shape, n=NPRE, decode=None):
    """decode ONLY the first 17 frames of root/clips/stem.mp4 -> (17, H, W, 3) uint8; any other n is refused"""
    if n != NPRE: raise Refused('prefix length %d != %d' % (n, NPRE))
    x = (decode or _decode_first)('%s/clips/%s.mp4' % (root, stem), n)
    if x.shape != (NPRE,) + tuple(shape) + (3,): raise Refused('prefix of %s has shape %s' % (stem, x.shape))
    return x


def ctx_rows_fn(rows, ncp):
    """a lat() replacement for G1.mem that returns exactly the NC * P prefix rows (G1.mem slices [:NC * P]); nothing else exists"""
    if rows.shape[0] != ncp: raise Refused('prefix latent rows %s != %d' % (tuple(rows.shape), ncp))
    return lambda ci: rows


def forbid_full_cache(D):
    def _no(ci): raise Refused('the whole-clip latent cache (lat_full) is forbidden in the prefix extraction (clip %s)' % ci)
    D['lat'] = _no; return D


def check_clips(split, clips, train, val, test):
    clips, train, val, test = [int(c) for c in clips], set(int(c) for c in train), set(int(c) for c in val), set(int(c) for c in test)
    if not clips: raise Refused('no clip')
    if len(set(clips)) != len(clips): raise Refused('a clip is listed twice')
    if set(clips) & test: raise Refused('test clips in the list: %s' % sorted(set(clips) & test)[:5])
    if split == 'train' and not set(clips) <= train: raise Refused('non-training clips in a training sample: %s' % sorted(set(clips) - train)[:5])
    if split == 'train' and set(clips) & val: raise Refused('validation clips in a training sample')
    if split == 'val' and not set(clips) <= val: raise Refused('non-validation clips in the validation list')
    if split not in ('train', 'val'): raise Refused('split %r' % split)
    return clips


def prefix_inputs(g, PD, NC, P, GW, GH, ci, b, mm):
    """q, kin, base of the selected bodies from prefix quantities only (G1.inputs without the targets)"""
    q = g['q'][ci][b.to(g['q'].device)].float(); kin = PD.kin_raw(g, ci, b).float()
    tok = (q[:, 1].clamp(0, GH - 1e-3).floor() * GW + q[:, 0].clamp(0, GW - 1e-3).floor()).long(); base = mm['h0'][(NC - 1) * P + tok]
    return q, kin, base


def write_outputs(out, H, index):
    """H {(model, view): {clip: array}} -> npz files + index.json; refuses label-like keys and existing files"""
    HC.no_label_keys(list(index.keys()))
    for (m, v), d in H.items():
        f = '%s/h_%s_%s.npz' % (out, m, v)
        if os.path.exists(f): raise Refused('exists: %s' % f)
        keys = ['c%d' % c for c in d]; HC.no_label_keys(keys); np.savez(f, **{'c%d' % c: a for c, a in d.items()})
    f = out + '/index.json'
    if os.path.exists(f): raise Refused('exists: %s' % f)
    json.dump(index, open(f, 'w'), indent=1, default=str)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--split', required=True, choices=('train', 'val')); ap.add_argument('--sample'); ap.add_argument('--dedup')
    ap.add_argument('--models', default='G1,B,Cproj'); ap.add_argument('--out', required=True); ap.add_argument('--budget-min', type=float, default=100.0); a = ap.parse_args(); t0 = time.time()
    if os.path.exists(a.out): print('HPX_REFUSED output folder exists (not overwritten):', a.out, flush=True); sys.exit(7)
    try:
        import xapp_x1b as X1, train_g1 as TG, pst_data as PD, pst_core as PC, eval_guard as EG, train_xapp_hcons_r1 as R1
        from pst_core import NC, P
        CL = X1.guard(CACHE)
        if sha256(REF) != PIN_REF: raise Refused('reference checkpoint sha256')
        SPH = {'G1': PIN_REF}
        for m, (p, pin) in SPS.items():
            if m in a.models.split(',') and sha256(p) != pin: raise Refused('%s weights sha256' % m)
            SPH[m] = pin
        models = [m for m in a.models.split(',') if m in ('G1', 'B', 'Cproj')]
        bk = torch.load(REF, map_location='cpu', weights_only=False); ga = argparse.Namespace(**bk['args']); ga.limit = 0; ga.smoke = False; torch.manual_seed(ga.seed); G = TG.G1(ga)
        D, g, dev = G.D, G.g, G.dev; stems = list(D['stems']); idx = {s: i for i, s in enumerate(stems)}
        if a.split == 'train':
            S = json.load(open(a.sample)); clips = [idx[s] for s in S['stems']]
            if hashlib.sha256(json.dumps(S['stems']).encode()).hexdigest() != S['stems_sha256']: raise Refused('training sample sha256')
            prov = dict(sample=a.sample, sample_file_sha256=sha256(a.sample), stems_sha256=S['stems_sha256'])
        else:
            dd = json.load(open(a.dedup)); drop = set(dd['val_runs_flagged']) | set(dd['val_runs_unchecked']); clips = [int(c) for c in D['val'] if stems[int(c)] not in drop]
            prov = dict(dedup=a.dedup, dedup_sha256=sha256(a.dedup), val_dropped=sorted(drop))
        clips = check_clips(a.split, clips, D['train'], D['val'], D['test']); EG.check('h_prefix_extract ' + a.split, clips, [int(c) for c in D['test']])
        G.mem = EG.tripwire(G.mem, [int(c) for c in D['test']]); forbid_full_cache(D)
        views = ['E0'] + (['E3'] if a.split == 'val' else [])
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        smp = CL.load_sampler(MODEL, torch.device('cuda')); rows = {v: {} for v in views}
        for i, c in enumerate(clips):
            fr = read_prefix(ROOTS[0] if c < D['n_main'] else ROOTS[1], stems[c], (CL.H, CL.W)); rows['E0'][c] = X1.enc_ctx(smp, fr)
            if 'E3' in views: rows['E3'][c] = X1.enc_ctx(smp, R1.e3(fr))
            if (time.time() - t0) / 60 > a.budget_min: print('HPX_BUDGET during the encode at clip %d' % i, flush=True); sys.exit(3)
        enc_flags = dict(matmul_tf32=False, cudnn_tf32=True, cudnn_deterministic=True); del smp; torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        SP = {'G1': {k: v.to(dev) for k, v in bk['sp'].items()}}
        for m in models:
            if m != 'G1': SP[m] = {k: v.to(dev) for k, v in torch.load(SPS[m][0], map_location='cpu', weights_only=False)['sp'].items()}
        H = {(m, v): {} for m in models for v in views}; slots = {}; nonfin = 0; ident = None; nref = G.a.nref
        with torch.no_grad():
            for i, c in enumerate(clips):
                b = g['qm'][c].nonzero()[:, 0].cpu(); slots[c] = [int(x) for x in b.tolist()]
                if len(b) == 0: continue
                for v in views:
                    mm = G.mem(c, lat=ctx_rows_fn(rows[v][c].to(dev), NC * P)); q, kin, base = prefix_inputs(g, PD, NC, P, PC.GW, PC.GH, c, b, mm)
                    if ident is None:
                        _, q2, kin2, base2 = G.inputs(c, b, mm); ident = bool(torch.equal(q, q2) and torch.equal(kin, kin2) and torch.equal(base, base2))
                        if not ident: raise Refused('prefix_inputs differ from G1.inputs on clip %d' % c)
                    perm = torch.arange(len(b), device=dev)
                    for m in models:
                        G.sp.load_state_dict(SP[m]); hn = G.rollout(mm, base, kin, q, perm, nref, qchunk=4096)[-1][0]
                        nonfin += int((~torch.isfinite(hn)).sum()); H[(m, v)][c] = hn.half().cpu().numpy()
                if nonfin: print('HPX_STOP non-finite h at clip %d' % c, flush=True); sys.exit(6)
                if (time.time() - t0) / 60 > a.budget_min: print('HPX_BUDGET at clip %d / %d' % (i, len(clips)), flush=True); sys.exit(3)
        os.makedirs(a.out)
        index = dict(version='h_prefix_extract_r1', code=os.path.abspath(__file__), code_sha256=sha256(os.path.abspath(__file__)), split=a.split, views=views, models=models,
                     model_sha256=SPH, clips=clips, stems={str(c): stems[c] for c in clips}, slots={str(c): slots[c] for c in clips}, encode_flags=enc_flags,
                     model_flags=dict(matmul_tf32=True, cudnn_tf32=True), prefix_frames=NPRE, whole_clip_cache='forbidden (G.D[lat] raises)', inputs_identity_first_clip=ident,
                     provenance=prov, sec=round(time.time() - t0))
        write_outputs(a.out, H, index)
    except Refused as e: print('HPX_REFUSED', e, flush=True); sys.exit(7)
    print('HPX_DONE split %s views %s models %s clips %d -> %s (%d s)' % (a.split, views, models, len(clips), a.out, time.time() - t0), flush=True)


if __name__ == '__main__': main()

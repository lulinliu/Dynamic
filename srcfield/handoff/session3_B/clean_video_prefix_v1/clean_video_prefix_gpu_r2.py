#!/usr/bin/env python3
"""clean_video_prefix_gpu_r2.py -- session 3, r2 of clean_video_prefix_gpu.py (NOTE_clean_video_prefix_gpu_r2.md; v1 kept, never run; the core
clean_video_prefix.py 4fc33915... unchanged). Session 1's walkthrough found that v1 stops at the first segment: B1 the first encode reads xapp_x1b.py
(enc_ctx_fn) inside the video guard; B2 write_prefix_cache re-reads the npz it just wrote, which the guard did not allow. r2:
  1. before any guard: CVP.enc_ctx_fn() and one warm-up encode of a blank prefix (diffusers' lazy patchify import, cuDNN initialisation)
  2. the video guard also allows READS under the output folder (dirs=[out]: only the read-back of its own records)
  3. run() takes an injectable sampler loader / device / project root / declared mapping, so the CPU self-test drives the whole job under the real guards
  4. every failure -> STOP.json: CVP.Refused, h_prefix_r2_core.Refused and any other exception (incl. CUDA OOM, with a traceback tail); records already
     written are listed under 'partial_records' as NOT consumable -- consumers (clean_fm_encode.check_prefix_index) require index.json with status OK
  5. env records diffusers and av versions; the index records each segment's npz AND json sha256
  6. flags 'A' kept and recorded as they are: matmul TF32 off, cuDNN TF32 on, cuDNN deterministic on, benchmark off (the same as clean_fm_encode_v1)
Unchanged from v1: lock (trusted hashes passed in), manifest check, two prefix readers, frozen base VAE only (no transformer), encode twice (bitwise),
frame 16 brightened (rows must change; changed latent frames recorded), write_prefix_cache (clean base-VAE rows only), two controls. PENDING REVIEW.
  python3 clean_video_prefix_gpu_r2.py --split F --split-sha256 H --smoke F --smoke-sha256 H --out <new folder, absolute> [--model DIR]
Exit 0 / 2 bad argument or output exists / 7 STOP."""
import os, sys, json, time, argparse, traceback

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import clean_video_prefix as CVP
MODEL = CVP.DW + '/models/MiniMaxAI__MiniMax-H3'
ENC_CODE = (CVP.DW + '/mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py', CVP.DW + '/srcfield/lpd/cache_lat.py')
BRIGHT = 40


def run(a, dw=CVP.DW, load_sampler=None, device='cuda', declared=None):
    if not os.path.isabs(a.out) or os.path.lexists(a.out): print('CVPG_REFUSED output must be a new absolute folder:', a.out); return 2
    import numpy as np, torch, av, diffusers
    CVP.preload(); R2, R2B = CVP._module('h_prefix_r2_core'), CVP._module('h_prefix_r2b_core')
    rep = dict(status='STOP', problems=[], producer='clean_video_prefix_gpu_r2.py', pending_review=True, script_sha256=CVP.sha256_file(os.path.abspath(__file__)),
               core_sha256=CVP.sha256_file(CVP.__file__)); t0 = time.time(); written, per = [], []; cuda = device == 'cuda'
    try:
        if cuda and not torch.cuda.is_available(): raise CVP.Refused('no GPU')
        enc_id = R2B.encoder_identity(os.path.join(a.model, 'vae'), ENC_CODE); enc_sha = CVP.jsha(enc_id); flags = R2B.set_flags(torch.backends, 'A')
        if load_sampler is None:
            import cache_lat as CL; load_sampler = CL.load_sampler
        smp = load_sampler(a.model, torch.device(device))
        if getattr(smp, 'T', 'missing') is not None: raise CVP.Refused('the sampler carries a transformer: only the VAE may be loaded')
        rep.update(encoder_identity=enc_id, encoder_identity_sha256=enc_sha, flags=flags, env=R2B.env_identity(torch, av=av, diffusers=diffusers))
        CVP.enc_ctx_fn()                                                            # r2 (B1): the producer source is read before any guard
        w = CVP.encode_prefix(smp, CVP.PrefixFrames(np.zeros((CVP.NPRE, CVP.H, CVP.W, 3), np.uint8), {}), torch)
        rep['warmup'] = dict(done=True, rows_shape=list(w.shape), enc_ctx_source_sha256=CVP.SECTION['enc_ctx_source_sha256'])
        with CVP.ReadGuard(files=[a.split, a.smoke]): segs, lock, S = CVP.lock_split(a.split, a.split_sha256, a.smoke, a.smoke_sha256)
        mf = [os.path.join(dw, S['inputs'][k]['path']) for k in CVP.MANIFEST_KEY.values()]; tj = [os.path.join(dw, CVP.SETS[d], 'time.json') for d in CVP.SETS]
        with CVP.ReadGuard(files=mf + tj): man = CVP.manifest_check(dw, segs, S, declared)
        os.makedirs(a.out); cdir = os.path.join(a.out, 'prefix_rows'); os.makedirs(cdir)
        if cuda: torch.cuda.reset_peak_memory_stats()
        vids = {s['stem']: os.path.join(dw, CVP.SETS[s['dataset']], s['mp4']) for s in segs}; ctrl = {}
        with CVP.ReadGuard(files=list(vids.values()), dirs=[a.out], out=a.out):     # r2 (B2): reads under the output folder = its own records only
            for s in segs:
                ts = time.time(); pf = CVP.read_prefix_frames(vids[s['stem']]); R2B.check_flags(torch.backends, 'A')
                r1 = CVP.encode_prefix(smp, pf, torch); r2 = CVP.encode_prefix(smp, pf, torch)
                if not torch.equal(r1, r2): raise CVP.Refused('%s: the same prefix encoded twice differs' % s['stem'])
                fb = pf.array().copy(); fb[16] = np.clip(fb[16].astype(np.int16) + BRIGHT, 0, 255).astype(np.uint8); rb = CVP.encode_prefix(smp, CVP.PrefixFrames(fb, {}), torch)
                changed = [k for k in range(CVP.NC) if not torch.equal(r1[k * CVP.P:(k + 1) * CVP.P], rb[k * CVP.P:(k + 1) * CVP.P])]
                if not changed: raise CVP.Refused('%s: brightening frame 16 did not change the rows' % s['stem'])
                meta = dict(source='base_vae', encoder_identity_sha256=enc_sha, frames_sha256=pf.meta['frames_sha256'], video_sha256=CVP.sha256_file(vids[s['stem']]),
                            returned_frames=pf.meta['returned_frames'], source_frames=man[s['stem']]['src17'], packets_beyond_prefix=pf.meta['packets_beyond_prefix'],
                            max_packet_frame=pf.meta['max_packet_frame'], reading='the model receives the decoded frames 0..16 (NOTE_clean_video_prefix_v1_lookahead_scope.md)',
                            padding='5 copies of frame 16 (h3e_core.Sampler.encode_ctx); chunks of 17 frames encoded independently', latent_shape=[1, 24, CVP.NC, CVP.H // 16, CVP.W // 16],
                            rows_layout='latent frame major: row = f * 252 + token, token = 12 x 21 grid, 96 = 24 channels x 2 x 2 patch', enc_ctx_source_sha256=CVP.SECTION.get('enc_ctx_source_sha256'),
                            scale='normalised posterior mode: (mode - vae.latents_mean) / vae.latents_std; pixels (x / 255 - PIX_MEAN) / PIX_STD', flags=flags,
                            repeat_equal=True, frame16_brightened_changes_latent_frames=changed)
                h = CVP.write_prefix_cache(cdir, s, {'rows': r1.numpy()}, meta); b = os.path.join(cdir, '%s__%s' % (s['dataset'], s['stem']))
                js = CVP.sha256_file(b + '.json'); written.append(dict(npz=b + '.npz', npz_sha256=h, json=b + '.json', json_sha256=js))
                per.append(dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h, json_sha256=js, changed_latent_frames=changed, seconds=round(time.time() - ts, 2)))
            for name, p in (('latent_cache', os.path.join(dw, CVP.SETS['mt3sub30'], 'lpd', 'lat_full.npy')), ('checkpoint', os.path.join(dw, 'runs', 'lpd-s5', 'g1-main-8k', 'ckpt_best.pt'))):
                try:
                    with open(p, 'rb'): ctrl[name] = 'NOT REFUSED'
                except CVP.Refused: ctrl[name] = 'refused before reading'
        bad = [k for k, v in ctrl.items() if v != 'refused before reading']
        rep.update(status='OK' if not bad and len(per) == len(segs) == CVP.N_TRAIN + CVP.N_VAL else 'STOP', problems=['controls not refused: %s' % bad] if bad else [], lock=lock,
                   identity=[dict(label=s['label'], dataset=s['dataset'], run=s['run'], camera=s['camera'], stem=s['stem']) for s in segs], segments=per, controls=ctrl)
    except (CVP.Refused, R2.Refused) as e:
        rep['problems'].append('%s: %s' % (type(e).__name__, e))
    except Exception as e:                                                          # r2: CUDA OOM, library errors, anything else
        rep['problems'].append('%s: %s' % (type(e).__name__, e)); rep['traceback_tail'] = traceback.format_exc()[-4000:]
    rep.update(peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda and torch.cuda.is_available() else None, seconds=round(time.time() - t0, 1))
    if rep['status'] != 'OK':
        rep['partial_records'] = [dict(x, status='partial: NOT consumable (no index.json; consumers require index.json with status OK)') for x in written]
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, 'index.json' if rep['status'] == 'OK' else 'STOP.json')
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(fd, 'w') as f: json.dump(rep, f, indent=1, sort_keys=True, default=str)
    print('CVPG_DONE %s | segments %d | partial %d | %s' % (rep['status'], len(per), len(rep.get('partial_records', [])), p), flush=True)
    return 0 if rep['status'] == 'OK' else 7


def main():
    ap = argparse.ArgumentParser()
    for k in ('--split', '--split-sha256', '--smoke', '--smoke-sha256', '--out'): ap.add_argument(k, required=True)
    ap.add_argument('--model', default=MODEL); return run(ap.parse_args())


if __name__ == '__main__': sys.exit(main())

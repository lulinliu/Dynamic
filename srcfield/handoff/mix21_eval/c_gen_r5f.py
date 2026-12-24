#!/usr/bin/env python3
"""c_gen_r5f.py -- generation loop of eval chain r5f (session 4, 2026-12-21; independent audit of supplement 7; c_gen_r5e.py kept) = c_gen_r5e with:
(1) other jobs' temp folders are never touched (r5e removed them): they are left in place and logged, and c_formal_r5f preshard requires terminal evidence
for their jobs before this shard runs; (2) the shard summary is written to a unique temp file and moved into place atomically (r5e wrote it in place);
(3) the producer field is c_gen_r5f. c_gen_r5e header follows:
c_gen_r5e.py -- generation loop of eval chain r5e (session 4, 2026-12-21; user's offline review of r5d). c_gen_r5c.py (SNAPSHOT_C_r5c) is kept
and imported unchanged: Env (API r5.1 build_sampler / encoder / noise), norm_window, the pairing rules and the file layout are its own. r5e changes
only the loop around it:
  producer   every sample's rec.json carries producer = {job, shard, tag, attempt, c_gen_r5e, c_gen_r5c}, written inside the sample's temp folder and
             moved into place atomically with it; the per-shard summary file stays as before but is no longer needed to attribute a sample
             (r5d: a sample written by a still-running shard had no summary yet, so a concurrently starting shard's preshard refused it)
  attempt    --attempt K: folders gen_<ckpt12> / <arm>_test_<ckpt12> for K = 1, gen_<ckpt12>_a<K> / <arm>_test_<ckpt12>_a<K> for K >= 2 (a retry never
             writes into an earlier attempt's folder)
  partition  the shard touches only its own samples items[i::n]:
             - leftover temp folders '.<sid>.tmp.<job>' of its sids from dead jobs are removed (ORPHAN_TMP);
             - a sample whose rec.json is in place but whose protocol file is still inside the sample folder (killed between the two moves) is
               completed when that file hashes to the record (ORPHAN_PROTO), else regenerated;
             - a finished sample is skipped only when its producer is this tag + attempt, its ckpt / arm are this run's and its protocol file
               hashes to the record; any other existing sample in the partition is refused (foreign old result: never skipped, never overwritten)
  test       a test never skips: an existing sample in the test folder is refused
Modes: run --handoff H --arm A --tag test|formal --attempt K [--shard i/n] [--limit N] [--repeat-check] | selftest (CPU, mock API).
Exit: 0 all samples done and every required check true; 8 some samples failed; 7 refused."""
import os, sys, json, time, shutil, argparse, traceback, glob
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import c_gen_r5c as CG

SELF_E = os.path.relpath(os.path.realpath(os.path.abspath(__file__)), os.path.realpath(CG.DW)); VERSION = 'mix21_eval c_gen r5f'


def write_json_atomic(path, D, dump=json.dump):
    """r5f: write to a unique temp file next to the target and move it into place; on any failure the temp file is removed and the target is untouched"""
    tmp = '%s.tmp%d.%d' % (path, os.getpid(), int(time.time() * 1e6))
    try:
        with open(tmp, 'w') as f: dump(D, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.lexists(tmp): os.remove(tmp)
        raise


def suffix(k): return '' if int(k) == 1 else '_a%d' % int(k)


def gen_dir(out_root, arm, cksha, tag, attempt):
    return os.path.join(out_root, ('gen_%s%s' % (cksha[:12], suffix(attempt))) if tag == 'formal' else ('%s_test_%s%s' % (arm, cksha[:12], suffix(attempt))))


def producer_ok(r, a, ck_sha):
    p = r.get('producer') or {}
    return isinstance(p, dict) and p.get('tag') == a.tag and int(p.get('attempt') or 0) == int(a.attempt) and (r.get('model') or {}).get('ckpt_sha256') == ck_sha and r.get('arm') == a.arm


def run(a, items_override=None, out_root=CG.OUT_ROOT, r20out=CG.R20OUT, interrupt_after=None):
    t0 = time.time(); log = CG.log
    PC = CG.load_module('piq_common', CG.R20C + '/piq_common.py')
    if PC.sha256_file(CG.R20C + '/piq_common.py') != CG.R20_COMMON_SHA: raise RuntimeError('piq_common.py is not the file of the 1723994 generation')
    Refused = PC.Refused
    if a.arm not in CG.ARMS: raise Refused('unknown arm %s' % a.arm)
    E = CG.Env(a, PC, main_self=SELF_E, extra_mods={'c_gen_r5c': os.path.relpath(os.path.realpath(CG.__file__), os.path.realpath(CG.DW))}); model = E.setup()
    gdir = gen_dir(out_root, a.arm, E.ck_sha, a.tag, a.attempt)
    os.makedirs(os.path.join(gdir, 'items'), exist_ok=True); os.makedirs(os.path.join(gdir, 'proto'), exist_ok=True)
    if PC.PROTO_DIR not in sys.path: sys.path.insert(0, PC.PROTO_DIR)
    import protocol as PR
    its = items_override if items_override is not None else PC.items(); si, sn = (int(x) for x in a.shard.split('/')); mine = its[si::sn]
    if a.limit: mine = mine[:a.limit]
    job = os.environ.get('SLURM_JOB_ID', 'x')
    producer = dict(job=job, shard=a.shard, tag=a.tag, attempt=int(a.attempt), c_gen_r5f=CG.sha_file(os.path.abspath(__file__)), c_gen_r5c=CG.sha_file(CG.__file__))
    log('SETUP %s; attempt %s shard %d/%d: %d samples -> %s' % ({k: model[k] for k in ('arm', 'step', 'ckpt_sha256', 'api_sha256')}, a.attempt, si, sn, len(mine), os.path.relpath(gdir, CG.DW) if gdir.startswith(CG.DW) else gdir))
    done, failed, skipped, orphans = [], [], [], []; n_gen = [0]
    for it in mine:                                                              # partition housekeeping before the guard (no generation here)
        for tmp in glob.glob(os.path.join(gdir, 'items', '.%04d.tmp.*' % it['sid'])):
            if tmp.rsplit('.', 1)[1] != job: orphans.append(dict(sid=it['sid'], kind='ORPHAN_TMP', path=os.path.basename(tmp), action='left in place')); log('ORPHAN_TMP left in place %s (another job: never touched)' % os.path.basename(tmp))
    with PC.GenGuard() as guard:
        for it in mine:
            sid = it['sid']; idir = os.path.join(gdir, 'items', '%04d' % sid); pn = os.path.join(gdir, 'proto', it['name']); rp = os.path.join(idir, 'rec.json')
            if os.path.exists(rp):
                r = json.load(open(rp))
                if a.tag == 'test': raise Refused('test folder already holds sample %04d (a test never reuses a sample)' % sid)
                if not producer_ok(r, a, E.ck_sha): raise Refused('foreign sample %04d in my partition (producer %s, ckpt %s, arm %s): refused, not overwritten' % (sid, r.get('producer'), str((r.get('model') or {}).get('ckpt_sha256'))[:12], r.get('arm')))
                inner = os.path.join(idir, 'proto.mp4')
                if not os.path.exists(pn) and os.path.exists(inner) and CG.sha_file(inner) == r.get('proto_sha256'):
                    os.replace(inner, pn); orphans.append(dict(sid=sid, kind='ORPHAN_PROTO', producer_job=r['producer'].get('job'))); log('ORPHAN_PROTO completed %04d' % sid)
                if os.path.exists(pn) and CG.sha_file(pn) == r.get('proto_sha256'): skipped.append(dict(sid=sid, producer_job=r['producer'].get('job'))); log('SKIP %04d done by job %s' % (sid, r['producer'].get('job'))); continue
                log('REGENERATE %04d (own earlier sample without a valid protocol file)' % sid); shutil.rmtree(idir)
            elif os.path.exists(pn): raise Refused('protocol file %s without a sample record in my partition (foreign): refused' % it['name'])
            tmp = os.path.join(gdir, 'items', '.%04d.tmp.%s' % (sid, job))
            try:
                if interrupt_after is not None and n_gen[0] >= interrupt_after: raise KeyboardInterrupt('self-test interruption')
                if os.path.lexists(tmp): shutil.rmtree(tmp)
                os.makedirs(tmp); ts0 = time.time()
                r20 = json.load(open(os.path.join(r20out, 'items', '%04d' % sid, 'rec.json')))
                f17, cmeta = it['reader'](it) if 'reader' in it else PC.read_conditioning(it['cond'])
                w1 = E.window(f17, sid, 'w1', a.repeat_check); w2 = E.window(w1['fr'][90:107], sid, 'w2', a.repeat_check)
                gen150 = np.concatenate([w1['fr'][17:107], w2['fr'][17:17 + PC.NKEEP_W2]], 0)
                if gen150.shape != (150, PC.H, PC.W, 3): raise Refused('gen150 %s' % (gen150.shape,))
                r20_rows = np.load(os.path.join(r20out, 'items', '%04d' % sid, 'lat_bi_w1.npy'), mmap_mode='r')[:CG.NC * CG.P]
                pair = dict(name=r20['name'] == it['name'], cond_sha256=r20['cond']['cond_sha256'] == cmeta['cond_sha256'], frames17_w1=r20['w1']['frames17_sha256'] == w1['info']['frames17_sha256'] == cmeta['frames17_sha256'],
                            noise_w1=r20['arms']['bi']['noise_w1'] == w1['info']['noise_sha256'], noise_w2=r20['arms']['bi']['noise_w2'] == w2['info']['noise_sha256'],
                            context_rows_equal_prefix=w1['info']['context_rows_equal_prefix'] and w2['info']['context_rows_equal_prefix'],
                            api_video_eps_not_contradicting=w1['info']['extra'].get('api_video_eps_sha256_equal') is not False and w2['info']['extra'].get('api_video_eps_sha256_equal') is not False,
                            rows_w1_sha_equal=r20['w1']['rows_sha256'] == w1['info']['rows_sha256'], rows_w1_max_abs_diff=float(np.abs(np.asarray(r20_rows, np.float32) - w1['rows']).max()))
                req = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'noise_w2', 'context_rows_equal_prefix', 'api_video_eps_not_contradicting') if not a.mock else ('name', 'context_rows_equal_prefix', 'api_video_eps_not_contradicting')
                if not all(pair[k] for k in req): raise Refused('pairing with 1723994 failed: %s' % {k: pair[k] for k in req})
                np.save(os.path.join(tmp, 'lat_w1.npy'), w1['x']); np.save(os.path.join(tmp, 'lat_w2.npy'), w2['x'])
                for wk, w in (('w1', w1), ('w2', w2)):
                    if w['plan']: np.savez_compressed(os.path.join(tmp, 'plan_%s.npz' % wk), **w['plan'])
                ctx17 = w1['fr'][:17]; npath = os.path.join(tmp, 'native.mp4')
                xp, pinfo = PC.proto_map(ctx17, gen150)
                if pinfo['idx_first'] != 18 or pinfo['idx_last'] != 166: raise Refused('protocol indices %s..%s' % (pinfo['idx_first'], pinfo['idx_last']))
                PR.write_video(npath, np.concatenate([ctx17, gen150], 0), fps=30); ptmp = os.path.join(tmp, 'proto.mp4'); PC.write_proto(ptmp, xp)
                steps = np.abs(np.diff(gen150.astype(np.float32), axis=0)).reshape(149, -1).mean(1)
                rec = dict(version=VERSION, sid=sid, view=it['view'], scenario=it['scen'], category=it['cat'], name=it['name'], arm=a.arm, model=model, cond=cmeta, producer=producer,
                           w1=w1['info'], w2=w2['info'], pair_1723994=pair, gen150_sha256=CG.sha_np(gen150), frames_distinct=int(len({PC.sha256_bytes(f.tobytes()) for f in gen150})),
                           native_mp4_sha256=CG.sha_file(npath), proto_sha256=CG.sha_file(ptmp), proto_info=pinfo, proto_frames_1_48_from='native 18..106 (window 1 only)',
                           boundary=dict(seam_mae_w2first_vs_w1last=float(np.abs(w2['fr'][17].astype(np.float32) - w1['fr'][106].astype(np.float32)).mean()), median_step_gen=float(np.median(steps)), step_at_boundary=float(steps[89])),
                           text='empty prompt (built by the API sampler); no Verified prompt', guard_physiq_reads=sorted(set(os.path.relpath(x, CG.DW) for x in guard.log)), sec=round(time.time() - ts0, 1))
                with open(os.path.join(tmp, 'rec.json'), 'w') as f: json.dump(rec, f, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
                if os.path.lexists(idir): shutil.rmtree(idir)
                os.replace(tmp, idir); os.replace(os.path.join(idir, 'proto.mp4'), pn); n_gen[0] += 1
                done.append(dict(sid=sid, sec=rec['sec'], rows_w1_sha_equal=pair['rows_w1_sha_equal'], rows_w1_max_abs_diff=pair['rows_w1_max_abs_diff']))
                log('DONE %04d %s | w1 %.0fs w2 %.0fs | pair %s%s' % (sid, it['scen'][:32], w1['info']['sec'], w2['info']['sec'], ' '.join('%s=%s' % (k, pair[k]) for k in pair),
                                                                   ' | repeat w1 %s w2 %s' % (w1['info']['repeat'], w2['info']['repeat']) if a.repeat_check else ''))
            except KeyboardInterrupt: raise                                      # self-test interruption: leave the temp folder, no summary (as a killed job)
            except Exception as e:
                traceback.print_exc(); failed.append(dict(sid=sid, error='%s: %s' % (type(e).__name__, e))); log('FAIL %04d %s' % (sid, failed[-1]['error']))
                if os.path.lexists(tmp): shutil.rmtree(tmp, ignore_errors=True)
                if isinstance(e, Refused) and ('read guard' in str(e) or 'pairing' in str(e)): raise
        guard_reads = sorted(set(guard.log)); guard_refused = list(guard.refused)
    import torch
    shard = dict(version=VERSION, job=job, shard=a.shard, tag=a.tag, attempt=int(a.attempt), arm=a.arm, model=model, encoder_identity_sha256=E.enc_sha, flags_at_setup=E.flags, producer=producer,
                 piq_common_sha256=CG.R20_COMMON_SHA, self_sha256=producer['c_gen_r5f'], c_gen_r5c_sha256=producer['c_gen_r5c'], done=done, skipped=skipped, orphans=orphans, failed=failed,
                 guard_reads_n=len(guard_reads), guard_refused=guard_refused, sec=round(time.time() - t0, 1), text='empty prompt; not the Verified prompts; one run per view',
                 peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() and not a.mock else None)
    sj = os.path.join(gdir, 'shard_%dof%d_j%s.json' % (si, sn, job))
    write_json_atomic(sj, shard)                                                 # r5f: unique temp file + atomic replace
    log('C_GEN_R5E_SHARD_%s %d done, %d skipped, %d orphans, %d failed -> %s' % ('OK' if not failed else 'PARTIAL', len(done), len(skipped), len(orphans), len(failed), sj)); return (not failed), gdir


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('run',)); ap.add_argument('--handoff', required=True); ap.add_argument('--arm', required=True)
    ap.add_argument('--tag', choices=('test', 'formal'), required=True); ap.add_argument('--attempt', type=int, required=True); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--repeat-check', action='store_true'); ap.add_argument('--mock', default=''); a = ap.parse_args(argv)
    if a.mock: print('--mock is for the self-test only'); return 7
    if a.attempt < 1: print('C_GEN_REFUSED --attempt must be >= 1'); return 7
    if a.tag == 'formal' and (a.limit or a.repeat_check): print('C_GEN_REFUSED a formal run is the full set without a repeat check'); return 7
    if a.tag == 'test' and (a.limit != 1 or not a.repeat_check or a.shard != '0/1'): print('C_GEN_REFUSED a test is --limit 1 --repeat-check --shard 0/1'); return 7
    try: good, _ = run(a)
    except Exception as e: traceback.print_exc(); print('C_GEN_R5E_REFUSED %s: %s' % (type(e).__name__, e)); return 7
    return 0 if good else 8


if __name__ == '__main__':
    sys.exit(main())

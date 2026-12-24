#!/usr/bin/env python3
"""phase2_clow20/clow_score_r4.py -- session 2 (2026-12-20; r4 of clow_score.py): the SAME scoring with session 1's numerical tracker fix p2_track64
(commit 3b792fc: NCC in float64, TF32 off, NCC 0 on exactly flat windows; PREREG_p2_eval rules / thresholds unchanged) installed as p2_eval.track before
ANY readout, and the 14 decoded truths re-read with it IN THIS JOB (p2_train.setup + rig.decode of the true latents in role 'fm', exactly as p2_eval.run;
the model is loaded only for that decode). The shards' v1-tracker truth readouts are kept and compared (truth_v1_vs_track64; frames sha must match).
Reason: the v1 tracker gives NCC > 1 (float32 / TF32 cancellation of the window variance) on 25 of 42 run x seed items (session 2, 1717053).
Below: the r1 description of clow_score.py (unchanged otherwise).
phase2_clow20/clow_score.py -- session 2 (2026-12-20): stage 2 / 3 of the C_low control (PREREG_clow.md). No model is loaded.
mode score (GPU, for the NCC readout exactly as session 1's p2_eval ran it): after the C_low shards (clow_film.py) and session 1's films_v1 jobs.
  1. verification against session 1's films_v1 (read only): per (run, seed) the fork values (seed value, fork sigma, e_std, rows, bodies) and arm B / C
     magnitudes recomputed by the shards (theta, unmatched, match_rel_max, dh, write, read-out drift, bf16 carrier, next-step response) == session 1's
     pair JSON; their mp4 sha256 == their JSON; on the --brep pairs the reproduced B clip (latents array, frames sha, mp4 sha, latent body proxies) ==
     session 1's B clip.
  2. calibration (pre-write per row: clow_core, 1e-4; bf16 carrier change per pair: ratio C_low / B inside [0.9, 1/0.9]); per pair / per row tables.
  3. the PREREG_p2_eval RGB readout (p2_eval.readout, imported unchanged) on arms A, B, C (session 1's mp4) and C_low (ours); validity as p2_eval
     (no cut 17-84, visible at 17, the decoded truth reproduces the label; truth readouts from the shards); reliability gate >= 12 / 14;
     contrasts by p2_eval.contrasts with its arm tuple set to (A, B, C, CL) and comparisons CL-B (primary), C-B, CL-A, C-CL (in this process only).
  4. latent body proxies (p2_film.body_eval) of C_low (shards) next to session 1's B / C rows (their bodies CSV), descriptive.
mode xcheck (CPU): our A / B / C item readouts and truth readouts vs session 1's own eval (p2_eval job) of the same clips.
Modes: selftest | score | xcheck. Codes: 0 ok, 3 self-test, 7 refused, 8 check failed."""
import os, sys, json, csv, glob, hashlib, argparse, traceback, time
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); P2 = DW + '/srcfield/handoff/phase2_locked20'; HERE = DW + '/srcfield/handoff/phase2_clow20'
for p in (P2, HERE):
    if p not in sys.path: sys.path.insert(0, p)
import p2_eval as P2E
import p2_track64 as T64
T64_SHA = 'e030b0f82f23bcf40b7cec99ea4e18afd111d3bc93794d86fe68cfad1fb97dd6'

VERSION = 'phase2_clow20_score_r4_track64'
SELF = 'srcfield/handoff/phase2_clow20/clow_score_r4.py'
OUT_ROOT = DW + '/runs/lpd-a/phase2_clow20/'
FILMS = DW + '/runs/lpd-s5/phase2_locked20/films_v1'
P2EVAL_SHA = 'f522723cf363858e858d541930c9daa349c0a90976fbeef7505d216af96734f7'
RUNLIST = P2E.RUNLIST; RUNLIST_SHA = '42c8de39c0145e71c96173f36717d8ddf067a9e597d82d128ee5e1964df75518'
ARMS_S = ('A', 'B', 'C', 'CL')
PAIRS_S = (('CL', 'B'), ('C', 'B'), ('CL', 'A'), ('C', 'CL'))
BF16_BAND = (0.9, 1 / 0.9)
TOP = ('seed_value', 'fork_sigma', 'e_std', 'n_rows', 'B')
ARM_FIELDS = dict(B=('theta_mean', 'unmatched', 'match_rel_max', 'degenerate', 'dh_rel', 'write_rel', 'readout.max_abs', 'readout.rel', 'carrier_bf16.rel', 'carrier_bf16.changed_fraction',
                     'carrier_bf16.max_abs', 'next_step_rel'),
                  C=('theta_mean', 'degenerate', 'dh_rel', 'write_rel', 'readout.max_abs', 'readout.rel', 'carrier_bf16.rel', 'carrier_bf16.changed_fraction', 'carrier_bf16.max_abs', 'next_step_rel'))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def get(d, path):
    for k in path.split('.'): d = d[k]
    return d


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    return sha256_file(path)


def contrasts_s(items, role_of, pair_of):
    """p2_eval.contrasts (unchanged code) with its module arm tuple / comparisons set to ours for this call only"""
    saved = (P2E.ARMS, P2E.PAIRS_VS)
    P2E.ARMS, P2E.PAIRS_VS = ARMS_S, PAIRS_S
    try: return P2E.contrasts(items, role_of, pair_of)
    finally: P2E.ARMS, P2E.PAIRS_VS = saved


def bf16_ok(rb, rl):
    if rb is None or rl is None or rb <= 0: return False, None
    q = rl / rb; return bool(BF16_BAND[0] <= q <= BF16_BAND[1]), q


def verify_pair(mine, theirs):
    """field by field equality of the recomputed fork values / B / C magnitudes with session 1's pair JSON -> (all equal, rows)"""
    rows = []
    for k in TOP: rows.append(dict(field=k, mine=mine[k], theirs=theirs[k], equal=mine[k] == theirs[k]))
    for arm, fl in ARM_FIELDS.items():
        for f in fl:
            a, b = get(mine['arms'][arm], f), get(theirs['arms'][arm], f); rows.append(dict(field='%s.%s' % (arm, f), mine=a, theirs=b, equal=a == b,
                                                                                         absdiff=abs(a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None))
    return all(r['equal'] for r in rows), rows


def selftest():
    ok = []

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    try:
        case('p2_eval_selftest', P2E.selftest())
        case('p2_eval_pinned', sha256_file(os.path.join(DW, P2E.SELF)) == P2EVAL_SHA and os.path.relpath(os.path.realpath(P2E.__file__), DW) == P2E.SELF)
        case('p2_track64_pinned', sha256_file(T64.__file__) == T64_SHA)
        for n_, g_, info_ in T64.selftest_cases(): case(n_, g_, info_)
        T64.patch()
        try: case('p2_eval_selftest_with_track64', P2E.selftest() and P2E.track is T64.track64)
        finally: P2E.track = T64.ORIG_TRACK
        case('track_restored_after_selftest', P2E.track is T64.ORIG_TRACK)
        items, pair_of, role = {}, {}, {}
        for p in range(4):
            for k, rl in enumerate(('collision', 'near_miss')):
                r = 'r%d%d' % (p, k); pair_of[r] = 'P%d' % p; role[r] = rl
                for s in range(3):
                    for a in ARMS_S: items[(r, s, a)] = dict(valid=True, correct=(a == 'CL' and rl == 'collision') or rl == 'near_miss')
        before = (P2E.ARMS, P2E.PAIRS_VS); c = contrasts_s(items, role, pair_of)
        case('patched_contrast_CL_vs_B', c['CL_vs_B']['item_fix'] == 12 and c['CL_vs_B']['item_brk'] == 0 and abs(c['CL_vs_B']['mean_pair_delta'] - 0.5) < 1e-12 and c['CL_vs_B']['n_pairs'] == 4,
             json.dumps({k: c['CL_vs_B'][k] for k in ('item_fix', 'item_brk', 'n_pairs', 'mean_pair_delta')}))
        case('patched_contrast_C_vs_B_zero', c['C_vs_B']['item_net'] == 0 and c['C_vs_B']['mean_pair_delta'] == 0 and c['CL_vs_A_item']['fix'] == 12)
        case('patch_restored', (P2E.ARMS, P2E.PAIRS_VS) == before and P2E.ARMS == ('A', 'Z', 'B', 'C', 'D', 'E'))
        items[('r00', 1, 'B')]['valid'] = False; c2 = contrasts_s(items, role, pair_of)
        case('invalid_reference_excluded', c2['CL_vs_B']['n_items'] == c['CL_vs_B']['n_items'] - 1)
        case('bf16_band', bf16_ok(1.0, 1.05)[0] and not bf16_ok(1.0, 1.2)[0] and not bf16_ok(1.0, 0.85)[0] and bf16_ok(1.0, 0.9)[0] and not bf16_ok(0.0, 1.0)[0])
        m = dict(seed_value=1, fork_sigma=0.5, e_std=1.0, n_rows=3, B=2, arms=dict(B={f.split('.')[0]: ({'max_abs': 1.0, 'rel': 2.0, 'changed_fraction': 0.1} if '.' in f else 1.0) for f in ARM_FIELDS['B']},
                                                                               C={f.split('.')[0]: ({'max_abs': 1.0, 'rel': 2.0, 'changed_fraction': 0.1} if '.' in f else 1.0) for f in ARM_FIELDS['C']}))
        t = json.loads(json.dumps(m)); e1, _ = verify_pair(m, t); t['arms']['B']['next_step_rel'] = 1.0 + 2 ** -40; e2, rr = verify_pair(m, t)
        case('verify_pair_exact', e1 and not e2 and [r['field'] for r in rr if not r['equal']] == ['B.next_step_rel'])
    except Exception as e:
        traceback.print_exc(); case('crashed', False, '%s: %s' % (type(e).__name__, e))
    bad = [n for n, g_ in ok if not g_]
    print('CLOWSCORE_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def score(clow_dirs, brep, out):
    import torch
    t0 = time.time(); dev = torch.device('cuda')
    if sha256_file(os.path.join(DW, P2E.SELF)) != P2EVAL_SHA or sha256_file(RUNLIST) != RUNLIST_SHA: raise RuntimeError('p2_eval.py / RUNLIST differ from the pins')
    rl = [r for r in csv.DictReader(open(RUNLIST)) if r['role'] in ('collision', 'near_miss')]
    role = {r['run']: r['role'] for r in rl}; pair_of = {r['run']: r['pair'] for r in rl}; q = {r['run']: (float(r['key_qx']), float(r['key_qy'])) for r in rl}
    mine, truth, mine_bodies, shard_json = {}, {}, [], {}
    for d in clow_dirs:
        fj = sorted(glob.glob(os.path.join(d, 'film_*.json')))
        if len(fj) != 1: raise RuntimeError('%s: %d film_*.json' % (d, len(fj)))
        sj = json.load(open(fj[0])); shard_json[d] = dict(file=os.path.relpath(fj[0], DW), sha256=sha256_file(fj[0]), ok=sj['ok'], checks=sj['checks'], job=sj['job'], calibration=sj['calibration'])
        if not sj['ok']: raise RuntimeError('shard %s not ok: %s' % (d, sj['checks']))
        for p in sorted(glob.glob(os.path.join(d, 'pairs', '*.json'))):
            r = json.load(open(p)); mine[(r['run'], r['seed'])] = dict(r, _dir=d)
        for p in sorted(glob.glob(os.path.join(d, 'truth', '*.json'))):
            r = json.load(open(p)); truth[r['run']] = r
        mine_bodies += list(csv.DictReader(open(os.path.join(d, 'bodies_%s.csv' % sj['job']))))
    keys = sorted((r, s) for r in role for s in (0, 1, 2))
    missing_mine = [k for k in keys if k not in mine]; extra = [k for k in mine if k not in keys]
    if missing_mine or extra or set(truth) != set(role): raise RuntimeError('C_low coverage: missing %s extra %s truth %d' % (missing_mine, extra, len(truth)))
    # ---- r4: track64 installed before any readout; truths decoded and re-read here (p2_eval.run's own procedure); v1 shard truths kept for comparison
    if sha256_file(T64.__file__) != T64_SHA: raise RuntimeError('p2_track64.py is not the pinned file')
    T64.patch()
    if P2E.track is not T64.track64: raise RuntimeError('track64 not installed')
    import p2_train as PT
    PT.EXTRA.clear(); PT.EXTRA.update({'__main__': SELF, 'p2_train': PT.SELF, 'film': 'srcfield/handoff/session5_state/clean_film_v2/film.py', 'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py',
                                       'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py', 'p2_eval': 'srcfield/handoff/phase2_locked20/p2_eval.py',
                                       'p2_track64': 'srcfield/handoff/phase2_locked20/p2_track64.py'})
    FM, TS, rd, data, model, allp, iso, meta = PT.setup(); dev = model.dev; truth_v1 = truth; truth = {}; tcmp = {}
    for run in sorted(role):
        iso(run)
        with TS.Role(data, 'fm'):
            x = torch.cat([TS.CFT.assert_state_input(data.prefix_rows(run), torch).float(), data.future_rows(run).float()], 0).to(dev)
        fr = FM.as_uint8(model.rig.decode(x)); t = P2E.readout(fr, *q[run], dev=dev)
        t['label_reproduced'] = t['moved'] == (role[run] == 'collision') and not t['cut_in_window'] and t['visible']
        t.update(run=run, role=role[run], pair=pair_of[run], q=list(q[run]), frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(), tracker='p2_track64')
        truth[run] = t; v = truth_v1[run]
        tcmp[run] = dict(frames_sha_equal=t['frames_sha256'] == v['frames_sha256'], v1_reproduced=v['label_reproduced'], t64_reproduced=t['label_reproduced'], v1_moved=v['moved'], t64_moved=t['moved'],
                         v1_max_consec=v['max_consec'], t64_max_consec=t['max_consec'], v1_ncc_f17=v['ncc_f17'], t64_ncc_f17=t['ncc_f17'], v1_visible=v['visible'], t64_visible=t['visible'])
        print('CLOWS_TRUTH64 %s %s moved %s consec %d ncc17 %.4f visible %s -> reproduced %s (v1: %s, frames equal %s)' % (run, role[run], t['moved'], t['max_consec'], t['ncc_f17'], t['visible'],
              t['label_reproduced'], v['label_reproduced'], tcmp[run]['frames_sha_equal']), flush=True); fr = x = None
    ra = data.take(); model = None; torch.cuda.empty_cache()
    truth_frames_bad = [r for r, v in tcmp.items() if not v['frames_sha_equal']]
    theirs, their_missing = {}, []
    for k in keys:
        p = os.path.join(FILMS, 'pairs', '%s__s%d.json' % k)
        if os.path.exists(p): theirs[k] = json.load(open(p))
        else: their_missing.append('%s__s%d' % k)
    their_bodies = []
    for p in sorted(glob.glob(os.path.join(FILMS, 'bodies_*.csv'))): their_bodies += list(csv.DictReader(open(p)))
    # ---- 1. verification
    ver_rows, ver_pairs, mism = [], {}, []
    if truth_frames_bad: mism.append('truth frames differ from the shards: %s' % truth_frames_bad)
    for k in keys:
        if k not in theirs: ver_pairs['%s__s%d' % k] = None; continue
        eq, rows = verify_pair(mine[k], theirs[k]); ver_pairs['%s__s%d' % k] = eq
        for r in rows: ver_rows.append(dict(run=k[0], seed=k[1], **r))
    brep_rows = []
    for b in brep:
        run, s = b.rsplit('__s', 1); k = (run, int(s)); m = mine[k]['arms'].get('Brep'); t = theirs.get(k)
        if m is None or t is None: brep_rows.append(dict(pair=b, available=False)); continue
        mf, tf = m['files'], t['arms']['B']['files']
        za = np.load(os.path.join(mine[k]['_dir'], 'clips', mf['latents_npz']))['future']; zb = np.load(os.path.join(FILMS, 'clips', tf['latents_npz']))['future']
        mb = {(r['body']): r for r in mine_bodies if r['run'] == run and int(r['seed']) == k[1] and r['arm'] == 'Brep'}
        tb = {(r['body']): r for r in their_bodies if r['run'] == run and int(r['seed']) == k[1] and r['arm'] == 'B'}
        beq = bool(mb) and set(mb) == set(tb) and all(float(mb[x][f]) == float(tb[x][f]) for x in mb for f in ('err', 'err_static', 'vanish', 'bg_err')) and all(mb[x]['right'] == tb[x]['right'] for x in mb)
        brep_rows.append(dict(pair=b, available=True, latents_equal=bool(za.shape == zb.shape and np.array_equal(za, zb)), latents_max_abs=float(np.abs(za.astype(np.float64) - zb).max()) if za.shape == zb.shape else None,
                              frames_sha_equal=mf['frames_sha256'] == tf['frames_sha256'], mp4_sha_equal=mf['mp4_sha256'] == tf['mp4_sha256'], their_mp4_file_sha_ok=sha256_file(os.path.join(FILMS, 'clips', tf['mp4'])) == tf['mp4_sha256'],
                              bodies_equal=beq, n_bodies=len(mb)))
    # ---- 2. calibration
    cal_rows, row_rows = [], []
    for k in keys:
        a = mine[k]['arms']; cl = a['CL']['clow']; okb, qb = bf16_ok(a['B']['carrier_bf16']['rel'], a['CL']['carrier_bf16']['rel'])
        cal_rows.append(dict(run=k[0], seed=k[1], pair=pair_of[k[0]], role=role[k[0]], n_rows=cl['n_rows'], **{'n_' + c: cl['n_' + c] for c in ('DEG', 'KEEP', 'SHRINK', 'TINY', 'FLOAT')},
                             b_unmatched=cl['b_unmatched'], n_not_calibrated=cl['n_not_calibrated'], not_calibrated_by_cat=json.dumps(cl['not_calibrated_by_cat']), relL_max=cl['relL_max'],
                             non_monotone=cl['non_monotone'], short=cl['short'], calibrated_pre_write=cl['calibrated'], theta_C_mean=cl['theta_C_mean'], theta_L_mean=cl['theta_L_mean'], theta_B_mean=a['B']['theta_mean'],
                             pre_norm_C=cl['write_norm_pre_C'], pre_norm_B=cl['write_norm_pre_B'], pre_norm_CL=cl['write_norm_pre_L'], pre_ratio_B_over_C=cl['write_norm_pre_B'] / cl['write_norm_pre_C'],
                             pre_ratio_CL_over_B=cl['write_norm_pre_L'] / cl['write_norm_pre_B'], write_rel_B=a['B']['write_rel'], write_rel_C=a['C']['write_rel'], write_rel_CL=a['CL']['write_rel'],
                             write_ratio_CL_over_B=a['CL']['write_rel'] / a['B']['write_rel'], bf16_rel_B=a['B']['carrier_bf16']['rel'], bf16_rel_C=a['C']['carrier_bf16']['rel'], bf16_rel_CL=a['CL']['carrier_bf16']['rel'],
                             bf16_ratio_CL_over_B=qb, bf16_in_band=okb, bf16_changed_B=a['B']['carrier_bf16']['changed_fraction'], bf16_changed_C=a['C']['carrier_bf16']['changed_fraction'],
                             bf16_changed_CL=a['CL']['carrier_bf16']['changed_fraction'], readout_B=a['B']['readout']['max_abs'], readout_C=a['C']['readout']['max_abs'], readout_CL=a['CL']['readout']['max_abs'],
                             next_step_B=a['B']['next_step_rel'], next_step_C=a['C']['next_step_rel'], next_step_CL=a['CL']['next_step_rel'], dh_rel_B=a['B']['dh_rel'], dh_rel_C=a['C']['dh_rel'], dh_rel_CL=a['CL']['dh_rel'],
                             calibrated=bool(cl['calibrated'] and okb)))
        z = np.load(os.path.join(mine[k]['_dir'], 'rows', '%s__s%d.npz' % k))
        if sha256_file(os.path.join(mine[k]['_dir'], 'rows', '%s__s%d.npz' % k)) != mine[k]['rows_npz_sha256']: mism.append('rows %s__s%d' % k)
        for j in range(len(z['cat'])):
            row_rows.append(dict(run=k[0], seed=k[1], row=j, body=int(z['bi'][j]), k=int(z['ki'][j]), cat=['DEG', 'KEEP', 'SHRINK', 'TINY', 'FLOAT'][int(z['cat'][j])], b_unmatched=bool(z['b_unmatched'][j]),
                                 a_C=float(z['aC'][j]), a_B=float(z['aB'][j]), a_CL=float(z['aL'][j]), rel_B_vs_C=float(z['relB'][j]), rel_CL_vs_B=float(z['relL'][j]), calibrated=bool(z['calibrated'][j]),
                                 theta_C=float(z['thetaC'][j]), theta_B=float(z['thetaB'][j]), theta_CL=float(z['thetaL'][j]), monotone=bool(z['monotone'][j]),
                                 **{'%s_%s' % (f, arm): float(z['%s_%s' % (f, arm)][j]) for f in ('add_row', 'car_row', 'car_changed_row', 'readout_row') for arm in ('B', 'C', 'CL')}))
    n_cal_pre = sum(r['calibrated_pre_write'] for r in cal_rows); n_bf = sum(r['bf16_in_band'] for r in cal_rows); n_cal = sum(r['calibrated'] for r in cal_rows)
    calibration = dict(pairs=len(cal_rows), calibrated_pre_write=n_cal_pre, bf16_in_band=n_bf, calibrated_both=n_cal, passed=n_cal == len(cal_rows) == 42,
                       rows=len(row_rows), rows_not_calibrated=sum(1 for r in row_rows if not r['calibrated']),
                       rows_by_cat={c: sum(1 for r in row_rows if r['cat'] == c) for c in ('DEG', 'KEEP', 'SHRINK', 'TINY', 'FLOAT')},
                       rows_not_calibrated_by_cat={c: sum(1 for r in row_rows if r['cat'] == c and not r['calibrated']) for c in ('DEG', 'KEEP', 'SHRINK', 'TINY', 'FLOAT')},
                       bf16_ratio_CL_over_B=dict(min=min(r['bf16_ratio_CL_over_B'] for r in cal_rows), median=float(np.median([r['bf16_ratio_CL_over_B'] for r in cal_rows])), max=max(r['bf16_ratio_CL_over_B'] for r in cal_rows)),
                       pre_ratio_B_over_C=dict(min=min(r['pre_ratio_B_over_C'] for r in cal_rows), max=max(r['pre_ratio_B_over_C'] for r in cal_rows)),
                       write_ratio_CL_over_B=dict(min=min(r['write_ratio_CL_over_B'] for r in cal_rows), max=max(r['write_ratio_CL_over_B'] for r in cal_rows)),
                       readout_CL_max=max(r['readout_CL'] for r in cal_rows), readout_B_max=max(r['readout_B'] for r in cal_rows), readout_C_max=max(r['readout_C'] for r in cal_rows))
    # ---- 3. RGB readout (PREREG_p2_eval rule)
    n_rep = sum(1 for v in truth.values() if v['label_reproduced']); gate = n_rep >= P2E.GATE
    items, item_rows = {}, []
    for k in keys:
        run, s = k
        srcs = {'CL': (os.path.join(mine[k]['_dir'], 'clips', mine[k]['arms']['CL']['files']['mp4']), mine[k]['arms']['CL']['files']['mp4_sha256'])}
        if 'Brep' in mine[k]['arms']: srcs['Brep'] = (os.path.join(mine[k]['_dir'], 'clips', mine[k]['arms']['Brep']['files']['mp4']), mine[k]['arms']['Brep']['files']['mp4_sha256'])
        if k in theirs:
            for a in ('A', 'B', 'C'): srcs[a] = (os.path.join(FILMS, 'clips', theirs[k]['arms'][a]['files']['mp4']), theirs[k]['arms'][a]['files']['mp4_sha256'])
        for a in ('A', 'B', 'C', 'CL', 'Brep'):
            if a not in srcs:
                if a != 'Brep': item_rows.append(dict(run=run, pair=pair_of[run], role=role[run], seed=s, arm=a, valid=False, invalid_reason='missing_clip'))
                continue
            path, sha = srcs[a]
            if not os.path.exists(path) or sha256_file(path) != sha: mism.append(os.path.basename(path)); item_rows.append(dict(run=run, pair=pair_of[run], role=role[run], seed=s, arm=a, valid=False, invalid_reason='mp4_sha_mismatch')); continue
            fr = P2E.read_mp4(path); ro = P2E.readout(fr, *q[run], dev=dev); fr = None
            valid = (not ro['cut_in_window']) and ro['visible'] and truth[run]['label_reproduced']; correct = ro['moved'] == (role[run] == 'collision')
            reason = 'ok' if valid else ('truth_not_reproduced' if not truth[run]['label_reproduced'] else ('shot_cut' if ro['cut_in_window'] else 'not_visible'))
            if a != 'Brep': items[(run, s, a)] = dict(valid=valid, correct=correct)
            item_rows.append(dict(run=run, pair=pair_of[run], role=role[run], seed=s, arm=a, moved=ro['moved'], correct=correct, valid=valid, invalid_reason=reason, max_consec=ro['max_consec'],
                                  max_disp_px=ro['max_disp_valid'], id_lost=ro['id_lost'], id_lost_vs_truth=ro['id_lost'] and not truth[run]['id_lost'], frac_low_ncc=round(ro['frac_low_ncc'], 4),
                                  cuts=' '.join(map(str, ro['cuts'])), cut_in_window=ro['cut_in_window'], ncc_f17=round(ro['ncc_f17'], 4), s5_cut=ro['s5_cut'], s5_view=ro['s5_view'], s5_global=ro['s5_global'],
                                  s5_gmax=round(ro['s5_gmax'], 3), s5_fracmax=round(ro['s5_fracmax'], 4), mp4_sha256=sha))
        print('CLOWS_ITEM %s s%d %s' % (run, s, ' '.join('%s:%s/%s' % (r['arm'], r.get('moved'), r['invalid_reason']) for r in item_rows if r['run'] == run and r['seed'] == s)), flush=True)
    brep_ro = []
    for b in brep:
        run, s = b.rsplit('__s', 1); x = {r['arm']: r for r in item_rows if r['run'] == run and r['seed'] == int(s) and r['arm'] in ('B', 'Brep')}
        if 'B' in x and 'Brep' in x and 'moved' in x['B'] and 'moved' in x['Brep']:
            brep_ro.append(dict(pair=b, readout_equal=all(x['B'][f] == x['Brep'][f] for f in ('moved', 'max_consec', 'max_disp_px', 'ncc_f17', 'cuts', 'frac_low_ncc', 'cut_in_window', 'id_lost'))))
        else: brep_ro.append(dict(pair=b, readout_equal=None))
    C = contrasts_s(items, role, pair_of)
    cov = {a: dict(n=sum(1 for x in item_rows if x['arm'] == a), valid=sum(1 for x in item_rows if x['arm'] == a and x['valid']),
                   by_reason={kk: sum(1 for x in item_rows if x['arm'] == a and x['invalid_reason'] == kk) for kk in ('truth_not_reproduced', 'shot_cut', 'not_visible', 'missing_clip', 'mp4_sha_mismatch')},
                   moved=sum(1 for x in item_rows if x['arm'] == a and x.get('moved')), correct_valid=sum(1 for x in item_rows if x['arm'] == a and x['valid'] and x.get('correct')),
                   id_lost=sum(1 for x in item_rows if x['arm'] == a and x.get('id_lost')), any_cut=sum(1 for x in item_rows if x['arm'] == a and x.get('cuts')),
                   s5_global=sum(1 for x in item_rows if x['arm'] == a and x.get('s5_global'))) for a in ARMS_S + ('Brep',)}
    # ---- 4. latent body proxies, descriptive
    lat = []
    tb = {(r['run'], int(r['seed']), r['arm'], r['body']): r for r in their_bodies}
    for r in mine_bodies:
        if r['arm'] != 'CL': continue
        b_ = tb.get((r['run'], int(r['seed']), 'B', r['body'])); c_ = tb.get((r['run'], int(r['seed']), 'C', r['body'])); a_ = tb.get((r['run'], int(r['seed']), 'A', r['body']))
        lat.append(dict(run=r['run'], seed=int(r['seed']), body=r['body'], err_CL=float(r['err']), err_B=float(b_['err']) if b_ else None, err_C=float(c_['err']) if c_ else None, err_A=float(a_['err']) if a_ else None,
                        err_static=float(r['err_static']), right_CL=r['right'] == 'True', right_B=(b_['right'] == 'True') if b_ else None, right_C=(c_['right'] == 'True') if c_ else None,
                        right_A=(a_['right'] == 'True') if a_ else None, vanish_CL=float(r['vanish']), vanish_B=float(b_['vanish']) if b_ else None, bg_err_CL=float(r['bg_err']), bg_err_B=float(b_['bg_err']) if b_ else None))
    have = [x for x in lat if x['err_B'] is not None and x['right_A'] is not None]
    def fb(arm): return dict(fix=sum(1 for x in have if not x['right_A'] and x['right_' + arm]), brk=sum(1 for x in have if x['right_A'] and not x['right_' + arm]), n=len(have))
    latent = dict(n_bodies_CL=len(lat), n_with_B_and_A=len(have), CL_vs_A=fb('CL'), B_vs_A=fb('B'), C_vs_A=fb('C') if all(x['right_C'] is not None for x in have) else None,
                  mean_err_CL_minus_B=float(np.mean([x['err_CL'] - x['err_B'] for x in have])) if have else None,
                  runs_CL_lower_err_than_B=None if not have else sum(1 for run in {x['run'] for x in have} if np.mean([x['err_CL'] - x['err_B'] for x in have if x['run'] == run]) < 0),
                  runs=len({x['run'] for x in have}), note='latent proxies at written-row positions; not a film outcome; descriptive only')
    verdict = ('C_low vs B reportable as an exploration proxy (calibration passed, gate passed)' if calibration['passed'] and gate and not their_missing else
               'MECHANISM DIAGNOSIS ONLY: no net-correction inference (%s)' % '; '.join(x for x in (('calibration failed: pre-write %d/42, bf16 band %d/42' % (n_cal_pre, n_bf)) if not calibration['passed'] else '',
                                                                                                  ('truth gate %d/14 < %d' % (n_rep, P2E.GATE)) if not gate else '',
                                                                                                  ('session 1 pairs missing: %d' % len(their_missing)) if their_missing else '') if x))
    jid = os.environ.get('SLURM_JOB_ID', 'local'); os.makedirs(out, exist_ok=True); shas = {}
    for nm, rows in (('items', item_rows), ('calib_pairs', cal_rows), ('calib_rows', row_rows), ('verify_B_C', ver_rows), ('latent_bodies', lat)):
        shas[nm] = write_csv(os.path.join(out, '%s_%s.csv' % (nm, jid)), rows) if rows else None
    rec = dict(version=VERSION, prereg='srcfield/handoff/phase2_clow20/PREREG_clow.md', verdict=verdict, calibration=calibration, truth=truth,
               truth_reproduced=n_rep, reliability_gate=dict(need=P2E.GATE, passed=gate), contrasts=C, coverage=cov, latent=latent,
               verification=dict(pairs_compared=sum(1 for v in ver_pairs.values() if v is not None), pairs_all_equal=sum(1 for v in ver_pairs.values() if v), pairs_missing_theirs=their_missing,
                                 per_pair=ver_pairs, fields_not_equal=sorted({r['field'] for r in ver_rows if not r['equal']}), brep=brep_rows, brep_readout=brep_ro),
               mismatches=mism, shards=shard_json, csv_sha256=shas, self_sha256=sha256_file(os.path.join(DW, SELF)), p2_eval_sha256=P2EVAL_SHA, sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'))
    rec.update(tracker=dict(name='p2_track64', sha256=T64_SHA, installed=P2E.track is T64.track64), truth_v1_vs_track64=tcmp, truth_read_audit=ra,
               truth_v1_reproduced=sum(1 for v in truth_v1.values() if v['label_reproduced']),
               ncc_out_of_bounds=dict(items=sum(1 for x in item_rows if x.get('ncc_f17') is not None and abs(float(x['ncc_f17'])) > 1 + 1e-9),
                                      truth=sum(1 for t in truth.values() if abs(float(t['ncc_f17'])) > 1 + 1e-9), items_total=sum(1 for x in item_rows if x.get('ncc_f17') is not None)))
    p = os.path.join(out, 'score_%s.json' % jid)
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True, default=str)
    okv = not mism and all(r.get('latents_equal') and r.get('frames_sha_equal') for r in brep_rows) and len(brep_rows) >= 1
    print('CLOWS_SUMMARY %s' % json.dumps(dict(calibration={k: calibration[k] for k in ('calibrated_pre_write', 'bf16_in_band', 'calibrated_both', 'passed')}, truth=n_rep, gate=gate,
                                                   CL_vs_B={k: C['CL_vs_B'][k] for k in ('item_fix', 'item_brk', 'n_items', 'n_pairs', 'mean_pair_delta', 'ci95_pair', 'pairs_pos', 'pairs_neg')},
                                                   C_vs_B={k: C['C_vs_B'][k] for k in ('item_fix', 'item_brk', 'n_items', 'n_pairs', 'mean_pair_delta')},
                                                   verify=rec['verification']['pairs_all_equal'], brep=brep_rows), default=str), flush=True)
    print('CLOWS_VERDICT %s' % verdict, flush=True)
    print('CLOWS_DONE %s items=%d sha256=%s' % ('OK' if okv else 'CHECK_FAILED', len(item_rows), sha256_file(p)), flush=True)
    return okv


def xcheck(score_json, eval_dir, out):
    """our A / B / C item readouts + truth readouts vs session 1's p2_eval outputs of the same clips (exact field equality)"""
    S = json.load(open(score_json)); jid_s = S['job']; mine = list(csv.DictReader(open(os.path.join(os.path.dirname(score_json), 'items_%s.csv' % jid_s))))
    ej = sorted(glob.glob(os.path.join(eval_dir, 'eval_*.json'))); ec = sorted(glob.glob(os.path.join(eval_dir, 'eval_items_*.csv')))
    if len(ej) != 1 or len(ec) != 1: raise RuntimeError('session 1 eval outputs: %d json, %d csv' % (len(ej), len(ec)))
    E = json.load(open(ej[0])); their = {(r['run'], r['seed'], r['arm']): r for r in csv.DictReader(open(ec[0]))}
    F = ('moved', 'correct', 'valid', 'invalid_reason', 'max_consec', 'max_disp_px', 'id_lost', 'frac_low_ncc', 'cuts', 'cut_in_window', 'ncc_f17', 's5_global')
    rows = []
    for r in mine:
        if r['arm'] not in ('A', 'B', 'C'): continue
        t = their.get((r['run'], r['seed'], r['arm']))
        if t is None: rows.append(dict(run=r['run'], seed=r['seed'], arm=r['arm'], available=False)); continue
        diff = [f for f in F if str(r.get(f, '')) != str(t.get(f, ''))]; rows.append(dict(run=r['run'], seed=r['seed'], arm=r['arm'], available=True, equal=not diff, fields_differ=' '.join(diff)))
    tr = {run: all(S['truth'][run][f] == E['truth'][run][f] for f in ('moved', 'max_consec', 'visible', 'label_reproduced', 'cut_in_window')) for run in S['truth'] if run in E['truth']}
    rec = dict(version=VERSION, score_json=os.path.relpath(score_json, DW), score_sha256=sha256_file(score_json), eval_json=os.path.relpath(ej[0], DW), eval_sha256=sha256_file(ej[0]),
               eval_items_sha256=sha256_file(ec[0]), items_compared=sum(1 for x in rows if x['available']), items_equal=sum(1 for x in rows if x.get('equal')), items_unavailable=sum(1 for x in rows if not x['available']),
               truth_runs_compared=len(tr), truth_runs_equal=sum(tr.values()), truth_per_run=tr, their_gate=E.get('reliability_gate'), their_truth_reproduced=E.get('truth_reproduced'),
               their_C_vs_B=E.get('contrasts_descriptive_even_if_gate_failed', {}).get('C_vs_B'), our_C_vs_B=S['contrasts'].get('C_vs_B'), job=os.environ.get('SLURM_JOB_ID'))
    jid = os.environ.get('SLURM_JOB_ID', 'local'); os.makedirs(out, exist_ok=True); write_csv(os.path.join(out, 'xcheck_items_%s.csv' % jid), rows)
    p = os.path.join(out, 'xcheck_%s.json' % jid)
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True, default=str)
    print('CLOWX_DONE items %d/%d equal, truth %d/%d equal, unavailable %d sha256=%s' % (rec['items_equal'], rec['items_compared'], rec['truth_runs_equal'], rec['truth_runs_compared'], rec['items_unavailable'], sha256_file(p)), flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'score', 'xcheck')); ap.add_argument('--clow', nargs='*'); ap.add_argument('--brep', nargs='*', default=[])
    ap.add_argument('--out'); ap.add_argument('--score-json'); ap.add_argument('--eval-dir')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)) or os.path.lexists(a.out): print('CLOWS_REFUSED out must be a new folder under %s' % OUT_ROOT); return 7
        if a.mode == 'score': return 0 if score(a.clow, a.brep, a.out) else 8
        return 0 if xcheck(a.score_json, a.eval_dir, a.out) else 8
    except Exception as e:
        traceback.print_exc(); print('CLOWS_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

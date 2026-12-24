#!/usr/bin/env python3
"""phase2_clow20/clow_film_r2.py -- session 2 (2026-12-20; r2 of clow_film.py: imports clow_core_r2): the C_low arm for session 1's Phase 2 fork films (phase2_locked20/films_v1), stage 1 (GPU).
Inference only; no training; no model / corrector update; the 14 exploration runs of session 5's RUNLIST_v1 (M141 train runs) x the original seeds
0, 1, 2; never test / ho1 (session 1's iso() check). Session 1's code (p2_core / p2_train / p2_film / p2_eval) is imported unchanged, pinned by sha256.

Per (run, seed i), exactly session 1's p2_film.run_films up to the fork: film-v2 state (p2_train.state_rows; rows / h / add digests compared with
session 1's snapshot files of the same run), sample noise TS.u32('dw20p12', 'sample', run, str(i)), the pure-noise trajectory to the fork step 15, the
model's own x0_hat read-back e, then p2_film.arm_rows (the SAME function the films used) -> the C and B rows. B's per-row 'unmatched' flags come from
re-running p2_core.match_theta exactly as arm_rows does (the B rows must reproduce bit for bit). C_low rows: clow_core.clow_rows (PREREG_clow.md).
Forwards: the fork-step forward of B and of C (next_step_rel, to compare with session 1's pair JSON = a check of the fork state), the full
continuation (steps 15..29) of C_low, and on the --brep pairs also the full continuation of B (an end-to-end reproduction of session 1's B clip).
Each generated arm -> decoded mp4 + frames sha256 + final future latents (.latents.npz). Per arm and per row: pre-write |W_R (h_X - h)| (float64), the
float32 add change, the bf16 carrier change, the locked read-out drift on the real head. Evaluation AFTER generation (role 'fm', as p2_film): latent
body proxies of the generated arms (p2_film.body_eval / bg_eval, no arm-A response) and, once per run, the decoded truth's RGB readout (p2_eval.readout,
the PREREG_p2_eval rule) for the scoring stage. Modes: selftest (CPU) | run (GPU). Codes: 0 ok, 3 self-test, 7 refused, 8 check failed."""
import os, sys, json, time, gc, csv, hashlib, argparse, traceback
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; P2 = DW + '/srcfield/handoff/phase2_locked20'
HERE = DW + '/srcfield/handoff/phase2_clow20'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', DW + '/srcfield/handoff/backloss_check_v1', P2, HERE):
    if p not in sys.path: sys.path.insert(0, p)
import p2_core as K
import backloss_check as BC
import p2_train as PT
import p2_film as P2F
import p2_eval as P2E
import clow_core_r2 as CC

VERSION = 'phase2_clow20_film_r2'
SELF = 'srcfield/handoff/phase2_clow20/clow_film_r2.py'
OUT_ROOT = DW + '/runs/lpd-a/phase2_clow20/'
PINS = {'srcfield/handoff/phase2_locked20/p2_core.py': 'fa1776bbe8c28f2b34b382bcae68ae29fe1ce299f18e734fdbeaa8abce2df425',
        'srcfield/handoff/phase2_locked20/p2_train.py': '123df294d3faf609d3c6e25e4fde9d531f90dffec293fabd0d967d4a10d4192b',
        'srcfield/handoff/phase2_locked20/p2_film.py': 'eb971e0fa457413278acd6d7e614cf29713aa4dbef9c5e45aeb514eee729508f',
        'srcfield/handoff/phase2_locked20/p2_eval.py': 'f522723cf363858e858d541930c9daa349c0a90976fbeef7505d216af96734f7',
        'srcfield/handoff/backloss_check_v1/backloss_check.py': 'af13162d9918518e2c692833ab887d42182abf9e81e63167a9332672b553e730',
        'srcfield/handoff/session5_state/clean_film_v2/film.py': '5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061',
        'srcfield/handoff/session5_state/phase1_preview20/RUNLIST_v1.csv': '42c8de39c0145e71c96173f36717d8ddf067a9e597d82d128ee5e1964df75518'}
CORR = DW + '/runs/lpd-s5/phase2_locked20/train_r2/correctors.pt'
CORR_SHA = 'fbf052ea86d3a447a42e5ee4ad8f455e9d351692b3a48530e0f0b8a2e0fe43fc'
CORR_LIST = P2 + '/logs/products_train_1713374.sha256'
SNAP_DIR = DW + '/runs/lpd-s5/phase2_locked20/train_v1/snaps'
RUNLIST = DW + '/srcfield/handoff/session5_state/phase1_preview20/RUNLIST_v1.csv'
NC, NL, P = P2F.NC, P2F.NL, P2F.P
STEPS, FORK, SEED_TAG = P2F.STEPS, P2F.FORK, P2F.SEED_TAG
LOCK_MAX = 1e-3                                                                                    # = p2_film checks locked_Z_B_C_D


def sha256_file(p): return PT.sha256_file(p)


def check_pins():
    bad = {k: sha256_file(os.path.join(DW, k)) for k in PINS if sha256_file(os.path.join(DW, k)) != PINS[k]}
    mods = {'p2_core': K, 'p2_train': PT, 'p2_film': P2F, 'p2_eval': P2E, 'backloss_check': BC}
    for n, m in mods.items():
        rel = os.path.relpath(os.path.realpath(m.__file__), DW)
        if rel not in PINS: bad[n] = 'loaded from %s' % rel
    if bad: raise RuntimeError('pinned files differ / wrong modules: %s' % bad)
    return dict(PINS)


def runlist():
    rl = [r for r in csv.DictReader(open(RUNLIST)) if r['role'] in ('collision', 'near_miss')]
    return {r['run']: dict(role=r['role'], pair=r['pair'], q=(float(r['key_qx']), float(r['key_qy']))) for r in rl}


def arm_record(model, sp, xs, R, h, ha, o0, car0):
    """session 1's per-arm magnitudes (p2_film recs) + per-row vectors: pre-write is computed by the caller; here add / bf16 carrier / read-out"""
    Ra = BC.with_add(R, model.inj.U(ha.float())); oa = sp.head(sp.hn(ha.float())); cara = BC.carrier(model, xs, Ra)
    rec = dict(dh_rel=float((ha.double() - h.double()).norm() / h.double().norm()), readout=K.drift(oa, o0),
               write_rel=float((Ra['add'] - R['add']).double().norm() / R['add'].double().norm()), carrier_bf16=BC.cdelta(cara, car0))
    rows = dict(add_row=(Ra['add'] - R['add']).double().norm(dim=-1), car_row=(cara.float() - car0.float()).double().norm(dim=-1),
                car_changed_row=(cara != car0).float().mean(-1).double(), readout_row=(oa.double() - o0.double()).abs().max(-1).values)
    return Ra, rec, rows


def run_clow(runs, seeds, brep, out):
    t0 = time.time(); pins = check_pins(); RL = runlist()
    if any(r not in RL for r in runs): raise RuntimeError('runs outside RUNLIST_v1 exploration list: %s' % [r for r in runs if r not in RL])
    if sha256_file(CORR) != CORR_SHA: raise RuntimeError('correctors.pt is not the pinned file')
    lst = {l.split()[1]: l.split()[0] for l in open(CORR_LIST) if len(l.split()) == 2}
    if lst.get('correctors.pt') != CORR_SHA: raise RuntimeError('correctors.pt sha differs from the training products list')
    PT.EXTRA.clear(); PT.EXTRA.update({'__main__': SELF, 'film': 'srcfield/handoff/session5_state/clean_film_v2/film.py', 'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py',
                                       'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py', 'p2_train': PT.SELF, 'p2_film': P2F.SELF, 'p2_eval': P2E.SELF,
                                       'clow_core_r2': 'srcfield/handoff/phase2_clow20/clow_core_r2.py'})
    FM, TS, rd, data, model, allp, iso, meta = PT.setup(); dig0 = model.digests(); sp = model.sp; dev = model.dev
    ck = torch.load(CORR, map_location='cpu'); Ks = {}
    for k in ('C', 'E'):
        m = K.Corrector(use_e=PT.KINDS[k]['use_e']); m.load_state_dict(ck['state'][k]); Ks[k] = m.to(dev).eval()
        for p in m.parameters(): p.requires_grad_(False)
    labels = {r: iso(r) for r in runs}
    Bm = K.lock_matrix(sp.head.weight, sp.hn.weight); Q64, rk, _ = K.row_basis(Bm); Q64 = Q64.to(dev); Qd = Q64.float(); W = model.inj.U.weight.detach()
    Rf = lambda video, audio, sv, sa, Rr: model.R(video, audio, sv, sa, Rr, None, False)
    for d in ('clips', 'pairs', 'rows', 'truth'): os.makedirs(os.path.join(out, d), exist_ok=True)
    body_rows, pair_recs, truth_done = [], [], set()
    print('CLOW_START runs %s seeds %s brep %s lock rank %d correctors %s' % (runs, seeds, sorted(brep), rk, CORR_SHA[:16]), flush=True); data.take()
    for run in runs:
        for i in seeds:
            tp = time.time(); name0 = '%s__s%d' % (run, i); do_brep = name0 in brep
            if os.path.lexists(os.path.join(out, 'pairs', name0 + '.json')): raise FileExistsError(name0)
            with torch.no_grad():
                S_ = PT.state_rows(FM, TS, model, data, run); R = S_['R']; h = S_['h']; bi, ki = R['bi'], R['ki']
                z = np.load(os.path.join(SNAP_DIR, run + '.npz'))
                state = dict(rows_digest=FM.rows_digest(R) == str(z['rows_digest']), h_digest=PT.tdig(h) == str(z['h_digest']), add_digest=PT.tdig(R['add']) == str(z['add_digest']))
                x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(dev)
                gen = torch.Generator(device=dev); gen.manual_seed(TS.u32(SEED_TAG, 'sample', run, str(i))); S = PT.Sampler(model.rig, x0c, gen)
                x = S.run(Rf, S.start(), 0, FORK, R); xs = x.clone(); pvA = S.forward(Rf, x, FORK, R); sig = S.sig[FORK]
                xh = BC.x0_hat(x[NC * P:], pvA[NC * P:], sig).detach(); e = BC.bilinear_read(xh, ki, S_['x'], S_['y']).float()
                rows = P2F.arm_rows(model, Ks, S_, e, sig, Qd, Q64, W, Bm, run, i)                # the films' own function
                hC, infoC = rows['C']; hB, infoB = rows['B']
                dC = Ks['C'](h, e, sig)
                gB = torch.Generator().manual_seed(PT.u32(PT.TAG, 'armB', run, str(i))); dB = K.random_dirs(len(h), h.shape[1], gB, h.device); _, iB0 = K.rotate(h, dB, Qd)
                tgt = K.written_delta(W, hC, h); thB, un, _ = K.match_theta(h, iB0['u'], Q64, W, tgt); hB2, _ = K.rotate(h, dB, Qd, theta=thB)
                brows = dict(hB_bitwise=bool(torch.equal(hB2, hB)), theta_mean=float(thB.mean()) == infoB['theta_mean'], unmatched=int(un.sum()) == infoB['unmatched'])
                hL, ci = CC.clow_rows(h, dC, Qd, W, hC, hB, un); cs = CC.summarise(ci)
                o0 = sp.head(sp.hn(h)); car0 = BC.carrier(model, xs, R); recs, rowv, Ras = {}, {}, {}
                for arm, ha in (('B', hB), ('C', hC), ('CL', hL)):
                    Ras[arm], recs[arm], rowv[arm] = arm_record(model, sp, xs, R, h, ha, o0, car0)
                recs['B'].update(theta_mean=infoB['theta_mean'], unmatched=infoB['unmatched'], match_rel_max=infoB['match_rel_max'], degenerate=infoB['degenerate'])
                recs['C'].update(theta_mean=infoC['theta_mean'], degenerate=infoC['degenerate'])
                recs['CL'].update(theta_mean=float(ci['thetaL'].mean()), clow=cs)
                finals = {}
                for arm in ('B', 'C', 'CL'):                                                      # fork-step forward (p2_film's order); full continuation for CL / Brep
                    xa = xs.clone(); pv1 = S.forward(Rf, xa, FORK, Ras[arm]); recs[arm]['next_step_rel'] = float((pv1[NC * P:] - pvA[NC * P:]).double().norm() / pvA[NC * P:].double().norm())
                    full = arm == 'CL' or (arm == 'B' and do_brep)
                    if full:
                        S.update(xa, FORK, pv1); pv1 = None; xa = S.run(Rf, xa, FORK + 1, STEPS, Ras[arm])
                        if not bool(torch.isfinite(xa).all()): raise ValueError('non-finite sample %s %s' % (name0, arm))
                        xa[:NC * P] = x0c; finals['Brep' if arm == 'B' else arm] = xa
                    pv1 = None
            files = {}
            for arm, xa in finals.items():
                fr = FM.as_uint8(model.rig.decode(xa)); nm = '%s__%s' % (name0, arm); lp = os.path.join(out, 'clips', nm + '.latents.npz')
                np.savez_compressed(lp, future=xa[NC * P:].cpu().numpy())
                files[arm] = dict(mp4=nm + '.mp4', mp4_sha256=FM.write_mp4(os.path.join(out, 'clips', nm + '.mp4'), fr), frames_sha256=P2F.frames_sha(fr), latents_npz=nm + '.latents.npz',
                                  latents_npz_sha256=sha256_file(lp)); fr = None
            recs['CL']['files'] = files['CL']
            if 'Brep' in files: recs['Brep'] = dict(files=files['Brep'], of='B', note='end-to-end reproduction of session 1 arm B (same rows, same fork state)')
            with TS.Role(data, 'fm'):                                                              # evaluation only: after every arm of this (run, seed) exists
                T = data.future_rows(run).float().to(dev)
                xtruth = torch.cat([x0c, T], 0) if run not in truth_done else None
            Sst = x0c[(NC - 1) * P:NC * P].repeat(P2F.NFU, 1); app = BC.bilinear_read(x0c[(NC - 1) * P:NC * P].repeat(P2F.NFU, 1), torch.ones(S_['B'], dtype=torch.long, device=dev),
                                                                                       S_['e']['q'][:, 0].float() + 0.0, S_['e']['q'][:, 1].float())
            mask = P2F.bg_mask(ki, S_['x'], S_['y']).to(dev)
            for arm, xa in finals.items():
                G = xa[NC * P:]; ev = P2F.body_eval(G, T, Sst, G, app, bi, ki, S_['x'], S_['y']); bg = P2F.bg_eval(G, T, G, mask)
                (recs['Brep'] if arm == 'Brep' else recs[arm])['bg_err'] = bg['bg_err']
                for b, v in ev.items():
                    body_rows.append(dict(run=run, label=labels[run], seed=i, arm=arm, body=b, n_rows=v['n_rows'], err=v['err'], err_static=v['err_static'], right=v['right'], vanish=v['vanish'], bg_err=bg['bg_err']))
            if xtruth is not None:
                fr = FM.as_uint8(model.rig.decode(xtruth)); q = RL[run]['q']; tr = P2E.readout(fr, *q, dev=dev)
                tr['label_reproduced'] = tr['moved'] == (RL[run]['role'] == 'collision') and not tr['cut_in_window'] and tr['visible']
                tr.update(run=run, role=RL[run]['role'], pair=RL[run]['pair'], q=list(q), frames_sha256=P2F.frames_sha(fr), job=os.environ.get('SLURM_JOB_ID'))
                with open(os.path.join(out, 'truth', run + '.json'), 'w') as f: json.dump(tr, f, indent=1, sort_keys=True)
                truth_done.add(run); fr = xtruth = None
                print('CLOW_TRUTH %s %s moved %s consec %d visible %s cuts %s -> reproduced %s' % (run, RL[run]['role'], tr['moved'], tr['max_consec'], tr['visible'], tr['cuts'], tr['label_reproduced']), flush=True)
            T = None
            rv = {'cat': ci['cat'], 'aC': ci['aC'], 'aB': ci['aB'], 'aL': ci['aL'], 'relB': ci['relB'], 'relL': ci['relL'], 'calibrated': ci['calibrated'], 'thetaC': ci['thetaC'], 'thetaL': ci['thetaL'],
                  'thetaB': thB, 'b_unmatched': ci['b_unmatched'], 'short': ci['short'], 'monotone': ci['monotone'], 'bisect_target_rel': ci['bisect_target_rel'], 'bi': bi, 'ki': ki, 'x': S_['x'], 'y': S_['y']}
            for arm in ('B', 'C', 'CL'):
                for k, v in rowv[arm].items(): rv['%s_%s' % (k, arm)] = v
            np.savez(os.path.join(out, 'rows', name0 + '.npz'), **{k: v.detach().cpu().numpy() for k, v in rv.items()})
            pr = dict(version=VERSION, run=run, label=labels[run], role=RL[run]['role'], pair=RL[run]['pair'], seed=i, seed_value=TS.u32(SEED_TAG, 'sample', run, str(i)), fork_step=FORK, fork_sigma=sig,
                      n_rows=int(len(bi)), B=S_['B'], e_std=float(e.std()), state_vs_snapshot=state, b_rows_reproduced=brows, arms=recs, brep=do_brep, sec=round(time.time() - tp, 1),
                      rows_npz_sha256=sha256_file(os.path.join(out, 'rows', name0 + '.npz')))
            with open(os.path.join(out, 'pairs', name0 + '.json'), 'w') as f: json.dump(pr, f, indent=1, sort_keys=True)
            pair_recs.append(pr); finals = None; gc.collect(); torch.cuda.empty_cache()
            print('CLOW_PAIR %s s%d (%.0fs) state %s brows %s | calib %s rows %d notcal %d (cat %s) relLmax %s | pre B/C %.4f L/B %.6f | w B %.4g C %.4g CL %.4g | bf16 B %.4g C %.4g CL %.4g | ro CL %.2g | nx B %.6g C %.6g CL %.6g%s' % (
                run, i, pr['sec'], all(state.values()), all(brows.values()), cs['calibrated'], cs['n_rows'], cs['n_not_calibrated'], json.dumps({k: cs['n_' + k] for k in CC.CAT}),
                cs['relL_max'], cs['aB_over_aC_sum'] or -1, cs['aL_over_aB_sum'] or -1, recs['B']['write_rel'], recs['C']['write_rel'], recs['CL']['write_rel'], recs['B']['carrier_bf16']['rel'],
                recs['C']['carrier_bf16']['rel'], recs['CL']['carrier_bf16']['rel'], recs['CL']['readout']['max_abs'], recs['B']['next_step_rel'], recs['C']['next_step_rel'], recs['CL']['next_step_rel'],
                ' | Brep frames %s' % files['Brep']['frames_sha256'][:16] if 'Brep' in files else ''), flush=True)
    ra = data.take(); state_future = [m for m in ra['calls'].get('state', {}) if m in ('future_rows', 'object_loss')]
    checks = dict(state_matches_snapshots=all(all(p['state_vs_snapshot'].values()) for p in pair_recs), b_rows_reproduced=all(all(p['b_rows_reproduced'].values()) for p in pair_recs),
                  model_unchanged=model.digests() == dig0, no_future_in_state_role=not state_future, CL_locked=all(p['arms']['CL']['readout']['max_abs'] < LOCK_MAX for p in pair_recs),
                  brep_done=all(any(p['run'] + '__s%d' % p['seed'] == b and 'Brep' in p['arms'] for p in pair_recs) for b in brep), truth_all_runs=truth_done == set(runs))
    calib = dict(pairs=len(pair_recs), calibrated_pre_write=sum(p['arms']['CL']['clow']['calibrated'] for p in pair_recs),
                 not_calibrated_pairs=[p['run'] + '__s%d' % p['seed'] for p in pair_recs if not p['arms']['CL']['clow']['calibrated']])
    rec = dict(version=VERSION, label='C_low control for phase2_locked20 films_v1 (exploration runs, M141-seen; proxies, see PREREG_clow.md)', runs=runs, seeds=seeds, brep=sorted(brep), fork_step=FORK,
               checks=checks, ok=all(checks.values()), calibration=calib, correctors=dict(path=CORR, sha256=CORR_SHA), read_audit=ra, ckpt=dict(path=meta['ckpt'], sha256=meta['ckpt_sha']),
               imports=meta['imports'], pins=pins, self_sha256=sha256_file(os.path.join(DW, SELF)), core_sha256=sha256_file(os.path.join(HERE, 'clow_core_r2.py')), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'), flags=meta['flags'], threads=meta['threads'])
    jid = os.environ.get('SLURM_JOB_ID', 'local'); PT.write_csv(os.path.join(out, 'bodies_%s.csv' % jid), body_rows)
    p = os.path.join(out, 'film_%s.json' % jid)
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('CLOW_DONE %s pairs=%d checks %s calibrated_pre_write %d/%d sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', len(pair_recs), json.dumps(checks, sort_keys=True),
          calib['calibrated_pre_write'], calib['pairs'], sha256_file(p)), flush=True)
    return rec['ok']


def selftest():
    ok = [('clow_core_selftest', CC.selftest()), ('p2_film_selftest', P2F.selftest())]

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    try:
        bad = {k: v for k, v in PINS.items() if sha256_file(os.path.join(DW, k)) != v}
        case('pins_match_files', not bad, str(bad))
        RL = runlist(); case('runlist_14_runs_7_pairs', len(RL) == 14 and len({v['pair'] for v in RL.values()}) == 7 and sorted({v['role'] for v in RL.values()}) == ['collision', 'near_miss'])
        case('arms_of_p2_film_unchanged', P2F.ARMS == ('A', 'Z', 'B', 'C', 'D', 'E') and P2F.FORK == 15 and P2F.STEPS == 30 and P2F.SEED_TAG == 'dw20p12')
        case('modules_from_pinned_paths', all(os.path.relpath(os.path.realpath(m.__file__), DW) in PINS for m in (K, PT, P2F, P2E, BC)))
    except Exception as e:
        traceback.print_exc(); case('crashed', False, '%s: %s' % (type(e).__name__, e))
    bad = [n for n, g_ in ok if not g_]
    print('CLOWFILM_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'run')); ap.add_argument('--out'); ap.add_argument('--runs', nargs='*'); ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--brep', nargs='*', default=[])
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)): print('CLOW_REFUSED out must be under %s' % OUT_ROOT); return 7
        if os.path.lexists(a.out): print('CLOW_REFUSED out exists: %s' % a.out); return 7
        if not a.runs or sorted(a.seeds) != [0, 1, 2]: print('CLOW_REFUSED need --runs and the original seeds 0 1 2'); return 7
        os.makedirs(a.out); return 0 if run_clow(a.runs, a.seeds, set(a.brep), a.out) else 8
    except Exception as e:
        traceback.print_exc(); print('CLOW_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

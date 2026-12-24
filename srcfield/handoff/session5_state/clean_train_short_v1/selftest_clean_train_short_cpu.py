#!/usr/bin/env python3
"""selftest_clean_train_short_cpu.py (clean_train_short_v1) -- session 5: the short-run version's regression = clean_train_smoke_v6's 32 cases with
their conditions unchanged, run against train_short.py (the module under test and the file the static cases read; the frozen v5 trainer stays the
device-guard positive control) + 7 cases appended (M135): access.1 (runtime read audit), access.2 (causal future check), rows.1 (written-row
digest), replay.1 (the update after the middle checkpoint, re-run in a fresh model), curves.1 (pre-registered curves), response.3 (forward
response against the repeat floor and its classes), accept.1 (the 3-arm acceptance). 39 cases.
(v6 header follows) selftest_clean_train_smoke_cpu.py (clean_train_smoke_v6) -- session 5: v6 = v5's 30 cases unchanged + 2 cases appended after GPU gate job 1542471:
static.3 (AST device guard: v6 clean, the frozen v5 file flagged exactly at forward_response:667, planted unplaced tensors caught) and response.2
(no seed derived from VERSION; cpu_unit = v5's response direction bit for bit, on the CPU). 32 cases.
(v5 header follows) selftest_clean_train_smoke_cpu.py (clean_train_smoke_v5) -- session 5: v5 = v4's 28 cases (conditions unchanged; gate.3 now also prints E's coupling
profile in its detail) + 2 cases appended after job 1542410: audit.3 (the __mp_main__ alias is skipped only as the same object as __main__; a distinct one
is flagged) and static.2 (the two Refused classes reached through accepted modules, the same module objects; no direct import). 30 cases.
(v4 header follows) selftest_clean_train_smoke_cpu.py (clean_train_smoke_v4) -- session 5: v4 = v3's 27 cases unchanged + 1 case (flags: the real h_prefix_r2b_core.set_flags
path -- job 1542398 stopped here because v3 took its returned read-back dict for mismatches; matching flags return, planted mismatches are refused as
EnvRefused). 28 cases.
(v3 header follows) selftest_clean_train_smoke_cpu.py (clean_train_smoke_v3) -- session 5: v3 = v2's 21 cases (the test configuration uses ckpt_steps (2, 4, 6) and a zero storage
reserve instead of save_every; train.1's budget expectation follows the v3 rule: a budget stops only right after a checkpoint) + 5 cases:
  storage   too little free space -> refused before writing (no file, no step), exit 9; the gate's checkpoint record (bytes, estimate, timings, free space)
            and the short-run estimate; full checkpoints only at the checkpoint steps, light step lines with the schedule, nothing deleted or overwritten
  bind      the CPU report binds version, every CODE file, the configuration, its path and job; each change is refused; the loaded modules must be the
            bound files and equal the CPU audit; the thread gate (exit 5); the output folder rule; the binding is checked before reading inputs
  audit.2   EXPECTED = an independent AST closure of every trainer import (nvtime included); a planted unlisted import is flagged
and, after session 1's review of v2: audit.1 really imports the production chain; inputs.2 needs each refusal's reason (a crash is no refusal);
static.1 again asserts torch.load only in load_calib / load_ckpt. 27 cases.
(v2 header follows) selftest_clean_train_smoke_cpu.py (clean_train_smoke_v2) -- session 5: v2 = v1's 16 cases (deps and static adapted to the v2 interface: the model
gate reads the pinned identity file; the missing-input list no longer has a model listing pin; np.load only in tamper_tests on copies) + 5 cases:
  inputs    synthetic record trees written by the PRODUCERS' own save code (clean_video_prefix.write_prefix_cache, clean_fm_encode_r2.write_future_target)
            with indexes in their real formats: the v2 readers accept them and bind targets to prefix records; every one-change copy (npz, json,
            swapped order, STOP.json, forged lock, forged binding, forged prefix index) is refused; session 3's r2 reader alone accepts both json tampers
  audit     import_audit: the loaded project modules are the EXPECTED files; a planted unexpected module and an expected name at another path are flagged
  record    every step records the per-group parameter change; the gate records the throughput, GPU hours and the import audit
21 cases. The real 72-record reading runs in the same CPU job as stage B (train_smoke.py verify-inputs).
(v1 header follows) selftest_clean_train_smoke_cpu.py -- session 5: CPU synthetic regression of clean_train_smoke_v1/train_smoke.py. The REAL trainer code (Model,
state_entry, batch, losses, train_step, calibrate, gate, resume_check, train, compare, checkpoints, mirror noise, schedule) runs on fresh tiny
random H3 rigs (selftest_cpu.tiny: the real diffusers classes, hidden 64, 3 blocks, the real packed layout) with h3rig.Rig's own draw /
audio_sigma / noised bound to the tiny rig, session 3's clean_fm_target.fm_batch / assert_state_input unchanged, and a SYNTHETIC data object
with session 2 / 3's interfaces (identity and order checked like theirs; one training clip without a valid body, one with bodies but no matched
one). No H3 weights, no clip data, no GPU. Cases (16; no case() call in a loop or a try):
  deps      missing inputs are named and refused before anything loads (exit 6 with FAIL json); the model listing pin; unknown arm / config refused
  noise     mirror noise: deterministic per identity, its own namespace, independent of the FM noise (a forced equal seed is refused)
  entry     the state entry takes only prefix rows (a whole-clip tensor is refused by session 3's assert_state_input), no x0 / label
  schedule  stateless, the same for every arm, every training run once per epoch, never a validation run
  build     three arms from one seed: fresh render adapter (B = 0), identical render / state tensors, U_R zero (E 12 inputs), the same optimiser budget
  calib     once with arm N on training runs only; E and V load the same file and become identical; wrong pin / other seed / arm V refused
  step      one step: finite losses, object terms apart, every valid body, the zero-body clip runs FM only (no rows, no object term)
  gate      V / N / E: three R states, the FM -> LoRA_S gate closed at the start and open after real updates, LoRA_S moves, coupling profile
            (D < 0 zero; N only D = 0; V / E adjacent rows respond, nothing beyond the 3-block reach D > 6)
  resume    a fresh model from the gate's step-numbered checkpoint reproduces the next step (losses and the post-step digest, CPU); tampering refused
  train     the smoke loop: step-numbered checkpoints, resume from step 2 = the continuous run at step 6; the time budget stops with a checkpoint
  compare   one stream, one start (U_R aside), one budget across the three gate records; a tampered record fails
  response  forward response (same noise): repeats identical, forbidden state rows exactly 0, adjacent rows respond (V), the rendered output
            does not move at the zero U_R of the start and moves after real updates ('differentiable' vs 'affects the video')
  static    imports, torch.load only in load_calib / load_ckpt, no np.load, no posterior / skv option, train_step the only optimiser step
Prints H_CTS_ASSERTIONS; exit 0 = 'H_CTS_SELFTEST_OK 16 cases'. Measures neither the real FM, the real H3 nor GPU memory."""
import os, sys, ast, json, copy, types, time, resource, tempfile, traceback
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import train_short as TS
CA, PC, PR, TP, CFT = TS.CA, TS.PC, TS.PR, TS.TP, TS.CFT
import selftest_cpu as ST
import h3rig as H3
from pst_core import NK, NC, NL, P, GH, GW
N = {}; FAILS = []; BASE = dict(write_mode='A', steps=6, ckpt_steps=(2, 4, 6), min_free_gb=0.0, gate_steps=4, n_cal=3, read=(2, 3), rank_s=4, alpha_s=4.0, p_none=0.0, seed=0)


def case(group, lab, ok, det=''):
    N[group] = N.get(group, 0) + 1; print('CASE %s.%d %s  %s%s' % (group, N[group], 'ok  ' if ok else 'FAIL', lab, '' if ok else ' :: ' + str(det)[:900]), flush=True)
    if not ok: FAILS.append('%s.%d: %s' % (group, N[group], lab))


def why(f):
    try: f(); return None
    except Exception as e: return '%s: %s' % (type(e).__name__, e)


def tiny_rig():
    T, lay, prm, nar = ST.tiny()
    rig = types.SimpleNamespace(T=T, dev=torch.device('cpu'), lay=lay, vs=lay['vs'], vi=lay['video_indices'], ai=lay['audio_indices'], S=int(lay['position_ids'].shape[0]), prm=prm, HD=64, na_rows=nar)
    rig.draw = lambda gen: H3.Rig.draw(rig, gen); rig.audio_sigma = lambda s: H3.Rig.audio_sigma(rig, s); rig.noised = lambda x0, eps, s: H3.Rig.noised(rig, x0, eps, s)
    return rig


class SynthData:
    """session 2 / 3's interfaces on synthetic arrays; 4 training runs (run 2: no valid body; run 3: bodies, none matched) + 2 validation runs"""
    NB = [2, 3, 0, 2, 2, 1]

    def __init__(self, seed=5, bad_prefix=False):
        g = torch.Generator().manual_seed(seed); self.identity = []; self.calls = []; self.bad_prefix = bad_prefix
        for i in range(6):
            run = 'sc%s_%08x_%d' % ('AB'[i % 2], 0xabc000 + i, i); self.identity.append(dict(label='train' if i < 4 else 'val', run=run, stem='nv_' + run, dataset=('nvx30', 'mt3sub30')[i % 2], camera='C%d' % i))
        self.train_runs = [x['run'] for x in self.identity if x['label'] == 'train']; self._id = {x['run']: x for x in self.identity}; self._pre, self._rows, self._fut, self._tg = {}, {}, {}, {}
        for i, x in enumerate(self.identity):
            B = self.NB[i]; rows = np.array(sorted(np.random.RandomState(i).choice(7, B, replace=False)), np.int64)
            q = (torch.rand(B, 2, generator=g) * torch.tensor([GW - 3.0, GH - 3.0]) + 1.5).numpy().astype(np.float32); kin = torch.randn(B, 10, generator=g).numpy().astype(np.float32)
            self._pre[x['run']] = dict(rows=rows, q=q, kin_raw=kin, carrier_b0=(np.floor(q[:, 1]) * GW + np.floor(q[:, 0])).astype(np.int64))
            self._rows[x['run']] = torch.randn(NC * P, 96, generator=g); self._fut[x['run']] = torch.randn((NL - NC) * P, 96, generator=g); n = 0 if i == 3 else min(B, 1)
            self._tg[x['run']] = (n, dict(D=torch.randn(n, 90, 2, generator=g), val=torch.ones(n, 90, dtype=torch.bool), dep=torch.rand(n, 91, generator=g) + 1.0, still=torch.ones(n, dtype=torch.bool)))
        K = np.concatenate([self._pre[r]['kin_raw'] for r in self.train_runs]); self.kin_mu, self.kin_sd = torch.from_numpy(K.mean(0)), torch.from_numpy(K.std(0, ddof=1))

    def ident(self, run): return self._id[run]
    def prefix(self, run): return {k: v.copy() for k, v in self._pre[run].items()}
    def prefix_rows(self, run): return torch.randn(NL * P, 96) if self.bad_prefix else self._rows[run]
    def future_rows(self, run): return self._fut[run]

    def ph_ref(self, run, rows, q):
        p = self._pre[run]
        if not np.array_equal(np.asarray(rows, np.int64), p['rows']) or not np.array_equal(np.asarray(q), p['q']): raise ValueError('ph_ref: rows / q differ (identity, order or k = 0)')
        qq = torch.from_numpy(p['q']); return (qq[:, None] + torch.arange(NK).float()[None, :, None] / 9.0 * torch.tensor([0.4, -0.3])).contiguous()

    def object_loss(self, run, body_ids, preds, w):
        self.calls.append((run, [int(b) for b in body_ids]))
        if not np.array_equal(np.asarray(body_ids, np.int64), self._pre[run]['rows']) or set(preds) != {'dp', 'vel', 'left', 'ddep'}: raise ValueError('object_loss: identity / keys')
        n, tg = self._tg[run]
        if n == 0: return None, dict(n_obj=0, note='no matched body')
        tot, parts = PC.clip_loss(preds['dp'][:n], preds['vel'][:n], preds['left'][:n], preds['ddep'][:n], tg, w); return tot, dict(parts, n_obj=n)

    def hashes(self): return dict(identity_jsha=TS.jsha(self.identity), synthetic=True)


def cfg(arm, **k): return dict(BASE, arm=arm, **k)


def zero_body_step(data, c):
    z = [r for r in data.train_runs if len(data.prefix(r)['rows']) == 0][0]
    return next(s for s in range(16) if TS.schedule(c, data.train_runs, s)['run'] == z)


# ---------------------------------------------------------------- groups
def g_deps(tmp):
    def ev(f):
        try: f(); return None
        except TS.MissingDependency as e: return list(e.ev)
    eA, eB = ev(lambda: TS.RealData({}, 'A')), ev(lambda: TS.RealData({}, 'B')); md = os.path.join(tmp, 'model'); os.makedirs(md + '/transformer'); open(md + '/transformer/x.bin', 'w').write('x')
    import h_prefix_r2b_core as R2B
    idp = os.path.join(tmp, 'identity.json'); json.dump(dict(transformer_listing=R2B.folder_listing(md + '/transformer')), open(idp, 'w')); ish = TS.sha256_file(idp)
    idw = os.path.join(tmp, 'identity_wrong.json'); json.dump(dict(transformer_listing={'y.bin': dict(bytes=1, mtime=0)}), open(idw, 'w')); iws = TS.sha256_file(idw)
    case('deps', 'missing external inputs are named before anything loads: A needs the prefix index + sha, the target index + sha and the ph_ref sha (B not the ph_ref); the model gate (v2) reads a pinned identity file: its listing equal to the live one passes, another listing or a wrong pin is refused',
         eA is not None and len(eA) == 5 and any('ph_ref_sha' in x for x in eA) and eB is not None and len(eB) == 4 and not any('ph_ref' in x for x in eB)
         and TS.model_gate(md, idp, ish) == TS.jsha(R2B.folder_listing(md + '/transformer')) and 'differs' in (why(lambda: TS.model_gate(md, idw, iws)) or '') and 'not the pinned' in (why(lambda: TS.model_gate(md, idp, '0' * 64)) or ''), (eA, eB))
    o = os.path.join(tmp, 'out'); blank = ['--target-index-sha', '']                                 # v2: every pin defaults to an accepted value; a blank one must stop the run
    r1 = TS.main(['gate', '--out', o, '--arm', 'V'] + blank); f1 = json.load(open(os.path.join(o, 'FAIL_gate_V.json'))); r2 = TS.main(['prep', '--out', o] + blank); r4 = TS.main(['verify-inputs', '--out', o] + blank)
    r3 = TS.main(['gate', '--out', o + '3', '--arm', 'X']); f3 = json.load(open(os.path.join(o + '3', 'FAIL_gate_X.json')))
    case('deps', 'the entry exits 6 with a FAIL json naming every missing input (v2: every index and ph_ref pin defaults to an accepted value; with the target pin blanked, gate misses it and calib_sha, prep and verify-inputs miss it) and 7 for an unknown arm; nothing is loaded first',
         r1 == 6 and f1['code'] == 6 and any('target_index' in x for x in f1['evidence']) and any('calib_sha' in x for x in f1['evidence']) and not any('prefix_index' in x or 'ph_ref' in x for x in f1['evidence'])
         and r2 == 6 and r4 == 6 and r3 == 7 and f3['code'] == 7, (r1, r2, r3, r4, f1.get('evidence')))


def g_noise():
    rig = tiny_rig(); d = SynthData(); a, b = d.identity[0], d.identity[1]; e1, n1 = TS.mirror_noise(rig, a); e2, _ = TS.mirror_noise(rig, a); e3, _ = TS.mirror_noise(rig, b)
    m = TS.Model(rig, cfg('V')); sc = TS.schedule(m.cfg, d.train_runs, 0); e = TS.state_entry(m, d, sc['run']); b0 = TS.batch(m, d, sc, e)
    forced = dict(sc, fm_seed=TS.PD.MSEED + TS.mirror_offset(d.ident(sc['run'])))
    case('noise', 'mirror noise is a function of the identity key only (same twice, different for another clip), in its own namespace (another tag gives another offset); the FM noise differs from it, and a seed forced equal to the mirror stream is refused',
         torch.equal(e1, e2) and not torch.equal(e1, e3) and TS.mirror_offset(a) != TS.u32('other/mirror', a['dataset'], a['run'], a['camera'], a['stem']) and not torch.equal(b0['eps'], e['eps_m'])
         and 'mirror noise' in (why(lambda: TS.batch(m, d, forced, e)) or ''), why(lambda: TS.batch(m, d, forced, e)))


def g_entry():
    m = TS.Model(tiny_rig(), cfg('V')); bad = SynthData(bad_prefix=True); r = bad.train_runs[0]; good = SynthData(); e = TS.state_entry(m, good, r)
    t = ast.parse(open(os.path.join(HERE, 'train_short.py')).read()); fn = [n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == 'state_entry'][0]
    used = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'data'}
    case('entry', 'the state entry takes only the prefix rows (session 3\'s assert_state_input refuses a whole-clip (NL P, 96) tensor), the loader\'s prefix fields and the identity key: it reads data.prefix_rows / prefix / ident only and returns no x0, target or label',
         why(lambda: TS.state_entry(m, bad, r)) is not None and used == {'prefix_rows', 'prefix', 'ident'} and not ({'x0', 'tg', 'target', 'video', 'eps'} & set(e)) and e['B'] == len(good.prefix(r)['rows']), (used, sorted(e)))


def g_schedule():
    d = SynthData(); cV, cE = TS.run_config(cfg('V')), TS.run_config(cfg('E', write_mode='B')); s = [TS.schedule(cV, d.train_runs, i) for i in range(8)]
    case('schedule', 'the schedule is stateless and arm-independent (E in mode B gets the same steps), covers every training run once per epoch, never a validation run, rounds in 1..nref, sigma in (0, 1); another seed changes its hash; a posterior key is refused',
         s == [TS.schedule(cE, d.train_runs, i) for i in range(8)] and sorted(x['run'] for x in s[:4]) == sorted(d.train_runs) and sorted(x['run'] for x in s[4:8]) == sorted(d.train_runs)
         and all(1 <= x['rounds'] <= 4 and 0 < x['sig'] < 1 for x in s) and TS.schedule_sha(cV, d.train_runs, 6) != TS.schedule_sha(dict(cV, seed=1), d.train_runs, 6)
         and 'unknown run configuration keys' in (why(lambda: TS.run_config(cfg('V', p_post=0.0))) or ''), s[:2])


def g_build():
    M = {a: TS.Model(tiny_rig(), cfg(a)) for a in ('E', 'N', 'V')}; D = {a: m.digests() for a, m in M.items()}
    grp = lambda m: [(len(g['params']), g['lr'], g['weight_decay']) for g in m.opt.param_groups]
    sig = [p for p in __import__('inspect').signature(TS.Model.__init__).parameters]
    case('build', 'three arms from one seed: a fresh render adapter (12 attn q / k / v / out.0 adapters on 3 blocks, every B zero, no file read), identical render and state tensors, U_R zero with 12 inputs for E and 256 for V / N (V == N), the same optimiser groups (lr, weight decay; E\'s third group smaller by U_R only); the model holds no data object',
         all(len(m.lmods) == 12 and all(bool((x.B == 0).all()) for x in m.lmods.values()) for m in M.values()) and len({(D[a]['render'], D[a]['sp_init']) for a in M}) == 1
         and D['V']['inj'] == D['N']['inj'] != D['E']['inj'] and M['E'].inj.cin == 12 and M['V'].inj.cin == 256 and grp(M['V']) == grp(M['N']) and [x[1:] for x in grp(M['E'])] == [x[1:] for x in grp(M['V'])]
         and grp(M['V'])[2][0] == grp(M['E'])[2][0] and sig == ['self', 'rig', 'cfg'], (grp(M['V']), grp(M['E'])))


def g_calib(tmp):
    d = SynthData(); mN = TS.Model(tiny_rig(), cfg('N')); cal = TS.calibrate(mN, d); sha = TS.save_calib(tmp, cal, d); p = os.path.join(tmp, 'calib.pt')
    mE, mV = TS.Model(tiny_rig(), cfg('E')), TS.Model(tiny_rig(), cfg('V')); TS.load_calib(mE, p, sha); TS.load_calib(mV, p, sha)
    st = lambda m: [getattr(m.sp, n).clone() for n in CA.STATIC]; same = all(all(torch.equal(x, y) for x, y in zip(st(mN), st(m))) for m in (mE, mV))
    w = [why(lambda: TS.load_calib(TS.Model(tiny_rig(), cfg('V')), p, '0' * 64)), why(lambda: TS.load_calib(TS.Model(tiny_rig(), cfg('V', seed=1)), p, sha)), why(lambda: TS.calibrate(TS.Model(tiny_rig(), cfg('V')), d))]
    case('calib', 'the calibration runs once with arm N on training runs only (3 drawn) and is written with its sha256; E and V load it and their statics and shared digests equal N\'s; a wrong pin, another starting state pathway (seed 1) and calibrating with arm V are refused',
         set(cal['cal_runs']) <= set(d.train_runs) and len(cal['cal_runs']) == 3 and bool(mN.sp.calibrated) and same and mE.digests()['shared'] == mN.digests()['shared'] == mV.digests()['shared']
         and all(x is not None for x in w) and 'not the pinned' in w[0] and 'another starting' in w[1] and 'arm N' in w[2], w)
    return p, sha


def g_step(calib):
    d = SynthData(); m = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m, *calib); r = TS.train_step(m, d); m2 = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m2, *calib)
    m2.step = zero_body_step(d, m2.cfg); r0 = TS.train_step(m2, d)
    case('step', 'one real step: finite FM loss and grad norm, the object terms reported apart when a body is matched, every valid body is a state row and its id is passed to the object loss in model order, the gradient policy is recorded; the clip without a valid body runs FM only (no rows, no object term, finite)',
         r['step'] == 0 and np.isfinite(r['L_fm']) and np.isfinite(r['grad_norm']) and r['B'] == len(d.prefix(r['run'])['rows']) and (r['n_obj'] == 0 or set(r['obj_parts']) == {'traj', 'left', 'vel', 'dep'})
         and (r['B'] == 0 or d.calls[0] == (r['run'], [int(x) for x in d.prefix(r['run'])['rows']])) and r0['mode'] == 'no_bodies' and r0['nR'] == 0 and r0['L_obj'] is None and np.isfinite(r0['L_fm']) and m.step == 1,
         (r, r0))


TEST_EXTRA = {'selftest_cpu': 'srcfield/handoff/session5_state/selftest_cpu.py', '__main__': 'srcfield/handoff/session5_state/clean_train_short_v1/selftest_clean_train_short_cpu.py'}


def gate_of(arm, calib, tmp):
    d = SynthData(); m = TS.Model(tiny_rig(), cfg(arm)); TS.load_calib(m, *calib); return TS.gate(m, d, tmp, audit_extra=TEST_EXTRA), d


def g_gate(calib, tmp):
    G = {}
    for arm in ('V', 'N', 'E'): G[arm] = gate_of(arm, calib, tmp)[0]
    pr = lambda a: {int(k): v for k, v in G[a]['coupling']['start']['profile'].items()}
    v, n_, e = pr('V'), pr('N'), pr('E')
    case('gate', 'V gate: every check true (rows present; zero U_R = add 0 bit for bit and differs from None; FM -> LoRA_S gate closed at the start, open within the steps; LoRA_S moves; content after updates; object terms apart; geometry A fixed); coupling: D < 0 zero, D = 1..6 non-zero (window 3 x 3 blocks), D >= 7 zero',
         G['V']['ok'] and all(G['V']['checks'].values()) and not G['V']['probes'][0]['gate_ok'] and all(v[d_] == 0 for d_ in (-2, -1, 7, 8, 9, 10)) and all(v[d_] > 0 for d_ in range(0, 7)), dict(checks=G['V']['checks'], coupling=v))
    case('gate', 'N gate: every check true; coupling only at D = 0 (no cross-time path)', G['N']['ok'] and all(G['N']['checks'].values()) and n_[0] > 0 and all(x == 0 for d_, x in n_.items() if d_ != 0), dict(checks=G['N']['checks'], coupling=n_))
    case('gate', 'E gate: every check true (the gate opens once U_R and the head have moved); coupling as V (the same evolving pathway)',
         G['E']['ok'] and all(G['E']['checks'].values()) and all(e[d_] == 0 for d_ in (-2, -1, 7, 8, 9, 10)) and all(e[d_] > 0 for d_ in range(0, 7)), dict(checks=G['E']['checks'], first=G['E']['first_update_gate_open'], coupling=e))
    return G


def g_resume(calib, G, tmp):
    d = SynthData(); gp = os.path.join(tmp, 'gate_V.json'); TS.write_json_new(gp, G['V']); ck = G['V']['checkpoint']
    m = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m, *calib); r = TS.resume_check(m, d, ck['path'], ck['sha256'], gp)
    class D2(SynthData):
        def hashes(self): return dict(SynthData.hashes(self), synthetic='tampered')
    w = [why(lambda: TS.load_ckpt(TS.Model(tiny_rig(), cfg('V')), D2(), ck['path'], ck['sha256'])), why(lambda: TS.load_ckpt(TS.Model(tiny_rig(), cfg('V')), d, ck['path'], '0' * 64))]
    m3 = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m3, *calib); m3.step = G['V']['checkpoint']['step']; w.append(why(lambda: TS.save_ckpt(m3, d, os.path.dirname(os.path.dirname(ck['path'])))))
    left = [f for f in os.listdir(os.path.dirname(ck['path'])) if '.tmp.' in f]
    case('resume', 'a fresh model loads the gate\'s step-numbered checkpoint (trainables, AdamW, schedule, step, digests checked) and reproduces the next step: losses equal and, on CPU, the post-step digest equal; another data hash or a wrong pin is refused; an existing checkpoint is never overwritten; no temporary file remains',
         r['forward_equal'] and r['post_digest_equal'] and r['ok'] and all(x is not None for x in w) and 'does not belong' in w[0] and 'not the pinned' in w[1] and 'never overwritten' in w[2] and not left, (r['record'], r['reference'], w, left))


def g_train(calib, tmp):
    d = SynthData(); a = os.path.join(tmp, 'a'); b = os.path.join(tmp, 'b'); c_ = os.path.join(tmp, 'c')
    for p in (a, b, c_): os.makedirs(p)
    m = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m, *calib); ra = TS.train(m, d, a); dA = m.digests()['all']
    ck2 = os.path.join(a, 'ckpt_V', 'step_000002.pt'); m2 = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m2, *calib); TS.load_ckpt(m2, d, ck2, TS.sha256_file(ck2)); rb = TS.train(m2, d, b)
    m3 = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m3, *calib); rc = TS.train(m3, d, c_, budget_min=1e-9)
    files = sorted(os.listdir(os.path.join(a, 'ckpt_V'))); lines = open(os.path.join(a, 'steps_V.jsonl')).read().splitlines(); cl = open(os.path.join(a, 'coupling_V.jsonl')).read().splitlines()
    case('train', 'the smoke loop (the same train_step): checkpoints at steps 2, 4, 6 with their json, 6 step lines, a coupling line per checkpoint; resuming from step 2 in a fresh model reaches step 6 with the continuous run\'s digest (CPU); a time budget stops right after the first checkpoint (step 2, status budget; v3 rule: no extra checkpoint)',
         ra == dict(status='done', step=6, sec=ra['sec']) and files == ['step_000002.pt', 'step_000002.pt.json', 'step_000004.pt', 'step_000004.pt.json', 'step_000006.pt', 'step_000006.pt.json'] and len(lines) == 6 and len(cl) == 3
         and rb['step'] == 6 and m2.digests()['all'] == dA and rc['status'] == 'budget' and rc['step'] == 2 and os.path.exists(os.path.join(c_, 'ckpt_V', 'step_000002.pt')) and not os.path.exists(os.path.join(c_, 'ckpt_V', 'step_000001.pt')), (ra, rb, rc, files))


def g_compare(G, tmp):
    ps = []
    for a in ('E', 'N', 'V'):
        p = os.path.join(tmp, 'cmp_%s.json' % a); TS.write_json_new(p, G[a]); ps.append(p)
    r = TS.compare(ps); bad = copy.deepcopy(G['V']); bad['schedule_sha256'] = '0' * 64; pb = os.path.join(tmp, 'cmp_bad_V.json'); TS.write_json_new(pb, bad); r2 = TS.compare(ps[:2] + [pb])
    case('compare', 'the three gate records share one schedule, data and code hashes, one budget, one probe clip, one start (render and state digests; U_R V == N) and one row geometry (A); a record with another schedule hash fails the comparison',
         r['ok'] and all(r['checks'].values()) and not r2['ok'] and not r2['checks']['schedule'], (r['checks'], r2['checks']))


def g_static():
    src = open(os.path.join(HERE, 'train_short.py')).read(); t = ast.parse(src)
    imps = {a.name.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {n.module.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module}
    fns = {n.name: n for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}
    calls_in = lambda attr: sorted({f for f, n in fns.items() for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == attr and getattr(getattr(c.func, 'value', None), 'id', getattr(getattr(c.func, 'value', None), 'attr', None)) in ('torch', 'np', 'opt')})
    names = {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    kw = {k.arg for n in ast.walk(t) if isinstance(n, ast.Call) for k in n.keywords}
    uses_ts = lambda f: any(isinstance(c, ast.Call) and getattr(c.func, 'id', '') == 'train_step' for c in ast.walk(fns[f]))
    npl = sorted({f for f, n in fns.items() for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == 'load' and getattr(c.func.value, 'id', None) == 'np'})
    tl = sorted({f for f, n in fns.items() for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == 'load' and getattr(c.func.value, 'id', None) == 'torch'})
    case('static', 'train_smoke imports only stdlib, numpy, torch and the accepted modules (v2: clean_fm_encode_r2, never v1 clean_fm_encode); torch.load only in load_calib / load_ckpt (never in tamper_tests); np.load only in tamper_tests and its renpz helper (on copies); no posterior / teacher / skv option; the optimiser steps only in train_step, which gate, resume_check and train call',
         imps <= {'os', 'sys', 'json', 'time', 'math', 'hashlib', 'argparse', 'traceback', 'numpy', 'torch', 'arms_core', 'clean_fm_target', 'pst_data', 'pst_core', 'lora_render', 'h3rig',
                  'h_prefix_r2b_core', 'clean_geometry_loader', 'clean_fm_encode_r2', 'clean_ph_ref', 'shutil', 'tempfile'} and 'clean_fm_encode' not in imps and tl == ['load_calib', 'load_ckpt'] and npl == ['renpz', 'tamper_tests'] and calls_in('step') == ['train_step']
         and not ({'p_post', 'explicit_true', 'EPhys', 'teacher'} & names) and 'skv' not in kw and all(uses_ts(f) for f in ('gate', 'resume_check', 'train')), (sorted(imps), calls_in('load'), calls_in('step')))


def g_response(G):
    rV, rN, rE = G['V']['response'], G['N']['response'], G['E']['response']; sV = {int(k): v for k, v in rV['start']['state']['1.0'].items()}; sN = {int(k): v for k, v in rN['start']['state']['1.0'].items()}
    case('response', 'forward response on the fixed clip, same noise: repeats are identical (h and the rendered output); the state change is exactly 0 for D < 0 (and for N at every D != 0) at both scales; V responds at D = 1, 2 at scale 1 (one hop is measurable in float32); with the zero U_R of the start the rendered output does not move at all, after the real updates it does (V, N, E)',
         all(G[a]['response'][w]['repeat_identical'] and G[a]['response'][w]['state_forbidden_zero'] for a in ('V', 'N', 'E') for w in ('start', 'after')) and sV[1] > 0 and sV[2] > 0 and sV[-1] == 0 == sV[-2]
         and all(v == 0 for d, v in sN.items() if d != 0) and sN[0] > 0 and not any(G[a]['response']['start']['video_any'] for a in ('V', 'N', 'E')) and all(G[a]['response']['after']['video_any'] for a in ('V', 'N', 'E')),
         dict(V=rV['start']['state'], N=rN['start']['state'], video_after={a: G[a]['response']['after']['video'] for a in ('V', 'N', 'E')}))


# ---------------------------------------------------------------- v2 groups (appended)
SLOCK = dict(split_sha256='1' * 64, smoke_sha256='2' * 64, content_sha256='3' * 64, assignment_sha256='4' * 64)


def synth_trees(tmp):
    """prefix and target record trees written by the producers' own save functions, with indexes in their real formats (clean_video_prefix_gpu_r2 /
    clean_fm_encode_r2 run(): status, identity, lock, encoder identity / prefix index sha, segments with key, label, npz and json sha256)"""
    import clean_fm_encode_r2 as CFE
    CVP = CFE.CVP; d = SynthData(); segs = TS._segs(d.identity); enc = 'e' * 64; g = np.random.RandomState(3)
    pt, tt = os.path.join(tmp, 'prefix_tree'), os.path.join(tmp, 'target_tree'); os.makedirs(pt + '/prefix_rows'); os.makedirs(tt + '/future_rows'); pseg, tseg, fr = [], [], {}
    for i, s in enumerate(segs):
        fr[s['run']] = ('%064x' % (1000 + i), '%064x' % (2000 + i))
        h = CVP.write_prefix_cache(pt + '/prefix_rows', s, dict(rows=g.randn(NC * P, 96).astype(np.float32)), dict(source='base_vae', encoder_identity_sha256=enc, frames_sha256=fr[s['run']][0], video_sha256=fr[s['run']][1], reading='synthetic'))
        pseg.append(dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h, json_sha256=TS.sha256_file(os.path.join(pt, 'prefix_rows', '%s__%s.json' % (s['dataset'], s['stem'])))))
    pidx = os.path.join(pt, 'index.json'); json.dump(dict(status='OK', identity=CFE.identity_of(segs), lock=dict(SLOCK), encoder_identity_sha256=enc, segments=pseg), open(pidx, 'w'), indent=1, sort_keys=True); psha = TS.sha256_file(pidx)
    for i, s in enumerate(segs):
        h = CFE.write_future_target(tt + '/future_rows', s, g.randn((NL - NC) * P, 96).astype(np.float32), dict(source=CFT.TARGET_SOURCE, latent_frames=list(range(NC, NL)), encoder_identity_sha256=enc,
                                                                                                              video_sha256=fr[s['run']][1], frames107_sha256='%064x' % (3000 + i), prefix_frames_sha256=fr[s['run']][0], rows_layout='synthetic'))
        tseg.append(dict(key=list(CVP.segment_key(s)), label=s['label'], npz_sha256=h, json_sha256=TS.sha256_file(os.path.join(tt, 'future_rows', '%s__%s.json' % (s['dataset'], s['stem'])))))
    tidx = os.path.join(tt, 'index.json'); json.dump(dict(status='OK', identity=CFE.identity_of(segs), lock=dict(SLOCK), prefix_index_sha256=psha, segments=tseg), open(tidx, 'w'), indent=1, sort_keys=True)
    return segs, pidx, psha, tidx, TS.sha256_file(tidx)


def g_inputs(tmp):
    segs, pidx, psha, tidx, tsha = synth_trees(tmp); I, rows, meta = TS.read_prefix_index(pidx, psha, segs, SLOCK); TI, fut = TS.read_targets(tidx, tsha, segs, psha, meta, SLOCK)
    case('inputs', 'synthetic trees written by the producers\' own save code and index formats are read by the v2 readers: all %d prefix rows (1260, 96) and targets (6804, 96), each target bound to its prefix record (prefix_frames_sha256, encoder identity, video sha256)' % len(segs),
         len(rows) == len(fut) == len(segs) and all(tuple(rows[s['run']].shape) == (NC * P, 96) and tuple(fut[s['run']].shape) == ((NL - NC) * P, 96) for s in segs), (len(rows), len(fut)))
    tm = TS.tamper_tests(pidx, psha, tidx, tsha, segs, SLOCK, os.path.join(tmp, 'tamper')); C = tm['cases']
    want = dict(prefix_npz='prefix .npz differs', prefix_json='prefix .json differs', prefix_order_repinned='segments differ', prefix_order_original_pin='not the trusted', prefix_stop_json='STOP.json',
                prefix_lock_repinned='lock differs', target_npz='target npz differs', target_json='target .json differs', target_order_repinned='order / key differs', target_binding_forged_repinned='not bound',
                target_prefix_index_forged_repinned='built from prefix index', target_stop_json='STOP.json')
    case('inputs', 'every one-change copy is refused, each for its own reason: prefix npz, prefix json, swapped order (re-pinned and original pin), STOP.json, forged lock (re-pinned); target npz, json, swapped order, forged prefix binding and forged prefix index (re-pinned), STOP.json; the positive copies read 6 + 6',
         tm['all_refused'] and want == TS.TAMPER_REASONS and all(C[k]['refused'] and C[k]['reason_ok'] and not C[k]['crashed'] for k in want) and tm['crashed'] == [] and tm['positive'] == dict(prefix=len(segs), targets=len(segs)), {k: v['reason'] for k, v in C.items()})
    case('inputs', 'the gap the v2 readers close: session 3\'s r2 reader alone (check_prefix_index + prefix_record; consume + load_future_target) accepts a record whose json was changed in a field it does not read, while the v2 readers refuse it by the json sha256 in the index',
         tm['r2_alone'] == dict(prefix_json_accepted_by_r2_alone=True, target_json_accepted_by_r2_alone=True) and C['prefix_json']['refused'] and C['target_json']['refused'], tm['r2_alone'])


def g_audit():
    import clean_geometry_loader, clean_ph_ref                                                     # v3: the production chain really imported (no data read)
    a0 = TS.import_audit(TEST_EXTRA); fake = types.ModuleType('fake_project_module'); fake.__file__ = os.path.join(TS.DW, 'srcfield/handoff/session5_state/clean_arms_v1/arms_core.py'); sys.modules['fake_project_module'] = fake
    try: a1 = TS.import_audit(TEST_EXTRA)
    finally: del sys.modules['fake_project_module']
    a2 = TS.import_audit(dict(TEST_EXTRA, pst_core='srcfield/elsewhere/pst_core.py'))
    case('audit', 'import_audit (v3: after really importing the production chain clean_geometry_loader -> clean_geometry -> gt_tracks -> nvtime and clean_ph_ref): every loaded project module of this process is an EXPECTED file (arms_core = clean_arms_v3, clean_fm_encode_r2, the adapters, nvtime) or the self-test\'s own; a planted module (an old arms_core path) is flagged as unexpected; an expected name at another path is flagged; CODE lists every EXPECTED file and each exists',
         a0['ok'] and a0['modules']['arms_core']['path'] == TS.EXPECTED['arms_core'] and a0['modules'].get('nvtime', {}).get('path') == TS.EXPECTED['nvtime'] and 'clean_geometry_loader' in a0['modules'] and 'clean_fm_encode' not in a0['modules'] and not a1['ok'] and any('fake_project_module' in x for x in a1['problems'])
         and not a2['ok'] and any(x.startswith('pst_core loaded from') for x in a2['problems']) and set(TS.EXPECTED.values()) <= set(TS.CODE) and all(os.path.isfile(os.path.join(TS.DW, f)) for f in TS.CODE), (a0['problems'], a1['problems'], a2['problems']))


def g_record(G):
    r = G['V']['steps'][0]; gv = G['V']
    case('record', 'every step records the per-group parameter change (render, lora_s, other; finite, the render group moved at step 0), the gate records the throughput (seconds per step, steps per hour), its GPU hours and the import audit (ok)',
         set(r['param_change']) == {'render', 'lora_s', 'other'} and all(np.isfinite(v) for v in r['param_change'].values()) and r['param_change']['render'] > 0
         and gv['throughput']['sec_per_step'] > 0 and gv['throughput']['steps_per_hour'] > 0 and gv['gpu_hours'] > 0 and gv['imports']['ok'], (r['param_change'], gv['throughput']))


# ---------------------------------------------------------------- v3 groups (appended)
def g_storage(calib, G, tmp):
    import collections
    U = collections.namedtuple('U', 'total used free'); real = TS.DISK; d = SynthData(); m = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m, *calib); od = os.path.join(tmp, 'full'); os.makedirs(od)
    TS.DISK = lambda p: U(10 ** 12, 10 ** 12 - 10 ** 6, 10 ** 6)
    try:
        e1 = None
        try: TS.save_ckpt(m, d, od)
        except TS.StorageRefused as e: e1 = e
        e2 = None
        try: TS.train(m, d, od)
        except TS.StorageRefused as e: e2 = e
    finally: TS.DISK = real
    left = [os.path.join(r, f) for r, _, fs in os.walk(od) for f in fs]
    src = open(os.path.join(HERE, 'train_short.py')).read(); mn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'main'][0]
    maps9 = any(isinstance(h, ast.ExceptHandler) and getattr(h.type, 'id', '') == 'StorageRefused' and any(isinstance(x, ast.Return) and getattr(x.value, 'value', None) == 9 for x in ast.walk(h)) for h in ast.walk(mn))
    case('storage', 'with too little free space the checkpoint is refused BEFORE writing (StorageRefused with free / need / reserve as evidence) and the short run refuses before its first step: no file, no temporary file, no step line, the step counter unchanged; the entry maps StorageRefused to exit 9',
         e1 is not None and e2 is not None and e1.ev['free'] == 10 ** 6 and e1.ev['need'] > 0 and 'nothing written' in str(e1) and left == [] and m.step == 0 and maps9, (str(e1), str(e2), left))
    ck = G['V']['checkpoint']; se = G['V']['storage_estimate']
    case('storage', 'the gate records its checkpoint: bytes equal the file size, not above the estimate, write and replace+fsync and sha256 seconds, the free space before and after and the reserve; and the storage estimate of the short run (3 arms x 3 checkpoint steps here = 9 files, 9 x bytes)',
         ck['bytes'] == os.path.getsize(ck['path']) > 0 and ck['bytes'] <= ck['estimate_bytes'] and min(ck['write_sec'], ck['replace_fsync_sec'], ck['sha_sec']) >= 0 and ck['free_before'] > 0 and ck['free_after'] > 0
         and ck['reserve'] == 0 and se['short_run_ckpts'] == 9 and se['short_run_bytes'] == 9 * ck['bytes'], (ck, se))
    x, y = os.path.join(tmp, 'x'), os.path.join(tmp, 'y'); os.makedirs(x); os.makedirs(y)
    mx = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(mx, *calib); TS.train(mx, d, x)
    snap = lambda r: {os.path.relpath(os.path.join(a, f), r): TS.sha256_file(os.path.join(a, f)) for a, _, fs in os.walk(r) for f in fs}; s0 = snap(x)
    ck4 = os.path.join(x, 'ckpt_V', 'step_000004.pt'); my = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(my, *calib); TS.load_ckpt(my, d, ck4, TS.sha256_file(ck4)); TS.train(my, d, y)
    lines = [json.loads(l) for l in open(os.path.join(x, 'steps_V.jsonl'))]; sch = lambda s: TS.schedule(mx.cfg, d.train_runs, s)
    case('storage', 'the short run writes full checkpoints ONLY at the checkpoint steps (2, 4, 6), named by arm and step, plus one light line per step carrying the reproducible schedule entry and one coupling line per checkpoint -- nothing else; a resume from step 4 in another folder writes only step 6 there and leaves every earlier file byte for byte (nothing deleted or overwritten)',
         sorted(s0) == ['ckpt_V/step_000002.pt', 'ckpt_V/step_000002.pt.json', 'ckpt_V/step_000004.pt', 'ckpt_V/step_000004.pt.json', 'ckpt_V/step_000006.pt', 'ckpt_V/step_000006.pt.json', 'coupling_V.jsonl', 'steps_V.jsonl']
         and [l['step'] for l in lines] == list(range(6)) and all(l['schedule'] == sch(l['step']) for l in lines) and snap(x) == s0 and sorted(snap(y)) == ['ckpt_V/step_000006.pt', 'ckpt_V/step_000006.pt.json', 'coupling_V.jsonl', 'steps_V.jsonl'],
         (sorted(s0), sorted(snap(y))))


def g_bind(tmp):
    import shutil
    c = TS.run_config(cfg('V')); aud = TS.import_audit(TEST_EXTRA)
    def mk(k, mutate=None):
        d = os.path.join(tmp, 'verify_%s' % k); os.makedirs(d); p = os.path.join(d, 'verify_inputs.json')
        R = dict(ok=True, binding=dict(TS.bind_record(c), job=str(k), report_path=os.path.realpath(p)), imports=aud)
        if mutate: mutate(R)
        TS.write_json_new(p, R); return p, TS.sha256_file(p)
    base = mk(123); now, R0 = TS.bind_check(*base, c)
    mv = os.path.join(tmp, 'verify_124'); os.makedirs(mv); shutil.copy(base[0], os.path.join(mv, 'verify_inputs.json')); moved = os.path.join(mv, 'verify_inputs.json')
    w = [why(lambda: TS.bind_check(base[0], '0' * 64, c)), why(lambda: TS.bind_check(*mk(201, lambda R: R.__setitem__('ok', False)), c)),
         why(lambda: TS.bind_check(*mk(202, lambda R: R['binding']['code_hashes'].__setitem__(TS.EXPECTED['pst_core'], '0' * 64)), c)), why(lambda: TS.bind_check(*base, TS.run_config(cfg('V', seed=1)))),
         why(lambda: TS.bind_check(*mk(203, lambda R: R['binding'].__setitem__('version', 'clean_train_smoke_v2')), c)), why(lambda: TS.bind_check(base[0], None, c)),
         why(lambda: TS.bind_check(moved, TS.sha256_file(moved), c)), why(lambda: TS.bind_check(*mk(205, lambda R: R['binding'].__setitem__('job', '999')), c))]
    case('bind', 'the CPU report binds version, every CODE file\'s sha256, the configuration (arm excluded: E / N / V share it), its own resolved path and the job that named its folder verify_<job>; recomputed equal -> accepted; refused: another pin, a report not ok, one changed code file, another configuration (seed 1), another version, no pin (missing), the same report moved to another folder, a job id that does not name the folder',
         now['code_jsha'] == TS.jsha(TS.code_hashes()) and TS.bind_record(TS.run_config(cfg('E')))['cfg_jsha'] == now['cfg_jsha'] and 'not the pinned' in w[0] and 'report not ok' in w[1] and TS.EXPECTED['pst_core'] in w[2]
         and 'cfg_jsha' in w[3] and 'version' in w[4] and w[5].startswith('MissingDependency') and 'report path' in w[6] and 'job id' in w[7], w)
    ch = TS.code_hashes(); c0 = TS.audit_consistent(aud, ch); c1 = TS.audit_consistent(aud, dict(ch, **{TS.EXPECTED['pst_core']: '0' * 64}))
    alt = json.loads(json.dumps(aud)); alt['modules']['pst_core']['sha256'] = '0' * 64; m0, m1 = TS.imports_match(R0['imports'], aud), TS.imports_match(alt, aud)
    old = os.environ.pop('SLURM_CPUS_PER_TASK'); e5 = None
    try: TS.thread_gate()
    except TS.EnvRefused as e: e5 = e
    finally: os.environ['SLURM_CPUS_PER_TASK'] = old
    nthr = TS.thread_gate()
    src = open(os.path.join(HERE, 'train_short.py')).read(); mn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'main'][0]; msrc = ast.get_source_segment(src, mn)
    line = lambda name: min([x.lineno for x in ast.walk(mn) if isinstance(x, ast.Call) and getattr(x.func, 'id', '') == name] or [10 ** 9])
    maps = lambda exc, code: any(isinstance(h, ast.ExceptHandler) and getattr(h.type, 'id', '') == exc and any(isinstance(x, ast.Return) and getattr(x.value, 'value', None) == code for x in ast.walk(h)) for h in ast.walk(mn))
    case('bind', 'every loaded project module must be the bound file byte for byte and equal the CPU report\'s audit on every module both loaded (a changed pst_core hash is caught either way); threads = SLURM_CPUS_PER_TASK read back, unset -> EnvRefused (exit 5); the entry runs the thread gate, refuses outputs outside runs/lpd-s5/ and checks the binding before it reads any input or builds the model',
         c0['ok'] and not c1['ok'] and c1['sha_mismatch'] == ['pst_core'] and m0['ok'] and not m1['ok'] and m1['mismatch'] == ['pst_core'] and e5 is not None and nthr == int(old)
         and maps('EnvRefused', 5) and maps('StorageRefused', 9) and "DWR + '/runs/lpd-s5/'" in msrc and line('thread_gate') < line('bind_check') < line('RealData') < 10 ** 9, (c1['sha_mismatch'], m1, str(e5)))


def static_closure(start_src, roots):
    """an INDEPENDENT reconstruction (AST) of the project modules a source imports at any level, followed through their module-level imports"""
    def find(name):
        for r in roots:
            p = os.path.join(TS.DW, r, name + '.py')
            if os.path.isfile(p): return os.path.relpath(p, TS.DW)
    def imps(src, top):
        t = ast.parse(src); nodes = []
        if top:
            st = list(t.body)
            while st:
                n = st.pop(); nodes.append(n)
                if isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.ExceptHandler)): st.extend(ast.iter_child_nodes(n))
        else: nodes = list(ast.walk(t))
        out = set()
        for n in nodes:
            if isinstance(n, ast.Import): out |= {a.name.split('.')[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level: out.add(n.module.split('.')[0])
        return {x for x in out if find(x)}
    seen, todo = {}, list(imps(start_src, False))
    while todo:
        m = todo.pop()
        if m in seen: continue
        seen[m] = find(m); todo += list(imps(open(os.path.join(TS.DW, seen[m])).read(), True))
    return seen


ROOTS = ['srcfield/handoff/session5_state/clean_arms_v3', 'srcfield/handoff/session5_state', 'srcfield/lpd', 'srcfield/handoff/session2_A/clean_geometry_v1', 'srcfield/handoff/session2_A/clean_ph_ref_smoke_v1',
         'srcfield/handoff/session3_B/clean_video_prefix_v1', 'srcfield/handoff/session3_B/clean_fm_target_v1', 'srcfield/handoff/session3_B/clean_fm_encode_v1', 'probe_prep/scripts']


def g_closure():
    src = open(os.path.join(HERE, 'train_short.py')).read(); cl = static_closure(src, ROOTS); miss = sorted(m for m in cl if TS.EXPECTED.get(m) != cl[m])
    planted = static_closure(src + '\ndef _x():\n    import motw\n', ROOTS); pm = sorted(m for m in planted if TS.EXPECTED.get(m) != planted[m])
    case('audit', 'EXPECTED covers, at the same paths, the module-level closure of every project module the trainer imports at any level, rebuilt independently from the sources (AST; it contains nvtime via gt_tracks); a planted import of an unlisted project module (motw) is flagged',
         not miss and 'nvtime' in cl and cl['nvtime'] == 'probe_prep/scripts/nvtime.py' and pm == ['motw'], (sorted(cl), miss, pm))


# ---------------------------------------------------------------- v4 group (appended)
def g_flags():
    import h_prefix_r2b_core as R2B
    got = TS.set_flags(); real_read, real_set = R2B.read_flags, R2B.set_flags; w = []
    R2B.read_flags = lambda b: dict(real_read(b), matmul_tf32=not real_read(b)['matmul_tf32'])                  # planted: the read-back differs -> check_flags raises
    try: w.append(why(TS.set_flags))
    finally: R2B.read_flags = real_read
    R2B.set_flags = lambda b, st: dict(R2B.STAGE_FLAGS[st], cudnn_benchmark=True)                               # planted: a wrong dict returned without raising
    try: w.append(why(TS.set_flags))
    finally: R2B.set_flags = real_set
    case('flags', 'the REAL h_prefix_r2b_core.set_flags path: matching flags return the read-back dict (= STAGE_FLAGS A) and are the torch backends now; a planted read-back mismatch (check_flags raises h_prefix_r2_core.Refused) and a planted wrong returned dict are each refused as EnvRefused (exit 5); job 1542398 failed here (v3 took the dict for mismatches)',
         got == R2B.STAGE_FLAGS['A'] and R2B.read_flags(torch.backends) == got and all(x is not None and x.startswith('EnvRefused') for x in w) and 'did not read back' in w[0] and 'expected' in w[1], (got, w))


# ---------------------------------------------------------------- v5 group (appended; job 1542410)
def g_alias():
    import multiprocessing                                                                           # already imported by torch (torch/multiprocessing/__init__.py)
    a = TS.import_audit(TEST_EXTRA); same = sys.modules.get('__mp_main__') is sys.modules['__main__']; saved = sys.modules.get('__mp_main__'); out = []
    for path in ('srcfield/handoff/session5_state/clean_arms_v1/arms_core.py', TEST_EXTRA['__main__']):
        fake = types.ModuleType('__mp_main__'); fake.__file__ = os.path.join(TS.DW, path); sys.modules['__mp_main__'] = fake            # planted: a DISTINCT module object
        try: out.append(TS.import_audit(TEST_EXTRA))
        finally:
            if saved is None: sys.modules.pop('__mp_main__', None)
            else: sys.modules['__mp_main__'] = saved
    flag = lambda r, p: ('unexpected project module __mp_main__ (%s)' % p) in r['problems'] and not r['ok']
    case('audit', 'the standard library alias __mp_main__ (multiprocessing/__init__.py binds it to the __main__ module object; job 1542410 failed on it) is skipped only as that same object and listed under aliases, while __main__ itself stays audited; a distinct __mp_main__ module is audited and flagged, both for an old project file (clean_arms_v1) and for the very file of __main__',
         same and a['ok'] and a['aliases'] == ['__mp_main__ is __main__'] and '__mp_main__' not in a['modules'] and a['modules']['__main__']['path'] == TEST_EXTRA['__main__']
         and flag(out[0], 'srcfield/handoff/session5_state/clean_arms_v1/arms_core.py') and flag(out[1], TEST_EXTRA['__main__']) and sys.modules.get('__mp_main__') is saved, (a['problems'], a['aliases'], out[0]['problems'], out[1]['problems']))


def g_reach():
    import clean_fm_encode_r2 as CFE, h_prefix_r2b_core as R2B
    src = open(os.path.join(HERE, 'train_short.py')).read(); t = ast.parse(src); fns = {n.name: n for n in t.body if isinstance(n, ast.FunctionDef)}
    direct = {a.name.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {n.module.split('.')[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module}
    rel = lambda m: os.path.relpath(os.path.realpath(m.__file__), TS.DWR)
    attr = lambda f, chain: any(ast.unparse(x) == chain for x in ast.walk(fns[f]) if isinstance(x, ast.Attribute))
    case('static', 'the two Refused classes the trainer needs are reached through accepted modules that already import them, as the SAME module objects at their EXPECTED paths: clean_fm_encode_r2.CVP is clean_video_prefix (tamper_tests), h_prefix_r2b_core.R2 is h_prefix_r2_core (set_flags); train_smoke imports neither directly (job 1542410: static.1)',
         CFE.CVP is sys.modules['clean_video_prefix'] and R2B.R2 is sys.modules['h_prefix_r2_core'] and rel(CFE.CVP) == TS.EXPECTED['clean_video_prefix'] and rel(R2B.R2) == TS.EXPECTED['h_prefix_r2_core']
         and not ({'clean_video_prefix', 'h_prefix_r2_core'} & direct) and attr('tamper_tests', 'CFE.CVP') and attr('set_flags', 'R2B.R2.Refused'), (sorted(direct), rel(CFE.CVP), rel(R2B.R2)))


# ---------------------------------------------------------------- v6 group (appended; GPU gate job 1542471)
DEV_FACTORIES = {'randn', 'rand', 'randint', 'randperm', 'zeros', 'ones', 'full', 'empty', 'arange', 'linspace', 'tensor', 'as_tensor', 'from_numpy', 'eye', 'normal'}
CPU_PRODUCERS = {'ph_ref', 'cpu_unit'}                      # return CPU tensors on purpose: every CALL of them is checked like a factory
CPU_ONLY_FUNCS = {'schedule', 'verify_inputs', 'tamper_tests', 'renpz', 'tensor_digest', 'ph_ref', 'cpu_unit'}   # never meet model tensors
DEV_ALLOW = {('state_entry', 'carrier_b0')}                 # make_rows converts the carrier with .cpu() and compares it on the CPU (clean_arms_v3)


def device_findings(src):
    """every tensor a torch factory (or a CPU producer) creates must be placed in the same expression (device= or .to / .cuda), or turned into
    Python values there (float / int / bool, .item, .tolist); otherwise it is reported as (function, line) -- the class of 1542471's dirn"""
    t = ast.parse(src); par = {c: n for n in ast.walk(t) for c in ast.iter_child_nodes(n)}; out = []
    def func_of(n):
        while n in par:
            n = par[n]
            if isinstance(n, ast.FunctionDef): return n.name
        return '<module>'
    for n in ast.walk(t):
        if not isinstance(n, ast.Call): continue
        f = n.func
        fac = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == 'torch' and f.attr in DEV_FACTORIES
        prod = (isinstance(f, ast.Attribute) and f.attr in CPU_PRODUCERS) or (isinstance(f, ast.Name) and f.id in CPU_PRODUCERS)
        if not (fac or prod): continue
        fn = func_of(n)
        if fn in CPU_ONLY_FUNCS or any(fn == a and b in ast.unparse(n) for a, b in DEV_ALLOW) or any(k.arg == 'device' for k in n.keywords): continue
        up, ok = n, False
        while up in par:
            p = par[up]
            if isinstance(p, ast.Subscript) and p.value is up: up = p; continue
            if isinstance(p, ast.Attribute) and p.value is up:
                if p.attr in ('to', 'cuda', 'item', 'tolist'): ok = True; break
                up = p; continue
            if isinstance(p, ast.Call) and p.func is up: up = p; continue
            if isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id in ('float', 'int', 'bool') and up in p.args: ok = True
            break
        if not ok: out.append((fn, n.lineno))
    return sorted(set(out))


DEV_PLANT = """
def bad_dir(x):
    d = torch.randn(3, generator=torch.Generator().manual_seed(1)); d = d / d.norm()
    return x * d
def bad_ref(data, x):
    return x + data.ph_ref(1, 2, 3)
def bad_unit(x):
    return x * cpu_unit(3, 'a')
def good(x, dev, data):
    return x * torch.randn(3, device=dev) + torch.zeros(3)[:2].to(dev) + float(torch.rand(())) + data.ph_ref(1, 2, 3).to(dev) + cpu_unit(3, 'a').to(x.device)
"""


def g_device():
    v6 = device_findings(open(os.path.join(HERE, 'train_short.py')).read()); v5 = device_findings(open(os.path.join(HERE, '..', 'clean_train_smoke_v5', 'train_smoke.py')).read())
    pl = device_findings(DEV_PLANT)
    case('static', 'device guard (AST): every tensor the trainer creates with a torch factory or a CPU producer (ph_ref, cpu_unit) is placed in the same expression (device= / .to / .cuda) or turned into Python values there; CPU-only functions and the carrier (compared on the CPU by make_rows) excepted. v6: none left; the frozen v5 file: exactly forward_response line 667 (the dirn of job 1542471); planted unplaced direction, ph_ref and cpu_unit uses are all caught, placed ones are not',
         v6 == [] and v5 == [('forward_response', 667)] and [f for f, _ in pl] == ['bad_dir', 'bad_ref', 'bad_unit'], (v6, v5, pl))


def g_seeds():
    src = open(os.path.join(HERE, 'train_short.py')).read(); t = ast.parse(src)
    calls = [c for c in ast.walk(t) if isinstance(c, ast.Call) and getattr(c.func, 'id', '') == 'u32' and c.args and isinstance(c.args[0], ast.Name)]
    ver, tag = [ast.unparse(c) for c in calls if c.args[0].id == 'VERSION'], sorted(ast.unparse(c) for c in calls if c.args[0].id == 'SEED_TAG')
    n = 37; d5 = torch.randn(n, generator=torch.Generator().manual_seed(TS.u32('clean_train_smoke_v5', 'response'))); d5 = d5 / d5.pow(2).mean().sqrt(); d6 = TS.cpu_unit(n, 'response')
    case('response', 'v6 keeps every seed of v5: no seed is derived from VERSION any more (render LoRA init, coupling direction and cpu_unit use SEED_TAG = clean_train_smoke_v5), and cpu_unit returns v5\'s response direction bit for bit, on the CPU (the caller places it)',
         TS.SEED_TAG == 'clean_train_smoke_v5' and ver == [] and len(tag) == 3 and torch.equal(d6, d5) and d6.device.type == 'cpu', (ver, tag))


# ---------------------------------------------------------------- clean_train_short_v1 group (appended; M135 items 1-5, replay, acceptance)
def g_short(calib, tmp):
    """a synthetic 3-arm short run (6 steps, checkpoints 2 / 4 / 6, curve steps 0 / 2 / 6) with the real train loop, then the replays from the
    middle checkpoint and the acceptance; planted leaks and changed records as negative controls"""
    import shutil
    out = os.path.join(tmp, 'run'); os.makedirs(out)
    for arm in ('E', 'N', 'V'):
        ma = TS.Model(tiny_rig(), cfg(arm)); TS.load_calib(ma, *calib); TS.train(ma, SynthData(), out)
    rd = lambda p: [json.loads(x) for x in open(p)]
    L = {a: rd(os.path.join(out, 'steps_%s.jsonl' % a)) for a in 'ENV'}; C = {a: rd(os.path.join(out, 'coupling_%s.jsonl' % a)) for a in 'ENV'}
    cs = TS.curve_steps(TS.run_config(cfg('V'))); ALW = TS.Audited.ALLOWED

    def aud_ok(l):
        x = l['audit']; cl = x['calls']
        return set(cl) <= set(ALW) and all(set(cl[r]) <= set(ALW[r]) for r in cl) and x['runs'] == [l['run']] and 'prefix_rows' in cl.get('state', {}) and 'future_rows' in cl.get('fm', {})
    real_ok = all(aud_ok(l) for a in 'ENV' for l in L[a])
    m = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(m, *calib); realse, realb = TS.state_entry, TS.batch

    def leak_state(model, data, run):
        with TS.Role(data, 'state'): data.future_rows(run)
        return realse(model, data, run)

    def other_run(model, data, sc, e):
        rs = data.train_runs; data.prefix_rows(rs[(rs.index(sc['run']) + 1) % len(rs)]); return realb(model, data, sc, e)
    w = []; TS.state_entry = leak_state
    try: w.append(why(lambda: TS.train_step(m, TS.Audited(SynthData()))))
    finally: TS.state_entry = realse
    w.append(why(lambda: TS.train_step(m, TS.Audited(SynthData(bad_prefix=True))))); TS.batch = other_run
    try: w.append(why(lambda: TS.train_step(m, TS.Audited(SynthData()))))
    finally: TS.batch = realb
    case('access', 'M135 item 1 (read audit, runtime): in the real loop every step line carries its reader calls by role -- state only ident / prefix / prefix_rows, fm prefix_rows + future_rows, loss ph_ref / object_loss, all for the scheduled run, no call outside a role; refused at once: a planted future-rows read inside the state entry, a prefix of the whole clip (prefix out of bounds), a read of another run during the step; nothing is updated',
         real_ok and 'inside role state' in (w[0] or '') and 'future / label read' in (w[0] or '') and 'prefix out of bounds' in (w[1] or '') and 'during the step of' in (w[2] or '') and m.step == 0, (w, L['V'][0]['audit']))

    def leak_base(model, data, run):
        e = realse(model, data, run); e['base'] = e['base'] + 1e-3 * torch.as_tensor(data.future_rows(run)).float().mean(); return e
    d0 = SynthData(); pc = TS.probe_clip(m, d0); TS.state_entry = leak_base
    try: fp_leak = TS.future_probe(m, d0, pc)
    finally: TS.state_entry = realse
    fp_clean = TS.future_probe(m, d0, pc)
    case('access', 'M135 item 1 (causal, runtime): h, ph and the written rows with their content are identical bit for bit when every future / label reader is replaced -- at the start and at every checkpoint of every arm; a planted leak of the future rows into the state entry, on an unaudited data object so that only this check can see it, makes them differ',
         all(x['future_probe']['identical'] for a in 'ENV' for x in C[a]) and all(L[a][0]['start']['future_probe']['identical'] for a in 'ENV') and fp_clean['identical']
         and not fp_leak['identical'] and fp_leak['real']['h'] != fp_leak['swapped']['h'], (fp_leak['real'], fp_leak['swapped']))
    src = torch.tensor([3, 5]); pos = torch.tensor([[1.5, 2.5, 0.0], [4.0, 1.0, 2.0]]); p1 = pos.clone(); p1[0, 0] = torch.nextafter(p1[0, 0], torch.tensor(10.0))
    R0 = dict(src=src, pos=pos, bi=torch.tensor([0, 1]), ki=torch.tensor([1, 2])); R1 = dict(R0, pos=p1); old = lambda R: TS.jsha([R['src'].tolist(), R['ki'].tolist()])
    case('rows', 'M135 item 2: every step line carries the digest of the written rows (src, pos, bi, ki), equal in E / N / V at every step (geometry A, one schedule) and present exactly when rows were written; one float32 ulp in one position changes it, while the gate\'s rows_digest (src, ki only) does not',
         all(L['E'][s]['rows_digest_full'] == L['N'][s]['rows_digest_full'] == L['V'][s]['rows_digest_full'] for s in range(6)) and all((l['rows_digest_full'] is not None) == (l['nR'] > 0) for a in 'ENV' for l in L[a])
         and TS.rows_digest_full(R0) != TS.rows_digest_full(R1) and old(R0) == old(R1) and TS.rows_digest_full(R0) == TS.rows_digest_full(dict(R0)), [L[a][1]['rows_digest_full'] for a in 'ENV'])
    rp = {}
    for a in 'ENV':
        ma = TS.Model(tiny_rig(), cfg(a)); TS.load_calib(ma, *calib); cka = os.path.join(out, 'ckpt_%s' % a, 'step_%06d.pt' % cs[1]); rp[a] = TS.replay(ma, SynthData(), out, cka, json.load(open(cka + '.json'))['sha256'])
    out2 = os.path.join(tmp, 'run_lfm'); shutil.copytree(out, out2); Ls = rd(os.path.join(out2, 'steps_V.jsonl')); i = [l['step'] for l in Ls].index(cs[1]); Ls[i]['L_fm'] = Ls[i]['L_fm'] * (1 + 2 ** -20)
    open(os.path.join(out2, 'steps_V.jsonl'), 'w').write(''.join(json.dumps(l, sort_keys=True) + '\n' for l in Ls))
    mb = TS.Model(tiny_rig(), cfg('V')); TS.load_calib(mb, *calib); cb = os.path.join(out2, 'ckpt_V', 'step_%06d.pt' % cs[1]); rbad = TS.replay(mb, SynthData(), out2, cb, json.load(open(cb + '.json'))['sha256'])
    ckv = os.path.join(out, 'ckpt_V', 'step_%06d.pt' % cs[1]); wsha = why(lambda: TS.replay(TS.Model(tiny_rig(), cfg('V')), SynthData(), out, ckv, '0' * 64))
    case('replay', 'M135 item 3: the update right after each checkpoint carries the full post-update digest (steps 2 and 4 here; the 101st update after step 100 in the real run); a fresh model from the middle checkpoint re-runs the checkpoint diagnostics and that update in the run\'s order: schedule and every forward quantity equal the step line bit for bit, every forward diagnostic equals the checkpoint line and, on CPU, the post-update digest equals digest_after, in all three arms; a copy whose step line has a changed L_fm fails only the L_fm comparison; a wrong checkpoint pin is refused',
         all([l['step'] for l in L[a] if 'digest_after' in l] == [2, 4] for a in 'ENV') and all(rp[a]['ok'] and all(rp[a]['forward'].values()) and all(rp[a]['diagnostics_forward'].values())
         and rp[a]['update']['digest_after_equal'] is True and rp[a]['step'] == cs[1] for a in 'ENV') and not rbad['ok'] and [k for k, v in rbad['forward'].items() if not v] == ['L_fm'] and 'not the pinned' in (wsha or ''),
         ({a: (rp[a]['forward'], rp[a]['diagnostics_forward'], rp[a]['update']) for a in rp}, rbad['forward'], wsha))
    cv = {a: {0: L[a][0]['start']['curves'], **{x['step']: x['curves'] for x in C[a]}} for a in 'ENV'}; dset = SynthData()
    want = sorted([r for r in dset.train_runs if len(dset.prefix(r)['rows'])], key=lambda r: TS.u32(TS.CURVE_TAG, r))[:TS.CURVE_N]
    m5 = TS.Model(tiny_rig(), cfg('N')); TS.load_calib(m5, *calib); c1, c2 = TS.curves(m5, SynthData()), TS.curves(m5, SynthData())
    case('curves', 'M135 item 4 (pre-registered): per-term losses on the fixed training samples with the same noise at the start (before step 0), the middle and the end (0 / 2 / 6 here; 0 / 100 / 200 in the real run), for every arm: the same sample set (training runs with a valid body ordered by the curve tag, at most 8; the body-less run excluded) and sigma grid everywhere, 3 x 3 samples with finite FM losses, object parts where a body is matched, nothing at the other checkpoints; recomputed on the same state they are identical',
         all({k for k, v in cv[a].items() if v is not None} == set(cs) for a in 'ENV') and all(cv[a][s]['set'] == want and cv[a][s]['u'] == list(TS.CURVE_U) and len(cv[a][s]['samples']) == len(want) * len(TS.CURVE_U)
         and all(np.isfinite(x['L_fm']) for x in cv[a][s]['samples']) for a in 'ENV' for s in cs) and dset.train_runs[2] not in want and any(x['obj_parts'] for x in cv['V'][0]['samples']) and c1 == c2,
         (want, {a: sorted(k for k, v in cv[a].items() if v is not None) for a in 'ENV'}))
    rf = {a: [x['response_floor'] for x in C[a]] for a in 'ENV'}
    eps_of = lambda r: float(torch.finfo(getattr(torch, r['dtype']['h'].split('.')[1])).eps)
    t1 = TS.classify_response({'+1': dict(state={'-1': 0.0, '0': 0.5, '1': 0.0}, video={'0': 1e-3})}, dict(state={'-1': 0.0, '0': 0.0, '1': 0.0}, video={'0': 0.0}), True)
    t2 = TS.classify_response({'+1': dict(state={'-1': 1e-6, '0': 0.5, '1': 2e-7}, video={'0': 1e-3})}, dict(state={'-1': 2e-6, '0': 0.0, '1': 5e-7}, video={'0': 2e-3}), True)
    t3 = TS.classify_response({'+1': dict(state={'-1': 1e-9, '0': 0.5, '1': 1e-3}, video={})}, dict(state={'-1': 0.0, '0': 0.0, '1': 0.0}, video={}), False)
    case('response', 'M135 item 5: at every checkpoint the forward change of h and of the video under perturbations of both signs at scales 1 and 0.01 is set against the same-input repeat floor in the recorded dtype: on CPU the floor is 0, the forbidden edges are exactly 0 in every arm, N is above the floor only at D = 0, V and E at D = 0 and 1 at scale +1; the pre-registered classes on planted numbers: a forbidden exact zero, an allowed change over a zero floor, an allowed zero not resolved; inside a non-zero floor an allowed change is not_resolved and a forbidden non-zero not_determinable; a forbidden non-zero over a zero floor is FORBIDDEN_NONZERO',
         all(r['floor_zero'] and r['forbidden_exact'] and r['dtype']['eps_h'] == eps_of(r) and r['reps'] == 3 and sorted(r['change']) == ['+0.01', '+1', '-0.01', '-1'] for a in 'ENV' for r in rf[a])
         and all(r['above_floor'][k] == [0] for r in rf['N'] for k in r['above_floor']) and all({0, 1} <= set(r['above_floor']['+1']) for a in 'EV' for r in rf[a])
         and t1['classes']['+1'] == {'state:-1': 'zero', 'state:0': 'above_floor', 'state:1': 'not_resolved', 'video:0': 'above_floor'} and t1['forbidden_exact'] and t1['floor_zero']
         and t2['classes']['+1'] == {'state:-1': 'not_determinable', 'state:0': 'above_floor', 'state:1': 'not_resolved', 'video:0': 'not_resolved'} and not t2['forbidden_exact'] and not t2['floor_zero']
         and t3['classes']['+1'] == {'state:-1': 'FORBIDDEN_NONZERO', 'state:0': 'above_floor', 'state:1': 'FORBIDDEN_NONZERO'} and not t3['forbidden_exact'], ([(r['above_floor'], r['floor_zero']) for r in rf['V']], t1, t2, t3))
    rj = {}
    for a in 'ENV': rj[a] = os.path.join(tmp, 'replay_%s.json' % a); TS.write_json_new(rj[a], rp[a])
    c6 = TS.run_config(cfg('N')); ac = TS.accept(out, [rj[a] for a in 'ENV'], c6)
    out3 = os.path.join(tmp, 'run_sched'); shutil.copytree(out, out3); Ls = rd(os.path.join(out3, 'steps_N.jsonl')); Ls[3]['schedule']['sig'] = Ls[3]['schedule']['sig'] * 0.5
    open(os.path.join(out3, 'steps_N.jsonl'), 'w').write(''.join(json.dumps(l, sort_keys=True) + '\n' for l in Ls)); ac3 = TS.accept(out3, [rj[a] for a in 'ENV'], c6)
    out4 = os.path.join(tmp, 'run_rows'); shutil.copytree(out, out4); Ls = rd(os.path.join(out4, 'steps_E.jsonl')); Ls[1]['rows_digest_full'] = '0' * 64
    open(os.path.join(out4, 'steps_E.jsonl'), 'w').write(''.join(json.dumps(l, sort_keys=True) + '\n' for l in Ls)); ac4 = TS.accept(out4, [rj[a] for a in 'ENV'], c6)
    bad = lambda r: sorted(k for k, v in r['checks'].items() if not v)
    case('accept', 'the acceptance of the 3-arm run from its own records holds: complete lines and checkpoints (sha256), one schedule bound to the checkpoints, equal data / code / configuration, equal write rows, the read audit of every step, forbidden edges, repeat identity, the causal future check, the pre-registered curves and the three replays; a copy with one changed schedule entry fails exactly the two schedule checks, a copy with one changed row digest fails exactly rows_same_all_arms',
         ac['ok'] and bad(ac) == [] and len(ac['checks']) == 14 and not ac3['ok'] and bad(ac3) == ['schedule_bound_to_checkpoints', 'schedule_same_all_arms'] and not ac4['ok'] and bad(ac4) == ['rows_same_all_arms'],
         (ac['checks'], bad(ac3), bad(ac4)))


def main():
    n = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if not n.isdigit(): print('H_CTS_ENV no SLURM_CPUS_PER_TASK: compute nodes only', flush=True); sys.exit(5)
    torch.set_num_threads(int(n))
    if torch.get_num_threads() != int(n): print('H_CTS_ENV torch threads %d != %s' % (torch.get_num_threads(), n), flush=True); sys.exit(5)
    print('THREADS SLURM_CPUS_PER_TASK=%s torch=%d flags %s' % (n, torch.get_num_threads(), json.dumps(TS.set_flags(), sort_keys=True)), flush=True); t0 = time.time()
    td = os.environ.get('TMPDIR')
    with tempfile.TemporaryDirectory(dir=td if td and os.access(td, os.W_OK) else None) as tmp:
        sub = lambda s: (os.makedirs(os.path.join(tmp, s)) or os.path.join(tmp, s)); calib, G = None, None
        for f, args in ((g_deps, (sub('deps'),)), (g_noise, ()), (g_entry, ()), (g_schedule, ()), (g_build, ()), (g_inputs, (sub('inputs'),)), (g_audit, ()), (g_closure, ()), (g_flags, ())):
            try: f(*args)
            except Exception as e: FAILS.append('%s crashed: %r' % (f.__name__, e)); traceback.print_exc()
        try: calib = g_calib(sub('calib'))
        except Exception as e: FAILS.append('g_calib crashed: %r' % (e,)); traceback.print_exc()
        if calib is not None:
            try: g_step(calib)
            except Exception as e: FAILS.append('g_step crashed: %r' % (e,)); traceback.print_exc()
            try: G = g_gate(calib, sub('gate'))
            except Exception as e: FAILS.append('g_gate crashed: %r' % (e,)); traceback.print_exc()
            for f, args in ((g_resume, (calib, G, sub('resume'))), (g_train, (calib, sub('train'))), (g_compare, (G, sub('compare'))), (g_response, (G,)), (g_record, (G,)), (g_storage, (calib, G, sub('storage')))):
                if G is None and f is not g_train: FAILS.append('%s skipped: no gate records' % f.__name__); continue
                try: f(*args)
                except Exception as e: FAILS.append('%s crashed: %r' % (f.__name__, e)); traceback.print_exc()
        try: g_bind(sub('bind'))
        except Exception as e: FAILS.append('g_bind crashed: %r' % (e,)); traceback.print_exc()
        try: g_static()
        except Exception as e: FAILS.append('g_static crashed: %r' % (e,)); traceback.print_exc()
        for f in (g_alias, g_reach, g_device, g_seeds):
            try: f()
            except Exception as e: FAILS.append('%s crashed: %r' % (f.__name__, e)); traceback.print_exc()
        if calib is not None:
            try: g_short(calib, sub('short'))
            except Exception as e: FAILS.append('g_short crashed: %r' % (e,)); traceback.print_exc()
        else: FAILS.append('g_short skipped: no calibration')
    print('H_CTS_ASSERTIONS %s' % json.dumps(N), flush=True)
    print('H_CTS_COST seconds=%.1f maxrss_GiB=%.2f threads=%d' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, torch.get_num_threads()), flush=True)
    if FAILS or sum(N.values()) != 39: print('H_CTS_SELFTEST_FAIL %d cases run, %d failures: %s' % (sum(N.values()), len(FAILS), FAILS), flush=True); sys.exit(1)
    print('H_CTS_SELFTEST_OK 39 cases', flush=True); sys.exit(0)


if __name__ == '__main__': main()

#!/usr/bin/env python3
"""phase2_locked20/p2_train.py -- session 1 (2026-12-20): learn the SMALL read-back correctors of Phase 2 on TRAINING runs of M141 V step 200 (1542948).
The model is frozen (no parameter of H3 / the state pathway / U_R requires a gradient; digests checked); only the correctors (p2_core.Corrector,
~0.2 M parameters each) are optimised. Never test / ho1; dev (val) runs only in the paired validation.

mode snap  (--runs ...): per run ONE self-sampled trajectory from PURE NOISE (seed TS.u32(TAG, 'snap', run, '0'), the film-v2 state: FILM_TAG permutation,
           mirror noise, prefix rows, geometry A rows) up to the fork step (mid = 15 of 30); at the fork the model's own x0_hat = x + sigma v_hat
           (detached) is read bilinearly at every written row's ph_ref position (backloss_check.bilinear_read, the rrows formula) -> e (M, 96).
           No future row or label is read (read audit checked). -> snaps/<run>.npz (e, sigma, step, digests of rows / h / x0_hat).
mode train: the read-back e of the snapshot -> corrector -> corrected h of the written rows -> U_R (unchanged) -> the renderer. Supervision = an
           AUXILIARY flow-matching loss with INDEPENDENT standard noising of the training run's true future (clean_fm_target.fm_batch at tau = the
           fork sigma, noise seeded (TAG, 'aux', run, step), independent of the snapshot's sample noise); the true future enters ONLY this loss, never
           the read-back. This is a one-step denoising objective at the fork level, NOT terminal supervision of the 30-step film (stated in records).
           Three correctors, same samples / noise per step (paired):
             C  restricted: h -> p2_core.rotate(h, K_C(h, e, sigma)) inside ker [1; W_head diag(gamma)] (12 explicit read-outs locked)
             E  free:       h -> h + K_E(h, e, sigma)
             H  h-only control, restricted like C: K_H(h, sigma) (no e)
           Train runs: the 64 train runs minus 8 held out (deterministic by hash) -> 56; validation: the 8 held-out train runs + the 8 dev runs, 2
           independent noise draws each, paired native vs corrected (and C with the read-back of ANOTHER body of the same k = arm D's input), at step
           0 and at the end. -> correctors.pt (state dicts) + train_log.csv + val_<tag>.csv + train.json
Modes: selftest (CPU synthetic; last line P2TRAIN_SELFTEST_OK <n> checks) | snap | train."""
import os, sys, json, time, gc, csv, hashlib, argparse, traceback, math
import numpy as np, torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); S5 = DW + '/srcfield/handoff/session5_state'; HERE = DW + '/srcfield/handoff/phase2_locked20'
for p in (DW + '/srcfield/lpd', S5, S5 + '/clean_train_short_v1', S5 + '/clean_film_v2', DW + '/srcfield/handoff/backloss_check_v1', HERE):
    if p not in sys.path: sys.path.insert(0, p)
import p2_core as K
import backloss_check as BC
VERSION = 'phase2_locked20_train_v1'
SELF = 'srcfield/handoff/phase2_locked20/p2_train.py'
TAG = 'phase2_locked20/v1'
OUT_ROOT = DW + '/runs/lpd-s5/phase2_locked20/'
NC, NL, P, NK = 5, 32, 252, 28
STEPS, FORK = 30, 15
N_HOLD = 8
RUN_DIR = DW + '/runs/lpd-s5/clean_train_short_v1/short_r1'
PINS = dict(accept='1fce3b4543b44c48a51d6c91bf89f2fce25f251aaf6c31e3e6216f502cc70986', calib='5750c10b059ff0e6004bf8702ac99f6cd109359ad9bc4708758cfbfc98da3a84',
            verify_json=DW + '/runs/lpd-s5/clean_train_short_v1/verify_1542860/verify_inputs.json', verify='33b66cc460c9c5d4e2f1949bb6518bbc09daeaae4443041ec5ce58d8bc2c32c7',
            ckpt=dict(V='c0c3e32f86facd24e92e7e754191d0be4f8e8bb77066b8cc29bad3b5b5efdbad'), film_py='5578d297692aef2e7f2f84f541c950b849d03d660f5953594bcb1fc338286061',
            ho1_list=DW + '/data/nvsynth/nvx/lists/md5_heldout_nv.txt')
KINDS = dict(C=dict(constrained=True, use_e=True), E=dict(constrained=False, use_e=True), H=dict(constrained=True, use_e=False))
EXTRA = {'__main__': SELF, 'film': 'srcfield/handoff/session5_state/clean_film_v2/film.py', 'p2_core': 'srcfield/handoff/phase2_locked20/p2_core.py',
         'backloss_check': 'srcfield/handoff/backloss_check_v1/backloss_check.py'}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def tdig(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def split_train(train_runs, n_hold=N_HOLD):
    """deterministic hold-out of n_hold train runs (smallest u32(TAG, 'hold', run)) -> (fit, hold)"""
    order = sorted(train_runs, key=lambda r: (u32(TAG, 'hold', r), r)); hold = sorted(order[:n_hold]); return [r for r in train_runs if r not in hold], hold


def corrected_h(kind, Kx, h, e, sigma, Qd):
    """the corrected written-row h of one corrector kind (graph kept for training)"""
    d = Kx(h, e if KINDS[kind]['use_e'] else None, sigma)
    if KINDS[kind]['constrained']: return K.rotate(h, d, Qd)[0]
    return h + d


class Sampler:
    """h3rig.Rig.sample (anchor None, audio 'zero') split into steps (identical to p2_probe.Sampler)"""
    def __init__(self, rig, x0_ctx, gen, steps=STEPS):
        import h3rig as H3
        if getattr(rig, 'anchor', None) is not None: raise ValueError('anchor not supported')
        self.rig, self.sig = rig, H3.sigma_grid(steps); self.eps, self.na = rig.draw(gen); self.x0c = x0_ctx; self.held = H3.CTX_T * x0_ctx + (1.0 - H3.CTX_T) * self.eps[:NC * P]

    def start(self): return self.eps.clone()

    def forward(self, Rf, x, i, R):
        s = self.sig[i]; sa = self.rig.audio_sigma(s); x[:NC * P] = self.held; return Rf(x, sa * self.na, s, sa, R)

    def update(self, x, i, pv):
        s, s2 = self.sig[i], self.sig[i + 1]; x[NC * P:] = x[NC * P:] + (s - s2) * pv[NC * P:]

    def run(self, Rf, x, i0, i1, R):
        for i in range(i0, i1): self.update(x, i, self.forward(Rf, x, i, R))
        return x


def selftest():
    import types, h3rig as H3
    ok = [('p2_core_selftest', K.selftest(verbose=True))]

    def case(name, g_, info=''):
        ok.append((name, bool(g_))); print('%s %s %s' % ('ok' if g_ else 'FAIL', name, info), flush=True)
    tr = ['r%02d' % i for i in range(64)]; fit, hold = split_train(tr)
    case('holdout_8_disjoint_deterministic', len(hold) == 8 and len(fit) == 56 and not set(fit) & set(hold) and split_train(list(reversed(tr)))[1] == hold)
    g = torch.Generator().manual_seed(4); n = 256; head = torch.nn.Linear(n, 12); ln = torch.nn.LayerNorm(n)
    with torch.no_grad(): ln.weight.copy_(1 + 0.2 * torch.randn(n, generator=g))
    Q, rk, _ = K.row_basis(K.lock_matrix(head.weight, ln.weight)); Qf = Q.float(); h = torch.randn(20, n, generator=g); e = torch.randn(20, 96, generator=g)
    Ks = {k: K.Corrector(alpha=0.05, seed=u32(TAG, 'init', k), use_e=v['use_e']) for k, v in KINDS.items()}
    with torch.no_grad():
        oC = head(ln(corrected_h('C', Ks['C'], h, e, 0.9, Qf))); oE = head(ln(corrected_h('E', Ks['E'], h, e, 0.9, Qf))); oH = head(ln(corrected_h('H', Ks['H'], h, e, 0.9, Qf))); o0 = head(ln(h))
    case('C_and_H_lock_readout_E_does_not', K.drift(oC, o0)['max_abs'] < 1e-4 and K.drift(oH, o0)['max_abs'] < 1e-4 and K.drift(oE, o0)['max_abs'] > 1e-3,
         'C %.2g H %.2g E %.2g' % (K.drift(oC, o0)['max_abs'], K.drift(oH, o0)['max_abs'], K.drift(oE, o0)['max_abs']))
    case('H_ignores_e', torch.equal(corrected_h('H', Ks['H'], h, e, 0.9, Qf), corrected_h('H', Ks['H'], h, torch.randn(20, 96, generator=g), 0.9, Qf)))
    W = torch.randn(64, n, generator=g) / 16; tgt = torch.randn(20, 64, generator=g)
    opt = torch.optim.Adam(Ks['C'].parameters(), lr=1e-2); L0 = None
    for it in range(60):
        L = ((corrected_h('C', Ks['C'], h, e, 0.9, Qf).float() @ W.T) - tgt).square().mean(); L0 = float(L) if L0 is None else L0; opt.zero_grad(); L.backward(); opt.step()
    case('C_trains_on_synthetic_target', float(L) < L0, '%.5f -> %.5f' % (L0, float(L)))
    with torch.no_grad(): oC2 = head(ln(corrected_h('C', Ks['C'], h, e, 0.9, Qf)))
    case('C_still_locked_after_training', K.drift(oC2, o0)['max_abs'] < 1e-4, '%.2g' % K.drift(oC2, o0)['max_abs'])
    frig = types.SimpleNamespace(dev=torch.device('cpu'), anchor=None, audio_sigma=lambda s: 0.5 * s)
    frig.draw = lambda gen: (torch.randn(NL * P, 96, generator=gen), torch.randn(6, 32, generator=gen))
    frig.forward = lambda video, audio, sv, sa, grad=False: (torch.tanh(video * 0.9 + sv), None); xc = torch.randn(NC * P, 96, generator=g)
    xref = H3.Rig.sample(frig, xc, torch.Generator().manual_seed(5), 8); Rf = lambda video, audio, sv, sa, R: torch.tanh(video * 0.9 + sv)
    S = Sampler(frig, xc, torch.Generator().manual_seed(5), 8); x = S.run(Rf, S.start(), 0, 8, None); x[:NC * P] = xc
    case('sampler_equals_h3rig_sample', torch.equal(x, xref))
    bad = [nm for nm, g_ in ok if not g_]
    print('P2TRAIN_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ---------------------------------------------------------------- GPU common
def setup():
    import film as FM
    TS = FM.TS
    if sha256_file(os.path.join(DW, FM.SELF)) != PINS['film_py']: raise RuntimeError('film.py is not the pinned file')
    flags = TS.set_flags(); nthr = TS.thread_gate()
    cfg = TS.run_config(dict(arm='V', write_mode='A', seed=0, steps=200, ckpt_steps=(50, 100, 150, 200))); bind, _ = TS.bind_check(PINS['verify_json'], PINS['verify'], cfg)
    FM.lock_accept(os.path.join(RUN_DIR, 'accept', 'accept.json'), PINS['accept'], RUN_DIR); ck, ck_sha = FM.final_ckpt(RUN_DIR, 'V', cfg, PINS['ckpt']['V'])
    ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
    rd = TS.RealData(ext, 'A'); data = TS.Audited(rd); model = TS.Model(TS.real_rig(ext), cfg)
    aud = TS.import_audit(EXTRA); cons = TS.audit_consistent(aud, bind['code_hashes'])
    if not cons['ok']: raise RuntimeError('loaded modules not the bound files: %s %s' % (cons['problems'], cons['sha_mismatch']))
    TS.load_calib(model, os.path.join(RUN_DIR, 'calib.pt'), PINS['calib']); TS.load_ckpt(model, data, ck, ck_sha)
    allp = list(model.T.parameters()) + list(model.sp.parameters()) + list(model.inj.parameters()) + list(model.R.parameters())
    for p in allp: p.requires_grad_(False); p.grad = None
    ho1 = set(l.strip() for l in open(PINS['ho1_list']) if l.strip()); lab = {x['run']: x['label'] for x in rd.identity}
    def iso(r):
        idn = rd.ident(r); bad = ('nv_' + r) in ho1 or idn['stem'] in ho1 or r in ho1
        if lab.get(r) not in ('train', 'val') or bad: raise RuntimeError('run isolation failed: %s (label %s, ho1 %s)' % (r, lab.get(r), bad))
        return lab[r]
    return FM, TS, rd, data, model, allp, iso, dict(ckpt=ck, ckpt_sha=ck_sha, flags=flags, threads=nthr, imports=aud)


def state_rows(FM, TS, model, data, run):
    import pst_render as PR
    CA = TS.CA; c = model.cfg; e = TS.state_entry(model, data, run)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(TS.u32(FM.FILM_TAG, 'perm', run)))[:e['B']].to(model.dev)
    with torch.no_grad():
        st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(c['nref']), perm)
        ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(model.dev); R = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier'])
    toks = PR.body_tokens(np.full(P, -1), e['q'].detach().cpu(), torch.arange(len(e['q']))); x, y = BC.row_xy(toks, ph_ref, e['q'], R['bi'], R['ki'])
    return dict(e=e, R=R, h=st['h'][R['bi'], R['ki']].detach().float(), x=x, y=y, B=int(e['B']))


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
    return sha256_file(path)


# ---------------------------------------------------------------- snap
def snap(runs, out):
    FM, TS, rd, data, model, allp, iso, meta = setup(); dig0 = model.digests(); os.makedirs(os.path.join(out, 'snaps'), exist_ok=True); data.take(); t0 = time.time(); recs = []
    Rf = lambda video, audio, sv, sa, Rr: model.R(video, audio, sv, sa, Rr, None, False)
    for run in runs:
        lab = iso(run); p = os.path.join(out, 'snaps', run + '.npz')
        if os.path.lexists(p): raise FileExistsError(p)
        tr = time.time()
        with torch.no_grad():
            S_ = state_rows(FM, TS, model, data, run); R = S_['R']
            if S_['B'] == 0 or R.get('add') is None: recs.append(dict(run=run, label=lab, skipped='no written rows')); continue
            x0c = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev)
            gen = torch.Generator(device=model.dev); gen.manual_seed(u32(TAG, 'snap', run, '0')); S = Sampler(model.rig, x0c, gen)
            x = S.run(Rf, S.start(), 0, FORK, R); pv = S.forward(Rf, x, FORK, R); sig = S.sig[FORK]
            xh = BC.x0_hat(x[NC * P:], pv[NC * P:], sig).detach(); e = BC.bilinear_read(xh, R['ki'], S_['x'], S_['y']).float().cpu()
        tmp = p[:-4] + '.tmp.npz'
        np.savez(tmp, e=e.numpy(), sigma=np.float64(sig), step=np.int64(FORK), bi=R['bi'].cpu().numpy(), ki=R['ki'].cpu().numpy(), rows_digest=np.array(FM.rows_digest(R)),
                 h_digest=np.array(tdig(S_['h'])), xhat_digest=np.array(tdig(xh)), add_digest=np.array(tdig(R['add'])))
        os.replace(tmp, p); recs.append(dict(run=run, label=lab, n_rows=int(len(e)), sigma=float(sig), e_std=float(e.std()), sec=round(time.time() - tr, 1), sha256=sha256_file(p)))
        print('P2_SNAP %s %s rows %d sigma %.4f e_std %.4f (%.0fs)' % (lab, run, len(e), sig, float(e.std()), time.time() - tr), flush=True); gc.collect(); torch.cuda.empty_cache()
    ra = data.take(); fut = [m for d in ra['calls'].values() for m in d if m in ('future_rows', 'object_loss', 'n_obj')]
    checks = dict(no_future_read=not fut, model_unchanged=model.digests() == dig0, all_written=all('skipped' not in r for r in recs))
    rec = dict(version=VERSION, mode='snap', runs=runs, fork_step=FORK, records=recs, checks=checks, ok=checks['no_future_read'] and checks['model_unchanged'], read_audit=ra,
               ckpt=dict(path=meta['ckpt'], sha256=meta['ckpt_sha']), imports=meta['imports'], self_sha256=sha256_file(os.path.join(DW, SELF)), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    p = os.path.join(out, 'snap_%s.json' % os.environ.get('SLURM_JOB_ID', 'local'))
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('P2_SNAP_DONE %s runs=%d checks %s sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', len(runs), json.dumps(checks, sort_keys=True), sha256_file(p)), flush=True); return rec['ok']


# ---------------------------------------------------------------- train
def train(out, snap_dir, n_steps, lr, val_every):
    FM, TS, rd, data, model, allp, iso, meta = setup(); dig0 = model.digests(); t0 = time.time(); sp = model.sp
    fit, hold = split_train(list(rd.train_runs)); dev = [x['run'] for x in rd.identity if x['label'] == 'val']
    for r in fit + hold + dev: iso(r)
    Qd = K.row_basis(K.lock_matrix(sp.head.weight, sp.hn.weight))[0].to(model.dev).float(); W = model.inj.U.weight.detach()
    cache = {}; skipped = []
    for run in fit + hold + dev:
        p = os.path.join(snap_dir, run + '.npz')
        if not os.path.exists(p): skipped.append((run, 'no snapshot')); continue
        z = np.load(p); S_ = state_rows(FM, TS, model, data, run); R = S_['R']
        if str(z['rows_digest']) != FM.rows_digest(R) or str(z['h_digest']) != tdig(S_['h']): raise RuntimeError('snapshot of %s does not match the rows / h of this state' % run)
        cache[run] = dict(R=R, h=S_['h'], e=torch.from_numpy(z['e']).to(model.dev), sigma=float(z['sigma']), ki=R['ki'], snap_sha=sha256_file(p))
    fit = [r for r in fit if r in cache]; hold = [r for r in hold if r in cache]; dev = [r for r in dev if r in cache]
    print('P2_TRAIN_START fit %d hold %d dev %d skipped %s | steps %d lr %g' % (len(fit), len(hold), len(dev), skipped, n_steps, lr), flush=True)
    Ks = {k: K.Corrector(alpha=0.05, seed=u32(TAG, 'init', k), use_e=v['use_e']).to(model.dev) for k, v in KINDS.items()}
    opts = {k: torch.optim.Adam(m.parameters(), lr=lr) for k, m in Ks.items()}

    def batch(run, seed):
        with TS.Role(data, 'fm'):
            g = torch.Generator(device=model.dev); g.manual_seed(seed); return TS.CFT.fm_batch(model.rig, data.prefix_rows(run), data.future_rows(run), g, cache[run]['sigma'], torch)

    def lfm(pv, b): return (pv[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean()

    def validate(tag):
        rows = []
        with torch.no_grad():
            for grp, rr in (('hold', hold), ('dev', dev)):
                for run in rr:
                    c = cache[run]; midx, _ = BC.derange_within(c['ki'], u32(TAG, 'mismatch', run))
                    for nd in range(2):
                        b = batch(run, u32(TAG, 'val', run, str(nd))); L0 = float(lfm(model.R(b['video'], b['aud'], b['sig'], b['sa'], c['R'], None, False), b)); row = dict(tag=tag, group=grp, run=run, draw=nd, L_native=L0)
                        for k, m in Ks.items():
                            hk = corrected_h(k, m, c['h'], c['e'], c['sigma'], Qd); Rk = BC.with_add(c['R'], model.inj.U(hk.float()))
                            row['L_%s' % k] = float(lfm(model.R(b['video'], b['aud'], b['sig'], b['sa'], Rk, None, False), b))
                            row['write_rel_%s' % k] = float((Rk['add'] - c['R']['add']).double().norm() / c['R']['add'].double().norm())
                            if k == 'C':
                                hd = corrected_h('C', m, c['h'], c['e'][midx], c['sigma'], Qd); Rd = BC.with_add(c['R'], model.inj.U(hd.float()))
                                row['L_C_wrong_e'] = float(lfm(model.R(b['video'], b['aud'], b['sig'], b['sa'], Rd, None, False), b))
                        rows.append(row)
        summ = {}
        for grp in ('hold', 'dev'):
            g_ = [r for r in rows if r['group'] == grp]
            if not g_: continue
            s = dict(n=len(g_), L_native=float(np.mean([r['L_native'] for r in g_])))
            for k in list(KINDS) + ['C_wrong_e']:
                d = np.array([r['L_%s' % k] - r['L_native'] for r in g_]); rel = np.array([(r['L_%s' % k] - r['L_native']) / r['L_native'] for r in g_])
                per_run = {}
                for r in g_: per_run.setdefault(r['run'], []).append(r['L_%s' % k] - r['L_native'])
                pr = np.array([np.mean(v) for v in per_run.values()])
                s[k] = dict(mean_dL=float(d.mean()), mean_rel=float(rel.mean()), frac_improved=float((d < 0).mean()), runs_improved=int((pr < 0).sum()), runs=len(pr))
            summ[grp] = s
        print('P2_VAL %s %s' % (tag, json.dumps(summ, sort_keys=True)), flush=True); return rows, summ
    vrows0, vs0 = validate('step0'); log = []
    order = []; ep = 0
    for step in range(n_steps):
        if not order: order = [fit[i] for i in torch.randperm(len(fit), generator=torch.Generator().manual_seed(u32(TAG, 'epoch', str(ep)))).tolist()]; ep += 1
        run = order.pop(0); c = cache[run]; b = batch(run, u32(TAG, 'aux', run, str(step)))
        with torch.no_grad(): L0 = float(lfm(model.R(b['video'], b['aud'], b['sig'], b['sa'], c['R'], None, False), b))
        row = dict(step=step, run=run, L_native=L0)
        for k, m in Ks.items():
            hk = corrected_h(k, m, c['h'], c['e'], c['sigma'], Qd); Rk = BC.with_add(c['R'], model.inj.U(hk.float()))
            L = lfm(model.R(b['video'], b['aud'], b['sig'], b['sa'], Rk, None, True), b); opts[k].zero_grad(set_to_none=True); L.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)); opts[k].step()
            row.update({'L_%s' % k: float(L), 'gnorm_%s' % k: gn, 'alpha_%s' % k: float(m.alpha), 'dh_rel_%s' % k: float((hk.detach().double() - c['h'].double()).norm() / c['h'].double().norm())})
            del L, hk, Rk
        log.append(row)
        if step % 10 == 0 or step == n_steps - 1:
            print('P2_STEP %d %s L0 %.5f | %s | %.0fs' % (step, run[-22:], L0, ' '.join('%s %.5f (dh %.3g a %.3g)' % (k, row['L_%s' % k], row['dh_rel_%s' % k], row['alpha_%s' % k]) for k in KINDS), time.time() - t0), flush=True)
        if val_every and step and step % val_every == 0: validate('step%d' % step)
    vrows1, vs1 = validate('final')
    if any(p.grad is not None or p.requires_grad for p in allp): raise RuntimeError('a model parameter got a gradient')
    unchanged = model.digests() == dig0
    ck = os.path.join(out, 'correctors.pt'); torch.save(dict(version=VERSION, kinds=KINDS, state={k: m.state_dict() for k, m in Ks.items()}, init_seeds={k: u32(TAG, 'init', k) for k in KINDS},
                                                     steps=n_steps, lr=lr, fork_step=FORK), ck)
    shas = dict(correctors=sha256_file(ck), train_log=write_csv(os.path.join(out, 'train_log.csv'), log), val_step0=write_csv(os.path.join(out, 'val_step0.csv'), vrows0),
                val_final=write_csv(os.path.join(out, 'val_final.csv'), vrows1))
    ra = data.take(); roles = ra['calls']; state_future = [m for m in roles.get('state', {}) if m in ('future_rows', 'object_loss')]
    checks = dict(model_unchanged=unchanged, no_future_in_state_role=not state_future, n_fit=len(fit) >= 40)
    rec = dict(version=VERSION, mode='train', supervision='auxiliary FM, independent standard noising at the fork sigma (one-step denoising proxy; not terminal 30-step supervision)',
               fit=fit, hold=hold, dev=dev, skipped=skipped, steps=n_steps, lr=lr, kinds=KINDS, val_step0=vs0, val_final=vs1, checks=checks, ok=all(checks.values()), sha256=shas,
               snaps={r: cache[r]['snap_sha'] for r in cache}, read_audit=ra, ckpt=dict(path=meta['ckpt'], sha256=meta['ckpt_sha']), imports=meta['imports'],
               self_sha256=sha256_file(os.path.join(DW, SELF)), core_sha256=sha256_file(os.path.join(HERE, 'p2_core.py')), sec=round(time.time() - t0, 1),
               peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), job=os.environ.get('SLURM_JOB_ID'))
    p = os.path.join(out, 'train.json')
    with open(p, 'w') as f: json.dump(rec, f, indent=1, sort_keys=True)
    print('P2_TRAIN_DONE %s checks %s correctors_sha256=%s train_json_sha256=%s' % ('OK' if rec['ok'] else 'CHECK_FAILED', json.dumps(checks, sort_keys=True), shas['correctors'], sha256_file(p)), flush=True)
    return rec['ok']


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'snap', 'train')); ap.add_argument('--out'); ap.add_argument('--runs', nargs='*'); ap.add_argument('--shard', default='')
    ap.add_argument('--snap-dir'); ap.add_argument('--steps', type=int, default=240); ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--val-every', type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if not a.out or not os.path.realpath(a.out).startswith(os.path.realpath(OUT_ROOT)): print('P2_REFUSED out must be under %s' % OUT_ROOT); return 7
        if a.mode == 'snap':
            runs = list(a.runs or [])
            if a.shard:                                                                          # 'i/n' of the 72 smoke runs (train + val), deterministic
                import film as FM
                TS = FM.TS; ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, target_index=TS.TARGET_INDEX, target_index_sha=TS.TARGET_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
                allr = [x['run'] for x in TS.RealData(ext, 'A').identity]; i, n = map(int, a.shard.split('/')); runs = allr[i::n]
            os.makedirs(a.out, exist_ok=True); return 0 if snap(runs, a.out) else 8
        if os.path.lexists(os.path.join(a.out, 'train.json')) or os.path.lexists(os.path.join(a.out, 'correctors.pt')): print('P2_REFUSED train output exists'); return 2
        os.makedirs(a.out, exist_ok=True); return 0 if train(a.out, a.snap_dir, a.steps, a.lr, a.val_every) else 8
    except Exception as e:
        traceback.print_exc(); print('P2_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

#!/usr/bin/env python3
"""mix21_pa/pa_stepdiag_r7.py -- session 9 (2026-12-21): RELEASE r7 optimisation records of the PA arms at global steps 9 / 19 / 29 (the user's
05:54 PST request: pre- / post-reduction norms, direction, clipping, the actual null norm, the update), read-only inside session 11's
ddp_core_r3, which has no arm hook after reduction / clip / step. Session 1 accepted this design with conditions, all met here:
  read-only (gradients and parameters are only read; copies are new tensors); no collectives; no RNG draws; no tensor mutation; no retained
  graph (everything under no_grad on detached tensors); hooks removed right after the last armed step (29); values emitted in the logs of the
  next step_loss of the same rank (ddp_core gathers every rank's logs into its step log).
Mechanism (each hook returns at its first line unless this StepDiag is armed for the current step):
  Tensor.register_post_accumulate_grad_hook on every trainable of the arm (LoRA, PlanWrite, PlanNet): a detached clone of the RANK-LOCAL
    gradient right after backward accumulated it (ddp_core reduces only after backward returns: sync_grads -> fingerprint -> clip -> step);
  torch.optim.optimizer.register_optimizer_step_pre_hook / _post_hook (global): only for an optimizer whose param groups are this arm's groups
    (by 'name', parameter count and shapes; in ddp_core 'check' mode that is the SHADOW AdamW, whose .grad are copies of the synced, clipped
    gradients): before the step the post-reduction post-clip gradients and a clone of theta are read; after the step the update.
  expected-gradient residual (read-back steps): Arm.step_loss passes LAM_P * g_plan_fm and lambda_back * g_theta (detached); the PlanNet
    rank-local gradient must equal their sum (the video FM loss does not reach PlanNet: p_D is sampled without grad).
Record per armed step s (floats; emitted as 'diag<s>/...'):
  <group> in render_lora / pa_plan / pa_write: local_norm (rank-local, pre-reduction), post_norm (post-reduction, post-clip), cos_local_post,
    n_local_missing, theta_norm, theta_fp (float64 sum of theta before the step), update_norm, update_rel, cos_update_negpost, clipped
    (post_norm >= 0.999 MAXNORM; ddp_core logs the pre-clip reduced norm and clip_coef per clip group in the same step's record)
  null: norm_before, norm_after, local_grad_norm, post_grad_norm, update_norm
  inj (read-back steps): inj_norm (||lambda g_theta||), planfm_norm, expect_norm, resid_norm, resid_rel, resid_ulp_max (max |resid| /
    (2^-23 (|LAM_P g_plan_fm| + |lambda g_theta|) + 2^-149)); with non-deterministic kernels in PlanNet's backward resid is not 0 (reported)
selftest (CPU, synthetic): last line PA_STEPDIAG_R7_SELFTEST_OK <n> checks."""
import os, sys, math, weakref, traceback
import torch

SELF = 'srcfield/handoff/mix21_pa/pa_stepdiag_r7.py'
DIAG_STEPS = (9, 19, 29)
MAXNORM = 1.0                                               # ddp_core_r3 MAXNORM (clip per clip_group)
EPS32 = 2.0 ** -23; TINY = 2.0 ** -149


class StepDiag:
    def __init__(s, arm, steps=DIAG_STEPS, null_fn=None):
        s.steps = tuple(sorted(int(x) for x in steps)); s.last = s.steps[-1] if s.steps else -1
        s._arm = weakref.ref(arm); s._null_fn = null_fn
        s.armed = None; s.local = {}; s.pre = None; s.expect = None; s.records = {}; s.pending = []; s.handles = []; s.removed = not s.steps
        if s.steps: s._install()

    # ---------------------------------------------------------------- hooks
    def _groups(s):
        a = s._arm()
        return [] if a is None else [(g['name'], list(g['params'])) for g in a.param_groups()]

    def _install(s):
        ref = weakref.ref(s)
        def acc_hook(p):
            d = ref()
            if d is None or d.armed is None or p.grad is None: return
            with torch.no_grad(): d.local[id(p)] = p.grad.detach().clone()
        for _, ps in s._groups():
            for p in ps: s.handles.append(p.register_post_accumulate_grad_hook(acc_hook))
        def pre_hook(opt, args, kwargs):
            d = ref()
            if d is not None and d.armed is not None: d._pre(opt)
        def post_hook(opt, args, kwargs):
            d = ref()
            if d is not None and d.armed is not None: d._post(opt)
        from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook
        s.handles.append(register_optimizer_step_pre_hook(pre_hook)); s.handles.append(register_optimizer_step_post_hook(post_hook))

    def remove(s):
        for h in s.handles: h.remove()
        s.handles = []; s.removed = True; s.armed = None; s.local = {}; s.pre = None; s.expect = None

    def __del__(s):
        try: s.remove()
        except Exception: pass

    # ---------------------------------------------------------------- called by Arm.step_loss
    def arm_step(s, step):
        """at the start of step_loss (before the forward): arm for an armed step; after the last armed step the hooks are removed"""
        if s.removed: return
        step = int(step)
        if step > s.last: s.remove(); return
        s.local = {}; s.pre = None; s.expect = None
        s.armed = step if step in s.steps else None

    def set_expect(s, params, planfm, inj):
        """read-back step: params (PlanNet order), LAM_P * g_plan_fm and lambda * g_theta (detached tensors, same order)"""
        if s.armed is None: return
        s.expect = dict(ids=[id(p) for p in params], planfm=[t.detach() for t in planfm], inj=[t.detach() for t in inj])

    def emit(s):
        out = {}
        for st in s.pending: out.update({'diag%d/%s' % (st, k): v for k, v in s.records[st].items()})
        s.pending = []; return out

    # ---------------------------------------------------------------- optimizer hooks
    def _match(s, opt):
        mine = dict(s._groups()); out = []
        if not opt.param_groups: return None
        for g in opt.param_groups:
            ps = mine.get(g.get('name'))
            if ps is None or len(ps) != len(g['params']) or any(tuple(q.shape) != tuple(p.shape) for q, p in zip(g['params'], ps)): return None
            out.append((g['name'], ps, list(g['params'])))
        return out

    def _pre(s, opt):
        m = s._match(opt)
        if m is None: return
        rec = {}; theta = []
        nul = s._null_fn() if s._null_fn is not None else None
        with torch.no_grad():
            for name, real, opq in m:
                l2 = p2 = lp = t2 = tf = 0.0; miss = 0
                for p, q in zip(real, opq):
                    loc = s.local.get(id(p)); post = q.grad
                    qd = q.detach().double(); t2 += float((qd * qd).sum()); tf += float(qd.sum())
                    if post is not None:
                        pd = post.detach().double(); p2 += float((pd * pd).sum())
                    if loc is None: miss += 1
                    else:
                        ld = loc.double(); l2 += float((ld * ld).sum())
                        if post is not None: lp += float((ld * pd).sum())
                    if nul is not None and p is nul:
                        rec['null/norm_before'] = math.sqrt(float((qd * qd).sum()))
                        rec['null/local_grad_norm'] = math.sqrt(float((loc.double() ** 2).sum())) if loc is not None else float('nan')
                        rec['null/post_grad_norm'] = math.sqrt(float((post.detach().double() ** 2).sum())) if post is not None else float('nan')
                theta.append([q.detach().clone() for q in opq])
                ln, pn = math.sqrt(l2), math.sqrt(p2)
                rec.update({name + '/local_norm': ln, name + '/post_norm': pn, name + '/cos_local_post': lp / (ln * pn) if ln > 0 and pn > 0 else float('nan'),
                            name + '/n_local_missing': float(miss), name + '/theta_norm': math.sqrt(t2), name + '/theta_fp': tf,
                            name + '/clipped': float(pn >= 0.999 * MAXNORM)})
            E = s.expect
            if E is not None:
                byid = {}
                for name, real, opq in m:
                    for p in real: byid[id(p)] = p
                i2 = f2 = e2 = r2 = 0.0; umax = 0.0
                for pid, gf, gi in zip(E['ids'], E['planfm'], E['inj']):
                    loc = s.local.get(pid)
                    if loc is None: umax = float('inf'); continue
                    gfd, gid, ld = gf.double(), gi.double(), loc.double(); ex = gfd + gid; r = ld - ex
                    i2 += float((gid ** 2).sum()); f2 += float((gfd ** 2).sum()); e2 += float((ex ** 2).sum()); r2 += float((r ** 2).sum())
                    bound = EPS32 * (gfd.abs() + gid.abs()) + TINY; umax = max(umax, float((r.abs() / bound).max()))
                rec.update({'inj/inj_norm': math.sqrt(i2), 'inj/planfm_norm': math.sqrt(f2), 'inj/expect_norm': math.sqrt(e2), 'inj/resid_norm': math.sqrt(r2),
                            'inj/resid_rel': math.sqrt(r2) / math.sqrt(e2) if e2 > 0 else float('nan'), 'inj/resid_ulp_max': umax})
        s.pre = dict(opt=opt, match=m, theta=theta, rec=rec, null=nul)

    def _post(s, opt):
        P = s.pre
        if P is None or P['opt'] is not opt: return
        rec = P['rec']
        with torch.no_grad():
            for (name, real, opq), th in zip(P['match'], P['theta']):
                u2 = up = g2 = 0.0
                for p, q, t0 in zip(real, opq, th):
                    du = q.detach().double() - t0.double(); u2 += float((du * du).sum())
                    if q.grad is not None:
                        gd = q.grad.detach().double(); up += float((du * (-gd)).sum()); g2 += float((gd * gd).sum())
                    if P['null'] is not None and p is P['null']:
                        rec['null/norm_after'] = math.sqrt(float((q.detach().double() ** 2).sum())); rec['null/update_norm'] = math.sqrt(float((du * du).sum()))
                un = math.sqrt(u2); tn = rec[name + '/theta_norm']
                rec.update({name + '/update_norm': un, name + '/update_rel': un / tn if tn > 0 else float('nan'),
                            name + '/cos_update_negpost': up / (un * math.sqrt(g2)) if un > 0 and g2 > 0 else float('nan')})
        st = s.armed; s.records[st] = rec; s.pending.append(st)
        s.armed = None; s.local = {}; s.pre = None; s.expect = None
        if st == s.last: s.remove()


# ------------------------------------------------------------------ self-test (CPU, synthetic)
def selftest():
    n = [0]; fails = []
    def case(name, fn):
        n[0] += 1
        try: ok, info = fn()
        except Exception: ok, info = False, traceback.format_exc()[-900:]
        print('%-4s %-72s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    import torch.nn as nn
    class Toy(nn.Module):
        def __init__(s):
            super().__init__(); g = torch.Generator().manual_seed(1)
            s.a = nn.Linear(6, 5); s.b = nn.Linear(5, 1); s.null = nn.Parameter(torch.zeros(5))
            with torch.no_grad():
                for p in s.parameters(): p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        def param_groups(s): return [dict(name='g_a', params=list(s.a.parameters())), dict(name='g_b', params=list(s.b.parameters()) + [s.null])]
    def run(steps, diag_steps, scale=1.0):
        torch.manual_seed(0); m = Toy(); D = StepDiag(m, diag_steps, null_fn=lambda: m.null) if diag_steps is not None else None
        opt = torch.optim.AdamW([dict(params=g['params'], lr=1e-2, name=g['name']) for g in m.param_groups()], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, fused=False)
        g = torch.Generator().manual_seed(7); losses = []; logs = []; rng = []
        for st in range(steps):
            logs.append(D.emit() if D is not None else {})                        # as Arm.step_loss: records of earlier steps leave in this step's logs
            opt.zero_grad(set_to_none=True); x = torch.randn(4, 6, generator=g)
            if D is not None: D.arm_step(st)
            L = (scale * m.b(torch.relu(m.a(x)) + m.null)).square().mean(); losses.append(float(L.detach()))
            if D is not None:
                ps = list(m.b.parameters()) + [m.null]; gl = torch.autograd.grad(L, ps, retain_graph=True)
                D.set_expect(ps, gl, [torch.zeros_like(t) for t in gl])
            L.backward()
            for gg in m.param_groups(): torch.nn.utils.clip_grad_norm_(gg['params'], MAXNORM, foreach=False)
            opt.step(); rng.append(torch.get_rng_state().clone())
        return m, D, losses, logs, rng
    def c_records():
        m, D, L, logs, _ = run(8, (2, 5))
        k2 = [k for k in logs[3] if k.startswith('diag2/')]; k5 = [k for k in logs[6] if k.startswith('diag5/')]
        ok = len(k2) > 10 and len(k5) > 10 and not any(k.startswith('diag') for i in (0, 1, 2, 4, 5, 7) for k in logs[i])
        return ok and D.removed and not D.handles, 'step 2 -> emitted at 3 (%d keys), step 5 -> at 6 (%d keys); removed after 5: %s' % (len(k2), len(k5), D.removed)
    case('records only at armed steps, emitted next step, hooks removed after the last', c_records)
    def c_values():
        m, D, L, logs, _ = run(4, (2,)); r = {k[6:]: v for k, v in logs[3].items()}
        ok = abs(r['g_a/cos_local_post'] - 1.0) < 1e-9 and (r['g_a/clipped'] == 1.0 or abs(r['g_a/local_norm'] - r['g_a/post_norm']) < 1e-6 * max(1.0, r['g_a/local_norm']))
        ok = ok and r['g_a/update_norm'] > 0 and -1.0 <= r['g_a/cos_update_negpost'] <= 1.0 and r['null/norm_after'] >= 0 and r['inj/resid_ulp_max'] <= 1.0
        return ok, 'world 1: cos(local, post) %.12f, clipped %s, null %.3g -> %.3g, resid_ulp %.2f' % (r['g_a/cos_local_post'], r['g_a/clipped'], r['null/norm_before'], r['null/norm_after'], r['inj/resid_ulp_max'])
    case('world-1 values: local == post direction, update and null recorded, expected-gradient residual within rounding', c_values)
    def c_equal():
        m1, _, L1, _, R1 = run(8, (2, 5)); m0, _, L0, _, R0 = run(8, None)
        same = all(torch.equal(a.view(-1).view(torch.int32), b.view(-1).view(torch.int32)) for a, b in zip(m1.parameters(), m0.parameters()))
        return same and L1 == L0 and all(torch.equal(a, b) for a, b in zip(R1, R0)), 'parameters byte-equal, losses equal, global RNG state equal with / without hooks'
    case('with vs without hooks: parameters, losses and RNG state identical (read-only, no RNG draws)', c_equal)
    def c_foreign():
        torch.manual_seed(0); m = Toy(); D = StepDiag(m, (0,), null_fn=lambda: m.null); other = nn.Linear(3, 3)
        o2 = torch.optim.SGD(other.parameters(), lr=0.1); D.arm_step(0); other(torch.ones(3)).sum().backward(); o2.step()
        return D.pre is None and not D.records, 'an optimizer of other parameters is ignored'
    case('a foreign optimizer is ignored', c_foreign)
    def c_gc():
        torch.manual_seed(0); m = Toy(); D = StepDiag(m, (3,)); r = weakref.ref(m); h = len(D.handles); del m, D
        import gc; gc.collect(); return r() is None and h > 0, 'arm released (weakref dead) with hooks installed'
    case('hooks hold the arm only by weakref', c_gc)
    print('PA_STEPDIAG_R7_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']: sys.exit(selftest())
    print(__doc__); sys.exit(2)

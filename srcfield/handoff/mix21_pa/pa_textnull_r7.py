#!/usr/bin/env python3
"""mix21_pa/pa_textnull_r7.py -- session 9 (2026-12-21): RELEASE r7 text branch (formal; the user's 05:54 PST decision selects PA C1b / Joint C1
as the dedicated empty condition with a unified explicit bool flag and identity cross-check). = candidate_c1/pa_textnull_c1.py (8228e6c1..., kept)
with ONE change: cond_c1 and check_switch refuse a non-bool drop (isinstance(drop, bool)), matching joint (session 10). Imported by both
pa_arm_r7 (pa0 / paback) and joint v2, so both plan paths run literally this code. Self-test: the 10 C1 cases + 1 appended (bool refusal).
candidate docstring follows.
mix21_pa/candidate_c1/pa_textnull_c1.py -- session 9 (2026-12-21): CANDIDATE C1 (NOT ENABLED) -- explicit missing-text handling for the PlanNet
text branch, shared by pa0 and paback (and proposed to joint). Stage-5 verdict kept as declared ('no variant passed phase 1'; F5 undefined at
the genuine init). Only the plan TEXT branch changes; H3's input (the formal empty prompt via TextSwitch), lambda, the 10 % dropout, the training
protocol, pa_plan.py (plan_inputs, targets) and the existing releases are untouched.
INTERFACE
  cond_c1(prefix_rows, prm, drop) -> dict(ctx, txt) with txt = [t_s (5120) | mask (1)] (float32, 5121):
      drop is EXPLICIT (training: draw['txt_drop'] == cond_view(x)['txt_drop']; inference: True, PAWindow sets the known empty prompt);
      FAIL CLOSED: formal_empty(prm) (prm bitwise equal to mix21_data.empty_prompt() rows) must equal drop, else Refused;
      SANITIZE BEFORE PROJECTION: t_s = where(mask, 0, mean(prompt rows)) as tensor ops (pa_plan.plan_inputs computes the mean).
  TxtMaskC1(base)  replaces PlanNet.txt: out = torch.where(mask, null, base(t_s)); BOTH branches are always computed (tensor mask, no Python
      routing), so txt.weight / txt.bias and null are in the graph on every rank and their gradients are materialised (exact zeros where masked); captions are
      bitwise the original (where selects base(t) itself; a non-finite open null cannot leak into captions).
  Semantics aligned with session 10's joint candidate (2026-12-21): explicit declaration verified against the formal identity (int16 view of the
  prompt rows AND the pooled vector, bitwise) if and only if declared; at inference also TextSwitch.cur['key'] == 'empty' when available.
      null: zero-initialised parameter (d). Refuses a 5120-d (unflagged) input, a mask outside {0, 1}, or a masked but unsanitised text.
selftest (CPU): see selftest(); last line PA_TEXTNULL_C1_SELFTEST_OK <n> checks."""
import os, sys, traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
for p_ in (HERE, DW + '/srcfield/handoff/mix21'):          # r7: the release root (the candidate used its parent)
    if p_ not in sys.path: sys.path.append(p_)
SELF = 'srcfield/handoff/mix21_pa/pa_textnull_r7.py'
TEXT_DIM = 5120


class Refused(Exception):
    pass


_EMPTY = None


def empty_rows():
    """the formal empty prompt rows (bf16, CPU) from mix21_data.empty_prompt() -- the same function TextSwitch / txt_drop / PAWindow use"""
    global _EMPTY
    if _EMPTY is None:
        import mix21_data as D
        _EMPTY = D.empty_prompt()[0].detach().to('cpu', torch.bfloat16).contiguous()
    return _EMPTY


def formal_empty(prm):
    """bitwise identity with the formal empty prompt: shape and the int16 view of the bf16 rows"""
    p = prm[0] if prm.dim() == 3 else prm
    e = empty_rows()
    if tuple(p.shape) != tuple(e.shape): return False
    return bool(torch.equal(p.detach().to('cpu', torch.bfloat16).contiguous().view(torch.int16), e.view(torch.int16)))


def empty_pooled():
    return empty_rows().float().mean(0)


def check_switch(sw, drop):
    """inference cross-check: a TextSwitch that records its key must say 'empty' exactly when drop is declared"""
    if not isinstance(drop, bool): raise Refused('C1 drop must be an explicit bool, got %s' % type(drop).__name__)
    cur = getattr(sw, 'cur', None) if sw is not None else None
    if isinstance(cur, dict) and 'key' in cur and (cur['key'] == 'empty') != bool(drop):
        raise Refused('C1 fail closed: TextSwitch key %r but declared drop %s' % (cur['key'], drop))


def cond_c1(prefix_rows, prm, drop):
    import pa_plan as PP
    if not isinstance(drop, bool): raise Refused('C1 drop must be an explicit bool, got %s' % type(drop).__name__)      # r7: no coercion (joint identical)
    ident = formal_empty(prm)
    if drop != ident:
        raise Refused('C1 fail closed: explicit drop %s but formal-empty identity %s (the prompt must be the formal empty prompt exactly when dropped)' % (drop, ident))
    c = PP.plan_inputs(prefix_rows, prm)
    t = c['txt']
    if drop and not bool(torch.equal(t.detach(), empty_rows().to(t.device).float().mean(0))):           # same op, same device as pa_plan.plan_inputs
        raise Refused('C1 fail closed: pooled vector differs from the formal empty pooled vector')
    m = torch.full((1,), 1.0 if drop else 0.0, dtype=torch.float32, device=t.device)
    t_s = torch.where(m > 0, torch.zeros_like(t), t)
    return dict(ctx=c['ctx'], txt=torch.cat([t_s, m]))


class TxtMaskC1(nn.Module):
    """owns the original Linear's own Parameters under the same names (keys txt.weight / txt.bias carry over; only txt.null is new);
    the caption output is F.linear(t, weight, bias), i.e. exactly what nn.Linear computes"""
    def __init__(s, base):
        super().__init__()
        if not isinstance(base, nn.Linear) or base.in_features != TEXT_DIM: raise Refused('C1 wraps the PlanNet text Linear(5120, d)')
        s.weight = base.weight; s.bias = base.bias; s.in_features, s.out_features = base.in_features, base.out_features
        s.null = nn.Parameter(torch.zeros(base.out_features, dtype=base.weight.dtype, device=base.weight.device))

    def base(s, t): return F.linear(t, s.weight, s.bias)

    def forward(s, tm):
        if tm.dim() != 1 or tm.shape[0] != TEXT_DIM + 1:
            raise Refused('C1 text input must be [sanitised pooled text (5120) | mask (1)] from cond_c1, got shape %s' % (tuple(tm.shape),))
        t, m = tm[:TEXT_DIM].contiguous(), tm[TEXT_DIM:]
        if not bool(((m == 0) | (m == 1)).all()): raise Refused('C1 mask must be 0 or 1')
        if bool((m == 1).all()) and bool((t != 0).any()): raise Refused('C1 masked text is not sanitised')
        return torch.where(m > 0, s.null, s.base(t))


def install(planet):
    """replace planet.txt by TxtMaskC1 (idempotent refusal: installing twice is refused)"""
    if isinstance(planet.txt, TxtMaskC1): raise Refused('C1 already installed')
    planet.txt = TxtMaskC1(planet.txt); return planet.txt


def selftest():
    n = [0]; fails = []
    def case(name, fn):
        n[0] += 1
        try: ok, info = fn()
        except Exception: ok, info = False, traceback.format_exc()[-900:]
        print('%-4s %-76s %s' % ('ok' if ok else 'FAIL', name, info), flush=True)
        if not ok: fails.append(name)
    import pa_plan as PP
    g = torch.Generator().manual_seed(3)
    pre = torch.randn(PP.NC * PP.P, 96, generator=g); cap = (torch.randn(40, TEXT_DIM, generator=g) * 3).to(torch.bfloat16); emp = empty_rows()
    def refused(f):
        try: f(); return False
        except Refused: return True
    case('formal identity: the empty prompt is formal, a caption is not', lambda: (formal_empty(emp) and not formal_empty(cap) and formal_empty(emp[None]), 'bitwise identity'))
    case('fail closed: drop without the formal prompt / formal prompt without drop', lambda: (refused(lambda: cond_c1(pre, cap, True)) and refused(lambda: cond_c1(pre, emp, False)), 'both refused'))
    def c_cond():
        cc = cond_c1(pre, cap, False); ce = cond_c1(pre, emp, True); base = PP.plan_inputs(pre, cap)
        return (cc['txt'].shape == (TEXT_DIM + 1,) and torch.equal(cc['txt'][:TEXT_DIM], base['txt']) and float(cc['txt'][-1]) == 0.0 and torch.equal(cc['ctx'], base['ctx'])
                and float(ce['txt'][-1]) == 1.0 and bool((ce['txt'][:TEXT_DIM] == 0).all())), 'caption = plan_inputs bitwise + mask 0; empty = zeros + mask 1'
    case('cond_c1: caption bitwise plan_inputs + mask 0; empty sanitised zeros + mask 1', c_cond)
    LIN = nn.Linear(TEXT_DIM, 16); LIN_ref = nn.Linear(TEXT_DIM, 16); LIN_ref.load_state_dict(LIN.state_dict()); W = TxtMaskC1(LIN)
    case('wrapper refuses an unflagged 5120-d input, a bad mask, an unsanitised masked text',
         lambda: (refused(lambda: W(torch.zeros(TEXT_DIM))) and refused(lambda: W(torch.cat([torch.zeros(TEXT_DIM), torch.tensor([0.5])])))
                  and refused(lambda: W(torch.cat([torch.ones(TEXT_DIM), torch.tensor([1.0])]))), 'refused'))
    def c_vals():
        t = torch.randn(TEXT_DIM, generator=g); yc = W(torch.cat([t, torch.zeros(1)])); ye = W(torch.cat([torch.zeros(TEXT_DIM), torch.ones(1)]))
        return (torch.equal(yc, LIN_ref(t)) and torch.equal(yc.view(torch.int32), LIN_ref(t).view(torch.int32)) and torch.equal(ye, W.null.detach())
                and float(W.null.abs().max()) == 0.0), 'caption byte-identical to the original Linear; empty = null (zero init)'
    case('wrapper values: caption bitwise base(t), empty = null', c_vals)
    def c_grad():
        t = torch.randn(TEXT_DIM, generator=g); ps = [W.weight, W.bias, W.null]
        gc = torch.autograd.grad(W(torch.cat([t, torch.zeros(1)])).square().sum(), ps, allow_unused=False)      # null reaches the graph only via the mask
        ge = torch.autograd.grad((W(torch.cat([torch.zeros(TEXT_DIM), torch.ones(1)])) + 1.0).square().sum(), ps, allow_unused=False)
        iso = (not bool((gc[2] != 0).any())) and (not bool((ge[0] != 0).any())) and (not bool((ge[1] != 0).any()))
        live = bool((gc[0] != 0).any()) and bool((ge[2] != 0).any())
        return iso and live and all(bool(torch.isfinite(x).all()) for x in gc + ge), 'materialised (allow_unused=False); caption: null 0; empty: base 0'
    case('gradients materialised for base and null; exact isolation by mask', c_grad)
    def c_parity():
        torch.manual_seed(0); lin = nn.Linear(TEXT_DIM, 8); Wp = TxtMaskC1(lin); ps = list(Wp.parameters())
        ins = []
        for r in range(8):
            if r in (1, 4, 6): ins.append(torch.cat([torch.zeros(TEXT_DIM), torch.ones(1)]))
            else: ins.append(torch.cat([torch.randn(TEXT_DIM, generator=g), torch.zeros(1)]))
        tgt = torch.randn(8, 8, generator=g)
        per = [torch.autograd.grad((Wp(ins[r]) - tgt[r]).square().sum(), ps, allow_unused=False) for r in range(8)]
        red = [sum(per[r][q] for r in range(8)) / 8 for q in range(len(ps))]
        one = torch.autograd.grad(sum((Wp(ins[r]) - tgt[r]).square().sum() for r in range(8)) / 8, ps, allow_unused=False)
        rel = max(float((a - b).norm() / b.norm().clamp_min(1e-30)) for a, b in zip(red, one))
        return rel <= 1e-6 and all(x is not None for pr in per for x in pr), 'rank-order reduction vs one graph rel %.1e; 8/8 ranks materialised' % rel
    case('mixed 8-rank reduction parity (ranks 1/4/6 empty), every rank materialised', c_parity)
    def c_install():
        class PN(nn.Module):
            def __init__(s): super().__init__(); s.txt = nn.Linear(TEXT_DIM, 8)
        pn = PN(); w0 = pn.txt.weight; install(pn)
        keys = sorted(pn.state_dict().keys())
        return isinstance(pn.txt, TxtMaskC1) and pn.txt.weight is w0 and keys == ['txt.bias', 'txt.null', 'txt.weight'] and refused(lambda: install(pn)), 'keys %s; same Parameter objects; twice refused' % keys
    case('install replaces PlanNet.txt once', c_install)
    def c_switch():
        class SW: pass
        sw = SW(); sw.cur = dict(key='empty'); ok1 = refused(lambda: check_switch(sw, False)); check_switch(sw, True)
        sw.cur = dict(key='nv_000001'); ok2 = refused(lambda: check_switch(sw, True)); check_switch(sw, False); check_switch(None, True)
        return ok1 and ok2, 'switch key must agree with the declaration'
    case('inference cross-check: TextSwitch key vs declared drop (fail closed)', c_switch)
    def c_nan_null():
        W2 = TxtMaskC1(nn.Linear(TEXT_DIM, 8))
        with torch.no_grad(): W2.null.fill_(float('nan'))
        t = torch.randn(TEXT_DIM, generator=g); yc = W2(torch.cat([t, torch.zeros(1)]))
        gc = torch.autograd.grad(yc.square().sum(), [W2.weight, W2.null], allow_unused=False)
        return bool(torch.isfinite(yc).all()) and torch.equal(yc, F.linear(t, W2.weight, W2.bias)) and bool(torch.isfinite(gc[0]).all()) and not bool((gc[1] != 0).any()), 'non-finite null never reaches captions (forward / backward)'
    case('captions are immune to a non-finite null (where, not multiplication)', c_nan_null)
    # ---- r7 case (appended)
    def c_bool():
        r = [refused(lambda v=v: cond_c1(pre, emp, v)) for v in (1, 1.0, torch.tensor(True), 'True', None)] + [refused(lambda v=v: cond_c1(pre, cap, v)) for v in (0, 0.0, torch.tensor(False))]
        r += [refused(lambda: check_switch(None, 1))]
        ok_e = float(cond_c1(pre, emp, True)['txt'][-1]) == 1.0; ok_c = float(cond_c1(pre, cap, False)['txt'][-1]) == 0.0
        return all(r) and ok_e and ok_c, 'non-bool drop refused %d / %d (1, 1.0, tensor, str, None, 0, 0.0, tensor, switch 1); bool accepted' % (sum(r), len(r))
    case('r7: drop must be an explicit bool (no coercion) in cond_c1 and check_switch', c_bool)
    print('PA_TEXTNULL_R7_SELFTEST_%s %d checks%s' % ('OK' if not fails else 'FAIL', n[0], '' if not fails else ' failed: %s' % fails), flush=True)
    return 0 if not fails else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']: sys.exit(selftest())
    print(__doc__); sys.exit(2)

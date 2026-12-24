#!/usr/bin/env python3
"""mix21_joint/arm_joint_selftest.py -- session 10 (2026-12-20): CPU self-test of arm_joint.py on a SYNTHETIC H3 (50 tiny blocks with the real
call signature blk(h, temb, ada, rope, ex), rope / time_proj / time_embedder / proj_in / audio_proj_in / context_embedder / token_refiner /
norm_out / proj_out, render-LoRA modules A / B / scale on attn.to_q / k / v / out.0 of every block), the real layout sizes (text N + audio
356 + video 8064 rows), the real clean_fm_target.fm_batch with h3rig.Rig.draw / audio_sigma / noised, arm_fm.check_lora / check_frozen /
render_forward unchanged, and a synthetic stand-in for session 9's pa_plan (Read is NOT tested here; the GPU dry run uses the real one).
Every case prints its own diagnostics; a failing case never stops the others. Last line: ARM_SELFTEST_OK <n> checks (or _FAIL)."""
import os, sys, ast, json, math, types, tempfile, traceback

import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import arm_joint as AJ                                                                       # noqa: E402

NC, NL, P, NFU = AJ.NC, AJ.NL, AJ.P, AJ.NFU
HD, CT, NTXT, NA = 16, 12, 7, 356


class LoraLin(nn.Module):
    def __init__(s, din, dout, r=16, alpha=16.0):
        super().__init__(); s.base = nn.Linear(din, dout); s.A = nn.Parameter(torch.randn(r, din) * 0.1); s.B = nn.Parameter(torch.randn(dout, r) * 0.05); s.scale = alpha / r

    def forward(s, x): return s.base(x) + (x @ s.A.t() @ s.B.t()) * s.scale


class Attn(nn.Module):
    def __init__(s):
        super().__init__(); s.to_q, s.to_k, s.to_v = LoraLin(HD, HD), LoraLin(HD, HD), LoraLin(HD, HD); s.to_out = nn.ModuleList([LoraLin(HD, HD)])


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.norm = nn.LayerNorm(HD); s.attn = Attn(); s.tag = nn.Embedding(3 * 64, HD); s.ff = nn.Linear(HD, HD)

    def forward(s, h, temb, ada, rope, ex):
        assert ex is None
        x = s.norm(h); q, k, v = s.attn.to_q(x), s.attn.to_k(x), s.attn.to_v(x)
        m = torch.softmax(k, 1).transpose(1, 2) @ v                                              # (1, HD, HD): every row reads every row
        g = 1.0 + 0.1 * torch.tanh(temb.mean())
        return h + 0.5 * s.attn.to_out[0](q @ m) * g + 0.05 * s.tag(ada)[None] + 0.1 * torch.tanh(s.ff(x))


class NormOut(nn.Module):
    def __init__(s): super().__init__(); s.n = nn.LayerNorm(HD)

    def forward(s, h, temb, tix): return s.n(h)


class TimeProj(nn.Module):
    def forward(s, ts): return torch.stack([torch.sin(ts * 3.0 * (i + 1)) for i in range(8)], -1)


class FakeT(nn.Module):
    def __init__(s):
        super().__init__(); torch.manual_seed(11)
        s.transformer_blocks = nn.ModuleList([Block() for _ in range(50)]); s.time_proj = TimeProj(); s.time_embedder = nn.Linear(8, 8)
        s.proj_in, s.audio_proj_in, s.context_embedder = nn.Linear(96, HD), nn.Linear(32, HD), nn.Linear(CT, HD)
        s.token_refiner = nn.Identity(); s.norm_out = NormOut(); s.proj_out = nn.Linear(HD, 96)

    def rope(s, pos): return pos


def make_rig():
    import h3rig as H3
    T = FakeT(); T.requires_grad_(False)
    names, lora = [], []
    for b in range(50):
        for kd in ('to_q', 'to_k', 'to_v', 'to_out.0'): names.append('%d.attn.%s' % (b, kd))
    names = sorted(names)
    for k in names:
        b, sub = k.split('.', 1); m = T.transformer_blocks[int(b)].get_submodule(sub); m.A.requires_grad_(True); m.B.requires_grad_(True); lora += [m.A, m.B]
    S = NTXT + NA + NL * P; ti = torch.arange(NTXT); ai = torch.arange(NTXT, NTXT + NA); vi = torch.arange(NTXT + NA, S)
    tags = torch.zeros(S, dtype=torch.long); tags[ai] = 2; tags[vi] = 1
    rig = types.SimpleNamespace(T=T, dev=torch.device('cpu'), HD=HD, S=S, vs=NTXT + NA, vi=vi, ai=ai, ti=ti, na_rows=NA, anchor=None,
                                lay=dict(position_ids=torch.zeros(S, 3), token_tags=tags, video_indices=vi, audio_indices=ai, text_indices=ti),
                                prm=torch.randn(1, NTXT, CT, generator=torch.Generator().manual_seed(3)))
    rig.draw = lambda gen: H3.Rig.draw(rig, gen); rig.audio_sigma = lambda s: H3.Rig.audio_sigma(rig, s); rig.noised = lambda x0, eps, s: H3.Rig.noised(rig, x0, eps, s)

    class R3M(nn.Module):
        def __init__(s): super().__init__(); s.rig = [rig]; s.typ = nn.Parameter(torch.zeros(HD), requires_grad=False)
    R3 = R3M(); model = types.SimpleNamespace(R=R3, sp=None, inj=None, rig=rig)
    import clean_fm_target as CFT
    E = dict(model=model, rig=rig, TS=types.SimpleNamespace(CFT=CFT), names=names, lora=lora, HD=HD, dev=torch.device('cpu'), world=1, rank=0)
    return rig, R3, E


class FakePlan:
    """synthetic stand-in for pa_plan (shapes and loss side only; NOT session 9's Read)"""
    __file__ = 'synthetic'

    @staticmethod
    def plan_target(prefix_rows, future_rows):
        f = torch.as_tensor(future_rows).float().view(NFU, P, 96); pr = torch.as_tensor(prefix_rows).float()
        p = torch.stack([f[..., :32].mean(-1), f[..., 32:64].mean(-1), (f[..., 64:] - pr.view(NC, P, 96)[-1:, :, 64:]).abs().mean(-1)], -1)
        return p, torch.sigmoid(f.mean(-1))


class FakePlanV2:
    """synthetic stand-in for pa_plan v2: plan_target(x) from a cache keyed by x['id'] (here: a seeded function of the id); NOT session 9's reader"""
    __file__ = 'synthetic_v2'; VERSION = 'fake_v2'

    @staticmethod
    def plan_target(x):
        import hashlib as _h
        g = torch.Generator().manual_seed(int(_h.sha256(str(x['id']).encode()).hexdigest()[:8], 16))
        return torch.randn(NFU, P, 3, generator=g), torch.rand(NFU, P, generator=g)


class FakePlanCP5:
    """synthetic stand-in for a 5-channel pa_plan v2 (plan_target(x) by id, its own plan_distance); NOT session 9's module"""
    __file__ = 'synthetic_cp5'; VERSION = 'fake_cp5'; CP = 5

    @staticmethod
    def plan_target(x):
        import hashlib as _h
        g = torch.Generator().manual_seed(int(_h.sha256(('cp5' + str(x['id'])).encode()).hexdigest()[:8], 16))
        return torch.randn(NFU, P, 5, generator=g), torch.rand(NFU, P, generator=g)

    @staticmethod
    def plan_distance(a, b, w):
        e = (a.float() - b.float()).square(); w = w.detach().float()
        return (w * e[..., :4].sum(-1) + e[..., 4]).sum() / (4.0 * w + 1.0).sum()

    @staticmethod
    def fake_target(i):
        g = torch.Generator().manual_seed(len(str(i)) + 77)
        return 0.5 * torch.randn(NFU, P, 5, generator=g), torch.rand(NFU, P, generator=g)


def sample_x(seed, prm, fut=None):
    """mix21_data.load_sample's layout: future rows ONLY inside x['loss'] (LossSide)"""
    import mix21_data as MD
    g = torch.Generator().manual_seed(seed); pre = torch.randn(NC * P, 96, generator=g); f = torch.randn(NFU * P, 96, generator=g) if fut is None else fut
    return dict(id='m21_nv_%012x' % seed, domain='nv', source_id='s', group_id='g', prefix_rows=pre, prm=prm[0].clone(), tags=torch.zeros(NTXT, dtype=torch.long),
                state=None, clip_fps=30.0, stride=1, source_fps=30.0, draw={}, txt_drop=False, loss=MD.LossSide(f))


def draw_of(x, step, sig, aux, fm=77):
    return dict(step=step, rank=0, epoch=0, id=x['id'], domain='nv', sig=sig, fm_seed=fm, txt_drop=False, mirror_seed=1, perm_seed=2, aux_seed=aux)


def gnz(params):
    return sum(1 for p in params if p.grad is not None and bool((p.grad != 0).any()))


def selftest():
    R = []; info = {}

    def case(name, fn):
        try:
            ok, det = fn()
        except Exception as e:
            ok, det = False, 'EXC %s: %s | %s' % (type(e).__name__, e, traceback.format_exc()[-600:].replace('\n', ' / '))
        R.append((name, bool(ok))); print('%s %-70s %s' % ('ok' if ok else 'FAIL', name, str(det)[:700]), flush=True)

    case('assertions_live', lambda: (__debug__ and sys.flags.optimize == 0 and not os.environ.get('PYTHONOPTIMIZE'), dict(debug=__debug__, opt=sys.flags.optimize)))
    import h3rig as H3, arm_fm as AF
    case('sigma_grid_equals_h3rig', lambda: (AJ.sigma_grid(30) == H3.sigma_grid(30) and AJ.sigma_grid(8) == H3.sigma_grid(8), AJ.sigma_grid(30)[:3]))

    def addexact():
        h = torch.tensor([1.5, -0.0, 0.0, 2.0], dtype=torch.bfloat16, requires_grad=True); d = torch.zeros(4, dtype=torch.bfloat16, requires_grad=True)
        o = AJ.AddExact.apply(h, d); same = o.view(torch.int16).tolist() == h.detach().view(torch.int16).tolist()
        (o * torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)).sum().backward()
        g_ok = d.grad.tolist() == [1.0, 2.0, 3.0, 4.0] and h.grad.tolist() == [1.0, 2.0, 3.0, 4.0]
        d2 = torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=torch.bfloat16); o2 = AJ.AddExact.apply(h.detach(), d2)
        return same and g_ok and torch.equal(o2, h.detach() + d2), dict(bitwise_incl_neg0=same, grad_plain_add=g_ok)
    case('addexact_bitwise_forward_plain_add_backward', addexact)

    torch.manual_seed(0); rig, R3, E = make_rig(); codec = AJ.ReadCodec(FakePlan())
    st = AJ.PlanStream(HD, d=32, heads=4, ntxt=CT)

    def groups():
        gr = st.groups(); wz = all(bool((st.st[j].w_out.weight == 0).all()) and bool((st.st[j].w_out.bias == 0).all()) for j in range(len(st.st)) if st.st[j].has_write)
        nw = sum(1 for s_ in st.st if s_.has_write)
        return wz and nw == len(AJ.WRITE_AT) and len(st.st) == len(AJ.READ_AT) and st.read_at == AJ.READ_AT, dict(groups=len(gr), writes=nw, w_out_zero=wz)
    case('stream_groups_cover_params_wout_zero', groups)

    g = torch.Generator().manual_seed(5); x0 = torch.randn(NL * P, 96, generator=g); eps = torch.randn(NL * P, 96, generator=g)
    vid = rig.noised(x0, eps, 0.6); aud = torch.randn(NA, 32, generator=g); pin = torch.randn(NFU, P, 3, generator=g)
    cond = AJ.cond_inputs(x0[:NC * P], rig.prm)

    def cond_ok():
        tok, tx = cond; i = 37
        want = torch.cat([x0[l * P + i] for l in range(NC)]); return torch.equal(tok[i], want) and tuple(tok.shape) == (P, NC * 96) and torch.allclose(tx, rig.prm[0].mean(0)), tuple(tok.shape)
    case('cond_inputs_token_context_rows_and_mean_prompt', cond_ok)

    def init_bitwise():
        out = {}
        for grad in (False, True):
            o_fm, _ = AF.render_forward(R3, vid, aud, 0.6, rig.audio_sigma(0.6), (), grad=grad)
            o_j, vp, s_ = AJ.joint_forward(R3, vid, aud, 0.6, rig.audio_sigma(0.6), pin, 0.4, st, cond, grad)
            out[grad] = (torch.equal(o_fm, o_j), o_fm.detach().numpy().tobytes() == o_j.detach().numpy().tobytes(), max(s_['write_norm']), tuple(vp.shape))
        return all(v[0] and v[1] and v[2] == 0.0 for v in out.values()), out
    case('step0_video_output_equals_render_forward_bitwise_grad_on_off', init_bitwise)

    params = dict(st.groups()); lora = E['lora']

    def grads_init():
        for p_ in list(st.parameters()) + lora: p_.grad = None
        vv = vid.clone().requires_grad_(True); pp = pin.clone().requires_grad_(True)
        o, vp, _ = AJ.joint_forward(R3, vv, aud, 0.6, rig.audio_sigma(0.6), pp, 0.4, st, cond, True)
        Lv = (o[NC * P:] * torch.randn(o[NC * P:].shape, generator=torch.Generator().manual_seed(9))).sum()
        gv = torch.autograd.grad(Lv, list(st.parameters()) + [pp], allow_unused=True, retain_graph=True)
        names_ = [n for n, _ in st.named_parameters()] + ['plan_in']; nzv = {n for n, t in zip(names_, gv) if t is not None and bool((t != 0).any())}
        only_wout = nzv and all('.w_out.' in n for n in nzv)
        Lp = (vp * torch.randn(vp.shape, generator=torch.Generator().manual_seed(10))).sum()
        gp = torch.autograd.grad(Lp, [vv] + lora + params['read0'] + params['mix2'] + params['embed'] + params['head'], allow_unused=True)
        vid_g = gp[0] is not None and bool((gp[0][NC * P:] != 0).any()); lora_g = sum(1 for t in gp[1:1 + len(lora)] if t is not None and bool((t != 0).any()))
        rest = all(t is not None and bool((t != 0).any()) for t in gp[1 + len(lora):] if t is not None)
        return bool(only_wout) and vid_g and lora_g > 0 and rest, dict(video_loss_nonzero=sorted(nzv)[:6], n=len(nzv), plan_to_video_rows=vid_g, plan_to_lora_tensors=lora_g)
    case('step0_video_loss_reaches_only_wout_plan_loss_reaches_video_and_lora', grads_init)

    st_open = AJ.PlanStream(HD, d=32, heads=4, ntxt=CT)
    with torch.no_grad():
        for s_ in st_open.st:
            if s_.has_write: s_.w_out.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(21)); s_.w_out.bias.normal_(0, 0.05, generator=torch.Generator().manual_seed(22))
    pin2 = torch.randn(NFU, P, 3, generator=torch.Generator().manual_seed(31)); vid2 = rig.noised(x0, torch.randn(NL * P, 96, generator=torch.Generator().manual_seed(32)), 0.6)
    sa6 = rig.audio_sigma(0.6)

    def two_way():
        oa, va, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False); ob, vb, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin2, 0.4, st_open, cond, False)
        oc, vc, _ = AJ.joint_forward(R3, vid2, aud, 0.6, sa6, pin, 0.4, st_open, cond, False)
        p2v = float((oa[NC * P:] - ob[NC * P:]).norm() / oa[NC * P:].norm()); pre = torch.equal(oa[:NC * P], ob[:NC * P])
        v2p = float((va - vc).norm() / va.norm())
        pp = pin.clone().requires_grad_(True); o, _, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pp, 0.4, st_open, cond, True)
        gpl = torch.autograd.grad(o[NC * P:].square().mean(), pp)[0]
        vv = vid.clone().requires_grad_(True); _, vp, _ = AJ.joint_forward(R3, vv, aud, 0.6, sa6, pin, 0.4, st_open, cond, True)
        gvi = torch.autograd.grad(vp.square().mean(), vv)[0]
        info['two_way'] = dict(plan_to_video_rel=p2v, video_to_plan_rel=v2p, d_video_d_plan=float(gpl.norm()), d_plan_d_video=float(gvi[NC * P:].norm()))
        return p2v > 0 and v2p > 0 and float(gpl.norm()) > 0 and float(gvi[NC * P:].norm()) > 0, dict(info['two_way'], prefix_rows_output_also_depend=not pre)
    case('opened_write_both_directions_by_intervention_and_gradient', two_way)

    def modes():
        o_fm, _ = AF.render_forward(R3, vid, aud, 0.6, sa6, (), grad=False)
        oc, _, scut = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'cut')
        oj, vj, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False)
        _, vn1, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'noread'); _, vn2, _ = AJ.joint_forward(R3, vid2, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'noread')
        o0, v0, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'shift:0')
        o1, _, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'shift:1'); om, _, _ = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'shift:-3')
        _, _, scap = AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'capture')
        rel = lambda a, b: float((a[NC * P:] - b[NC * P:]).norm() / b[NC * P:].norm())
        c = dict(cut_eq_fm=torch.equal(oc, o_fm), cut_writes_0=max(scut['write_norm']) == 0.0, noread_indep_of_video=torch.equal(vn1, vn2), noread_differs=not torch.equal(vn1, vj),
                 shift0_eq_joint=torch.equal(o0, oj) and torch.equal(v0, vj), shift1_rel=rel(o1, oj), shiftm3_rel=rel(om, oj), capture_taps=sorted(scap['captured']))
        try: AJ.joint_forward(R3, vid, aud, 0.6, sa6, pin, 0.4, st_open, cond, False, 'bogus'); c['bad_mode_refused'] = False
        except AJ.Refused: c['bad_mode_refused'] = True
        return all(v is True for k, v in c.items() if isinstance(v, bool)) and c['shift1_rel'] > 0 and c['shiftm3_rel'] > 0 and c['capture_taps'] == list(AJ.READ_AT), c
    case('modes_cut_noread_shift_capture', modes)

    def tau_rule():
        draws = [AJ.tau_draw(a, 0.37) for a in range(4000)]; fr = {n: sum(1 for _, b in draws if b == n) / len(draws) for n, _ in AJ.TAU_MIX}
        det = AJ.tau_draw(123, 0.37) == AJ.tau_draw(123, 0.37); sync_ok = all(t == 0.37 for t, b in draws if b == 'sync'); one_ok = all(t == 1.0 for t, b in draws if b == 'one')
        never_below = all(AJ.tau_draw(a, sg)[0] >= sg for a in range(500) for sg in (0.02, 0.37, 0.9, 1.0)); s1 = all(AJ.tau_draw(a, 1.0)[0] == 1.0 for a in range(500))
        close = all(abs(fr[n] - p) < 0.03 for n, p in AJ.TAU_MIX) and [n for n, _ in AJ.TAU_MIX] == ['sync', 'one']
        return det and sync_ok and one_ok and never_below and s1 and close, dict(freq={k: round(v, 3) for k, v in fr.items()}, tau_never_below_sigma=never_below, sigma1_gives_tau1=s1)
    case('tau_mixture_deterministic_and_as_declared', tau_rule)

    def noise_rules():
        a, b, c = AJ.plan_noise('piqv_0001_w1', 'cpu'), AJ.plan_noise('piqv_0001_w1', 'cpu'), AJ.plan_noise('piqv_0001_w2', 'cpu')
        g1 = torch.Generator().manual_seed(77); e1, n1 = rig.draw(g1); _ = AJ.plan_noise('k', 'cpu'); g2 = torch.Generator().manual_seed(77); e2, n2 = rig.draw(g2)
        t1, t2 = AJ.train_plan_noise(5, 'cpu'), AJ.train_plan_noise(6, 'cpu')
        gx = torch.Generator(); gx.manual_seed(AJ.u32('mix21/plan_noise_v1', 'piqv_0001_w1')); ref = torch.randn(NFU, P, 3, generator=gx)
        return torch.equal(a, b) and not torch.equal(a, c) and torch.equal(e1, e2) and torch.equal(n1, n2) and not torch.equal(t1, t2) and torch.equal(a, ref), 'shape %s' % (tuple(a.shape),)
    case('plan_noise_keyed_separate_from_video_draw', noise_rules)

    def sampler():
        x0c = x0[:NC * P].clone(); calls = []
        def spy(F):
            def G(x, audio, s, sa, p, t): calls.append((s, t, x[NC * P:].clone(), p.clone())); return F(x, audio, s, sa, p, t)
            return G
        F = AJ.make_F(R3, st_open, cond); res = {}
        for sch in ('sync', ('serial', 30, 30), 'video_only'):
            calls.clear(); g_ = torch.Generator().manual_seed(4242); S = AJ.JointSampler(rig, x0c, g_, 'piqv_0007_w1', 30, sch); xo, po = S.run(spy(F))
            g3 = torch.Generator().manual_seed(4242); e3, _ = rig.draw(g3)
            r = dict(forwards=S.forwards, first=S.first, eps_paired=torch.equal(S.eps, e3), ctx_restored=torch.equal(xo[:NC * P], x0c))
            if sch == 'sync':
                r['plan_moves_every_step'] = all(not torch.equal(calls[i][3], calls[i + 1][3]) for i in range(29)); r['video_moves_every_step'] = all(not torch.equal(calls[i][2], calls[i + 1][2]) for i in range(29))
                r['tau_eq_sigma'] = all(c_[0] == c_[1] for c_ in calls)
            elif sch == 'video_only': r['plan_never_moves'] = all(torch.equal(c_[3], S.eps_p) for c_ in calls) and all(c_[1] == 1.0 for c_ in calls)
            else:
                r['video_fixed_during_plan_phase'] = all(torch.equal(calls[i][2], S.eps[NC * P:]) and calls[i][0] == 1.0 for i in range(30))
                r['plan_held_tau0_video_phase'] = all(torch.equal(calls[i][3], calls[30][3]) and calls[i][1] == 0.0 for i in range(30, 60))
            res[str(sch)] = r
        ok = res['sync']['forwards'] == 30 and res["('serial', 30, 30)"]['forwards'] == 60 and res['video_only']['forwards'] == 30
        ok = ok and all(v['first']['video_future_is_eps'] and v['first']['plan_is_eps'] and v['eps_paired'] and v['ctx_restored'] for v in res.values())
        ok = ok and all(v is True for r_ in res.values() for k, v in r_.items() if isinstance(v, bool))
        return ok, {k: {kk: vv for kk, vv in v.items() if kk != 'first'} for k, v in res.items()}
    case('sampler_sync_serial_videoonly_paired_noise_sigma1_inputs_are_noise', sampler)

    arm = None

    def arm_build():
        nonlocal arm
        try: AJ.Arm(E, codec=codec); refused = False
        except AJ.Refused: refused = True
        arm = AJ.Arm(E, codec=codec, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT), allow_synthetic=True)
        pg = arm.param_groups(); ids = [id(p) for g_ in pg for p in g_['params']]
        return refused and len(ids) == len(set(ids)) and [g_['clip_group'] for g_ in pg] == ['lora', 'joint'] and arm.inference_noop is False and arm.tap_blocks == (), \
            dict(synthetic_refused=refused, groups=[(g_['name'], len(g_['params']), g_['lr']) for g_ in pg])
    case('arm_builds_groups_frozen_check_synthetic_codec_refused', arm_build)

    xs = sample_x(101, rig.prm)

    def arm_losses():
        d1 = draw_of(xs, 3, 0.6, aux=11); r1 = arm.step_loss(xs, d1)                                                  # ADD1 form
        arm.extra_rows(xs, d1); g_ = torch.Generator(); g_.manual_seed(77); b = E['TS'].CFT.fm_batch(rig, xs['prefix_rows'], xs['loss']._f, g_, 0.6, torch)
        o, aux_ = arm.forward(None, b['video'], b['aud'], b['sig'], b['sa'], None, True); r2 = arm.step_loss(xs, d1, o, aux_, {})       # ADD2 form
        o_fm, _ = AF.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=False)
        same = float(r1['loss']) == float(r2['loss']) and r1['fm'] == float(AJ.fm_loss(o_fm, b)) and torch.equal(r1['pred'], r2['pred']) and tuple(r1['pred'].shape) == (NFU * P, 96)
        tau, _ = AJ.tau_draw(11, 0.6); roles = sorted(set(xs['loss'].accessed))
        r2['loss'].backward(); gl = gnz(E['lora']); gw = gnz([p for k, v in arm.stream.groups().items() if k.startswith('wout') for p in v]); gr = gnz(arm.stream.groups()['read0'])
        for p_ in list(arm.stream.parameters()) + E['lora']: p_.grad = None
        return same and gl > 0 and gw > 0 and gr > 0 and roles == ['fm_target', 'loss'] and not r1['pred'].requires_grad, \
            dict(loss=round(float(r1['loss']), 5), fm=round(r1['fm'], 5), plan=round(r1['extra']['plan'], 5), tau=tau, lora_grad_tensors=gl, wout_grad=gw, read0_grad=gr, loss_side_roles=roles, logs=r1['logs'])
    case('arm_add1_and_add2_paths_equal_fm_is_fm_arms_loss', arm_losses)

    def arm_tau1_and_refusals():
        aux1 = next(a for a in range(500) if AJ.tau_draw(a, 0.6)[1] == 'one'); d = draw_of(xs, 4, 0.6, aux=aux1); arm.extra_rows(xs, d)
        t1 = torch.equal(arm._pend['p_tau'], AJ.train_plan_noise(aux1, 'cpu')); arm._pend = None
        c = dict(tau1_plan_input_is_noise=t1)
        def refused(f):
            try: f(); return False
            except AJ.Refused: return True
        c['forward_before_extra_rows'] = refused(lambda: arm.forward(None, None, None, 0.6, 0.5, None, True))
        dd = dict(draw_of(xs, 5, 0.6, aux=12)); dd.pop('aux_seed'); c['draw_without_aux_seed'] = refused(lambda: arm.extra_rows(xs, dd))
        d2 = draw_of(xs, 6, 0.6, aux=13); arm.extra_rows(xs, d2); g_ = torch.Generator(); g_.manual_seed(999); b = E['TS'].CFT.fm_batch(rig, xs['prefix_rows'], xs['loss']._f, g_, 0.6, torch)
        o, a_ = arm.forward(None, b['video'], b['aud'], b['sig'], b['sa'], None, False); c['other_video_than_draw'] = refused(lambda: arm.step_loss(xs, d2, o, a_, {})); arm._pend = None
        d3 = draw_of(xs, 7, 0.6, aux=14); arm.extra_rows(xs, d3); o, a_ = arm.forward(None, b['video'], b['aud'], b['sig'], b['sa'], None, False)
        c['wrong_step_key'] = refused(lambda: arm.step_loss(xs, draw_of(xs, 8, 0.6, aux=14), o, a_, {})); arm._pend = None
        xb = dict(xs, prm=xs['prm'] + 1.0); c['prompt_not_set_on_rig'] = refused(lambda: arm.extra_rows(xb, draw_of(xb, 9, 0.6, aux=15)))
        d1 = draw_of(xs, 10, 1.0, aux=16); r = arm.step_loss(xs, d1); c['sigma1_step_runs'] = math.isfinite(float(r['loss']))
        xn = {k: v for k, v in xs.items() if k != 'loss'}; c['no_loss_side_object'] = refused(lambda: arm.extra_rows(xn, draw_of(xn, 11, 0.6, aux=17)))
        return all(c.values()), c
    case('arm_tau1_input_is_noise_and_refusals', arm_tau1_and_refusals)

    def sigma1_future_invariance():
        f2 = torch.randn(NFU * P, 96, generator=torch.Generator().manual_seed(555)); xa = sample_x(303, rig.prm); xb = sample_x(303, rig.prm, fut=f2)
        same_pre = torch.equal(xa['prefix_rows'], xb['prefix_rows']) and not torch.equal(xa['loss']._f, xb['loss']._f)
        ra = arm.step_loss(xa, draw_of(xa, 12, 1.0, aux=21)); rb = arm.step_loss(xb, draw_of(xb, 12, 1.0, aux=21))
        inv = torch.equal(ra['pred'], rb['pred']) and torch.equal(ra['pred_plan'], rb['pred_plan']); tau1 = ra['logs']['tau'] == 1.0 and ra['logs']['tau_is_one'] == 1.0
        return same_pre and inv and tau1 and float(ra['loss']) != float(rb['loss']), dict(same_prefix_other_future=same_pre, pred_and_plan_pred_equal=inv, tau1_logged=tau1, tau=ra['logs']['tau'],
                                                                             tau_is_one=ra['logs']['tau_is_one'], loss_a=round(float(ra['loss']), 5), loss_b=round(float(rb['loss']), 5))
    case('sigma1_tau1_prediction_independent_of_future_rows', sigma1_future_invariance)

    def plan_v2_cache_api():
        cod2 = AJ.ReadCodec(FakePlanV2()); arm2 = AJ.Arm(E, codec=cod2, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT), allow_synthetic=True)
        xv = sample_x(404, rig.prm); d_ = draw_of(xv, 13, 0.6, aux=31); arm2.extra_rows(xv, d_); p_used = arm2._pend['p0'].clone(); arm2._pend = None
        want, ww = FakePlanV2.plan_target(xv); xv2 = sample_x(404, rig.prm); r = arm2.step_loss(xv2, draw_of(xv2, 13, 0.6, aux=31))
        roles_v2 = sorted(set(xv2['loss'].accessed)); xs1 = sample_x(405, rig.prm); arm.step_loss(xs1, draw_of(xs1, 14, 0.6, aux=32)); roles_v1 = sorted(set(xs1['loss'].accessed))
        ok = torch.equal(p_used, want) and math.isfinite(float(r['loss'])) and roles_v2 == ['fm_target'] and roles_v1 == ['fm_target', 'loss']
        return ok, dict(v2_target_is_cache_by_id=torch.equal(p_used, want), v2_loss_side_roles=roles_v2, v1_loss_side_roles=roles_v1, loss=round(float(r['loss']), 5))
    case('plan_target_v2_cache_by_id_and_v1_rows_paths', plan_v2_cache_api)

    def plan_cp5():
        c5 = AJ.ReadCodec(FakePlanCP5())
        try: AJ.Arm(E, codec=c5, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT), allow_synthetic=True); mism = False
        except AJ.Refused: mism = True
        a5 = AJ.Arm(E, codec=c5, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT, cp=5), allow_synthetic=True)
        xv = sample_x(505, rig.prm); r = a5.step_loss(xv, draw_of(xv, 15, 0.6, aux=41)); sd = a5.state_dict()
        a6 = AJ.Arm(E, codec=c5, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT, cp=5, seed=7), allow_synthetic=True); a6.load_state_dict(sd)
        n5 = AJ.plan_noise('k', 'cpu', 5); t5 = AJ.train_plan_noise(3, 'cpu', 5)
        ok = mism and math.isfinite(float(r['loss'])) and tuple(r['pred_plan'].shape) == (NFU, P, 5) and sd['cp'] == 5 and a6.digest() == a5.digest() \
            and tuple(n5.shape) == (NFU, P, 5) and tuple(t5.shape) == (NFU, P, 5) and c5.spec()['shape'] == (NFU, P, 5)
        return ok, dict(stream_cp_mismatch_refused=mism, pred_plan=tuple(r['pred_plan'].shape), state_cp=sd['cp'], round_trip=a6.digest() == a5.digest(), loss=round(float(r['loss']), 5))
    case('plan_channels_from_pa_plan_CP_5', plan_cp5)

    def plan_fake_mode():
        cf = AJ.ReadCodec(FakePlanCP5(), fake=True)
        try: AJ.Arm(E, codec=cf, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT, cp=5), allow_synthetic=True); refused = False
        except AJ.Refused: refused = True
        af = AJ.Arm(E, codec=cf, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT, cp=5), allow_synthetic=True, allow_fake=True)
        xv = sample_x(606, rig.prm); d_ = draw_of(xv, 16, 0.6, aux=51); af.extra_rows(xv, d_); used = af._pend['p0'].clone(); af._pend = None
        want, _ = FakePlanCP5.fake_target(xv['id']); real_t, _ = FakePlanCP5.plan_target(xv)
        try: AJ.ReadCodec(FakePlanV2(), fake=True); nofake = False
        except AJ.Refused: nofake = True
        spec_differs = cf.spec() != AJ.ReadCodec(FakePlanCP5()).spec()
        ok = refused and torch.equal(used, want) and not torch.equal(used, real_t) and nofake and spec_differs
        return ok, dict(training_refused_without_allow_fake=refused, target_is_fake_target=torch.equal(used, want), module_without_fake_refused=nofake, spec_marks_fake=spec_differs)
    case('plan_fake_target_mode_for_checks_only', plan_fake_mode)

    def eval_build_path():
        import types as _t
        calls = []; rig2, R32, E2 = make_rig()
        fake = _t.ModuleType('arm_fm_v2')
        def build_E(world=1, rank=0, main_self=None, extra_mods=None):
            calls.append(dict(main_self=main_self, extra_mods=dict(extra_mods or {}))); return E2, dict(fake_meta=True)
        fake.build_E = build_E; old = sys.modules.get('arm_fm_v2'); sys.modules['arm_fm_v2'] = fake
        try:
            st = arm.state_dict(); H = dict(arm='joint', step=2500, arm_state=st, lora=st['lora'])
            def refused(f):
                try: f(); return False
                except AJ.Refused: return True
            no_main = refused(lambda: AJ.build_sampler(H, 'cpu', codec=codec, set_empty_prompt=False))
            w = AJ.build_sampler(H, 'cpu', codec=codec, main_self='srcfield/x/caller.py', extra_mods={'mix21_eval_api_r4': 'srcfield/handoff/mix21/mix21_eval_api_r4.py'}, set_empty_prompt=False)
            fwd = calls and calls[-1]['main_self'] == 'srcfield/x/caller.py' and calls[-1]['extra_mods'].get('arm_joint') == AJ.SELF and 'mix21_eval_api_r4' in calls[-1]['extra_mods']
            lora_put = all(torch.equal(E2['lora'][2 * q].detach(), st['lora'][k]['A']) and torch.equal(E2['lora'][2 * q + 1].detach(), st['lora'][k]['B']) for q, k in enumerate(E2['names']))
            bad_lora = {k: dict(A=v['A'] + 1.0, B=v['B']) for k, v in st['lora'].items()}
            mism = refused(lambda: AJ.build_sampler(dict(H, lora=bad_lora), 'cpu', base=dict(rig=rig2, R3=R32, names=E2['names'], lora=E2['lora']), codec=codec))
            stream_ok = all(torch.equal(x_, y_) for x_, y_ in zip(w.stream.state_dict().values(), arm.stream.state_dict().values())) and w.build_meta == dict(fake_meta=True)
        finally:
            if old is None: sys.modules.pop('arm_fm_v2', None)
            else: sys.modules['arm_fm_v2'] = old
        return no_main and bool(fwd) and lora_put and mism and stream_ok, dict(base_none_without_main_self_refused=no_main, main_self_and_extra_mods_forwarded=bool(fwd), lora_from_arm_state=lora_put,
                                                                               handoff_lora_mismatch_refused=mism, plan_stream_loaded=stream_ok)
    case('eval_build_sampler_forwards_main_self_extra_mods_api_handoff', eval_build_path)

    def state_rt():
        sd = arm.state_dict(); rig2, R32, E2 = make_rig(); arm2 = AJ.Arm(E2, codec=codec, stream=AJ.PlanStream(HD, d=32, heads=4, ntxt=CT, seed=99), allow_synthetic=True)
        before = arm2.digest(); arm2.load_state_dict(sd); after = arm2.digest()
        bad = dict(sd, version='x');
        try: arm2.load_state_dict(bad); r1 = False
        except AJ.Refused: r1 = True
        bad2 = dict(sd, write_at=[8]);
        try: arm2.load_state_dict(bad2); r2 = False
        except AJ.Refused: r2 = True
        return before != after and after == arm.digest() and r1 and r2, dict(digest=after[:16], refuse_version=r1, refuse_layout=r2)
    case('arm_state_round_trip_and_refusals', state_rt)

    def handoff():
        td = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None); ck = os.path.join(td, 'ckpt_step2500.pt'); torch.save(dict(arm_state=arm.state_dict()), ck)
        import bidit as BD
        good = dict(arm='joint', step=2500, ckpt=ck, ckpt_sha256=BD.sha256_file(ck), base_model='MiniMax-H3', parent_sha256=AJ.PARENT_SHA, code_sha256='x', whitelist_sha256='y')
        res = {}
        for nm, d in (('good', good), ('step1250', dict(good, step=1250)), ('bool_step', dict(good, step=True)), ('sha', dict(good, ckpt_sha256='0' * 64)), ('missing', {k: v for k, v in good.items() if k != 'whitelist_sha256'})):
            p = os.path.join(td, nm + '.json'); json.dump(d, open(p, 'w'))
            try: AJ.load_handoff(p); res[nm] = 'accepted'
            except AJ.Refused: res[nm] = 'refused'
        base = dict(rig=rig, R3=R3, names=E['names'], lora=E['lora']); win = AJ.build_sampler(good, 'cpu', base=base, codec=codec)
        import numpy as np
        orig_decode = getattr(rig, 'decode', None); rig.decode = lambda x: torch.zeros(107, 384, 672, 3, dtype=torch.uint8)
        try:
            out = win.window(np.zeros((17, 384, 672, 3), np.uint8), xs['prefix_rows'], torch.Generator().manual_seed(1), 'piqv_0002_w1')
        finally:
            if orig_decode is None: del rig.decode
        ok_out = tuple(out['rows'].shape) == (NL * P, 96) and out['frames'].shape == (107, 384, 672, 3) and tuple(out['plan'].shape) == (NFU, P, 3) and out['forwards'] == 30 and out['first_call']['plan_is_eps']
        try: win.window(np.zeros((16, 384, 672, 3), np.uint8), xs['prefix_rows'], torch.Generator().manual_seed(1), 'k'); bad = False
        except AJ.Refused: bad = True
        return res == dict(good='accepted', step1250='refused', bool_step='refused', sha='refused', missing='refused') and ok_out and bad, dict(res, window_ok=ok_out, bad_frames_refused=bad)
    case('handoff_final_step_only_and_window_interface', handoff)

    def distance():
        a, b = torch.randn(NFU, P, 3), torch.randn(NFU, P, 3); w = torch.rand(NFU, P); d = AJ.plan_distance(a, b, w)
        num = 0.0; den = 0.0
        for k in range(0, NFU, 13):
            for i in range(0, P, 50):
                num += float(w[k, i] * ((a[k, i, 0] - b[k, i, 0]) ** 2 + (a[k, i, 1] - b[k, i, 1]) ** 2) + (a[k, i, 2] - b[k, i, 2]) ** 2); den += float(2 * w[k, i] + 1)
        sub = AJ.plan_distance(a[::13, ::50], b[::13, ::50], w[::13, ::50])
        return abs(float(sub) - num / den) < 1e-5 and float(AJ.plan_distance(a, a, w)) == 0.0 and float(d) > 0, dict(sub=float(sub), ref=num / den)
    case('plan_distance_is_interface_formula', distance)

    def ast_device_guard():
        src = open(AJ.__file__).read(); tree = ast.parse(src); FACT = {'zeros', 'ones', 'randn', 'rand', 'full', 'arange', 'tensor', 'empty', 'linspace', 'randperm', 'randint'}
        CPU_OK = {'sigma_grid', 'tau_draw', 'semb', '_shift_index', 'token_centres', 'joint_forward', 'Stage', '__init__'}
        parents = {}
        for node in ast.walk(tree):
            for ch in ast.iter_child_nodes(node): parents[ch] = node
        def enclosing(n):
            while n in parents:
                n = parents[n]
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)): return n.name
            return None
        bad = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'torch' and node.func.attr in FACT:
                has_dev = any(k.arg == 'device' for k in node.keywords); par = parents.get(node)
                placed = isinstance(par, ast.Attribute) and par.attr in ('to', 'cuda')
                if not (has_dev or placed or enclosing(node) in CPU_OK): bad.append((node.lineno, enclosing(node), node.func.attr))
        jf = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'joint_forward'][0]
        jf_cpu = [(n.lineno, n.func.attr) for n in ast.walk(jf) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch'
                  and n.func.attr in FACT and not any(k.arg == 'device' for k in n.keywords) and not (isinstance(parents.get(n), ast.Attribute) and parents[n].attr in ('to', 'cuda'))]
        return not bad and len(jf_cpu) == 1, dict(unplaced=bad, joint_forward_cpu_factories=jf_cpu, note='the one CPU factory in joint_forward is render_forward\'s rt (CPU by design, indexed by rig.vi)')
    case('ast_device_guard', ast_device_guard)

    bad = [n for n, ok in R if not ok]
    print('ARM_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(R), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


if __name__ == '__main__':
    sys.exit(0 if selftest() else 3)

#!/usr/bin/env python3
"""mix21_z13/arm_z_selftest.py -- session 13 (2026-12-22): CPU self-test of arm_z.py (zcarry / zrebuild) on the SYNTHETIC 50-block rig of the frozen
arm_joint_selftest.py (real layout sizes, the real clean_fm_target.fm_batch, arm_fm.render_forward / check_lora / check_frozen unchanged), at the real
text width (one 5120-d prompt row, so session 9's C1 module and the formal empty prompt run as in the arm), a synthetic 6-channel plan codec (NOT
session 9's reader), and the REAL Z-net dimensions (NS 12, DZ 256, DR 256, DP 384). Drives the training path (step_loss, grad on), the no-grad
interventions and the production sampler. "Open copy" = W_out seeded non-zero (a declared control so that writes are active), never an effect.
Every case prints its diagnostics before the verdict; a failing case never stops the others.
  python3 arm_z_selftest.py      last line Z_SELFTEST_OK <n> checks (exit 0) / Z_SELFTEST_FAIL <k> of <n> (exit 3)"""
import os, sys, json, copy, traceback, hashlib

MJ = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/mix21_joint'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MJ)
import torch                                                                                              # noqa: E402
import arm_joint as AJ                                                                                    # noqa: E402
import arm_joint_selftest as AST                                                                          # noqa: E402  frozen synthetic rig
AST.CT, AST.NTXT = 5120, 1
sys.path.insert(0, HERE)
import arm_z as Z                                                                                         # noqa: E402

NC, NL, P, NFU = Z.NC, Z.NL, Z.P, Z.NFU
FU = slice(NC * P, None)


class FakePlanCP6:
    """synthetic stand-in for pa_plan v3's loss side: plan_target(x) by id (CP 6) and a weighted distance; NOT session 9's reader"""
    __file__ = 'synthetic_cp6'; VERSION = 'fake_cp6'; CP = 6

    @staticmethod
    def plan_target(x):
        g = torch.Generator().manual_seed(int(hashlib.sha256(('cp6' + str(x['id'])).encode()).hexdigest()[:8], 16))
        return torch.randn(NFU, P, 6, generator=g), torch.rand(NFU, P, generator=g)

    @staticmethod
    def plan_distance(a, b, w):
        e = (a.float() - b.float()).square(); w = w.detach().float()
        return (w * e[..., :5].sum(-1) + e[..., 5]).sum() / (5.0 * w + 1.0).sum()


def bv(t): return t.detach().contiguous().view(torch.int32) if t.dtype == torch.float32 else t.detach().contiguous().view(torch.int16)


def beq(a, b):
    if a is None or b is None: return a is None and b is None
    return tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and bool(torch.equal(bv(a), bv(b)))


def gn(ps): return float(sum(float(p.grad.double().square().sum()) for p in ps if p.grad is not None) ** 0.5)


def main():
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))); R = []

    def case(name, fn):
        try: ok, det = fn()
        except Exception as e: ok, det = False, 'EXC %s: %s | %s' % (type(e).__name__, e, traceback.format_exc()[-900:].replace('\n', ' / '))
        R.append((name, bool(ok))); print('%-4s %-66s %s' % ('ok' if ok else 'FAIL', name, json.dumps(det, default=str)[:1400]), flush=True)

    import mix21_data as MD, h3rig as H3
    case('assertions_live', lambda: (__debug__ and sys.flags.optimize == 0, dict(debug=__debug__)))
    torch.manual_seed(0); rig, R3, E = AST.make_rig(); codec = AJ.ReadCodec(FakePlanCP6())
    e0, t0 = MD.empty_prompt(); cap = torch.randn(1, 5120, generator=torch.Generator().manual_seed(17)).to(torch.bfloat16)
    arms = {n: Z.Arm(E, n, codec=codec, allow_synthetic=True) for n in Z.NAMES}; A, B = arms['zcarry'], arms['zrebuild']

    def mk(prm, drop, step=1, seed=31, aux=5, sig=0.6, fut=None):
        x = AST.sample_x(seed, prm[None], fut); x['txt_drop'] = drop
        dr = AST.draw_of(x, step, sig, aux); dr['txt_drop'] = drop; rig.prm = prm[None].clone(); return x, dr

    def aux_for(branch):
        for a in range(1000):
            if Z.tau_draw(a, 0.5)[1] == branch: return a
        raise RuntimeError('no aux seed for %s' % branch)
    AUX = dict(sync=aux_for('sync'), one=aux_for('one'))

    def open_copy(arm, seed=7, std=0.05):
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for m in arm.net.w_out: m.weight.copy_(std * torch.randn(m.weight.shape, generator=g)); m.bias.zero_()

    def closed(arm):
        with torch.no_grad():
            for m in arm.net.w_out: m.weight.zero_(); m.bias.zero_()

    # ---------------------------------------------------------------- constants, clocks, grid
    def c_clock():
        ok = all(Z.tf(k) == H3.tf(k) for k in range(NL)) and abs(sum(Z.dt_seconds(30.0)) - 90.0 / 30.0) < 1e-12 and Z.dt_seconds(30.0)[0] == 1.0 / 30.0
        sg = H3.sigma_grid(30); dev = max(abs(Z.next_sigma(sg[i]) - sg[i + 1]) for i in range(29))
        return ok and dev < 1e-6 and Z.next_sigma(sg[29]) == AJ.sig_of_u(Z.U_MIN2), dict(dt_k0=Z.dt_seconds(30.0)[0], grid_dev=dev, floor=Z.next_sigma(sg[29]))
    case('latent_clock_tf_eq_h3rig_dt_sum_and_next_sigma_eq_grid', c_clock)

    def c_pins():
        return Z._sha(os.path.join(MJ, 'arm_joint.py')) == Z.V1_SHA and Z._sha(os.path.join(Z.DW, Z.TN_REL)) == Z.TN_SHA and os.path.realpath(Z.TN.__file__) == os.path.realpath(os.path.join(Z.DW, Z.TN_REL)), dict(v1=Z.V1_SHA[:12], tn=Z.TN_SHA[:12])
    case('imports_pinned_frozen_joint_v1_and_c1_module', c_pins)

    # ---------------------------------------------------------------- parameters
    def c_params():
        net = Z.ZNet(5376); Z.TN.install(net); n = sum(p.numel() for p in net.parameters()); nl = 50 * 4 * 16 * (5376 + 7168)
        ckpt = 16 * (n + nl) + 4 * nl
        sda, sdb = A.net.state_dict(), B.net.state_dict(); same = list(sda) == list(sdb) and all(beq(sda[k], sdb[k]) for k in sda)
        return n <= 60_000_000 and same and A.n_params() == B.n_params(), dict(N_z_real=n, N_lora_real=nl, ckpt_bytes_real=ckpt, storage_need_per_save=20 * (n + nl) + (64 << 20),
                                                                               synthetic=A.n_params(), arms_identical=same, by_part={k: sum(p.numel() for n_, p in net.named_parameters() if n_.startswith(k)) for k in ('rd_', 'pe_', 'ro_', 'u_', 'p_', 'txt', 'w_', 'd_', 'slot0', 'k_emb', 'z_ln')})
    case('real_dims_param_count_le_60M_and_arms_identical', c_params)

    def c_groups():
        out = {}
        for n, a in arms.items():
            g = a.param_groups(); ids = [id(p) for gg in g for p in gg['params']]; tr = {id(p) for p in a.lora} | {id(p) for p in a.net.parameters()}
            out[n] = len(ids) == len(set(ids)) and set(ids) == tr and all(p.dtype == torch.float32 for gg in g for p in gg['params']) and [gg['clip_group'] for gg in g] == ['lora', 'z13']
            a.AF.check_frozen(a.model, a.rig, a.lora + list(a.net.parameters()))
        return all(out.values()), out
    case('param_groups_cover_trainables_once_float32_h3_frozen', c_groups)

    # ---------------------------------------------------------------- zero init == fm bitwise
    def c_zero():
        x, dr = mk(cap, False); out = {}
        for n, a in arms.items():
            pd = a.prepare(x, dr); b = pd['b']; Zw = torch.randn(NFU, Z.NS, Z.DZ, generator=torch.Generator().manual_seed(3))
            with torch.no_grad():
                o, vp, _, st = Z.z_forward(a.R3, b['video'], b['aud'], pd['sig'], b['sa'], pd['p_tau'], pd['tau'], a.net, pd['cond'], Zw, False, 'z')
                o_cut, _, _, _ = Z.z_forward(a.R3, b['video'], b['aud'], pd['sig'], b['sa'], pd['p_tau'], pd['tau'], a.net, pd['cond'], Zw, False, 'nowrite')
                o_fm, _ = a.AF.render_forward(a.R3, b['video'], b['aud'], pd['sig'], b['sa'], (), grad=False)
            out[n] = dict(eq_fm=beq(o, o_fm), eq_nowrite=beq(o_cut, o_fm), write_norm=st['write_norm'])
        return all(v['eq_fm'] and v['eq_nowrite'] and max(v['write_norm']) == 0.0 for v in out.values()), out
    case('step0_video_output_eq_render_forward_bitwise_both_arms', c_zero)

    # ---------------------------------------------------------------- training path: loss, gradient reach (closed init)
    def c_train():
        out = {}
        for n, a in arms.items():
            x, dr = mk(cap, False, step=3, aux=AUX['sync']); a.net.zero_grad(set_to_none=True)
            for p in a.lora: p.grad = None
            r = a.step_loss(x, dr); r['loss'].backward()
            ur = [p for p in a.net.u_read.parameters()]
            out[n] = dict(loss=float(r['loss']), finite=bool(torch.isfinite(r['loss'])), lora=gn(a.lora), w_out=gn(list(a.net.w_out.parameters())), u_read=gn(ur), u_read_none=all(p.grad is None for p in ur),
                          pe=gn([p for nn_, p in a.net.named_parameters() if nn_.startswith(('pe_', 'slot0', 'ro_'))]), p_head=gn(list(a.net.p_head.parameters())), d_head=gn(list(a.net.d_head.parameters())),
                          rd=gn(list(a.net.rd_k.parameters())), extra=r['extra'], sig2=r['logs']['sig2'], tau2=r['logs']['tau2'])
            for p in list(a.net.parameters()) + a.lora: p.grad = None
        ok = all(v['finite'] and v['lora'] > 0 and v['w_out'] > 0 and v['pe'] > 0 and v['p_head'] > 0 and v['d_head'] > 0 and v['rd'] > 0 for v in out.values())
        return ok and out['zcarry']['u_read'] > 0 and out['zrebuild']['u_read_none'], out
    case('step_loss_finite_and_gradient_reach_closed_init_u_read_only_zcarry', c_train)

    def c_refuse_add2():
        x, dr = mk(cap, False)
        try: A.step_loss(x, dr, fm_out=torch.zeros(1), aux={}); return False, 'not refused'
        except Z.Refused as e: return True, str(e)[:80]
    case('add2_split_call_refused', c_refuse_add2)

    # ---------------------------------------------------------------- open copy: Z-only path, no same-step shortcut
    def c_zpath():
        out = {}
        for n, a in arms.items():
            open_copy(a); x, dr = mk(cap, False, step=4, aux=AUX['sync']); pd = a.prepare(x, dr)
            u = a.unroll(pd, True); b = pd['b']
            FM2 = (u['o2'][FU] - ((b['x0'][FU] - u['X2'][FU].detach()) / pd['sig2'])).square().mean()
            g = torch.autograd.grad(FM2, list(a.net.u_read.parameters()), allow_unused=True)
            out[n] = Z.Arm.rel(u['o2'], u['o2'])['rel'] == 0.0 and dict(fm2_to_u_read=float(sum(float(t.square().sum()) for t in g if t is not None) ** 0.5), none=all(t is None for t in g))
            closed(a)
        return out['zcarry']['fm2_to_u_read'] > 0 and out['zrebuild']['none'], out
    case('open_copy_fm2_reaches_u_read_only_in_zcarry_Z_path', c_zpath)

    def c_shortcut():
        out = {}
        for n, a in arms.items():
            open_copy(a); x, dr = mk(cap, False, step=5, aux=AUX['sync']); pd = a.prepare(x, dr)
            with torch.no_grad():
                u0 = a.unroll(pd, False); sd = copy.deepcopy(a.net.state_dict()); g = torch.Generator().manual_seed(9)
                for nm, p in a.net.named_parameters():
                    if nm.startswith(('rd_', 'p_read', 'p_mix', 'p_head', 'p_hln', 'p_ht', 'u_read')): p.add_(0.3 * torch.randn(p.shape, generator=g))
                u1 = a.unroll(pd, False); a.net.load_state_dict(sd)
                for nm, p in a.net.named_parameters():
                    if nm.startswith('w_out'): p.add_(0.01 * torch.randn(p.shape, generator=g))
                u2 = a.unroll(pd, False); a.net.load_state_dict(sd)
            out[n] = dict(o1_same_under_read_perturb=beq(u1['o1'], u0['o1']), vp1_changed=not beq(u1['vp1'], u0['vp1']), o1_changed_by_wout=not beq(u2['o1'], u0['o1']),
                          o2_changed_under_read_perturb=not beq(u1['o2'], u0['o2']))
            closed(a)
        return all(v['o1_same_under_read_perturb'] and v['vp1_changed'] and v['o1_changed_by_wout'] and v['o2_changed_under_read_perturb'] for v in out.values()), out
    case('no_same_step_shortcut_reads_only_change_next_step_open_copy', c_shortcut)

    # ---------------------------------------------------------------- highest noise: replace future / PHI / weights independently
    def c_highnoise():
        out = {}
        for n, a in arms.items():
            for openw in (False, True):
                if openw: open_copy(a)
                for br in ('sync', 'one'):
                    x, dr = mk(cap, False, step=6, aux=AUX[br], sig=1.0); pd = a.prepare(x, dr)
                    with torch.no_grad():
                        u0 = a.unroll(pd, False)
                        fut = torch.randn(NFU * P, 96, generator=torch.Generator().manual_seed(44))
                        xf, drf = mk(cap, False, step=6, aux=AUX[br], sig=1.0, fut=fut); uf = a.unroll(a.prepare(xf, drf), False)
                        p_alt = torch.randn(NFU, P, 6, generator=torch.Generator().manual_seed(45)); w_alt = torch.rand(NFU, P, generator=torch.Generator().manual_seed(46))
                        up = a.unroll(a.prepare(x, dr, target=(p_alt, pd['w0'])), False); uw = a.unroll(a.prepare(x, dr, target=(pd['p0'], w_alt)), False)
                    res = {}
                    for tag, uu in (('future_rows', uf), ('phi_target', up), ('phi_weight', uw)):
                        res[tag] = dict(o1=beq(uu['o1'], u0['o1']), vp1=beq(uu['vp1'], u0['vp1']), o2=beq(uu['o2'], u0['o2']), vp2=beq(uu['vp2'], u0['vp2']))
                    out['%s|%s|%s' % (n, 'open' if openw else 'closed', br)] = dict(res, tau=pd['tau'], tau2=pd['tau2'], sig2=pd['sig2'])
                if openw: closed(a)
        ok = all(all(all(v2.values()) for k2, v2 in v.items() if k2 in ('future_rows', 'phi_target', 'phi_weight')) for v in out.values())
        return ok, out
    case('sigma1_two_step_video_plan_invariant_to_future_phi_weight_each', c_highnoise)

    # ---------------------------------------------------------------- targets / transitions
    def c_targets():
        x, dr = mk(cap, False, step=7, aux=AUX['sync'], sig=0.6); pd = A.prepare(x, dr); b = pd['b']
        with torch.no_grad(): u = A.unroll(pd, False)
        t1 = (b['x0'][FU] - b['video'][FU]) / pd['sig']; d = float((t1 - (b['x0'] - b['eps'])[FU]).norm() / (b['x0'] - b['eps'])[FU].norm())
        held = beq(u['X2'][:NC * P], b['video'][:NC * P]); tr = float((u['X2'][FU] - (b['video'][FU] + (pd['sig'] - pd['sig2']) * u['o1'][FU])).abs().max())
        pt = float((u['P2'] - (pd['p_tau'] + (pd['tau'] - pd['tau2']) * u['vp1'])).abs().max())
        x1, dr1 = mk(cap, False, step=7, aux=AUX['one'], sig=0.6); pd1 = A.prepare(x1, dr1)
        with torch.no_grad(): u1 = A.unroll(pd1, False)
        return d < 1e-5 and held and tr == 0.0 and pt == 0.0 and pd1['tau'] == 1.0 and pd1['tau2'] == 1.0 and beq(u1['P2'], pd1['eps_p']), dict(t1_rel=d, held=held, x_trans=tr, p_trans=pt, sig2=pd['sig2'], tau2=pd['tau2'])
    case('step1_target_eq_x0_minus_eps_actual_transitions_tau1_plan_stays_noise', c_targets)

    # ---------------------------------------------------------------- determinism, RNG, interventions
    def c_det():
        x, dr = mk(cap, False, step=8, aux=AUX['sync']); rs = torch.get_rng_state()
        with torch.no_grad(): l1 = A.losses(A.prepare(x, dr), A.unroll(A.prepare(x, dr), False))[0]; l2 = A.losses(A.prepare(x, dr), A.unroll(A.prepare(x, dr), False))[0]
        return beq(l1, l2) and torch.equal(rs, torch.get_rng_state()), dict(l1=float(l1), rng_same=torch.equal(rs, torch.get_rng_state()))
    case('deterministic_loss_and_global_rng_untouched', c_det)

    def c_interv():
        out = {}
        for n, a in arms.items():
            for openw in (False, True):
                if openw: open_copy(a)
                x, dr = mk(cap, False, step=9, aux=AUX['sync']); pd = a.prepare(x, dr); d2 = dict(dr, fm_seed=dr['fm_seed'] + 1); pdo = a.prepare(x, d2)
                with torch.no_grad(): u = a.unroll(pd, False); uo = a.unroll(pdo, False); iv = a.interventions(pd, u, other=(uo['Zin1'], uo['reads1'], uo['Z0']))
                out['%s|%s' % (n, 'open' if openw else 'closed')] = {k: dict(video=v['video']['rel'], plan=v['plan']['rel'], dz=v.get('dz_rel')) for k, v in iv.items()}
                if openw: closed(a)
        c = out
        ok = (c['zcarry|closed']['write_off']['video'] == 0.0 and c['zcarry|closed']['reset']['video'] == 0.0 and c['zrebuild|closed']['write_off']['video'] == 0.0
              and c['zrebuild|open']['reset']['video'] == 0.0 and c['zrebuild|open']['reset']['plan'] == 0.0 and c['zrebuild|open']['swap']['video'] == 0.0
              and c['zcarry|open']['reset']['video'] > 0 and c['zcarry|open']['swap']['video'] > 0 and c['zcarry|open']['readback_off']['video'] > 0 and c['zcarry|open']['write_off']['video'] > 0)
        return ok, out
    case('interventions_same_weights_fixed_XP_reset_swap_readback_write', c_interv)

    def c_diag():
        x, dr = mk(cap, False, step=250, aux=AUX['sync']); rs = torch.get_rng_state(); d = A.train_diag(x, dr)
        return 'error' not in d and d['rng_unchanged'] == 1.0 and torch.equal(rs, torch.get_rng_state()) and len(d['wstats2']) == 4 and not any(p.grad is not None for p in A.net.parameters()), {k: d[k] for k in ('eff_rank', 'z_step_rel', 'rng_unchanged', 'sec')}
    case('train_diag_no_update_rng_unchanged_no_grad_left', c_diag)

    # ---------------------------------------------------------------- write residual metric: fp32 residual vs bf16 elements changed
    def c_wstats():
        g = torch.Generator().manual_seed(5); hs = (10.0 * torch.randn(1, NFU * P, 16, generator=g)).to(torch.bfloat16)
        tiny = 1e-4 * torch.randn(NFU, P, 16, generator=g); big = 0.5 * torch.randn(NFU, P, 16, generator=g)
        st_t, st_b = Z._wstats(hs, tiny), Z._wstats(hs, big)
        h_full = torch.cat([torch.zeros(1, 7, 16, dtype=torch.bfloat16), torch.zeros(1, NC * P, 16, dtype=torch.bfloat16), hs], 1)
        ref = AJ.add_future(h_full, big, 7)[:, 7 + NC * P:]; d = big.reshape(hs.shape).to(hs.dtype); mine = torch.where(d != 0, hs + d, hs)
        return st_t['rel_fp32'] > 0 and st_t['frac_changed'] < 0.01 and st_b['frac_changed'] > 0.5 and beq(ref, mine), dict(tiny=st_t, big=st_b, eq_add_future=beq(ref, mine))
    case('wstats_detects_bf16_erasure_and_matches_add_future', c_wstats)

    # ---------------------------------------------------------------- sampler
    def c_sampler():
        open_copy(A); open_copy(B); x, dr = mk(e0, True); pr = torch.as_tensor(x['prefix_rows']).float()
        cond = (lambda c: (c['ctx'], c['txt']))(Z.TN.cond_c1(pr, rig.prm, True))
        run = lambda a, mode='arm': (lambda S: (S, S.run(cond)))(Z.ZSampler(a, pr, torch.Generator().manual_seed(11), 'k1', z_mode=mode))
        Sa, (xa, pa) = run(A); Sb, (xb, pb) = run(B); Sr, (xr, pr_) = run(A, 'reset_each_step'); Sa2, (xa2, _) = run(A)
        ok = Sa.forwards == 30 and beq(xa, xa2) and beq(xb, xr) and beq(pb, pr_) and not beq(xa, xb) and beq(xa[:NC * P], pr)
        closed(A); closed(B)
        return ok, dict(forwards=Sa.forwards, repeat=beq(xa, xa2), zrebuild_eq_zcarry_reset_each_step=beq(xb, xr), carry_differs=not beq(xa, xb), z_step_rel=[round(t['z_step_rel'], 4) for t in Sa.trace[:5]])
    case('sampler_30_forwards_repeatable_zrebuild_eq_carry_reset_each_step', c_sampler)

    # ---------------------------------------------------------------- state, C1, spec
    def c_state():
        sd = A.state_dict(); A2 = Z.Arm(E, 'zcarry', codec=codec, allow_synthetic=True)
        with torch.no_grad():
            for p in A2.net.parameters(): p.add_(1.0)
        d_before = A2.digest(); A2.load_state_dict(sd); ok = A2.digest() == A.digest() != d_before
        try: B.load_state_dict(sd); ref = False
        except Z.Refused: ref = True
        return ok and ref, dict(roundtrip=ok, cross_refused=ref)
    case('state_roundtrip_and_cross_arm_refused', c_state)

    def c_c1():
        x, dr = mk(cap, False); dr2 = dict(dr, txt_drop=True)
        try: A.prepare(x, dr2); r1 = False
        except Z.Refused: r1 = True
        xe, dre = mk(e0, True); pd = A.prepare(xe, dre)
        return r1 and float(pd['cond'][1][-1]) == 1.0, dict(mismatch_refused=r1, mask=float(pd['cond'][1][-1]))
    case('c1_explicit_drop_identity_and_mismatch_refused', c_c1)

    case('sampler_spec_json', lambda: (len(json.dumps([A.sampler_spec(), B.sampler_spec()])) > 100, A.sampler_spec()['z']))

    nf = sum(1 for _, ok in R if not ok)
    print(('Z_SELFTEST_OK %d checks' % len(R)) if nf == 0 else ('Z_SELFTEST_FAIL %d of %d' % (nf, len(R))), flush=True)
    return 0 if nf == 0 else 3


if __name__ == '__main__':
    sys.exit(main())

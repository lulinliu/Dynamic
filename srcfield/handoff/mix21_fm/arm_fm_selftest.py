#!/usr/bin/env python3
"""mix21_fm/arm_fm_selftest.py -- session 3: CPU self-test of arm_fm.py on a tiny H3 (the real diffusers MiniMaxH3 classes, hidden 64, 3 blocks,
the real packed layout; session 5's selftest_cpu.tiny) with the real render-LoRA injector (lora_render.inject, rank 4 here), the real
pst_render.RenderH3, the real bidit.bi_forward and the real clean_fm_target.fm_batch. Every case runs on its own (an exception fails that case
only, with its traceback tail). Last line: ARM_SELFTEST_OK <n> checks (or ARM_SELFTEST_FAIL ...).
Block numbering checked explicitly: tap b = INPUT of transformer_blocks[b - 1] (h3rig.Rig.tap), so tap 3 here = output of transformer_blocks[1]
(1-based block 2) -- the analogue of the production 'output of block 40' = tap 41; the old Rig.tap hook detaches, ours keeps the graph."""
import os, sys, io, types, inspect, traceback

import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import arm_fm as A

NC, NL, P = A.NC, A.NL, A.P


def tiny_setup(seed=0):
    import selftest_cpu as ST, h3rig as H3, pst_render as PR, lora_render as LR
    T, lay, prm, nar = ST.tiny()
    torch.manual_seed(1000 + seed); lm = LR.inject(T, A.LORA['pattern'], 4, 4.0)
    g = torch.Generator().manual_seed(77 + seed)
    with torch.no_grad():
        for k in sorted(lm): lm[k].B.copy_(torch.randn(lm[k].B.shape, generator=g) * 0.05)     # non-zero B: the LoRA changes the forward
    rig = types.SimpleNamespace(T=T, dev=torch.device('cpu'), lay=lay, vs=lay['vs'], vi=lay['video_indices'], ai=lay['audio_indices'], S=int(lay['position_ids'].shape[0]),
                                prm=prm, HD=64, na_rows=nar, taps={}, _tap_on=False)
    rig.draw = lambda gen: H3.Rig.draw(rig, gen); rig.audio_sigma = lambda s: H3.Rig.audio_sigma(rig, s); rig.noised = lambda x0, eps, s: H3.Rig.noised(rig, x0, eps, s)
    R3 = PR.RenderH3(rig); R3.typ.requires_grad_(False)
    model = types.SimpleNamespace(R=R3, T=T, sp=None, inj=None, rig=rig)
    names = sorted(lm); lora = [p for k in names for p in (lm[k].A, lm[k].B)]
    import clean_fm_target as CFT
    E = dict(model=model, rig=rig, TS=types.SimpleNamespace(CFT=CFT), BR=None, names=names, lora=lora, HD=64, dev=torch.device('cpu'), world=8, rank=3)
    return E, H3, CFT


class TinyArm(A.Arm):
    SPEC = dict(A.LORA, rank=4, alpha=4.0, n_blocks=3)


def sample(rig, seed=0, xid='nv_000001'):
    g = torch.Generator().manual_seed(500 + seed); N = int(rig.prm.shape[1])
    return dict(id=xid, domain='nv', source_id='src_' + xid, group_id='grp_' + xid, prefix_rows=torch.randn(NC * P, 96, generator=g).numpy(),
                future_rows=torch.randn((NL - NC) * P, 96, generator=g).numpy(), prm=rig.prm[0].clone(), tags=torch.zeros(N, dtype=torch.long),
                layout=dict(S=rig.S, vs=rig.vs, N=N), state=dict(q=np.zeros((2, 2), np.float32), B=2), clip_fps=29.97, stride=1, source_fps=29.97, loss_side=object())


def draw_of(x, rank=3, **kw):
    d = dict(step=7, rank=rank, epoch=0, id=x['id'], domain=x['domain'], sig=0.6, fm_seed=12345, txt_drop=False, mirror_seed=11, perm_seed=13); d.update(kw); return d


class RecDict(dict):
    FORBID = ('state', 'loss_side', 'source_id', 'group_id', 'clip_fps', 'stride', 'source_fps', 'domain')
    def __init__(self, *a, **k): super().__init__(*a, **k); self.read = []
    def __getitem__(self, k):
        self.read.append(k)
        if k in self.FORBID: raise AssertionError('FM path read x[%r]' % k)
        return dict.__getitem__(self, k)


class DummyPlugin:
    name, version = 'dummy_align', 't1'
    def __init__(self, taps=(3,), noop=True, bad_loss=False, steal=None, clip='dummy_align'):
        self.tap_blocks, self._noop, self.bad, self.steal, self.calls, self.clip = taps, noop, bad_loss, steal, 0, clip
    def inference_noop(self): return self._noop
    def build(self, ctx):
        g = torch.Generator().manual_seed(9); self.head = torch.nn.Linear(ctx['HD'], 8)
        with torch.no_grad(): self.head.weight.copy_(torch.randn(8, ctx['HD'], generator=g) * 0.1); self.head.bias.zero_()
        self.tw = torch.randn(96, 8, generator=g)
        return [dict(params=list(self.head.parameters()) + ([self.steal] if self.steal is not None else []), lr=5e-4, name='head', clip_group=self.clip, extra_key='kept')]
    def loss(self, taps, x, out, aux):
        self.calls += 1; f = taps[self.tap_blocks[0]][NC * P:]; tgt = torch.as_tensor(x['future_rows']) @ self.tw
        l = (self.head(f) - tgt).square().mean(); return dict(loss=l.reshape(1) if self.bad else l, logs=dict(align=float(l)))
    def state_dict(self): return {k: v.detach().clone() for k, v in self.head.state_dict().items()}
    def load_state_dict(self, d): self.head.load_state_dict(d)


def lora_grads(arm, loss):
    gr = torch.autograd.grad(loss, arm.lora, allow_unused=True, retain_graph=True)
    out = {}
    for i, k in enumerate(arm.names):
        ga, gb = gr[2 * i], gr[2 * i + 1]; out[k] = (ga is not None and bool((ga != 0).any())) and (gb is not None and bool((gb != 0).any())), (ga is None or not bool((ga != 0).any())) and (gb is None or not bool((gb != 0).any())), (ga, gb)
    return out                                                                                    # name -> (both non-zero, both zero, grads)


def refused(fn):
    try: fn(); return False
    except A.Refused: return True


def selftest():
    n = int(os.environ.get('SLURM_CPUS_PER_TASK', '0') or 0)
    if n: torch.set_num_threads(n)
    print('threads %d' % torch.get_num_threads(), flush=True)
    res = []

    def case(name, fn):
        try:
            ok, info = fn()
        except Exception:
            ok, info = False, traceback.format_exc()[-1500:]
        res.append((name, bool(ok))); print('%s %s %s' % ('ok' if ok else 'FAIL', name, '' if ok else info), flush=True)

    E, H3, CFT = tiny_setup(); rig, R3 = E['rig'], E['model'].R; x = sample(rig); dr = draw_of(x)
    import bidit as BD

    def batch(x_, d_):
        g = torch.Generator(device='cpu'); g.manual_seed(int(d_['fm_seed']))
        return CFT.fm_batch(rig, torch.as_tensor(x_['prefix_rows']), torch.as_tensor(x_['future_rows']), g, float(d_['sig']), torch)
    b = batch(x, dr)

    def c1():
        r = []
        for gd in (False, True):
            o1, t1 = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=gd); o2, _ = BD.bi_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], None, None, None, gd)
            o3 = R3.forward(b['video'], b['aud'], b['sig'], b['sa'], None, None, gd); r.append(torch.equal(o1, o2) and torch.equal(o1, o3) and t1 == {} and o1.shape == (NL * P, 96))
        return all(r), r
    case('forward_bitwise_equals_bidit_bi_forward_R_None_and_RenderH3_forward_grad_off_and_on', c1)

    def c2():
        cap = {}
        h1 = rig.T.transformer_blocks[1].register_forward_hook(lambda m, a, o: cap.__setitem__('out_blk1', o[0].index_select(0, rig.lay['video_indices']).detach().clone()))
        h2 = rig.T.transformer_blocks[2].register_forward_pre_hook(lambda m, a: cap.__setitem__('in_blk2', a[0][0].index_select(0, rig.lay['video_indices']).detach().clone()))
        rig.taps = {}; H3.Rig.tap(rig, [3])
        try: o_t, taps = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (3,), grad=True)
        finally: h1.remove(); h2.remove(); rig._tap_on = False
        o_n, _ = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=True); t = taps[3]
        old = torch.cat([rig.taps_ctx[3].reshape(NC * P, -1), rig.taps[3].reshape((NL - NC) * P, -1)], 0)
        ok = (torch.equal(t.detach(), cap['out_blk1']) and torch.equal(t.detach(), cap['in_blk2']) and torch.equal(t.detach(), old) and not rig.taps[3].requires_grad
              and t.requires_grad and t.grad_fn is not None and t.dtype == torch.float32 and t.shape == (NL * P, 64) and torch.equal(o_t, o_n))
        return ok, dict(eq_out_blk1=torch.equal(t.detach(), cap['out_blk1']), eq_rig_tap=torch.equal(t.detach(), old), old_detached=not rig.taps[3].requires_grad, ours_grad=t.requires_grad, same_out=torch.equal(o_t, o_n))
    case('tap3_is_output_of_transformer_blocks1_eq_input_of_blocks2_eq_h3rig_Rig_tap3_value_old_detached_ours_with_graph_output_unchanged', c2)

    def c3():
        arm = TinyArm(E); w = torch.randn(NL * P, 64, generator=torch.Generator().manual_seed(4)); r = {}
        for tb, live in ((3, (0, 1)), (2, (0,))):
            _, taps = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (tb,), grad=True); G = lora_grads(arm, (taps[tb] * w).sum())
            r[tb] = all(G[k][0] if int(k.split('.')[0]) in live else G[k][1] for k in arm.names)
        return all(r.values()), r
    case('tap_gradient_reaches_exactly_the_lora_of_blocks_before_the_tap_tap3_blocks01_tap2_block0_rest_zero', c3)

    def c4():
        arm = TinyArm(E); o, _ = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=True); L = A.fm_loss(o, b)
        man = (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean(); go, = torch.autograd.grad(L, o, retain_graph=True); G = lora_grads(arm, L)
        ok = torch.equal(L, man) and not bool((go[:NC * P] != 0).any()) and bool((go[NC * P:] != 0).all()) and all(G[k][0] for k in arm.names)
        return ok, dict(prefix_grad_zero=not bool((go[:NC * P] != 0).any()), lora_all=sum(G[k][0] for k in arm.names), n=len(arm.names))
    case('fm_loss_is_the_bidit20_expression_gradient_only_on_future_rows_and_reaches_every_lora_module', c4)

    def c5():
        arm = TinyArm(E); r = arm.step_loss(x, dr); o, _ = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=True); L = A.fm_loss(o, b)
        ok = (set(r) == {'loss', 'fm', 'extra', 'extra_total', 'logs', 'taps_used'} and torch.equal(r['loss'].detach(), L.detach()) and r['extra'] == {} and r['extra_total'] is None
              and r['taps_used'] == () and r['loss'].requires_grad and r['fm'] == float(L))
        return ok, dict(keys=sorted(r), loss=float(r['loss']), manual=float(L))
    case('step_loss_returns_add1_add2_keys_and_equals_fm_batch_plus_render_forward_plus_loss_bitwise', c5)

    def c6():
        arm = TinyArm(E); xr = RecDict(x); r1 = arm.step_loss(xr, dr); x2 = dict(x, state=dict(q=np.ones((5, 2), np.float32), B=5), loss_side='other'); r2 = arm.step_loss(x2, dr)
        ok = set(xr.read) <= set(A.FM_KEYS) and torch.equal(r1['loss'].detach(), r2['loss'].detach())
        return ok, dict(read=sorted(set(xr.read)))
    case('fm_path_reads_only_id_prefix_future_prm_tags_layout_never_state_loss_side_ids_and_ignores_them', c6)

    def c7():
        xf = dict(x, future_rows=x['future_rows'] + 1.0); xp = dict(x, prefix_rows=x['prefix_rows'] + 1.0); bf, bp = batch(xf, dr), batch(xp, dr); s = b['sig']
        form = torch.allclose(b['video'][NC * P:], (1 - s) * b['x0'][NC * P:] + s * b['eps'][NC * P:], rtol=1e-6, atol=1e-6)
        ok = (torch.equal(bf['video'][:NC * P], b['video'][:NC * P]) and not torch.equal(bf['video'][NC * P:], b['video'][NC * P:]) and torch.equal(bp['video'][NC * P:], b['video'][NC * P:])
              and not torch.equal(bp['video'][:NC * P], b['video'][:NC * P]) and torch.equal(bf['eps'], b['eps']) and form)
        return ok, dict(formula=form)
    case('future_rows_enter_the_input_only_on_future_rows_as_sigma_noised_rows_prefix_only_on_prefix_rows', c7)

    def c8():
        arm = TinyArm(E); a1, a2 = arm.step_loss(x, dr), arm.step_loss(x, dr); a3 = arm.step_loss(x, draw_of(x, fm_seed=12346)); a4 = arm.step_loss(x, draw_of(x, sig=0.3))
        bad = [refused(lambda: arm.step_loss(x, draw_of(x, rank=4))), refused(lambda: arm.step_loss(x, draw_of(x, id='other'))),
               refused(lambda: arm.step_loss(x, {k: v for k, v in dr.items() if k != 'txt_drop'}))]
        ok = torch.equal(a1['loss'].detach(), a2['loss'].detach()) and float(a3['loss']) != float(a1['loss']) and float(a4['loss']) != float(a1['loss']) and all(bad)
        return ok, dict(refusals=bad)
    case('deterministic_given_draw_fm_seed_and_sig_used_rank_id_and_missing_draw_key_refused', c8)

    def c9():
        arm = TinyArm(E); p2 = x['prm'].clone(); p2[0, 0] += 1.0
        bad = [refused(lambda: arm.step_loss(dict(x, prm=p2), dr)), refused(lambda: arm.step_loss(dict(x, tags=torch.zeros(len(x['tags']) + 1, dtype=torch.long)), dr)),
               refused(lambda: arm.step_loss(dict(x, layout=dict(x['layout'], S=rig.S + 1)), dr))]
        return all(bad), bad
    case('text_not_set_for_this_sample_refused_prompt_tags_layout', c9)

    def c10():
        arm = TinyArm(E); seen = []
        h = rig.T.transformer_blocks[0].register_forward_pre_hook(lambda m, a: seen.append(int(a[0].shape[1])))
        try: r = arm.step_loss(x, dr)
        finally: h.remove()
        R3.typ.requires_grad_(True)                                                               # typ_R live during this forward: it must not be in the graph
        try: gt = torch.autograd.grad(arm.step_loss(x, dr)['loss'], [R3.typ], allow_unused=True)[0]
        finally: R3.typ.requires_grad_(False)
        sig_ = list(inspect.signature(A.render_forward).parameters)
        ok = seen == [rig.S] and gt is None and sig_ == ['R3', 'video', 'audio', 'sig_v', 'sig_a', 'tap_blocks', 'grad'] and r['loss'].requires_grad
        return ok, dict(seq=seen, S=rig.S, typ_grad_none=gt is None, sig=sig_)
    case('no_extra_tokens_sequence_equals_layout_S_typR_unused_no_R_branch_ctx_parameters', c10)

    def c11():
        T = rig.T; p0 = T.proj_in.weight; bad = []
        p0.requires_grad_(True); bad.append(refused(lambda: TinyArm(E))); p0.requires_grad_(False)
        bad.append(refused(lambda: TinyArm(dict(E, names=E['names'][1:], lora=E['lora'][2:]))))
        class R8(A.Arm): SPEC = dict(A.LORA, rank=8, alpha=8.0, n_blocks=3)
        bad.append(refused(lambda: R8(E)))
        sw = list(E['lora']); sw[0], sw[1] = sw[1], sw[0]; bad.append(refused(lambda: TinyArm(dict(E, lora=sw))))
        bad.append(refused(lambda: A.Arm(E)))                                                     # production spec: 50 blocks, rank 16
        other = types.SimpleNamespace(**vars(E['model'])); other.R = types.SimpleNamespace(rig=[types.SimpleNamespace()], parameters=lambda: iter(()))
        bad.append(refused(lambda: TinyArm(dict(E, model=other)))); bad.append(refused(lambda: TinyArm(E, arm='bi')))
        return all(bad), bad
    case('setup_refuses_unfrozen_H3_missing_lora_module_wrong_rank_swapped_order_production_spec_on_tiny_foreign_rig_unknown_arm', c11)

    def c12():
        arm = TinyArm(E); g = arm.param_groups()
        ok = len(g) == 1 and g[0]['name'] == 'render_lora' and g[0]['lr'] == 1e-4 and g[0]['clip_group'] == 'lora' and len(g[0]['params']) == len(E['lora']) and all(p is q for p, q in zip(g[0]['params'], E['lora']))
        return ok, [(x_['name'], x_['lr'], len(x_['params'])) for x_ in g]
    case('param_groups_render_lora_only_same_objects_same_order_lr_1e-4_clip_group_lora', c12)

    def c13():
        arm = TinyArm(E); d0 = arm.digest(); buf = io.BytesIO(); torch.save(arm.state_dict(), buf); buf.seek(0); sd = torch.load(buf, map_location='cpu', weights_only=False)
        keep = [t.detach().clone() for t in E['lora']]
        with torch.no_grad(): E['lora'][0].add_(0.01)
        d1 = arm.digest(); arm.load_state_dict(sd); d2 = arm.digest(); same = all(torch.equal(a_, b_) for a_, b_ in zip(keep, E['lora']))
        bad = [refused(lambda: arm.load_state_dict(dict(sd, arm='fm1k'))), refused(lambda: arm.load_state_dict(dict(sd, version='x'))), refused(lambda: arm.load_state_dict(dict(sd, names=sd['names'][::-1])))]
        fmt = sorted(sd['lora']) == arm.names and all(set(v) == {'A', 'B'} for v in sd['lora'].values())
        return d1 != d0 and d2 == d0 and same and all(bad) and fmt, dict(changed=d1 != d0, restored=d2 == d0, refusals=bad)
    case('state_dict_roundtrip_restores_bitwise_digest_tracks_changes_foreign_state_refused_bidit_run_lora_format', c13)

    def c14():
        a0, a5 = TinyArm(dict(E, rank=0)), TinyArm(dict(E, rank=5))
        return a0.digest() == a5.digest() == a0.init_digest, a0.digest()[:16]
    case('digest_depends_on_trainables_only_equal_across_ranks_init_digest_recorded', c14)

    def c15():
        fm = TinyArm(E); pl = DummyPlugin(); al = TinyArm(E, arm='fmalign', plugin=pl); rf, ra = fm.step_loss(x, dr), al.step_loss(x, dr)
        gf = torch.autograd.grad(rf['loss'], E['lora'], allow_unused=True); ga = torch.autograd.grad(ra['loss'], E['lora'] + list(pl.head.parameters()), allow_unused=True, retain_graph=True)
        blk = [int(k.split('.')[0]) for k in fm.names for _ in (0, 1)]
        same2 = all(torch.equal(gf[i], ga[i]) for i in range(len(E['lora'])) if blk[i] == 2)
        diff01 = all(not torch.equal(gf[i], ga[i]) for i in range(len(E['lora'])) if blk[i] in (0, 1))
        head = all(t is not None and bool((t != 0).any()) for t in ga[len(E['lora']):])
        pg = al.param_groups()
        ok = (ra['fm'] == rf['fm'] and set(ra['extra']) == {'plugin/dummy_align'} and abs(float(ra['loss']) - (ra['fm'] + ra['extra_total'])) < 1e-5 and ra['taps_used'] == (3,) and same2 and diff01 and head
              and [g['name'] for g in pg] == ['render_lora', 'plugin:dummy_align:head'] and pg[1]['lr'] == 5e-4 and pg[1]['clip_group'] == 'dummy_align' and pg[1]['extra_key'] == 'kept'
              and 'plugin/align' in ra['logs'] and al.sampler_spec()['plugin_used'] is False)
        return ok, dict(fm_equal=ra['fm'] == rf['fm'], same_block2=same2, diff_blocks01=diff01, head_grad=head, groups=[g['name'] for g in pg])
    case('fmalign_plugin_tap3_fm_part_unchanged_extra_added_block2_grads_bitwise_equal_fm_blocks01_changed_head_trained', c15)

    def c16():
        bad = [refused(lambda: TinyArm(E, arm='fmalign')), refused(lambda: TinyArm(E, arm='fm', plugin=DummyPlugin())), refused(lambda: TinyArm(E, arm='fmalign', plugin=DummyPlugin(noop=False))),
               refused(lambda: TinyArm(E, arm='fmalign', plugin=DummyPlugin(taps=(4,)))), refused(lambda: TinyArm(E, arm='fmalign', plugin=DummyPlugin(taps=(3, 3)))),
               refused(lambda: TinyArm(E, arm='fmalign', plugin=DummyPlugin(steal=E['lora'][0]))), refused(lambda: TinyArm(E, arm='fmalign', plugin=DummyPlugin(clip='lora')))]
        al = TinyArm(E, arm='fmalign', plugin=DummyPlugin(bad_loss=True)); bad.append(refused(lambda: al.step_loss(x, dr)))
        return all(bad), bad
    case('plugin_guards_missing_or_unexpected_plugin_not_inference_noop_tap_out_of_range_duplicate_tap_shared_lora_param_lora_clip_group_nonscalar_loss', c16)

    def c17():
        pl = DummyPlugin(); TinyArm(E, arm='fmalign', plugin=pl); Rf = A.eval_forward(E['model']); was = torch.is_grad_enabled()
        o = Rf(b['video'], b['aud'], b['sig'], b['sa']); o_ref, _ = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=False)
        ok = torch.equal(o, o_ref) and not o.requires_grad and torch.is_grad_enabled() == was and pl.calls == 0
        return ok, dict(equal=torch.equal(o, o_ref), plugin_calls=pl.calls)
    case('eval_forward_equals_render_forward_no_grad_plugin_never_called_grad_mode_restored', c17)

    def c18():
        a, k = TinyArm(E, arm='fm'), TinyArm(E, arm='fm1k'); ra, rk = a.step_loss(x, dr), k.step_loss(x, dr); sp = k.sampler_spec()
        ok = (torch.equal(ra['loss'].detach(), rk['loss'].detach()) and sp['R'] is None and sp['branch'] is None and sp['plugin_used'] is False and sp['state_path_used'] is False
              and sp['lora']['n_modules'] == 200 and sp['lora']['rank'] == 16 and sp['arm'] == 'fm1k')
        return ok, sp
    case('fm1k_computes_exactly_as_fm_sampler_spec_R_None_no_branch_no_plugin_200_lora_modules_rank16', c18)

    def c19():
        pl = DummyPlugin(); al = TinyArm(E, arm='fmalign', plugin=pl); r1 = al.step_loss(x, dr)                       # ADD1 path
        out, aux = al.forward(dict(R3=R3), b['video'], b['aud'], b['sig'], b['sa'], None, True); r2 = al.step_loss(x, dr, out, aux, aux['taps'])   # ADD2, arm forward
        hk = {}
        def pre(m, a): hk[3] = a[0][0, rig.vs:rig.vs + NL * P].float(); return None                 # ADD2 section B trainer tap: pre-hook, graph kept
        h = rig.T.transformer_blocks[2].register_forward_pre_hook(pre)
        try: o_def = R3.forward(b['video'], b['aud'], b['sig'], b['sa'], None, None, True)        # ADD2 default forward (RenderH3, no extra rows)
        finally: h.remove()
        r3 = al.step_loss(dict(x, draw=dr), None, o_def, dict(video=b['video']), hk)              # draw from x['draw']
        b2 = batch(x, draw_of(x, fm_seed=999)); bad = [refused(lambda: al.step_loss(x, dr, out, dict(video=b2['video']), aux['taps'])), refused(lambda: al.step_loss(x, dr, out, aux, {})),
                                                       refused(lambda: al.forward(None, b['video'], b['aud'], b['sig'], b['sa'], dict(src=None), True))]
        ok = (torch.equal(r1['loss'].detach(), r2['loss'].detach()) and torch.equal(r1['loss'].detach(), r3['loss'].detach()) and torch.equal(hk[3].detach(), aux['taps'][3].detach())
              and hk[3].requires_grad and al.extra_rows(x, dr) is None and (al.name, al.version, al.inference_noop) == ('fmalign', A.VERSION, True) and all(bad))
        return ok, dict(add1_eq_add2=torch.equal(r1['loss'].detach(), r2['loss'].detach()), default_fwd_eq=torch.equal(r1['loss'].detach(), r3['loss'].detach()), prehook_tap_eq=torch.equal(hk[3].detach(), aux['taps'][3].detach()), refusals=bad)
    case('add2_path_forward_then_step_loss_equals_add1_default_RenderH3_forward_and_trainer_prehook_tap_bitwise_wrong_batch_missing_taps_extra_rows_refused', c19)

    bad = [n_ for n_, g in res if not g]
    print('ARM_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(res), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


if __name__ == '__main__': sys.exit(0 if selftest() else 3)

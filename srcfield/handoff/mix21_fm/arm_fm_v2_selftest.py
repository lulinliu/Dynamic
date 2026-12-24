#!/usr/bin/env python3
"""mix21_fm/arm_fm_v2_selftest.py -- session 3: CPU self-test of arm_fm_v2.py. Part 1 runs the 19 cases of arm_fm_selftest.py UNCHANGED against
arm_fm.py (v1, unchanged). Part 2 (v2 cases) first proves that every function v2 shares with v1 is AST-identical (so part 1 and GPU check 1741172
cover them), then tests what v2 changed, on samples in mix21_data.load_sample's format (future rows only inside a LossSide), through session 1's
real mix21_env.sample_step and mix21_env.sigma1_future_invariance (E['sw'] is a stub here: the tiny rig already carries the prompt; the real
TextSwitch runs in the GPU check). Each case runs on its own. Last line: ARM_SELFTEST_OK <19 + n> checks."""
import os, sys, ast, types, inspect, traceback

import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import arm_fm as A1
import arm_fm_selftest as S1
import arm_fm_v2 as A

NC, NL, P = A.NC, A.NL, A.P
SHARED = ('norm_taps', 'render_forward', 'fm_loss', 'eval_forward', 'lora_state', 'put_lora', 'tensor_digest', 'check_lora', 'check_frozen')


class TinyArm(A.Arm):
    SPEC = dict(A.LORA, rank=4, alpha=4.0, n_blocks=3)


class StubSw:
    def __init__(self): self.calls = []
    def set(self, prm, tags, key=None): self.calls.append(key); return dict(key=key)


class RecDict(dict):
    def __init__(self, *a, **k): super().__init__(*a, **k); self.read = []
    def __getitem__(self, k): self.read.append(k); return dict.__getitem__(self, k)


class DummyPlugin2:
    """the v1 test plugin, reading its loss-side target through the LossSide (role 'loss')"""
    name, version, tap_blocks = 'dummy_align', 't2', (3,)
    def __init__(self): self.calls = 0
    def inference_noop(self): return True
    def build(self, ctx):
        g = torch.Generator().manual_seed(9); self.head = torch.nn.Linear(ctx['HD'], 8)
        with torch.no_grad(): self.head.weight.copy_(torch.randn(8, ctx['HD'], generator=g) * 0.1); self.head.bias.zero_()
        self.tw = torch.randn(96, 8, generator=g); return [dict(params=list(self.head.parameters()), lr=5e-4, name='head', clip_group='dummy_align')]
    def loss(self, taps, x, out, aux):
        self.calls += 1; tgt = torch.as_tensor(x['loss'].future_rows('loss')) @ self.tw
        l = (self.head(taps[3][NC * P:]) - tgt).square().mean(); return dict(loss=l, logs=dict(align=float(l.detach())))
    def state_dict(self): return {k: v.detach().clone() for k, v in self.head.state_dict().items()}
    def load_state_dict(self, d): self.head.load_state_dict(d)


def sample2(rig, seed=0, xid='nv_000001', **dkw):
    g = torch.Generator().manual_seed(600 + seed); N = int(rig.prm.shape[1])
    d = dict(step=7, rank=3, epoch=0, id=xid, domain='nv', sig=0.6, txt_drop=False, fm_seed=12345, mirror_seed=11, perm_seed=13, aux_seed=17, rounds=2); d.update(dkw)
    return dict(id=xid, domain='nv', source_id='src_' + xid, group_id='grp_' + xid, prefix_rows=torch.randn(NC * P, 96, generator=g), prm=rig.prm[0].clone(),
                tags=torch.zeros(N, dtype=torch.long), state=dict(q=np.zeros((2, 2), np.float32), kin_raw=np.zeros((2, 10), np.float32), carrier_b0=np.zeros(2, np.int64),
                ph_ref=np.zeros((2, 28, 2), np.float32), B=2), clip_fps=29.97, stride=1, source_fps=29.97, draw=d, txt_drop=False, loss=A.D.LossSide(torch.randn((NL - NC) * P, 96, generator=g)))


def refused(fn):
    try: fn(); return False
    except A.Refused: return True


def fn_nodes(mod):
    t = ast.parse(open(mod.__file__).read()); return {n.name: ast.dump(n) for n in t.body if isinstance(n, ast.FunctionDef)}


def selftest():
    print('== part 1: the 19 v1 cases, unchanged, against arm_fm.py v1', flush=True)
    ok1 = S1.selftest()
    print('== part 2: v2', flush=True)
    res = []

    def case(name, fn):
        try: ok, info = fn()
        except Exception: ok, info = False, traceback.format_exc()[-1500:]
        res.append((name, bool(ok))); print('%s %s %s' % ('ok' if ok else 'FAIL', name, '' if ok else info), flush=True)

    E, H3, CFT = S1.tiny_setup(); E = dict(E, sw=StubSw()); rig, R3 = E['rig'], E['model'].R; x = sample2(rig)
    import mix21_env as ME

    def manual(x_, grad=True):
        g = torch.Generator(device='cpu'); g.manual_seed(int(x_['draw']['fm_seed']) % (2 ** 63))
        b = CFT.fm_batch(rig, x_['prefix_rows'], x_['loss']._f, g, float(x_['draw']['sig']), torch)
        o, _ = A.render_forward(R3, b['video'], b['aud'], b['sig'], b['sa'], (), grad=grad); return A.fm_loss(o, b), o[NC * P:].detach(), b

    def v1():
        n1, n2 = fn_nodes(A1), fn_nodes(A); same = {k: n1.get(k) == n2.get(k) and n1.get(k) is not None for k in SHARED}
        return all(same.values()), same
    case('shared_functions_ast_identical_to_v1_render_forward_fm_loss_eval_forward_lora_freeze_checks', v1)

    def v2():
        arm = TinyArm(E); r = ME.sample_step(E, arm, x); L, pred, _ = manual(x)
        ok = (set(r) >= {'loss', 'fm', 'extra', 'extra_total', 'logs', 'taps_used', 'pred'} and torch.equal(r['loss'].detach(), L.detach()) and torch.equal(r['pred'], pred)
              and not r['pred'].requires_grad and r['pred'].shape == ((NL - NC) * P, 96) and r['loss'].requires_grad and x['loss'].accessed[-1:] == ['fm_target'] and E['sw'].calls[-1] == x['id'])
        return ok, dict(keys=sorted(r), accessed=list(x['loss'].accessed))
    case('sample_step_v2_loss_and_pred_equal_fm_batch_from_loss_side_plus_render_forward_bitwise_pred_detached', v2)

    def v3():
        arm = TinyArm(E); seen = {}; orig = A.D.cond_view
        def spy(x_): v = RecDict(orig(x_)); seen['v'] = v; return v
        xr = RecDict(x); xr['loss'] = A.D.LossSide(x['loss']._f); A.D.cond_view = spy
        try: arm.step_loss(xr, x['draw'])
        finally: A.D.cond_view = orig
        direct = [k for k in xr.read if k not in A.D.COND_KEYS]                                   # keys read outside the cond view
        ok = set(seen['v'].read) == set(A.COND_USED) and direct == ['loss'] and xr['loss'].accessed == ['fm_target'] and 'future_rows' not in x and 'layout' not in x
        return ok, dict(cond_used=sorted(set(seen['v'].read)), direct=direct, accessed=xr['loss'].accessed)
    case('conditions_only_via_cond_view_id_prefix_prm_tags_future_only_via_loss_side_fm_target_once_no_layout_key', v3)

    def v4():
        arm = TinyArm(E); ok_s1, dmax = ME.sigma1_future_invariance(E, arm, x)
        x2 = dict(x, loss=A.D.LossSide(x['loss']._f + 1.0)); L1, _, b1 = manual(x); L2, _, b2 = manual(x2)
        ok = ok_s1 and dmax == 0.0 and torch.equal(b1['video'][:NC * P], b2['video'][:NC * P]) and not torch.equal(b1['video'][NC * P:], b2['video'][NC * P:]) and float(L1) != float(L2)
        return ok, dict(sigma1=ok_s1, dmax=dmax)
    case('mix21_env_sigma1_future_invariance_true_dmax0_future_changes_only_future_input_rows_and_loss', v4)

    def v5():
        arm = TinyArm(E); rg = arm.step_loss(x, x['draw'])
        with torch.no_grad(): rn = arm.step_loss(x, x['draw'])
        pl = DummyPlugin2(); al = TinyArm(E, arm='fmalign', plugin=pl)
        with torch.no_grad(): ra = al.step_loss(x, x['draw'])
        close = lambda u, v: torch.allclose(u, v, rtol=0, atol=1e-5)                              # grad vs no-grad kernels may differ in rounding: not claimed bitwise
        ok = (not rn['loss'].requires_grad and rn['loss'].grad_fn is None and close(rn['pred'], rg['pred']) and close(rn['loss'], rg['loss'].detach()) and pl.calls == 0
              and ra['extra'] == {} and ra['logs'].get('plugin_skipped_no_grad') == 1.0 and torch.equal(ra['pred'], rn['pred']))
        print('   v5 record: pred grad vs no-grad bitwise %s, max|d| %.3g' % (torch.equal(rn['pred'], rg['pred']), float((rn['pred'] - rg['pred']).abs().max())), flush=True)
        return ok, dict(no_grad_loss_req_grad=rn['loss'].requires_grad, plugin_calls=pl.calls, dmax=float((rn['pred'] - rg['pred']).abs().max()))
    case('follows_caller_grad_mode_no_grad_builds_no_graph_pred_within_1e-5_fmalign_plugin_not_called_same_pred', v5)

    def v6():
        fake = types.ModuleType('fmalign'); fake.AlignPlugin = DummyPlugin2; keep = sys.modules.get('fmalign'); sys.modules['fmalign'] = fake
        class Tmp(TinyArm): pass
        old = A.Arm; A.Arm = TinyArm                                                              # make_arm builds A.Arm: tiny spec here
        try:
            a, b, c = A.make_arm(E, 'fm'), A.make_arm(E, 'fm1k'), A.make_arm(E, 'fmalign'); bad = refused(lambda: A.make_arm(E, 'bi'))
            via_env = 'name' in A.make_arm.__code__.co_varnames and list(inspect.signature(A.make_arm).parameters) == ['E', 'name']
        finally:
            A.Arm = old
            if keep is None: sys.modules.pop('fmalign', None)
            else: sys.modules['fmalign'] = keep
        ok = (a.arm, b.arm, c.arm) == ('fm', 'fm1k', 'fmalign') and isinstance(c.plugin, DummyPlugin2) and a.plugin is None and b.plugin is None and bad and via_env
        return ok, dict(arms=(a.arm, b.arm, c.arm), refused_bi=bad, signature=list(inspect.signature(A.make_arm).parameters))
    case('make_arm_E_name_fm_fm1k_fmalign_with_session8_AlignPlugin_unknown_refused_mix21_env_call_shape', v6)

    def v7():
        arm = TinyArm(E); r0 = arm.step_loss(x); p2 = x['prm'].clone(); p2[0, 0] += 1.0; d = x['draw']
        bad = [refused(lambda: arm.step_loss(x, dict(d, rank=4))), refused(lambda: arm.step_loss(x, dict(d, id='other'))),
               refused(lambda: arm.step_loss(x, {k: v for k, v in d.items() if k != 'fm_seed'})), refused(lambda: arm.step_loss(dict(x, prm=p2), d)),
               refused(lambda: arm.step_loss(dict(x, tags=torch.zeros(len(x['tags']) + 1, dtype=torch.long)), d))]
        L, _, _ = manual(x); return torch.equal(r0['loss'].detach(), L.detach()) and all(bad), bad
    case('draw_from_x_when_not_passed_rank_id_missing_key_prompt_and_tag_count_refused', v7)

    def v8():
        arm = TinyArm(E); r1 = arm.step_loss(x, x['draw']); L, _, b = manual(x)
        out, aux = arm.forward(dict(R3=R3), b['video'], b['aud'], b['sig'], b['sa'], None, True); r2 = arm.step_loss(x, x['draw'], out, aux, aux['taps'])
        x3 = sample2(rig, seed=1); bad = refused(lambda: arm.step_loss(x, x['draw'], out, dict(video=manual(x3)[2]['video']), {}))
        return torch.equal(r1['loss'].detach(), r2['loss'].detach()) and torch.equal(r1['pred'], r2['pred']) and bad, dict(refused_wrong_batch=bad)
    case('add2_path_forward_then_step_loss_equals_add1_wrong_batch_refused', v8)

    def v9():
        fm = TinyArm(E); pl = DummyPlugin2(); al = TinyArm(E, arm='fmalign', plugin=pl); xf, xa = sample2(rig), sample2(rig)
        rf, ra = fm.step_loss(xf, xf['draw']), al.step_loss(xa, xa['draw'])
        gf = torch.autograd.grad(rf['loss'], E['lora']); ga = torch.autograd.grad(ra['loss'], E['lora'] + list(pl.head.parameters()))
        blk = [int(k.split('.')[0]) for k in fm.names for _ in (0, 1)]
        same2 = all(torch.equal(gf[i], ga[i]) for i in range(len(E['lora'])) if blk[i] == 2); diff01 = all(not torch.equal(gf[i], ga[i]) for i in range(len(E['lora'])) if blk[i] in (0, 1))
        ok = (torch.equal(rf['pred'], ra['pred']) and ra['fm'] == rf['fm'] and set(ra['extra']) == {'plugin/dummy_align'} and same2 and diff01
              and all(bool((t != 0).any()) for t in ga[len(E['lora']):]) and xa['loss'].accessed == ['fm_target', 'loss'] and ra['taps_used'] == (3,))
        return ok, dict(same_block2=same2, diff_blocks01=diff01, accessed=xa['loss'].accessed)
    case('fmalign_v2_plugin_target_via_loss_side_pred_unchanged_block2_grads_equal_fm_blocks01_changed', v9)

    def v10():
        arm = TinyArm(E, arm='fm1k'); sp = arm.sampler_spec()
        ok = (sp['version'] == 'mix21_fm_v2' and sp['code'] == 'srcfield/handoff/mix21_fm/arm_fm_v2.py' and sp['R'] is None and sp['plugin_used'] is False and 'empty_space_t2va' in sp['text']
              and sp['lora']['n_modules'] == 200 and arm.version == 'mix21_fm_v2' and A.VERSION != A1.VERSION)
        return ok, sp
    case('sampler_spec_v2_version_code_R_None_no_plugin_text_rule_states_eval_empty_prompt', v10)

    bad = [n for n, g in res if not g]; n = 19 + len(res); allok = ok1 and not bad
    print('ARM_SELFTEST_%s %d checks%s' % ('OK' if allok else 'FAIL', n, '' if allok else ' failed: v1 part %s, v2 %s' % ('ok' if ok1 else 'FAILED', bad)), flush=True)
    return allok


if __name__ == '__main__': sys.exit(0 if selftest() else 3)

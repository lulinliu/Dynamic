#!/usr/bin/env python3
"""mix21_joint/arm_joint_v2_selftest.py -- session 10 (2026-12-21): CPU self-test of arm_joint_v2.py on the synthetic 50-block rig of the frozen
v1 arm_joint_selftest.py, at the real text width (CT 5120, one prompt row, so session 9's shared text-null module and the official empty prompt
are used as in the arm). Drives the training path (step_loss, grad on) and the production no-grad sampler path. Every case prints its
diagnostics before the verdict; a failing case never aborts the others.
  python3 arm_joint_v2_selftest.py     last line JOINT_V2_SELFTEST_OK <n> checks (exit 0) / JOINT_V2_SELFTEST_FAIL ... (exit 3)"""
import os, sys, json, copy, traceback

MJ = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))) + '/srcfield/handoff/mix21_joint'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MJ)
import torch                                                                                              # noqa: E402
import arm_joint as AJ                                                                                    # noqa: E402  the frozen v1 (main tree)
import arm_joint_selftest as AST                                                                          # noqa: E402  its synthetic rig
AST.CT, AST.NTXT = 5120, 1                                                                                # real text width, one prompt row
sys.path.insert(0, HERE)
import arm_joint_v2 as V2                                                                                 # noqa: E402

NC, NL, P, NFU, HD = AJ.NC, AJ.NL, AJ.P, AJ.NFU, AST.HD


def bv(t): return t.detach().contiguous().view(torch.int32) if t.dtype == torch.float32 else t.detach().contiguous().view(torch.int16)


def beq(a, b):
    if a is None or b is None: return a is None and b is None
    return tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and bool(torch.equal(bv(a), bv(b)))


def main():
    R = []

    def case(name, fn):
        try: ok, det = fn()
        except Exception as e: ok, det = False, 'EXC %s: %s | %s' % (type(e).__name__, e, traceback.format_exc()[-800:].replace('\n', ' / '))
        R.append((name, bool(ok))); print('%-4s %-62s %s' % ('ok' if ok else 'FAIL', name, json.dumps(det, default=str)[:1100]), flush=True)

    import mix21_data as MD
    case('assertions_live', lambda: (__debug__ and sys.flags.optimize == 0, 'debug %s' % __debug__))
    torch.manual_seed(0); rig, R3, E = AST.make_rig(); codec = AJ.ReadCodec(AST.FakePlan())
    e0, t0 = MD.empty_prompt(); g = torch.Generator().manual_seed(17); cap = torch.randn(1, 5120, generator=g).to(torch.bfloat16)
    mkst = lambda seed=5: AJ.PlanStream(HD, d=32, heads=4, ntxt=5120, seed=seed)
    armA = AJ.Arm(E, codec=codec, stream=mkst(), allow_synthetic=True); armB = V2.Arm(E, codec=codec, stream=mkst(), allow_synthetic=True)
    dA0, dB0 = armA.digest(), armB.digest(); lora = armA.lora

    def mk(prm, drop, step=1, seed=31, aux=5, sig=0.6):
        x = AST.sample_x(seed, prm[None]); x['txt_drop'] = drop
        dr = AST.draw_of(x, step, sig, aux); dr['txt_drop'] = drop; rig.prm = prm[None].clone(); return x, dr

    def pins():
        tn = os.path.realpath(V2.TN.__file__); v1 = os.path.realpath(AJ.__file__)
        return V2._sha(tn) == V2.TN_SHA and V2._sha(v1) == V2.V1_SHA and v1 == os.path.realpath(os.path.join(MJ, 'arm_joint.py')), dict(tn=V2.TN_REL, v1=v1)
    case('imports_pinned_v1_base_and_shared_text_module', pins)

    def keys():
        ka, kb = list(armA.stream.state_dict()), list(armB.stream.state_dict()); i = ka.index('txt.bias'); emb = [id(p) for p in armB.stream.groups()['embed']]
        vals = all(beq(armA.stream.state_dict()[k], armB.stream.state_dict()[k]) for k in ka)
        return kb == ka[:i + 1] + ['txt.null'] + ka[i + 1:] and id(armB.stream.txt.null) in emb and vals and float(armB.stream.txt.null.abs().max()) == 0.0 and isinstance(armB.stream.txt, V2.TN.TxtMaskC1), dict(n=len(kb), vals=vals)
    case('stream_txt_null_key_group_values_equal_v1', keys)

    def grads(arm, x, dr):
        r = arm.step_loss(x, dr); ps = lora + [p for _, p in arm.stream.named_parameters()]; nm = [n for n, _ in arm.stream.named_parameters()]
        g_ = torch.autograd.grad(r['loss'], ps, allow_unused=False); return r, g_, nm

    def caption():
        out = {}
        for step in (1, 0):                                                                               # step 0 = a diagnostic step in v2
            x, dr = mk(cap, False, step=step); ra, ga, na = grads(armA, x, dr); rb, gb, nb = grads(armB, x, dr); L = len(lora); ix = {n: j for j, n in enumerate(nb)}
            eq = beq(ra['loss'].detach(), rb['loss'].detach()) and all(beq(a_, b_) for a_, b_ in zip(ga[:L], gb[:L])) and all(beq(ga[L + j], gb[L + ix[n]]) for j, n in enumerate(na))
            out['step%d' % step] = dict(byte_identical=eq, null_grad_zero=bool((gb[L + ix['txt.null']] == 0).all()), diag='diag' in rb['logs'])
        return all(v['byte_identical'] and v['null_grad_zero'] for v in out.values()) and out['step0']['diag'] and not out['step1']['diag'], out
    case('caption_v2_byte_identical_to_v1_incl_diag_step', caption)

    def diag():
        x, dr = mk(cap, False, step=0); pre = [p.grad for p in lora + list(armB.stream.parameters())]
        rs = torch.get_rng_state(); r = armB.step_loss(x, dr); d = r['logs']['diag']
        need = ('video_to_plan_rel', 'plan_to_video_rel', 'prefix_to_plan_rel', 'prefix_to_video_rel', 'g_lora_fm', 'g_lora_plan', 'g_stream_fm_readback', 'g_wout_fm', 'g_plan_input_fm', 'g_video_future_plan', 'g_null_plan', 'rng_unchanged')
        fin = all(isinstance(d.get(k), float) and d[k] == d[k] for k in need if d.get(k) is not None)
        x2, dr2 = mk(e0, True, step=250); d2 = armB.step_loss(x2, dr2)['logs']['diag']
        size = len(json.dumps(d)); nograd = all(p.grad is None for p in lora + list(armB.stream.parameters())) and all(q is None for q in pre)
        ok = all(k in d for k in need) and 'error' not in d and 'error' not in d2 and fin and d['rng_unchanged'] == 1.0 and torch.equal(torch.get_rng_state(), rs) and nograd and size < 1024 \
            and d['plan_to_video_rel'] == 0.0 and d['g_plan_input_fm'] == 0.0 and d['g_lora_plan'] > 0 and d['g_video_future_plan'] > 0 and d2['txt_drop'] == 1.0
        return ok, dict(keys=len(d), bytes=size, at_init_plan_to_video=d['plan_to_video_rel'], g_plan_input_fm=d['g_plan_input_fm'], video_to_plan=d['video_to_plan_rel'], prefix=d['prefix_to_plan_rel'],
                        g_lora_plan_over_fm=d.get('g_lora_plan_over_fm'), empty_step250=dict(g_null_plan=d2['g_null_plan'], err=d2.get('error')))
    case('diag_every_250_keys_finite_rng_untouched_no_grad_left', diag)

    def empty():
        x, dr = mk(e0, True); capd = {}; h = armB.stream.txt.register_forward_hook(lambda m, i, o: capd.update(inp=i[0].detach().clone(), out=o.detach().clone()))
        try: r, g_, nm = grads(armB, x, dr)
        finally: h.remove()
        L = len(lora); k = nm.index('txt.null'); kw, kb = nm.index('txt.weight'), nm.index('txt.bias')
        ok = float(capd['inp'][5120]) == 1.0 and bool((capd['inp'][:5120] == 0).all()) and beq(capd['out'], armB.stream.txt.null.detach()) and bool((g_[L + kw] == 0).all()) and bool((g_[L + kb] == 0).all()) \
            and bool(torch.isfinite(g_[L + k]).all()) and bool(torch.isfinite(r['loss']))
        return ok, dict(null_grad=float(g_[L + k].norm()), loss=float(r['loss']))
    case('empty_term_is_null_txt_grads_zero_no_missing_grads', empty)

    def refused(f):
        try: f(); return False
        except AJ.Refused: return True

    def fail_closed():
        rc = {}
        x, dr = mk(cap, True); rc['caption_with_drop'] = refused(lambda: armB.extra_rows(x, dr)); rc['pend_cleared'] = armB._pend is None
        x, dr = mk(e0, False); rc['empty_without_drop'] = refused(lambda: armB.extra_rows(x, dr))
        x, dr = mk(e0, True); dr['txt_drop'] = 1; rc['non_bool_draw_drop'] = refused(lambda: armB.extra_rows(x, dr))
        x, dr = mk(e0, True); x['txt_drop'] = 1; rc['non_bool_sample_flag'] = refused(lambda: armB.extra_rows(x, dr))
        x, dr = mk(e0, True); x['txt_drop'] = False; rc['draw_vs_sample_flag'] = refused(lambda: armB.extra_rows(x, dr))
        en = e0.clone(); en.view(torch.int16)[0, int(e0.float()[0].abs().argmax())] += 1; x, dr = mk(en, True); rc['near_empty_one_ulp'] = refused(lambda: armB.extra_rows(x, dr))
        rc['codec_drop_undeclared'] = refused(lambda: V2.CodecV2(codec, None))
        sw = type('SW', (), {})(); sw.cur = dict(key='m21_x'); pre = torch.zeros(NC * P, 96)
        rc['switch_key_disagrees'] = refused(lambda: V2.CodecV2(codec, True, sw=sw).inputs(pre, e0[None]))
        rc['codec_drop_true_caption'] = refused(lambda: V2.CodecV2(codec, True).inputs(pre, cap[None]))
        return all(rc.values()), rc
    case('fail_closed_training_and_inference', fail_closed)

    def state():
        sd = armB.state_dict(); a2 = V2.Arm(E, codec=codec, stream=mkst(99), allow_synthetic=True); a2.load_state_dict(sd); rt = a2.digest() == armB.digest()
        r = dict(round_trip=rt, version=sd['version'] == V2.VERSION, text_null=sd['text_null'] == V2.text_null_spec())
        r['v1_state_refused_by_v2'] = refused(lambda: a2.load_state_dict(armA.state_dict()))
        r['v2_state_refused_by_v1'] = refused(lambda: armA.load_state_dict(sd))
        bad = dict(sd, text_null=dict(sd['text_null'], sha256='0' * 64)); r['other_text_module_refused'] = refused(lambda: a2.load_state_dict(bad))
        return all(r.values()), r
    case('state_v2_round_trip_and_cross_version_refusals', state)

    def factory():
        a = V2.make_arm.__code__.co_varnames; s = armB.sampler_spec()
        r = dict(make_arm_signature=a[:2] == ('E', 'name'), refuses_other_name=refused(lambda: V2.make_arm(E, 'fm')), spec_version=s['version'] == V2.VERSION, spec_text_null=s['text_null'] == V2.text_null_spec(),
                 name=armB.name == 'joint' and armB.version == V2.VERSION)
        return all(r.values()), r
    case('make_arm_factory_and_sampler_spec', factory)

    def inference():
        x, dr = mk(e0, True); pre = x['prefix_rows'].float(); r = {}
        sw = type('SW', (), {})(); sw.cur = dict(key='empty')
        base = dict(rig=rig, R3=R3, names=E['names'], lora=lora); sB, sA = armB.state_dict(), armA.state_dict()
        w = V2.build_sampler(dict(arm_state=sB, lora=sB['lora']), 'cpu', base=base, codec=codec, sw=sw)
        r['window_is_v2'] = isinstance(w, V2.JointWindowV2) and isinstance(w.stream.txt, V2.TN.TxtMaskC1) and beq(w.stream.txt.null.detach(), armB.stream.txt.null.detach())
        def run(stream, cond):
            gg = torch.Generator().manual_seed(9); S = AJ.JointSampler(rig, pre, gg, 'v2test', 3, 'sync', 3); return S.run(AJ.make_F(R3, stream, cond))
        xb, pb = run(w.stream, w.codec.inputs(pre, rig.prm)); wa = AJ.JointWindow(base, sA, codec); xa, pa = run(wa.stream, codec.inputs(pre, rig.prm))
        r['init_video_equals_v1_bytes'] = beq(xa, xb); r['finite'] = bool(torch.isfinite(xb).all() and torch.isfinite(pb).all())
        r['needs_switch'] = refused(lambda: V2.build_sampler(dict(arm_state=sB, lora=sB['lora']), 'cpu', base=base, codec=codec))
        r['base_none_needs_main_self'] = refused(lambda: V2.build_sampler(dict(arm_state=sB, lora=sB['lora']), 'cpu', codec=codec))
        r['v1_state_refused'] = refused(lambda: V2.JointWindowV2(base, sA, V2.CodecV2(codec, True, sw=sw)))
        r['lora_mismatch_refused'] = refused(lambda: V2.build_sampler(dict(arm_state=sB, lora={k: dict(A=v['A'] + 1, B=v['B']) for k, v in sB['lora'].items()}), 'cpu', base=base, codec=codec, sw=sw))
        return all(r.values()), r
    case('inference_window_v2_strict_state_init_video_equals_v1', inference)

    case('no_update_digests', lambda: (armA.digest() == dA0 and armB.digest() == dB0, 'unchanged'))
    bad = [n for n, ok in R if not ok]
    print('JOINT_V2_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(R), '' if not bad else ' failed: %s' % bad), flush=True)
    return 0 if not bad else 3


if __name__ == '__main__': sys.exit(main())

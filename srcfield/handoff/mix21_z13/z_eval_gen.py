#!/usr/bin/env python3
"""mix21_z13/z_eval_gen.py -- session 13: ISOLATED PIQ Verified generation for the Z arms (EVALUATION ONLY; never used for development). One GPU
process = one shard of the 198 take-1 views. Reuses session 4's / round 20's PINNED parts unchanged: piq_common (sha cc874db9..., items, conditioning
reader, GenGuard, proto_map, write_proto, u32 / TAG seeds), session 3's clean_video_prefix encoder (identity == prefix_v1_gpu_r2 index == 1723994),
flags 'A', the empty prompt, and pairing with job 1723994 (view name, conditioning sha, 17-frame sha, video noise of both windows, prefix rows).
The arm: arm_z (zcarry / zrebuild) at the final step of its formal training (ckpt_step2500.pt of runs/mix21/z13/train_<arm>), ZSampler 30 steps,
plan noise u32('mix21/plan_noise_v1', key), Z0 rebuilt from EACH window's own prefix (no cross-window Z), clip_fps 30.
Stages (the 3 s diagnostic first, then the 5 s run):
  w1  window 1 per view -> items/<sid>/rec_w1.json (rows / frames hashes, pairing) + proto_w1/<name>: protocol video whose frames 1..48 are window 1
      (native 18..106); its frames 49..80 repeat window-1 frame 106 (declared placeholder; only F48 is scored from proto_w1)
  w2  window 1 REGENERATED (rows sha and frames 90..106 sha must equal rec_w1: no latents are stored) + window 2 from the generated frames 90..106
      re-encoded -> native.mp4 (30 FPS, 167 frames), proto/<name> (80 frames 16 FPS), rec.json; F80 / F48 scored from proto
  --test  one view, repeat check (bitwise), stage w1, into <out>/test_<job>
Outputs only under --out (runs/mix21/z13/eval_<arm>). Exit 0 only when every view of the shard is done.
v8 (2026-12-23, Z eval fix while session 13 is offline): job 1787965 (plumbing) died in bidit_run.setup's import audit, 'unexpected project module
protocol (h3eval_ctx/protocol.py)': both entries (main, plumbing) imported h3eval_ctx/protocol BEFORE Gen -> build_env -> setup. The import chain is
now that of the paired reference generator 1723994 (piq_bidi20/piq_bidi_gen.py run): bound setup FIRST (its audit unchanged), then the encoder
modules, then protocol, then an ENFORCED second audit with 1723994's extras (EXTRA_AUDIT + encoder modules; protocol at its exact path) -> Refused
otherwise. --import-audit OUT (CPU, clean process) runs the same sequence without H3 for the regression (z_regress case A_eval)."""
import os, sys, json, time, glob, shutil, hashlib, argparse, traceback, importlib.util

import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__)); SELF = os.path.relpath(os.path.abspath(__file__), DW)
LPD = DW + '/srcfield/lpd'; CVP_DIR = DW + '/srcfield/handoff/session3_B/clean_video_prefix_v1'; MODEL_DIR = DW + '/models/MiniMaxAI__MiniMax-H3'
R20C = DW + '/srcfield/handoff/piq_bidi20'; R20OUT = DW + '/runs/plan_ahead_repro20/piq_bidi20/formal_step200'
R20_COMMON_SHA = 'cc874db91b2d2ec35146399db6b0df9a5443588e5241737900b2671603ea2f5f'
PREFIX_INDEX = DW + '/runs/lpd-s5/clean_video_prefix/prefix_v1_gpu_r2/index.json'; PREFIX_INDEX_SHA = '1a1d671e54efb38613a4e74913bba8a597fb4ea333cd1606cb5191cf50516f33'
VERSION = 'mix21_z13 eval_gen v1'; FINAL_STEP = 2500
PROTO_REL = 'mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/protocol.py'                    # = piq_common.PROTO_DIR + protocol.py (1723994's EXTRA_AUDIT path)
POST_SETUP_AUDIT = {'clean_video_prefix': 'srcfield/handoff/session3_B/clean_video_prefix_v1/clean_video_prefix.py', 'protocol': PROTO_REL,          # 1723994 EXTRA_AUDIT
                    'clean_video_prefix_gpu_r2': 'srcfield/handoff/session3_B/clean_video_prefix_v1/clean_video_prefix_gpu_r2.py',            # + the encoder modules its
                    'h_prefix_extract': 'srcfield/handoff/session5_state/h_prefix_extract.py'}                                             #   post-setup audit adds


class Refused(Exception):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def sha_np(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def jdump(p, d):
    tmp = '%s.tmp.%s' % (p, os.environ.get('SLURM_JOB_ID', os.getpid())); json.dump(d, open(tmp, 'w'), indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)); os.replace(tmp, p)


def load_pc():
    p = os.path.join(R20C, 'piq_common.py')
    if sha_file(p) != R20_COMMON_SHA: raise Refused('piq_common.py is not the pinned file')
    sp = importlib.util.spec_from_file_location('piq_common', p); m = importlib.util.module_from_spec(sp); sys.modules['piq_common'] = m; sp.loader.exec_module(m); return m


def import_encoder_modules():
    """Gen's post-setup encoder imports, in Gen's order (session 3's clean_video_prefix + srcfield/lpd cache_lat), as 1723994 imports them: AFTER the bound setup"""
    for p_ in (LPD, CVP_DIR):
        if p_ not in sys.path: sys.path.insert(0, p_)
    import cache_lat as CL, clean_video_prefix as CVP
    CVP.preload(); R2B = CVP._module('h_prefix_r2b_core'); import clean_video_prefix_gpu_r2 as CVG
    return CL, CVP, R2B, CVG


def import_protocol(PC):
    """h3eval_ctx/protocol, imported only AFTER bidit_run.setup's import audit (as 1723994: piq_common.proto_map / write_proto import it lazily, after
    setup); it must resolve to PROTO_REL exactly (the post-setup audit checks the same path)"""
    if os.path.realpath(os.path.join(PC.PROTO_DIR, 'protocol.py')) != os.path.realpath(os.path.join(DW, PROTO_REL)): raise Refused('piq_common.PROTO_DIR %s is not %s' % (PC.PROTO_DIR, PROTO_REL))
    if PC.PROTO_DIR not in sys.path: sys.path.insert(0, PC.PROTO_DIR)
    import protocol as PR
    if os.path.realpath(PR.__file__) != os.path.realpath(os.path.join(DW, PROTO_REL)): raise Refused('protocol imported from %s, expected %s' % (PR.__file__, PROTO_REL))
    return PR


def post_setup_audit(TS, main_self, film_self, bidit_self, allow=None):
    """the ENFORCED second import audit of 1723994 (piq_bidi_gen.run aud_all): film.TS.import_audit over every loaded project module with the extras
    setup passes (__main__ / film / bidit; in Gen the build_env wrapper adds the release MODS + z_eval_gen + session 13's modules, passed as `allow`
    by the CPU audit) plus POST_SETUP_AUDIT -> the audit dict, or Refused"""
    aud = TS.import_audit(dict(POST_SETUP_AUDIT, **dict({'__main__': main_self, 'film': film_self, 'bidit': bidit_self}, **(allow or {}))))
    if not aud['ok']: raise Refused('post-setup import audit: %s' % aud['problems'][:6])
    return aud


class Gen:
    """the arm + the prefix encoder on one GPU"""
    def __init__(self, a, PC):
        import torch
        self.PC, self.dev = PC, torch.device('cuda')
        os.environ['MIX21_MAIN_SELF'] = SELF; os.environ.setdefault('Z13_MODE', 'check')
        if HERE not in sys.path: sys.path.insert(0, HERE)
        import mix21z_env as V                                                                            # the pinned release's mix21_env (Z13_RELEASE)
        self.E = V.build_env(self.dev, 0, 1, extra_mods={'z_eval_gen': SELF})
        import arm_z as Z, mix21_data as MD
        self.Z, self.MD = Z, MD
        self.arm = Z.make_arm(self.E, a.arm)
        if a.plumbing:                                                                                     # untrained initial state: plumbing only, never a score
            if a.ckpt != 'none': raise Refused('--plumbing takes --ckpt none')
            self.ck_sha = 'none (initial state, plumbing test)'
        else:
            ck = torch.load(os.path.join(DW, a.ckpt), map_location='cpu', weights_only=False); self.ck_sha = sha_file(os.path.join(DW, a.ckpt))
            st = ck.get('arm_state') if isinstance(ck, dict) else None
            if not isinstance(st, dict) or st.get('arm') != a.arm or int(ck.get('step', -1)) != FINAL_STEP: raise Refused('checkpoint is not %s at step %d (arm_state %s, step %s)' % (a.arm, FINAL_STEP, (st or {}).get('arm'), ck.get('step')))
            self.arm.load_state_dict(st); del ck
            if self.arm.digest() == self.arm.init_digest: raise Refused('the loaded state equals the initial state')
        self.arm.net.eval()
        e0, t0 = MD.empty_prompt(); self.E['sw'].set(e0, t0, key='empty'); Z.TN.check_switch(self.E['sw'], True)
        CL, CVP, R2B, CVG = import_encoder_modules()                                                       # after the bound setup (as 1723994)
        import film as FM, bidit as BD
        self.PR = import_protocol(PC)                                                                      # v8: protocol only after setup's audit (job 1787965)
        aud = post_setup_audit(self.E['TS'], self.E['BR'].SELF, FM.SELF, BD.SELF)                          # v8: 1723994's enforced second audit (Refused if not ok)
        self.audit_post = dict(ok=aud['ok'], n_modules=len(aud['modules']), protocol=aud['modules'].get('protocol'))
        if sha_file(PREFIX_INDEX) != PREFIX_INDEX_SHA: raise Refused('prefix index is not the pinned file')
        enc = CVP.jsha(R2B.encoder_identity(os.path.join(MODEL_DIR, 'vae'), CVG.ENC_CODE)); want = json.load(open(PREFIX_INDEX))['encoder_identity_sha256']
        r20 = {json.load(open(os.path.join(R20OUT, f)))['encoder_identity_sha256'] for f in os.listdir(R20OUT) if f.startswith('shard_') and f.endswith('.json')}
        if not (enc == want and {enc} == r20): raise Refused('encoder identity %s != index %s / 1723994 %s' % (enc, want, r20))
        smp = CL.load_sampler(MODEL_DIR, self.dev); CVP.enc_ctx_fn()
        self.encode = lambda f17: CVP.encode_prefix(smp, CVP.PrefixFrames(np.ascontiguousarray(f17), {}), torch)
        self.enc_sha = enc; self.flags = R2B.set_flags(torch.backends, 'A'); self.read_flags = lambda: R2B.read_flags(torch.backends)
        self.model = dict(arm=a.arm, step=FINAL_STEP, ckpt=a.ckpt, ckpt_sha256=self.ck_sha, arm_digest=self.arm.digest(), release=V.REL, encoder_identity_sha256=enc, flags_at_setup=self.flags,
                          sampler_spec=self.arm.sampler_spec(), code=dict(arm_z=sha_file(os.path.join(HERE, 'arm_z.py')), z_eval_gen=sha_file(os.path.abspath(__file__)), mix21z_env=sha_file(os.path.join(HERE, 'mix21z_env.py'))),
                          import_audit_post_setup=self.audit_post)

    def noise_sha(self, seed):
        import torch
        g = torch.Generator(device=self.dev); g.manual_seed(seed); return sha_np(torch.randn(self.Z.NL * self.Z.P, 96, device=self.dev, generator=g).cpu().numpy())

    def window(self, frames17, sid, wk, repeat=False):
        import torch
        PC, Z = self.PC, self.Z; flags = self.read_flags()
        rows = self.encode(frames17); rows = rows if torch.is_tensor(rows) else torch.as_tensor(rows); rows_np = rows.detach().float().cpu().numpy()
        if rows_np.shape != (Z.NC * Z.P, 96): raise Refused('prefix rows %s' % (rows_np.shape,))
        seed = PC.u32(PC.TAG, 'sample', int(sid), wk); key = 'piqv_%04d_%s' % (int(sid), wk); nsha = self.noise_sha(seed)
        pr = rows.detach().float().to(self.dev); Z.TN.check_switch(self.E['sw'], True); c = Z.TN.cond_c1(pr, self.E['rig'].prm, True); cond = (c['ctx'], c['txt'])

        def run():
            gen = torch.Generator(device=self.dev); gen.manual_seed(seed); S = Z.ZSampler(self.arm, pr, gen, key, clip_fps=Z.EVAL_FPS); x, p = S.run(cond)
            return x, S
        ts = time.time()
        with torch.no_grad():
            x, S = run(); fr = Z.AJ.as_uint8(self.E['rig'].decode(x))
        xn = x.detach().float().cpu().numpy()
        if xn.shape != (Z.NL * Z.P, 96) or fr.shape != (107, PC.H, PC.W, 3): raise Refused('window output rows %s frames %s' % (xn.shape, fr.shape))
        rep = None
        if repeat:
            with torch.no_grad(): x2, _ = run()
            rep = dict(bitwise_equal=bool(np.array_equal(xn, x2.detach().float().cpu().numpy())))
        eps_ok = sha_np(S.eps.detach().cpu().numpy()) == nsha
        return dict(x=xn, fr=fr, rows=rows_np, info=dict(seed=seed, key=key, noise_sha256=nsha, sampler_eps_sha256_equal=eps_ok, plan_eps_sha256=sha_np(S.eps_p.detach().float().cpu().numpy()),
                                                        rows_sha256=sha_np(rows_np), out_rows_sha256=sha_np(xn), frames17_sha_np=sha_np(np.ascontiguousarray(frames17)),
                                                        frames17_sha256=PC.sha256_bytes(np.ascontiguousarray(frames17).tobytes()), frames90_106_sha256=sha_np(fr[90:107]),
                                                        context_rows_equal_prefix=bool(np.array_equal(xn[:Z.NC * Z.P], rows_np)), flags=flags, sec=round(time.time() - ts, 1), repeat=rep,
                                                        z_trace=[dict(i=t['i'], z_step_rel=round(t['z_step_rel'], 5), eff_rank=round(t['eff_rank'], 2)) for t in S.trace[::5]]))


def pair_w1(PC, it, cmeta, w1, sid):
    r20 = json.load(open(os.path.join(R20OUT, 'items', '%04d' % sid, 'rec.json')))
    r20_rows = np.load(os.path.join(R20OUT, 'items', '%04d' % sid, 'lat_bi_w1.npy'), mmap_mode='r')[:1260]
    return dict(name=r20['name'] == it['name'], cond_sha256=r20['cond']['cond_sha256'] == cmeta['cond_sha256'], frames17_w1=r20['w1']['frames17_sha256'] == w1['info']['frames17_sha256'] == cmeta['frames17_sha256'],
                noise_w1=r20['arms']['bi']['noise_w1'] == w1['info']['noise_sha256'], context_rows_equal_prefix=w1['info']['context_rows_equal_prefix'], sampler_eps=w1['info']['sampler_eps_sha256_equal'],
                rows_w1_sha_equal=r20['w1']['rows_sha256'] == w1['info']['rows_sha256'], rows_w1_max_abs_diff=float(np.abs(np.asarray(r20_rows, np.float32) - w1['rows']).max())), r20


def import_audit_cpu(out_json):
    """--import-audit OUT (CPU, clean process, launched as z_eval_gen.sbatch launches this file: __main__, Z13_MODE=check): the entries' imports in
    their order (load_pc; Gen: MIX21_MAIN_SELF, mix21z_env, the modules mix21_env.build_env imports), the SAME film.TS.import_audit call bidit_run.setup
    makes with the SAME allow list build_env passes (release MODS + {'z_eval_gen'} + session 13's modules), then Gen's post-setup sequence (arm_z /
    mix21_data, arm_fm as Arm.__init__ imports it, import_encoder_modules, import_protocol) and post_setup_audit. H3 is not loaded (setup's GPU part);
    nothing is bypassed. Z13_AUDIT_NEGCTL=1 (regression only): protocol imported BEFORE the setup audit, as v7 did -> must FAIL like job 1787965."""
    os.environ['MIX21_MAIN_SELF'] = SELF; os.environ.setdefault('Z13_MODE', 'check')                       # = Gen.__init__
    PC = load_pc(); neg = os.environ.get('Z13_AUDIT_NEGCTL') == '1'
    if neg: import_protocol(PC)                                                                            # v7 order (negative control only)
    if HERE not in sys.path: sys.path.insert(0, HERE)
    import mix21z_env as V
    import bidit_run as BR, bidit_cli, bidit as BD, film as FM                                             # noqa: F401  (as mix21_env.build_env)
    allow = dict(V.BASE.MODS, **dict({'z_eval_gen': SELF}, **V.OWN))                                       # = build_env(extra_mods={'z_eval_gen': SELF}) via mix21z_env
    BR.SELF = os.environ.get('MIX21_MAIN_SELF', V.BASE.SELF)                                                # = mix21_env.build_env
    a1 = FM.TS.import_audit(dict({'__main__': BR.SELF, 'film': FM.SELF, 'bidit': BD.SELF}, **allow))       # = bidit_run.setup's call
    a2, err = None, None
    if a1['ok']:
        import arm_z, mix21_data, arm_fm                                                                   # noqa: F401  = Gen (arm_z, mix21_data; make_arm -> arm_fm)
        import_encoder_modules(); PR = import_protocol(PC)
        try: a2 = post_setup_audit(FM.TS, BR.SELF, FM.SELF, BD.SELF, allow=allow)
        except Refused as e: err = str(e)
    src = {m: os.path.relpath(os.path.realpath(sys.modules[m].__file__), DW) for m in sorted(sys.modules) if m.startswith(('mix21_', 'data_gate', 'prefix_', 'protocol')) and getattr(sys.modules[m], '__file__', None)}
    main_ok = os.path.relpath(os.path.realpath(sys.modules['__main__'].__file__), os.path.realpath(DW)) == BR.SELF
    ok = main_ok and a1['ok'] and a2 is not None and a2['ok'] and src.get('protocol') == PROTO_REL
    rec = dict(main_self=BR.SELF, main_file_equals_self=main_ok, negative_control=neg, release=V.REL, audit_setup=dict(ok=a1['ok'], problems=a1['problems'], n=len(a1['modules'])),
               audit_post_setup=None if a2 is None else dict(ok=a2['ok'], problems=a2['problems'], n=len(a2['modules']), protocol=a2['modules'].get('protocol')), post_error=err,
               module_sources=src, protocol_in_setup_audit='protocol' in a1['modules'], ok=ok)
    json.dump(rec, open(out_json, 'w'), indent=1)
    print('Z13_EVAL_IMPORT_AUDIT_%s neg %s main %s setup %s/%d post %s protocol %s problems %s' % ('OK' if ok else 'FAIL', neg, main_ok, a1['ok'], len(a1['modules']), None if a2 is None else a2['ok'],
                                                                                         src.get('protocol'), (a1['problems'] + ((a2 or {}).get('problems') or []))[:6] or err), flush=True)
    return 0 if ok else 3


def main():
    if sys.argv[1:2] == ['--import-audit']: return import_audit_cpu(sys.argv[2])
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True); ap.add_argument('--stage', choices=('w1', 'w2'), required=True)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--test', action='store_true'); ap.add_argument('--plumbing', action='store_true'); a = ap.parse_args()
    if a.plumbing: return plumbing(a)
    PC = load_pc(); t0 = time.time(); job = os.environ.get('SLURM_JOB_ID', 'x')
    G = Gen(a, PC); PR = G.PR; out = os.path.join(DW, a.out); base = os.path.join(out, 'test_%s' % job) if a.test else out   # v8: PR from Gen (imported after setup)
    pdir = os.path.join(base, 'proto_w1' if a.stage == 'w1' else 'proto'); idir_root = os.path.join(base, 'items'); os.makedirs(pdir, exist_ok=True); os.makedirs(idir_root, exist_ok=True)
    its = PC.items(); si, sn = (int(x) for x in a.shard.split('/')); mine = its[si::sn][:1] if a.test else its[si::sn]
    done, failed, skipped = [], [], []
    log('SETUP %s stage %s shard %s: %d views -> %s' % ({k: G.model[k] for k in ('arm', 'ckpt_sha256', 'release')}, a.stage, a.shard, len(mine), os.path.relpath(base, DW)))
    with PC.GenGuard() as guard:
        for it in mine:
            sid = it['sid']; idir = os.path.join(idir_root, '%04d' % sid); recn = 'rec_w1.json' if a.stage == 'w1' else 'rec.json'; rp = os.path.join(idir, recn); pn = os.path.join(pdir, it['name'])
            if os.path.exists(rp) and os.path.exists(pn):
                r = json.load(open(rp))
                if r.get('model', {}).get('ckpt_sha256') == G.ck_sha and r.get('proto_sha256') == sha_file(pn): skipped.append(sid); continue
                raise Refused('view %04d exists with another checkpoint / protocol file: never overwritten' % sid)
            try:
                os.makedirs(idir, exist_ok=True); ts0 = time.time()
                f17, cmeta = PC.read_conditioning(it['cond'])
                w1 = G.window(f17, sid, 'w1', repeat=a.test); pair, r20 = pair_w1(PC, it, cmeta, w1, sid)
                req = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'context_rows_equal_prefix', 'sampler_eps')
                if not all(pair[k] for k in req): raise Refused('pairing with 1723994 failed: %s' % {k: pair[k] for k in req})
                ctx17 = w1['fr'][:17]
                if a.stage == 'w1':
                    gen150 = np.concatenate([w1['fr'][17:107], np.repeat(w1['fr'][106:107], 60, 0)], 0)
                    xp, pinfo = PC.proto_map(ctx17, gen150); ptmp = pn + '.tmp.%s.mp4' % job; PC.write_proto(ptmp, xp)
                    rec = dict(version=VERSION, stage='w1', sid=sid, view=it['view'], scenario=it['scen'], category=it['cat'], name=it['name'], model=G.model, cond=cmeta, w1=w1['info'], pair_1723994=pair,
                               proto_sha256=sha_file(ptmp), proto_info=pinfo, proto_frames_1_48_sha256=sha_np(xp[:48]), proto_frames_1_48_from='native 18..106 (window 1 only)', proto_frames_49_80='PLACEHOLDER: repeats of window-1 frame 106 (not scored)',
                               guard_physiq_reads=sorted(set(os.path.relpath(x, DW) for x in guard.log)), producer=dict(job=job, shard=a.shard), sec=round(time.time() - ts0, 1))
                else:
                    r1 = json.load(open(os.path.join(idir, 'rec_w1.json')))
                    same = dict(out_rows=r1['w1']['out_rows_sha256'] == w1['info']['out_rows_sha256'], frames90_106=r1['w1']['frames90_106_sha256'] == w1['info']['frames90_106_sha256'])
                    if not all(same.values()) or r1['model']['ckpt_sha256'] != G.ck_sha: raise Refused('regenerated window 1 differs from the 3 s stage: %s' % same)
                    w2 = G.window(w1['fr'][90:107], sid, 'w2')
                    pair.update(noise_w2=r20['arms']['bi']['noise_w2'] == w2['info']['noise_sha256'], context_rows_equal_prefix_w2=w2['info']['context_rows_equal_prefix'],
                                w2_prefix_is_own_tail=w2['info']['frames17_sha_np'] == w1['info']['frames90_106_sha256'], sampler_eps_w2=w2['info']['sampler_eps_sha256_equal'])
                    if not all(pair[k] is True for k in ('noise_w2', 'context_rows_equal_prefix_w2', 'w2_prefix_is_own_tail', 'sampler_eps_w2')): raise Refused('window 2 pairing failed: %s' % pair)
                    gen150 = np.concatenate([w1['fr'][17:107], w2['fr'][17:17 + PC.NKEEP_W2]], 0)
                    xp, pinfo = PC.proto_map(ctx17, gen150); ptmp = pn + '.tmp.%s.mp4' % job
                    same['proto_frames_1_48'] = sha_np(xp[:48]) == r1.get('proto_frames_1_48_sha256')                 # the PRE-ENCODING protocol frames 1..48 (lossy encoding differs)
                    if same['proto_frames_1_48'] is not True: raise Refused('protocol frames 1..48 before encoding differ from the 3 s stage')
                    PC.write_proto(ptmp, xp)
                    ntmp = os.path.join(idir, 'native.mp4.tmp.%s.mp4' % job); PR.write_video(ntmp, np.concatenate([ctx17, gen150], 0), fps=30)
                    steps = np.abs(np.diff(gen150.astype(np.float32), axis=0)).reshape(149, -1).mean(1)
                    rec = dict(version=VERSION, stage='w2', sid=sid, view=it['view'], scenario=it['scen'], category=it['cat'], name=it['name'], model=G.model, cond=cmeta, w1=w1['info'], w2=w2['info'],
                               w1_regenerated_equal=same, pair_1723994=pair, gen150_sha256=sha_np(gen150), frames_distinct=int(len({PC.sha256_bytes(f.tobytes()) for f in gen150})),
                               native_mp4_sha256=sha_file(ntmp), proto_sha256=sha_file(ptmp), proto_info=pinfo, proto_frames_1_48_from='native 18..106 (window 1 only)', proto_frames_1_48_sha256=sha_np(xp[:48]),
                               boundary=dict(seam_mae_w2first_vs_w1last=float(np.abs(w2['fr'][17].astype(np.float32) - w1['fr'][106].astype(np.float32)).mean()), median_step_gen=float(np.median(steps)), step_at_boundary=float(steps[89])),
                               z_reset_at_w2='Z0 rebuilt from the re-encoded frames 90..106 (no cross-window state)', text='empty prompt (C1 drop True, TextSwitch key empty)',
                               guard_physiq_reads=sorted(set(os.path.relpath(x, DW) for x in guard.log)), producer=dict(job=job, shard=a.shard), sec=round(time.time() - ts0, 1))
                    os.replace(ntmp, os.path.join(idir, 'native.mp4'))
                if pinfo['idx_first'] != 18 or pinfo['idx_last'] != 166: raise Refused('protocol indices %s..%s' % (pinfo['idx_first'], pinfo['idx_last']))
                jdump(rp, rec); os.replace(ptmp, pn); done.append(dict(sid=sid, sec=rec['sec'], rows_w1_sha_equal=pair['rows_w1_sha_equal'], repeat=w1['info']['repeat']))
                log('DONE %04d %s %.0fs pair %s' % (sid, it['scen'][:30], rec['sec'], ' '.join('%s=%s' % (k, v) for k, v in pair.items())))
            except Exception as e:
                traceback.print_exc(); failed.append(dict(sid=sid, error='%s: %s' % (type(e).__name__, e))); log('FAIL %04d %s' % (sid, failed[-1]['error']))
                for t in glob.glob(os.path.join(idir, '*.tmp.*')) + glob.glob(pn + '.tmp.*'):
                    try: os.remove(t)
                    except OSError: pass
                if isinstance(e, Refused) and ('pairing' in str(e) or 'differs' in str(e) or 'guard' in str(e)): break
        reads, refused = sorted(set(guard.log)), list(guard.refused)
    import torch
    sh = dict(version=VERSION, job=job, stage=a.stage, shard=a.shard, test=a.test, model=G.model, done=done, skipped=skipped, failed=failed, guard_reads_n=len(reads), guard_refused=refused,
              peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), sec=round(time.time() - t0, 1))
    jdump(os.path.join(base, 'shard_%s_%dof%d_j%s.json' % (a.stage, si, sn, job)), sh)
    ok = not failed and not refused and (len(done) + len(skipped) == len(mine))
    log('Z_EVAL_GEN_%s stage %s shard %s: %d done %d skipped %d failed' % ('OK' if ok else 'FAIL', a.stage, a.shard, len(done), len(skipped), len(failed))); return 0 if ok else 8


def plumbing(a):
    """the whole generation path (encoder -> ZSampler w1 -> decode -> w2 re-encode -> protocol map -> files) with the UNTRAINED initial arm on a
    SYNTHETIC 17-frame clip, inside GenGuard: no PIQ / Verified file may be read (zero reads required). Not an evaluation, nothing is scored."""
    PC = load_pc(); job = os.environ.get('SLURM_JOB_ID', 'x'); t0 = time.time()
    G = Gen(a, PC); PR = G.PR; base = os.path.join(DW, a.out, 'test_plumbing_%s' % job); os.makedirs(base, exist_ok=True)
    yy, xx = np.mgrid[0:PC.H, 0:PC.W]; f17 = np.stack([np.stack([(xx * 255 // PC.W + 7 * t) % 256, (yy * 255 // PC.H) % 256, np.full_like(xx, 60 + 5 * t)], -1) for t in range(17)]).astype(np.uint8)
    with PC.GenGuard() as guard:
        w1 = G.window(f17, 1, 'w1', repeat=True); w2 = G.window(w1['fr'][90:107], 1, 'w2')
        gen150 = np.concatenate([w1['fr'][17:107], w2['fr'][17:17 + PC.NKEEP_W2]], 0); xp, pinfo = PC.proto_map(w1['fr'][:17], gen150)
        PC.write_proto(os.path.join(base, 'proto_plumbing.mp4'), xp); PR.write_video(os.path.join(base, 'native_plumbing.mp4'), np.concatenate([w1['fr'][:17], gen150], 0), fps=30)
        reads, refused = sorted(set(guard.log)), list(guard.refused)
    import torch
    ok = (not reads and not refused and w1['info']['repeat']['bitwise_equal'] and w1['info']['context_rows_equal_prefix'] and w2['info']['context_rows_equal_prefix'] and w1['info']['sampler_eps_sha256_equal']
          and w2['info']['sampler_eps_sha256_equal'] and pinfo['idx_first'] == 18 and pinfo['idx_last'] == 166 and gen150.shape == (150, PC.H, PC.W, 3))
    rec = dict(version=VERSION, kind='plumbing (untrained initial state, synthetic frames; NOT an evaluation)', ok=ok, model=G.model, w1=w1['info'], w2=w2['info'], proto_info=pinfo,
               physiq_reads=reads, guard_refused=refused, peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), sec=round(time.time() - t0, 1))
    jdump(os.path.join(base, 'plumbing.json'), rec); log('Z_EVAL_PLUMBING_%s reads %d w1 %.0fs w2 %.0fs repeat %s' % ('OK' if ok else 'FAIL', len(reads), w1['info']['sec'], w2['info']['sec'], w1['info']['repeat'])); return 0 if ok else 8


if __name__ == '__main__':
    sys.exit(main())

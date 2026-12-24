#!/usr/bin/env python3
"""c_gen_r5c.py -- r5c (c_gen_r5.py kept; 2026-12-21, from real e2e prechecks): pins eval API r5.1 release api_r5_rel_f27713bac8b8c0b8 (0-dim state digest for bi, training-release binding); Env takes optional main_self / extra_mods (defaults = the formal values: this file, {}), so an outer precheck that imports this module can declare its own __main__ to the import audit (c_precheck_r5x was refused: real job 1750715). (r5 header follows) c_gen_r5.py -- session 4, mix21_eval part C, r5 (c_gen_r3.py kept unchanged). r5 pins session 4's eval API r5 READ-ONLY RELEASE srcfield/handoff/mix21_eval/api_r5_rel_9e9aba0713495430/mix21_eval_api_r5.py (sha 9e9aba0713495430..., reviewed / pinned by session 1): the hand-over sampler_spec must be the v4 dict {entry mix21_eval_api_r5.build_sampler, api = that release path, api_sha256 = that sha} (a string spec or another path / sha is refused), and every setup records the API's cross-path assembly digest (window.assembly; a sampler without one is refused) in rec.json / shard json model fields. (r3 header follows) c_gen_r3.py -- r3 pins mix21_eval_api_r4.py and calls
build_sampler(H, dev, main_self=<this file>, extra_mods={}) (GPU pre-check 1743161-4: r3 failed bidit_run.setup's import audit for every arm),
and adds the mode `precheck` (no PIQ: an isolated e2e HANDOFF -> the formal Env.setup -> a real mix21 pilot training prefix -> both windows).
(r2 header follows) c_gen_r2.py -- session 4, mix21_eval part C, r2 of c_gen.py (c_gen.py kept unchanged; it pins mix21_eval_api_r2). r2 pins session 1's
mix21_eval_api_r3.py (load_handoff reads ck['ident']['env_meta'] and cross-checks every HANDOFF provenance field) and adds the no-PIQ mode
`dryload` (load_handoff + static arm dispatch, no sampling, no Physics-IQ file). Otherwise identical to c_gen.py:
(c_gen.py header follows) session 4, mix21_eval part C (EVALUATION ONLY: no training, no tuning, no selection). Physics-IQ Verified generation of ONE final
mix21 checkpoint (arm in bi, fm, fmalign, fm1k, pa0, paback, joint; step 2500 only) through session 1's read-only evaluation API
(srcfield/handoff/mix21/mix21_eval_api.py: load_handoff(path), build_sampler(handoff, dev).window(frames17, prefix_rows, gen, key)), under the
round-20 protocol of job 1723994 -- the same as part B (b_gen.py) except that the model comes from the API:
  items     piq_common.items(): 198 take-1 views; file name = descriptions generated_video_name; the Verified 30 FPS conditioning clip
  window 1  read_conditioning: the LAST 17 frames -> to_grid 384 x 672 -> session-3 clean_video_prefix encoder alone (identity checked) -> prefix
            rows (1260, 96) -> sampler.window(frames17, rows, gen, 'piqv_%04d_w1') with gen = CUDA generator seeded u32('piq_bidi20/v1', 'sample',
            sid, 'w1') -> 107 frames. The returned rows must hold the given prefix rows unchanged in the context block (same prefix, checked).
  window 2  the arm's own frames 90..106 re-encoded alone -> window(..., 'piqv_%04d_w2'), seed (..., 'w2') -> keep frames 17..76; 150 frames
  mapping   piq_common.proto_map + write_proto (80 frames at 16 FPS, native 18..166, 324 x 576); protocol frames 1..48 = window 1 only
  pairing   per sample vs the 1723994 record: file name, conditioning sha, 17-frame sha, the noise sha of both windows (first torch.randn draw of
            the seeded generator, = rig.draw's video eps) -> required; window-1 prefix rows vs 1723994 -> recorded (sha equality, max |diff|)
  guard     piq_common.GenGuard around all per-sample work (no test-side path; data/physiq reads logged); the model is built before the guard
  blind     outputs go to runs/mix21_eval/C/gen_<ckpt sha256[:12]>/ (no arm name in the scored folder); the arm label is in rec / shard files only
Outputs: <gen>/items/<sid>/{rec.json, lat_w1.npy, lat_w2.npy, native.mp4, plan_w*.npz (only if the API returns small plan diagnostics)},
<gen>/proto/<generated_video_name>, <gen>/shard_<i>of<n>_j<job>.json. Resumable; never overwrites a finished sample.
Modes: run --handoff H --arm A --tag test|formal [--shard i/n] [--limit K] [--repeat-check]  |  selftest (CPU, mock API + mock encoder)  |
       dryload --handoff H --arm A --out JSON (CPU, no PIQ: pinned API, load_handoff, meta filled, ckpt sha / name, static dispatch target)
Exit: 0 all samples done and every required check true; 8 some samples failed; 7 refused (identity / handoff / guard / pairing)."""
import os, sys, json, time, shutil, hashlib, argparse, traceback, importlib.util, tempfile
sys.dont_write_bytecode = True
import numpy as np

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); LPD = DW + '/srcfield/lpd'
R20C = DW + '/srcfield/handoff/piq_bidi20'; R20OUT = DW + '/runs/plan_ahead_repro20/piq_bidi20/formal_step200'
R20_COMMON_SHA = 'cc874db91b2d2ec35146399db6b0df9a5443588e5241737900b2671603ea2f5f'
CVP_DIR = DW + '/srcfield/handoff/session3_B/clean_video_prefix_v1'
MODEL_DIR = DW + '/models/MiniMaxAI__MiniMax-H3'
PREFIX_INDEX = DW + '/runs/lpd-s5/clean_video_prefix/prefix_v1_gpu_r2/index.json'
PREFIX_INDEX_SHA = '1a1d671e54efb38613a4e74913bba8a597fb4ea333cd1606cb5191cf50516f33'
API_DIR = DW + '/srcfield/handoff/mix21_eval/api_r5_rel_f27713bac8b8c0b8'
API_ALLOWED = {'mix21_eval_api_r5': 'f27713bac8b8c0b876bf9ff1a5322fc36bc45b424ad887e1fede0300e26347da'}   # API r5.1 release (test 1750775 40/40); r5 9e9aba07 stays pinned in c_gen_r5.py
SELF_REL = os.path.relpath(os.path.realpath(os.path.abspath(__file__)), os.path.realpath(DW))
PILOT = DW + '/runs/mix21/snapshots/pilot_v1_human.json'
ARMS = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint'); FINAL_STEP = 2500
OUT_ROOT = DW + '/runs/mix21_eval/C'
NC, P, NL = 5, 252, 32
VERSION = 'mix21_eval c_gen r5c'
PLAN_KEEP_BYTES = 4 << 20


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def sha_np(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def api_entry(raw, H=None):
    """the API module named by HANDOFF.json sampler_spec.entry ('<module>.build_sampler') -> (module name, file or None if not pinned)"""
    spec = raw.get('sampler_spec', (H or {}).get('sampler_spec'))
    entry = spec.get('entry') if isinstance(spec, dict) else spec
    if not isinstance(entry, str) or not entry.endswith('.build_sampler'): return None, None
    mod = entry[:-len('.build_sampler')]
    if mod not in API_ALLOWED: return mod, None
    p = os.path.join(API_DIR, mod + '.py')                             # r5: the v4 dict must name exactly this release file and its pinned sha
    if not isinstance(spec, dict) or spec.get('api') != os.path.relpath(p, DW) or spec.get('api_sha256') != API_ALLOWED[mod]: return mod, None
    return mod, p


def assembly_of(sampler, Refused):
    """r5: the API's cross-path assembly digest (window.assembly) and its sha256 over canonical JSON; a sampler without one is refused"""
    asm = getattr(sampler, 'assembly', None)
    if not isinstance(asm, dict) or not asm: raise Refused('the sampler carries no assembly digest (window.assembly): not the pinned API r5')
    return asm, hashlib.sha256(json.dumps(asm, sort_keys=True, default=str).encode()).hexdigest()


def loaded_modules():
    """sha256 of every imported module file under the project's srcfield/ and the round-20 worktree (what the API actually loaded)"""
    out = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, '__file__', None)
        if isinstance(f, str) and f.endswith('.py') and (f.startswith(DW + '/srcfield/') or f.startswith(DW + '/.claude/worktrees/')) and os.path.exists(f):
            out[os.path.relpath(f, DW)] = sha_file(f)
    return dict(sorted(out.items()))


def to_np(x):
    import torch
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def norm_window(out):
    """API window output -> (rows (8064, 96) float32, frames (107, 384, 672, 3) uint8, extra dict). Accepts a (rows, frames) tuple or a dict."""
    if isinstance(out, dict): rows, fr, extra = out['rows'], out['frames'], {k: v for k, v in out.items() if k not in ('rows', 'frames')}
    else: rows, fr, extra = out[0], out[1], (out[2] if len(out) > 2 else {})
    rows = to_np(rows).astype(np.float32, copy=False); fr = to_np(fr) if not isinstance(fr, np.ndarray) else fr
    if fr.dtype != np.uint8: fr = np.clip(fr, 0, 255).astype(np.uint8)
    return rows.reshape(-1, 96), fr, extra


def handoff_ckpt_path(H, raw):
    for k in ('ckpt_path', 'checkpoint_path', 'checkpoint', 'ckpt', 'path'):
        for d in (H, raw):
            v = d.get(k) if isinstance(d, dict) else None
            if isinstance(v, str) and v.endswith('.pt'): return v if os.path.isabs(v) else os.path.join(DW, v)
            if isinstance(v, dict) and isinstance(v.get('path'), str): p = v['path']; return p if os.path.isabs(p) else os.path.join(DW, p)
    return None


class Env:
    """everything model-side: the API sampler, the prefix encoder, the noise draw; a mock version for the CPU self-test"""
    def __init__(self, a, PC, main_self=None, extra_mods=None):
        self.a, self.PC = a, PC; self.main_self = main_self or SELF_REL; self.extra_mods = dict(extra_mods or {})   # r5c: defaults = the formal values

    def setup(self):
        import torch
        a, PC = self.a, self.PC; Refused = PC.Refused
        raw = json.load(open(a.handoff)); self.handoff_sha = sha_file(a.handoff)
        mod, apath = api_entry(raw)
        if apath is None: raise Refused('handoff sampler_spec entry names %r, not a pinned API module %s' % (mod, sorted(API_ALLOWED)))
        if a.mock:
            API = load_module('mix21_eval_api_mock', a.mock); self.dev = torch.device('cpu')
        else:
            if sha_file(apath) != API_ALLOWED[mod]: raise Refused('%s sha256 differs from the pinned %s' % (apath, API_ALLOWED[mod]))
            API = load_module(mod, apath); self.dev = torch.device('cuda'); torch.cuda.set_device(0)
        self.api_sha, self.api_mod = sha_file(API.__file__), mod
        H = API.load_handoff(a.handoff)
        if H.get('arm') != a.arm or int(H.get('step', -1)) != FINAL_STEP: raise Refused('handoff arm / step %s / %s, expected %s / %d' % (H.get('arm'), H.get('step'), a.arm, FINAL_STEP))
        ck = handoff_ckpt_path(H, raw)
        if ck is None or not os.path.exists(ck) or not os.path.basename(ck).endswith('step2500.pt'): raise Refused('final checkpoint path missing / not step 2500: %s' % ck)
        ck_sha = sha_file(ck)
        if ck_sha != H.get('ckpt_sha256'): raise Refused('checkpoint sha256 %s != handoff %s' % (ck_sha, H.get('ckpt_sha256')))
        self.H, self.ck, self.ck_sha = H, ck, ck_sha
        self.sampler = API.build_sampler(H, self.dev, main_self=self.main_self, extra_mods=dict(self.extra_mods)); self.modules = loaded_modules()   # r4: __main__ declared; API adds itself
        self.assembly, self.assembly_sha = assembly_of(self.sampler, Refused)                     # r5
        if a.mock:
            self.encode = lambda f17: torch.from_numpy(np.tile(np.asarray(f17, np.float32).mean(axis=(0, 1, 2))[None, :1], (NC * P, 96)) / 255.0)
            self.enc_sha, self.flags = 'mock', {}
            self.check_flags = lambda: {}
        else:
            for p_ in (LPD, CVP_DIR):
                if p_ not in sys.path: sys.path.insert(0, p_)
            import cache_lat as CL, clean_video_prefix as CVP
            CVP.preload(); R2B = CVP._module('h_prefix_r2b_core'); import clean_video_prefix_gpu_r2 as CVG
            if PC.sha256_file(PREFIX_INDEX) != PREFIX_INDEX_SHA: raise Refused('prefix index is not the pinned file')
            enc_sha = CVP.jsha(R2B.encoder_identity(os.path.join(MODEL_DIR, 'vae'), CVG.ENC_CODE)); want = json.load(open(PREFIX_INDEX))['encoder_identity_sha256']
            r20_enc = {json.load(open(os.path.join(R20OUT, f)))['encoder_identity_sha256'] for f in os.listdir(R20OUT) if f.startswith('shard_') and f.endswith('.json')}
            if not (enc_sha == want and {enc_sha} == r20_enc): raise Refused('encoder identity %s != prefix index %s / 1723994 %s' % (enc_sha, want, r20_enc))
            smp = CL.load_sampler(MODEL_DIR, self.dev); CVP.enc_ctx_fn()
            self.encode = lambda f17: CVP.encode_prefix(smp, CVP.PrefixFrames(np.ascontiguousarray(f17), {}), torch)
            self.enc_sha = enc_sha; self.flags = R2B.set_flags(torch.backends, 'A')
            self.check_flags = lambda: R2B.read_flags(torch.backends)
        return dict(arm=a.arm, step=FINAL_STEP, handoff=os.path.relpath(a.handoff, DW), handoff_sha256=self.handoff_sha, api_module=self.api_mod, api_sha256=self.api_sha, main_self=self.main_self, extra_mods_declared=dict(self.extra_mods), ckpt=os.path.relpath(ck, DW) if ck.startswith(DW) else ck,
                    ckpt_sha256=ck_sha, encoder_identity_sha256=self.enc_sha, flags_at_setup=self.flags, sampler_spec=raw.get('sampler_spec', H.get('sampler_spec')), loaded_modules_sha256=self.modules,
                    assembly=self.assembly, assembly_sha256=self.assembly_sha)

    def noise_sha(self, seed):
        import torch
        g = torch.Generator(device=self.dev); g.manual_seed(seed)
        return sha_np(torch.randn(NL * P, 96, device=self.dev, generator=g).cpu().numpy())

    def window(self, frames17, sid, wk, repeat):
        import torch
        PC = self.PC; flags = self.check_flags()
        rows = self.encode(frames17); rows_np = to_np(rows).astype(np.float32)
        if rows_np.shape != (NC * P, 96): raise PC.Refused('prefix rows %s' % (rows_np.shape,))
        seed = PC.u32(PC.TAG, 'sample', int(sid), wk); key = 'piqv_%04d_%s' % (int(sid), wk); nsha = self.noise_sha(seed)
        gen = torch.Generator(device=self.dev); gen.manual_seed(seed); ts = time.time()
        with torch.no_grad(): x, fr, extra = norm_window(self.sampler.window(np.ascontiguousarray(frames17), rows, gen, key))
        if x.shape != (NL * P, 96) or fr.shape != (107, PC.H, PC.W, 3): raise PC.Refused('window output rows %s frames %s' % (x.shape, fr.shape))
        ctx_equal = bool(np.array_equal(x[:NC * P], rows_np))
        rep = None
        if repeat:
            gen.manual_seed(seed)
            with torch.no_grad(): x2, _, _ = norm_window(self.sampler.window(np.ascontiguousarray(frames17), rows, gen, key))
            rep = dict(bitwise_equal=bool(np.array_equal(x, x2)), max_abs_diff=float(np.abs(x - x2).max()))
        ex = {}
        for k, v in extra.items():
            if isinstance(v, (str, bool, int, float)) or v is None: ex[k] = v; continue
            try:
                arr = to_np(v)
                if arr.dtype == object: raise TypeError('object array')
                ex[k] = dict(shape=list(arr.shape), dtype=str(arr.dtype), sha256=sha_np(arr), bytes=int(arr.nbytes)) if arr.ndim else float(arr)
            except Exception: ex[k] = str(v)[:300]
        plan = {k: to_np(v) for k, v in extra.items() if hasattr(v, 'shape') and int(np.prod(v.shape)) > 1}
        api_eps = extra.get('video_eps_sha256')                                   # an API may report its own video eps hash (session 10's joint does)
        ex['api_video_eps_sha256_equal'] = (api_eps == nsha) if isinstance(api_eps, str) else None
        if sum(a_.nbytes for a_ in plan.values()) > PLAN_KEEP_BYTES: plan = {}
        return dict(x=x, fr=fr, rows=rows_np, plan=plan, info=dict(seed=seed, key=key, noise_sha256=nsha, rows_sha256=sha_np(rows_np), frames17_sha256=PC.sha256_bytes(np.ascontiguousarray(frames17).tobytes()),
                                                                  context_rows_equal_prefix=ctx_equal, flags=flags, sec=round(time.time() - ts, 1), repeat=rep, extra=ex))


def run(a, items_override=None, out_root=OUT_ROOT, r20out=R20OUT):
    t0 = time.time()
    PC = load_module('piq_common', R20C + '/piq_common.py')
    if PC.sha256_file(R20C + '/piq_common.py') != R20_COMMON_SHA: raise RuntimeError('piq_common.py is not the file of the 1723994 generation')
    Refused = PC.Refused
    if a.arm not in ARMS: raise Refused('unknown arm %s' % a.arm)
    E = Env(a, PC); model = E.setup()
    gdir = os.path.join(out_root, 'gen_%s' % E.ck_sha[:12]) if a.tag == 'formal' else os.path.join(out_root, '%s_test_%s' % (a.arm, E.ck_sha[:12]))
    os.makedirs(os.path.join(gdir, 'items'), exist_ok=True); os.makedirs(os.path.join(gdir, 'proto'), exist_ok=True)
    if PC.PROTO_DIR not in sys.path: sys.path.insert(0, PC.PROTO_DIR)
    import protocol as PR
    its = items_override if items_override is not None else PC.items(); si, sn = (int(x) for x in a.shard.split('/')); mine = its[si::sn]
    if a.limit: mine = mine[:a.limit]
    log('SETUP %s; shard %d/%d: %d samples -> %s' % ({k: model[k] for k in ('arm', 'step', 'ckpt_sha256', 'api_sha256', 'encoder_identity_sha256')}, si, sn, len(mine), os.path.relpath(gdir, DW) if gdir.startswith(DW) else gdir))
    done, failed = [], []
    with PC.GenGuard() as guard:
        for it in mine:
            sid = it['sid']; idir = os.path.join(gdir, 'items', '%04d' % sid); pn = os.path.join(gdir, 'proto', it['name'])
            if os.path.exists(os.path.join(idir, 'rec.json')) and os.path.exists(pn): log('SKIP %04d done' % sid); continue
            tmp = os.path.join(gdir, 'items', '.%04d.tmp.%s' % (sid, os.environ.get('SLURM_JOB_ID', 'x')))
            try:
                if os.path.lexists(tmp): shutil.rmtree(tmp)
                os.makedirs(tmp); ts0 = time.time()
                r20 = json.load(open(os.path.join(r20out, 'items', '%04d' % sid, 'rec.json')))
                f17, cmeta = it['reader'](it) if 'reader' in it else PC.read_conditioning(it['cond'])
                w1 = E.window(f17, sid, 'w1', a.repeat_check); w2 = E.window(w1['fr'][90:107], sid, 'w2', a.repeat_check)
                gen150 = np.concatenate([w1['fr'][17:107], w2['fr'][17:17 + PC.NKEEP_W2]], 0)
                if gen150.shape != (150, PC.H, PC.W, 3): raise Refused('gen150 %s' % (gen150.shape,))
                r20_rows = np.load(os.path.join(r20out, 'items', '%04d' % sid, 'lat_bi_w1.npy'), mmap_mode='r')[:NC * P]
                pair = dict(name=r20['name'] == it['name'], cond_sha256=r20['cond']['cond_sha256'] == cmeta['cond_sha256'], frames17_w1=r20['w1']['frames17_sha256'] == w1['info']['frames17_sha256'] == cmeta['frames17_sha256'],
                            noise_w1=r20['arms']['bi']['noise_w1'] == w1['info']['noise_sha256'], noise_w2=r20['arms']['bi']['noise_w2'] == w2['info']['noise_sha256'],
                            context_rows_equal_prefix=w1['info']['context_rows_equal_prefix'] and w2['info']['context_rows_equal_prefix'],
                            api_video_eps_not_contradicting=w1['info']['extra'].get('api_video_eps_sha256_equal') is not False and w2['info']['extra'].get('api_video_eps_sha256_equal') is not False,
                            rows_w1_sha_equal=r20['w1']['rows_sha256'] == w1['info']['rows_sha256'], rows_w1_max_abs_diff=float(np.abs(np.asarray(r20_rows, np.float32) - w1['rows']).max()))
                req = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'noise_w2', 'context_rows_equal_prefix', 'api_video_eps_not_contradicting') if not a.mock else ('name', 'context_rows_equal_prefix', 'api_video_eps_not_contradicting')
                if not all(pair[k] for k in req): raise Refused('pairing with 1723994 failed: %s' % {k: pair[k] for k in req})
                np.save(os.path.join(tmp, 'lat_w1.npy'), w1['x']); np.save(os.path.join(tmp, 'lat_w2.npy'), w2['x'])
                for wk, w in (('w1', w1), ('w2', w2)):
                    if w['plan']: np.savez_compressed(os.path.join(tmp, 'plan_%s.npz' % wk), **w['plan'])
                ctx17 = w1['fr'][:17]; npath = os.path.join(tmp, 'native.mp4')
                xp, pinfo = PC.proto_map(ctx17, gen150)
                if pinfo['idx_first'] != 18 or pinfo['idx_last'] != 166: raise Refused('protocol indices %s..%s' % (pinfo['idx_first'], pinfo['idx_last']))
                PR.write_video(npath, np.concatenate([ctx17, gen150], 0), fps=30); ptmp = os.path.join(tmp, 'proto.mp4'); PC.write_proto(ptmp, xp)
                steps = np.abs(np.diff(gen150.astype(np.float32), axis=0)).reshape(149, -1).mean(1)
                rec = dict(version=VERSION, sid=sid, view=it['view'], scenario=it['scen'], category=it['cat'], name=it['name'], arm=a.arm, model=model, cond=cmeta,
                           w1=w1['info'], w2=w2['info'], pair_1723994=pair, gen150_sha256=sha_np(gen150), frames_distinct=int(len({PC.sha256_bytes(f.tobytes()) for f in gen150})),
                           native_mp4_sha256=sha_file(npath), proto_sha256=sha_file(ptmp), proto_info=pinfo, proto_frames_1_48_from='native 18..106 (window 1 only)',
                           boundary=dict(seam_mae_w2first_vs_w1last=float(np.abs(w2['fr'][17].astype(np.float32) - w1['fr'][106].astype(np.float32)).mean()), median_step_gen=float(np.median(steps)), step_at_boundary=float(steps[89])),
                           text='empty prompt (built by the API sampler); no Verified prompt', guard_physiq_reads=sorted(set(os.path.relpath(x, DW) for x in guard.log)), sec=round(time.time() - ts0, 1))
                with open(os.path.join(tmp, 'rec.json'), 'w') as f: json.dump(rec, f, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
                if os.path.lexists(idir): shutil.rmtree(idir)
                os.replace(tmp, idir); os.replace(os.path.join(idir, 'proto.mp4'), pn)
                done.append(dict(sid=sid, sec=rec['sec'], rows_w1_sha_equal=pair['rows_w1_sha_equal'], rows_w1_max_abs_diff=pair['rows_w1_max_abs_diff']))
                log('DONE %04d %s | w1 %.0fs w2 %.0fs | pair %s%s' % (sid, it['scen'][:32], w1['info']['sec'], w2['info']['sec'], ' '.join('%s=%s' % (k, pair[k]) for k in pair),
                                                                   ' | repeat w1 %s w2 %s' % (w1['info']['repeat'], w2['info']['repeat']) if a.repeat_check else ''))
            except Exception as e:
                traceback.print_exc(); failed.append(dict(sid=sid, error='%s: %s' % (type(e).__name__, e))); log('FAIL %04d %s' % (sid, failed[-1]['error']))
                if os.path.lexists(tmp): shutil.rmtree(tmp, ignore_errors=True)
                if isinstance(e, Refused) and ('read guard' in str(e) or 'pairing' in str(e)): raise
        guard_reads = sorted(set(guard.log)); guard_refused = list(guard.refused)
    import torch
    shard = dict(version=VERSION, job=os.environ.get('SLURM_JOB_ID'), shard=a.shard, tag=a.tag, arm=a.arm, model=model, encoder_identity_sha256=E.enc_sha, flags_at_setup=E.flags,
                 piq_common_sha256=R20_COMMON_SHA, self_sha256=sha_file(os.path.abspath(__file__)), done=done, failed=failed, guard_reads_n=len(guard_reads), guard_refused=guard_refused,
                 sec=round(time.time() - t0, 1), text='empty prompt; not the Verified prompts; one run per view', peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() and not a.mock else None)
    sj = os.path.join(gdir, 'shard_%dof%d_j%s.json' % (si, sn, os.environ.get('SLURM_JOB_ID', 'x')))
    with open(sj, 'w') as f: json.dump(shard, f, indent=1, sort_keys=True)
    log('C_GEN_SHARD_%s %d done, %d failed -> %s' % ('OK' if not failed else 'PARTIAL', len(done), len(failed), sj)); return (not failed), gdir


# ------------------------------------------------------------------ CPU self-test (mock API, mock encoder; no GPU, no real checkpoint)
MOCK_API = r'''
import json, os, hashlib, numpy as np, torch
FINAL = 2500
def load_handoff(path):
    d = json.load(open(path))
    if int(d['step']) != FINAL or 'seg_' in os.path.basename(d['ckpt_path']): raise ValueError('not final')
    return dict(arm=d['arm'], step=int(d['step']), ckpt_sha256=d['ckpt_sha256'], ckpt_path=d['ckpt_path'], sampler_spec=d['sampler_spec'])
class S:
    assembly = dict(mock=True, api='mock r5', arm_state_round_trip=True)      # r5: API r5 windows carry .assembly
    def window(self, frames17, prefix_rows, gen, key):
        eps = torch.randn(8064, 96, generator=gen)
        x = eps.clone(); x[:1260] = torch.as_tensor(prefix_rows, dtype=torch.float32)
        base = np.asarray(frames17[-1], np.int64)
        fr = np.stack([np.clip(base + (int(abs(float(eps[1260 + t, 0])) * 40) + t) % 50, 0, 255).astype(np.uint8) for t in range(107)])
        fr[:17] = frames17
        return dict(rows=x, frames=fr, plan=torch.zeros(27, 252, 3) + float(eps[0, 0]))
def build_sampler(H, dev, main_self=None, extra_mods=None):
    if not main_self: raise ValueError('build_sampler needs main_self')
    json.dump(dict(main_self=main_self, extra_mods=extra_mods), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mock_calls.json'), 'w'))
    return S()
'''


def selftest():
    import torch
    ok = []
    def case(name, good, info=''): ok.append((name, bool(good))); print('%s %s %s' % ('ok' if good else 'FAIL', name, info), flush=True)
    td = tempfile.mkdtemp(prefix='c_gen_selftest_', dir=os.environ.get('TMPDIR') or None)
    try:
        PC = load_module('piq_common', R20C + '/piq_common.py')
        api = os.path.join(td, 'mock_api.py'); open(api, 'w').write(MOCK_API)
        PIN5 = os.path.join(API_DIR, 'mix21_eval_api_r5.py')            # r5: the v4 spec dict names the pinned release file + sha
        SPEC5 = dict(entry='mix21_eval_api_r5.build_sampler', api=os.path.relpath(PIN5, DW), api_sha256=API_ALLOWED['mix21_eval_api_r5'])
        ck = os.path.join(td, 'ckpt_step2500.pt'); open(ck, 'wb').write(b'mock checkpoint')
        hand = os.path.join(td, 'HANDOFF.json'); json.dump(dict(arm='fm', step=2500, ckpt_path=ck, ckpt_sha256=sha_file(ck), sampler_spec=SPEC5), open(hand, 'w'))
        r20 = os.path.join(td, 'r20'); its = []
        rng = np.random.default_rng(7)
        for sid in (1, 2, 3):
            d = os.path.join(r20, 'items', '%04d' % sid); os.makedirs(d)
            f17 = rng.integers(0, 256, (17, 384, 672, 3), dtype=np.uint8); cm = dict(cond_sha256='c%d' % sid, frames17_sha256=PC.sha256_bytes(f17.tobytes()))
            name = '%04d_perspective-left_mock-%d.mp4' % (sid, sid)
            json.dump(dict(name=name, cond=dict(cond_sha256=cm['cond_sha256']), w1=dict(frames17_sha256=cm['frames17_sha256'], rows_sha256='x'), arms=dict(bi=dict(noise_w1='n', noise_w2='n'))), open(os.path.join(d, 'rec.json'), 'w'))
            np.save(os.path.join(d, 'lat_bi_w1.npy'), np.zeros((8064, 96), np.float32))
            its.append(dict(sid=sid, view='perspective-left', scen='mock-%d.mp4' % sid, cat='mock', name=name, f17=f17, cm=cm, reader=lambda it: (it['f17'], it['cm'])))
        A = lambda **k: argparse.Namespace(**dict(dict(handoff=hand, arm='fm', tag='formal', shard='0/1', limit=0, repeat_check=False, mock=api), **k))
        good, gdir = run(A(), items_override=its, out_root=os.path.join(td, 'C'), r20out=r20)
        case('mock_run_completes', good and len(os.listdir(os.path.join(gdir, 'proto'))) == 3, gdir)
        case('blind_folder_named_by_ckpt_sha', os.path.basename(gdir) == 'gen_%s' % sha_file(ck)[:12])
        r = json.load(open(os.path.join(gdir, 'items', '0001', 'rec.json')))
        case('rec_fields', all(k in r for k in ('pair_1723994', 'proto_info', 'frames_distinct', 'w1', 'w2', 'boundary', 'guard_physiq_reads', 'model')) and r['model']['ckpt_sha256'] == sha_file(ck))
        case('loaded_modules_recorded', any(k.endswith('piq_common.py') for k in r['model']['loaded_modules_sha256']), str(sorted(r['model']['loaded_modules_sha256'])[:4]))
        case('context_rows_equal_prefix', r['pair_1723994']['context_rows_equal_prefix'] is True)
        case('proto_indices', r['proto_info']['idx_first'] == 18 and r['proto_info']['idx_last'] == 166 and r['proto_info']['n_out'] == 80)
        case('plan_saved_small', os.path.exists(os.path.join(gdir, 'items', '0001', 'plan_w1.npz')) and r['w1']['extra']['plan']['shape'] == [27, 252, 3])
        case('seeds_round20', r['w1']['seed'] == PC.u32('piq_bidi20/v1', 'sample', 1, 'w1') and r['w2']['seed'] == PC.u32('piq_bidi20/v1', 'sample', 1, 'w2') and r['w1']['key'] == 'piqv_0001_w1')
        mt = os.path.getmtime(os.path.join(gdir, 'items', '0001', 'rec.json')); good2, _ = run(A(), items_override=its, out_root=os.path.join(td, 'C'), r20out=r20)
        case('resume_skips_done', good2 and os.path.getmtime(os.path.join(gdir, 'items', '0001', 'rec.json')) == mt)
        good3, g3 = run(A(tag='test', limit=1, repeat_check=True), items_override=its, out_root=os.path.join(td, 'C'), r20out=r20)
        r3 = json.load(open(os.path.join(g3, 'items', '0001', 'rec.json')))
        case('test_folder_separate_and_repeat_recorded', good3 and g3 != gdir and r3['w1']['repeat']['bitwise_equal'] is True)
        for nm, k in (('refuses_wrong_arm', dict(arm='bi')),):
            try: run(A(**k), items_override=its, out_root=os.path.join(td, 'C2'), r20out=r20); case(nm, False, 'not refused')
            except Exception as e: case(nm, type(e).__name__ == 'Refused', '%s: %s' % (type(e).__name__, e))
        hand2 = os.path.join(td, 'H2.json'); json.dump(dict(arm='fm', step=1250, ckpt_path=ck, ckpt_sha256=sha_file(ck), sampler_spec=SPEC5), open(hand2, 'w'))
        try: run(A(handoff=hand2), items_override=its, out_root=os.path.join(td, 'C3'), r20out=r20); case('refuses_non_final_step', False, 'not refused')
        except Exception as e: case('refuses_non_final_step', 'not final' in str(e), '%s: %s' % (type(e).__name__, e))     # r5: the reason is checked (a spec refusal would have passed r3's case)
        hand3 = os.path.join(td, 'H3.json'); json.dump(dict(arm='fm', step=2500, ckpt_path=ck, ckpt_sha256='0' * 64, sampler_spec=SPEC5), open(hand3, 'w'))
        try: run(A(handoff=hand3), items_override=its, out_root=os.path.join(td, 'C4'), r20out=r20); case('refuses_ckpt_sha_mismatch', False, 'not refused')
        except Exception as e: case('refuses_ckpt_sha_mismatch', type(e).__name__ == 'Refused' and 'sha256' in str(e), '%s: %s' % (type(e).__name__, e))
        ck2 = os.path.join(td, 'ckpt_step1250.pt'); open(ck2, 'wb').write(b'mid'); hand4 = os.path.join(td, 'H4.json')
        json.dump(dict(arm='fm', step=2500, ckpt_path=ck2, ckpt_sha256=sha_file(ck2), sampler_spec=SPEC5), open(hand4, 'w'))
        try: run(A(handoff=hand4), items_override=its, out_root=os.path.join(td, 'C5'), r20out=r20); case('refuses_intermediate_file_name', False, 'not refused')
        except Exception as e: case('refuses_intermediate_file_name', type(e).__name__ == 'Refused' and 'step 2500' in str(e), '%s: %s' % (type(e).__name__, e))
        hand5 = os.path.join(td, 'H5.json'); json.dump(dict(arm='fm', step=2500, ckpt_path=ck, ckpt_sha256=sha_file(ck), sampler_spec=dict(entry='mix21_eval_api.build_sampler')), open(hand5, 'w'))
        try: run(A(handoff=hand5), items_override=its, out_root=os.path.join(td, 'C6'), r20out=r20); case('refuses_unpinned_api_entry', False, 'not refused')
        except Exception as e: case('refuses_unpinned_api_entry', type(e).__name__ == 'Refused' and 'pinned API' in str(e), '%s: %s' % (type(e).__name__, e))
        case('api_module_recorded', r['model']['api_module'] == 'mix21_eval_api_r5', r['model']['api_module'])
        case('build_sampler_got_main_self', json.load(open(os.path.join(td, 'mock_calls.json')))['main_self'] == SELF_REL and r['model']['main_self'] == SELF_REL, SELF_REL)
        ms2, ex2 = 'srcfield/handoff/mix21_eval/c_precheck_r5x2.py', {'c_gen_r5c': SELF_REL}                      # r5c (appended): Env overrides reach the API
        m2 = Env(A(), PC, main_self=ms2, extra_mods=ex2).setup(); mc = json.load(open(os.path.join(td, 'mock_calls.json')))
        case('r5c_env_override_reaches_build_sampler', mc['main_self'] == ms2 and mc['extra_mods'] == ex2 and m2['main_self'] == ms2 and m2['extra_mods_declared'] == ex2, str(mc))
        m3 = Env(A(), PC).setup(); mc3 = json.load(open(os.path.join(td, 'mock_calls.json')))
        case('r5c_env_default_is_formal', mc3['main_self'] == SELF_REL and mc3['extra_mods'] == {} and m3['extra_mods_declared'] == {}, str(mc3))
        # schema compatibility with b_collect.py (the scoring gate): every field it reads from rec.json and shard json is present
        sh = json.load(open(sorted(f for f in [os.path.join(gdir, x) for x in os.listdir(gdir)] if os.path.basename(f).startswith('shard_'))[0]))
        need_pair = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'noise_w2', 'rows_w1_sha_equal', 'rows_w1_max_abs_diff')
        rec_ok = all(k in r['pair_1723994'] for k in need_pair) and all(k in r['proto_info'] for k in ('idx_first', 'idx_last', 'n_repeated')) and 'flags' in r['w1'] and 'flags' in r['w2'] \
            and all(k in r['boundary'] for k in ('seam_mae_w2first_vs_w1last', 'median_step_gen')) and all(k in r for k in ('frames_distinct', 'guard_physiq_reads', 'sec', 'proto_sha256', 'name'))
        sh_ok = all(k in sh for k in ('job', 'shard', 'done', 'failed', 'peak_gib', 'sec', 'guard_refused', 'encoder_identity_sha256', 'self_sha256', 'arm')) and 'ckpt_sha256' in sh['model']
        case('schema_matches_b_collect', rec_ok and sh_ok, 'rec %s shard %s' % (rec_ok, sh_ok))
        # ---- r5 cases (appended; the cases above are r3's with the v4 spec form)
        asm = dict(mock=True, api='mock r5', arm_state_round_trip=True)
        case('assembly_recorded_in_rec_and_shard', r['model'].get('assembly') == asm and r['model'].get('assembly_sha256') == hashlib.sha256(json.dumps(asm, sort_keys=True).encode()).hexdigest()
             and sh['model'].get('assembly_sha256') == r['model']['assembly_sha256'], str(r['model'].get('assembly_sha256'))[:12])
        case('pinned_release_file_exists_with_pinned_sha', os.path.isfile(PIN5) and sha_file(PIN5) == API_ALLOWED['mix21_eval_api_r5'], os.path.relpath(PIN5, DW))
        api_na = os.path.join(td, 'mock_api_noasm.py'); open(api_na, 'w').write(MOCK_API.replace("    assembly = dict(mock=True, api='mock r5', arm_state_round_trip=True)      # r5: API r5 windows carry .assembly\n", ''))
        try: run(A(mock=api_na), items_override=its, out_root=os.path.join(td, 'C7'), r20out=r20); case('refuses_sampler_without_assembly', False, 'not refused')
        except Exception as e: case('refuses_sampler_without_assembly', type(e).__name__ == 'Refused' and 'assembly' in str(e), '%s: %s' % (type(e).__name__, e))
        for nm, sp in (('refuses_spec_string_form', 'mix21_eval_api_r5.build_sampler'), ('refuses_spec_other_api_path', dict(SPEC5, api='srcfield/handoff/mix21_eval/mix21_eval_api_r5.py')),
                       ('refuses_spec_other_api_sha', dict(SPEC5, api_sha256='0' * 64)), ('refuses_spec_without_api_fields', dict(entry='mix21_eval_api_r5.build_sampler'))):
            hx = os.path.join(td, 'H_%s.json' % nm); json.dump(dict(arm='fm', step=2500, ckpt_path=ck, ckpt_sha256=sha_file(ck), sampler_spec=sp), open(hx, 'w'))
            try: run(A(handoff=hx), items_override=its, out_root=os.path.join(td, 'C_' + nm), r20out=r20); case(nm, False, 'not refused')
            except Exception as e: case(nm, type(e).__name__ == 'Refused' and 'pinned API' in str(e), '%s: %s' % (type(e).__name__, e))
        hx = os.path.join(td, 'H_dry.json'); json.dump(dict(arm='fm', step=2500, ckpt_path=ck, ckpt_sha256=sha_file(ck), sampler_spec=dict(SPEC5, api_sha256='1' * 64)), open(hx, 'w'))
        dr = dry_load(hx, 'fm'); case('dryload_refuses_unpinned_spec_before_loading', dr['checks'].get('api_pinned') is False and dr['ok'] is False, str(dr['checks']))
    finally: shutil.rmtree(td, ignore_errors=True)
    bad = [n for n, g in ok if not g]
    print('C_GEN_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


# ------------------------------------------------------------------ no-PIQ dry load (session 1's e2e handoffs; no sampling, no GPU)
# r5: no static dispatch table. The arm module / factory come from the hand-over v4 registry_entry, which API r5's load_handoff has already
# checked against the release MANIFEST, the release REGISTRY (AST) and the module sha. dry_load checks here only that the names exist (AST).
OWNER_EVAL = {'pa0': ('build_sampler',), 'paback': ('build_sampler',), 'joint': ('build_sampler',)}   # owner arms: their eval entry, beside the factory


def dry_load(handoff, arm):
    """pinned API -> load_handoff (CPU) -> arm / step / ckpt name / sha / meta / lora -> r5: the v4 registry_entry the API verified and the
    factory (+ owner build_sampler) defined in that module (AST; no model is built). Run inside piq_common.GenGuard: any Physics-IQ read fails."""
    import ast
    PC = load_module('piq_common', R20C + '/piq_common.py'); R = dict(version=VERSION, arm=arm, handoff=handoff, checks={}); C = R['checks']
    raw = json.load(open(handoff)); mod, apath = api_entry(raw); R['api_module'] = mod
    C['api_pinned'] = bool(apath) and sha_file(apath) == API_ALLOWED.get(mod)
    if not C['api_pinned']: R['ok'] = False; return R
    with PC.GenGuard() as g:
        API = load_module(mod, apath); H = API.load_handoff(handoff); ck = handoff_ckpt_path(H, raw)
        C['arm'] = H.get('arm') == arm and arm in ARMS
        C['step_2500_int'] = isinstance(raw.get('step'), int) and not isinstance(raw.get('step'), bool) and raw['step'] == FINAL_STEP and int(H.get('step')) == FINAL_STEP
        C['ckpt_final_name'] = bool(ck) and os.path.basename(ck) == 'ckpt_step2500.pt'
        C['ckpt_sha'] = bool(ck) and os.path.exists(ck) and sha_file(ck) == H.get('ckpt_sha256')
        meta = H.get('meta') or {}; R['meta'] = {k: meta.get(k) for k in sorted(meta)}
        C['meta_filled'] = all(meta.get(k) for k in ('whitelist_sha256', 'gate_sha256', 'schedule_digest', 'core_sha256'))
        C['lora_present'] = bool(H.get('lora')); R['n_lora_modules'] = len(H.get('lora') or {})
        V4 = H.get('v4') or {}; re_ = V4.get('registry_entry') or {}; rl = V4.get('release') or {}   # r5: verified by the API's load_handoff
        C['v4_registry_entry_verified'] = bool(re_) and bool(rl) and re_.get('arm') == arm
        rel = re_.get('module'); fns = (re_.get('factory'),) + OWNER_EVAL.get(arm, ())
        names = set()
        if rel and os.path.isfile(os.path.join(DW, rel)):
            tree = ast.parse(open(os.path.join(DW, rel)).read()); names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        C['dispatch_entries_defined'] = bool(rel) and all(f in names for f in fns)
        R['dispatch'] = dict(module=rel, sha256=sha_file(os.path.join(DW, rel)) if rel and os.path.isfile(os.path.join(DW, rel)) else None, entries=list(fns),
                             registry_entry=re_, release=rl)
    C['no_physiq_read'] = not g.log and not g.refused; R['ok'] = all(C.values()); return R


# ------------------------------------------------------------------ precheck: positive control on an isolated e2e HANDOFF (no PIQ)
def precheck(a):
    """the formal Env.setup (pinned API, load_handoff, ckpt sha / name, build_sampler(main_self=this file)) on an e2e HANDOFF that is NOT under
    runs/mix21/eval_handoff, then the session-3 encoder on a REAL mix21 pilot training clip (frames 0..16; stored training prefix rows compared),
    then window 1 and window 2 (own frames 90..106) inside piq_common.GenGuard. Nothing is written outside --out."""
    import torch
    if '/runs/mix21/eval_handoff/' in os.path.realpath(a.handoff): raise SystemExit('precheck refuses a real eval_handoff: %s' % a.handoff)
    PC = load_module('piq_common', R20C + '/piq_common.py'); os.makedirs(a.out, exist_ok=True)
    R = dict(version=VERSION, mode='precheck', arm=a.arm, handoff=a.handoff, main_self=SELF_REL, physiq='none (GenGuard around both windows)', checks={}, timing={}); t0 = time.time()
    out = os.path.join(a.out, 'PRECHECK_%s.json' % a.arm); rc = 8
    try:
        E = Env(a, PC); ts = time.time(); R['model'] = E.setup(); R['timing']['setup_s'] = round(time.time() - ts, 1); R['checks']['setup'] = True
        S = json.load(open(PILOT)); dom = 'wisa' if a.arm in ('fm1k', 'paback') else 'nv'; it = next(r for r in S['items'] if r['domain'] == dom)
        R['pilot'] = dict(id=it['id'], domain=dom, clip=it['clip'], snapshot_sha256=sha_file(PILOT)); R['checks']['pilot_clip_sha'] = sha_file(os.path.join(DW, it['clip'])) == it['clip_sha256']
        import clean_video_prefix as CVP
        pf = CVP.read_prefix_frames(os.path.join(DW, it['clip'])); f17 = np.array(pf.array()); R['checks']['pilot_prefix_sha'] = pf.meta.get('frames_sha256') == it.get('prefix_sha256')
        rows = E.encode(f17); rows_np = to_np(rows).astype(np.float32)
        p_, j = it['latent_ref'].split('#'); tr = np.asarray(np.load(os.path.join(DW, 'runs/mix21', p_))['prefix_rows'][int(j)], np.float32)
        R['checks']['prefix_rows_equal_training_rows'] = bool(tr.shape == rows_np.shape and np.array_equal(tr, rows_np))
        dev = E.dev; torch.cuda.reset_peak_memory_stats(); wins = {}
        with PC.GenGuard() as g:
            fr_in = f17
            for wk in ('w1', 'w2'):
                rw = E.encode(fr_in) if wk == 'w2' else rows; seed = u32_local('mix21_eval/precheck_v1', 'sample', it['id'], wk); gen = torch.Generator(device=dev); gen.manual_seed(seed)
                nsha = E.noise_sha(seed)
                tw = time.time(); x, fr, extra = norm_window(E.sampler.window(np.ascontiguousarray(fr_in), rw, gen, 'precheck_%s_%s' % (it['id'], wk)))
                rwn = to_np(rw).astype(np.float32)
                wins[wk] = dict(sec=round(time.time() - tw, 1), rows_shape=list(x.shape), frames_shape=list(fr.shape), dtype=str(fr.dtype), context_equal=bool(np.array_equal(x[:NC * P], rwn)),
                                finite=bool(np.isfinite(x).all()), distinct_future=int(len({hashlib.sha256(f.tobytes()).hexdigest() for f in fr[17:]})), frames_sha256=sha_np(fr),
                                extra_keys=sorted(extra), noise_sha256=nsha,
                                api_video_eps_equal=(extra.get('video_eps_sha256') == nsha) if isinstance(extra.get('video_eps_sha256'), str) else None)
                fr_in = fr[90:107]
        R['windows'] = wins; R['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2); C = R['checks']
        C['windows_shapes'] = all(w['rows_shape'] == [NL * P, 96] and w['frames_shape'] == [107, PC.H, PC.W, 3] and w['dtype'] == 'uint8' for w in wins.values())
        C['context_rows_equal_prefix'] = all(w['context_equal'] for w in wins.values()); C['finite'] = all(w['finite'] for w in wins.values())
        C['no_physiq_read'] = not g.log and not g.refused
        C['api_video_eps_not_contradicting'] = all(w['api_video_eps_equal'] is not False for w in wins.values())
        rc = 0 if all(v for k, v in C.items() if k not in ('pilot_prefix_sha', 'prefix_rows_equal_training_rows')) else 8
    except Exception as e:
        traceback.print_exc(); R['error'] = '%s: %s' % (type(e).__name__, str(e)[:3000]); R['traceback'] = traceback.format_exc()[-4000:]
    R['timing']['total_s'] = round(time.time() - t0, 1); json.dump(R, open(out, 'w'), indent=1, default=str)
    print('C_PRECHECK_%s arm %s checks %s%s -> %s' % ('OK' if rc == 0 else 'FAIL', a.arm, R['checks'], (' error ' + R['error'][:800]) if 'error' in R else '', out), flush=True); return rc


def u32_local(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('run', 'selftest', 'dryload', 'precheck')); ap.add_argument('--out', default=''); ap.add_argument('--handoff', default=''); ap.add_argument('--arm', default='')
    ap.add_argument('--tag', choices=('test', 'formal'), default='test'); ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--repeat-check', action='store_true'); ap.add_argument('--mock', default='')
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 1
    if a.mode == 'precheck': return precheck(a)
    if a.mode == 'dryload':
        try: R = dry_load(a.handoff, a.arm)
        except Exception as e: traceback.print_exc(); R = dict(arm=a.arm, handoff=a.handoff, ok=False, error='%s: %s' % (type(e).__name__, e))
        if a.out: json.dump(R, open(a.out, 'w'), indent=1, default=str)
        print('C_DRYLOAD_%s arm %s checks %s%s' % ('OK' if R.get('ok') else 'FAIL', a.arm, R.get('checks'), (' error ' + R['error']) if 'error' in R else ''), flush=True); return 0 if R.get('ok') else 7
    if a.mock: print('C_GEN_REFUSED --mock is for the self-test only'); return 7
    if a.tag == 'formal' and (a.limit or a.repeat_check): print('C_GEN_REFUSED a formal run is the full set without a repeat check'); return 7
    try: return 0 if run(a)[0] else 8
    except Exception as e:
        traceback.print_exc(); print('C_GEN_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

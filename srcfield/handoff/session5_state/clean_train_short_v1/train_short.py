#!/usr/bin/env python3
"""clean_train_short_v1/train_short.py -- session 5: the SHORT-RUN version (M135), isolated from clean_train_smoke_v6 (whose gate code is kept as is):
  v6 + (1) a runtime read audit of the data object (roles state / fm / loss; future or label reads in the state path, prefix out of bounds and
  reads of another run during a step refused) and a causal future check (state outputs identical with every future / label reader replaced);
  (2) the digest of the written rows (src, pos, bi, ki) in every step line; (3) the post-update digest of the update after each checkpoint and
  a replay mode (a fresh process from the middle checkpoint re-runs that update); (4) pre-registered fixed-sample per-term loss curves at the
  start / middle / end; (5) the forward response against the same-input repeat floor in the actual dtype; and an accept mode over the three
  arms' records. Seeds, schedule, mirror noise and every training computation are v6's (SEED_TAG stays clean_train_smoke_v5); diagnostics keep
  the global random state. Gradients and losses carry no film conclusion. PREREG_clean_train_short_v1.md / NOTE_clean_train_short_v1.md.
(v6 header follows) clean_train_smoke_v6/train_smoke.py -- session 5: v6 = v5 with the device fix of GPU gate job 1542471 (exit 7 in gate_E, forward_response):
  the response direction was drawn and normalised on the CPU and multiplied with z0 on cuda:0 before any .to(); it is now made by cpu_unit (CPU
  generator, CPU normalisation, the same numbers on every device) and placed on z0.device before use. Every seed that v5 derived from VERSION
  (render LoRA init, coupling and response directions) now uses SEED_TAG = 'clean_train_smoke_v5', so the version bump changes no number.
  No other tensor of this file is created off the device and used with model tensors (scan in NOTE_clean_train_smoke_v6.md; self-test static.3).
(v5 header follows) clean_train_smoke_v5/train_smoke.py -- session 5: v5 = v4 with two fixes found by job 1542410 (8 of 28 self-test cases failed):
  (1) import_audit flagged the standard library's alias sys.modules['__mp_main__'] (multiprocessing/__init__.py:37 binds it to the __main__ module
      object when multiprocessing is imported; torch imports it) as an unexpected project module -- in production too (__main__ = this file); the alias
      is now skipped ONLY when it is the same object as __main__ (which is audited itself) and is listed under aliases; any other __mp_main__ is audited;
  (2) train_smoke again imports only the whitelisted modules: v3 had added a direct import of clean_video_prefix (tamper_tests) and v4 one of
      h_prefix_r2_core (set_flags); their Refused classes are now reached through the accepted modules that already import them (clean_fm_encode_r2.CVP,
      h_prefix_r2b_core.R2 -- the same module objects). Everything else is v4's.
(v4 header follows) clean_train_smoke_v4/train_smoke.py -- session 5: v4 = v3 with ONE fix (job 1542398, rc 4): set_flags took h_prefix_r2b_core.set_flags' return value
(the read-back flag dict, never empty) for a list of mismatches and refused every time; now the read-back dict must equal STAGE_FLAGS['A'] and its own
refusal (h_prefix_r2_core.Refused) becomes EnvRefused (exit 5). Everything else is v3's.
(v3 header follows) clean_train_smoke_v3/train_smoke.py -- session 5: v3 = v2 (kept as evidence) + the lead's storage rules + the CPU -> GPU binding; readers, verify-inputs'
checks, the step and the gate checks are v2's: (1) save_ckpt checks BEFORE writing that the filesystem keeps min_free_gb free after the write (estimate:
trainables + AdamW's two moments + 64 MiB) and otherwise stops with evidence (StorageRefused, exit 9, nothing written); it fsyncs the file and its folder and
records bytes, the estimate, write / replace+fsync / sha256 seconds and the free space before and after; (2) the gate result carries that record and a
storage estimate for the short run (3 arms x ckpt_steps full checkpoints); (3) mode train (the 3 x 200-step short run) writes one LIGHT JSON line per step
(metrics + the schedule entry), a full resumable checkpoint named by arm and step ONLY at ckpt_steps (default 50 / 100 / 150 / 200), checks the storage of
every remaining checkpoint before its first step, and a time budget stops it only right after a checkpoint; nothing is deleted or overwritten (save_every
is replaced by ckpt_steps and min_free_gb); (4) binding: verify-inputs writes binding = version + sha256 of every CODE file + the configuration hash; prep,
gate, resume-check and train need that report and its sha256 and refuse (exit 7) unless everything recomputed at their start is equal, and unless every
loaded project module is the bound file byte for byte.
(v2 header follows) clean_train_smoke_v2/train_smoke.py -- session 5: v2 of the thin trainer (clean_train_smoke_v1 kept as evidence, never run). Changed for the
accepted inputs (session 1 / the lead): (1) the core is clean_arms_v3 (job 1541838, 32/32); (2) prefix rows and targets go through session 3's
accepted r2 path, clean_fm_encode_r2 (check_prefix_index / prefix_record / consume) + clean_fm_target.load_future_target, with the checks r2 does not do
added here: each record's json sha256 against the index (r2 checks the npz only), no STOP.json beside an index, the index lock against the clean_split
pins, the target index's prefix_index_sha256 = the prefix index used, and each target's prefix_frames_sha256 = its prefix record's frames_sha256;
the prefix and target indexes default to the accepted runs/lpd-s5/clean_video_prefix/prefix_v1_gpu_r2/index.json (1541731) and
runs/lpd-s5/clean_fm_target/future_r2/index.json (1541904); (3) the model gate uses the pinned
extraction identity.json of stage 1 (its transformer_listing must equal the live folder listing); (4) EXPECTED maps every project module the
trainer imports to its file, import_audit checks sys.modules (__file__ and sha256) against it and CODE hashes them all; (5) mode verify-inputs
(CPU): the real RealData entry reads all 72 prefix and target records (npz / json / identity / order / lock / model listing / ph_ref) and copies with
one npz, one json, a swapped order, a STOP.json, a forged lock or a forged binding are each refused; (6) each step records the per-group parameter
change, the gate the throughput and GPU hours; (7) stream tags no longer depend on VERSION. Everything else as v1.
(v1 header follows) clean_train_smoke_v1/train_smoke.py -- session 5: the thinnest runnable REAL training step of the clean three-arm round (E / N / V) and its
resume path. Static: nothing here has run. One arm per process; the three arms share ONE stream by construction (a stateless schedule from the
seed, the step number and the 64 training runs) and ONE calibration file. The same train_step serves the integration gate (a few steps) and the
later 3 x 200-step smoke (mode train); there is no second loop.
Inputs, only through the accepted adapters (a missing one is refused with exit 6 and never replaced; nothing is refilled or skipped):
  model    the H3 base folder; jsha(h_prefix_r2b_core.folder_listing(<model>/transformer)) must equal a pinned 64-hex value
  prefix   session 2 clean_geometry_loader.open_prefix() (default arguments = the formal package): rows, q[rows], kin_raw, carrier_b0[rows];
           kin mean / sd refit on the 64 training prefixes. EVERY valid body is used (no cap)
  loss     session 2 clean_geometry_loader.open_loss(): object_loss(run, body ids in model order, dict(dp, vel, left, ddep), train_p.W); None when no
           body is matched (no object term, not zero). The loss data never reach the model objects
  ph_ref   write mode A: session 2 clean_ph_ref.open_ph_ref(sha).get(run, rows, q), one shared frozen geometry. Per clip it does not beat a static
           reference (job 1541599): geometry A is a structural smoke only; a reference policy is fixed on separate training data before any
           formal experiment (the lead)
  rows     session 3 clean_fm_encode_r2.check_prefix_index + prefix_record: the 17-frame re-encode (1260, 96) float32 (state path and render context)
  targets  session 3 clean_fm_encode_r2.consume + clean_fm_target.load_future_target (27 P future rows, target only); clean_fm_target.fm_batch
State entry (state_entry): prefix rows (clean_fm_target.assert_state_input), the loader's prefix fields and the mirror noise -- no x0, no label.
  The mirror noise is generated inside the entry from the identity key in this file's own namespace (MIRROR_TAG; pst_data.mirror_noise = a seeded
  generator drawn as h3rig.Rig.draw); the flow-matching noise comes from the trainer's per-step generator (checked unequal). The mirror runs with the
  render adapter switched off (pst_core.render_lora_scale 0), as train_p.PS.mem.
Model: the clean H3 + a FRESH render adapter (carry-lora-30's architecture: attn.to_q / k / v / out.0, rank 16, alpha 16, B = 0; no old weight is
  read) + RenderH3 (typ_R = 0) + clean_arms_v3 (ArmSPath, Injector with U_R = 0). One seed gives identical starting tensors in every arm; U_R's
  input is 12 for E and 256 for V / N (the lead: kept, not padded). AdamW groups and schedule as train_p (render adapter + typ lr, LoRA_S lr_s, the
  rest lr_h with weight decay 0.01), one clip norm 1.0 over all trainables, p_post = 0 (no posterior step exists), skv = None, the same object-loss
  weight for every arm. Content gradient: clean_arms_v3's policy (last refinement round with graph; earlier rounds cut and recorded).
Calibration (prep, once): SPath statics from TRAINING prefixes only (n_cal runs of a seeded draw), with N's mask; every arm loads the same file
  (pinned sha256) and checks that its starting state pathway is the one that was calibrated.
Readings (the lead, quoted): V vs N tests cross-physical-time interaction at equal capacity; V vs E changes the written representation and the
  capacity together (1,311,744 more U_R parameters) and alone cannot show that a latent is better; E is not simulator truth.
Modes: prep | gate | resume-check | train | compare (| verify-inputs, v2). Exit 0 OK / 2 output exists / 3 time budget reached (checkpoint written) /
  5 environment / 6 missing dependency / 7 refused or a check failed (FAIL json) / 9 storage insufficient, nothing written (v3)."""
import os, sys, json, time, math, shutil, hashlib, argparse, traceback
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.dirname(HERE); HO = os.path.dirname(S5); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
for _p in (DW + '/srcfield/lpd', S5, HO + '/session2_A/clean_geometry_v1', HO + '/session2_A/clean_ph_ref_smoke_v1', HO + '/session3_B/clean_video_prefix_v1',
           HO + '/session3_B/clean_fm_target_v1', HO + '/session3_B/clean_fm_encode_v1', S5 + '/clean_arms_v3'):
    if _p not in sys.path: sys.path.insert(0, _p)
import arms_core as CA
import clean_fm_target as CFT
import pst_data as PD
PC, PR, TP = CA.PC, CA.PR, CA.TP
from pst_core import NK, NC, NL, P

VERSION = 'clean_train_short_v1'
MIRROR_TAG, SCHED_TAG = 'clean_train/mirror_v1', 'clean_train/schedule_v1'                  # v2: fixed, not tied to VERSION
SEED_TAG = 'clean_train_smoke_v5'                                                          # v6: the seeds v5 took from VERSION, frozen at v5's value
RENDER_LORA = dict(pattern=r'^attn\.to_(q|k|v|out\.0)$', rank=16, alpha=16.0)
ARM_KEYS = ('arm', 'write_mode', 'seed', 'dh', 'win', 'nref', 'read', 'rank_s', 'alpha_s', 'ur_init', 'ur_std')
CALIB_KEYS = ('seed', 'dh', 'win', 'read', 'rank_s', 'alpha_s', 'n_cal')
RUN = dict(arm=None, write_mode='A', seed=0, dh=256, win=3, nref=4, read=(36, 42), rank_s=16, alpha_s=16.0, ur_init='zero', ur_std=0.0, steps=200,
           ckpt_steps=(50, 100, 150, 200), min_free_gb=200.0, gate_steps=4, lr=1e-4, lr_s=5e-5, lr_h=1e-4, wd_h=0.01, clip=1.0, p_none=0.1, lam_obj=1.0, n_cal=8, render_lora=True)
MODEL_DIR = DW + '/models/MiniMaxAI__MiniMax-H3'
MODEL_IDENT = ('runs/lpd-s5/h_probe/extract_v3_train/identity.json', '579db439b12920b6e46c6f49a1aa2240f9f31b4fbd18a5ab86c3db73756246dd')   # = prefix_video_stage1_r3.EXT_PINS
PREFIX_INDEX = DW + '/runs/lpd-s5/clean_video_prefix/prefix_v1_gpu_r2/index.json'; PREFIX_INDEX_SHA = '1a1d671e54efb38613a4e74913bba8a597fb4ea333cd1606cb5191cf50516f33'   # 1541731
TARGET_INDEX = DW + '/runs/lpd-s5/clean_fm_target/future_r2/index.json'; TARGET_INDEX_SHA = '58b57282d2cd3be9606f7880b6a0f909566c9b20bae612df1dbf496b06dd88dd'   # 1541904
PH_REF_SHA = '654a56e33a4e7e9098ecef9fff2d9bcaff97d3f09a00b2dc380b4ece47969043'                                                       # 1541599
LOCK_PINS = dict(split_sha256='485e8850a8878c25d207c45bef47a4aba8e5a8e1777d6ad063fa4d47ef22a9ad', smoke_sha256='978f93f488c122a81733c9cf0972b3a3220f5d2aacad295ad258c694480cc639',
                 content_sha256='b0eab0f209b111fd52a502c4431769a5238981d7241520e78300582d0a809428', assignment_sha256='1f55257ef332f8ecfb35743320cda7ee01925680c942277a3db5f889c1bb4af6')   # clean_split_v1 (1540458)
SELF = 'srcfield/handoff/session5_state/clean_train_short_v1/train_short.py'
EXPECTED = {'arms_core': 'srcfield/handoff/session5_state/clean_arms_v3/arms_core.py', 'pst_core': 'srcfield/handoff/session5_state/pst_core.py',
            'pst_render': 'srcfield/handoff/session5_state/pst_render.py', 'pst_data': 'srcfield/handoff/session5_state/pst_data.py', 'train_p': 'srcfield/handoff/session5_state/train_p.py',
            'h_prefix_r2b_core': 'srcfield/handoff/session5_state/h_prefix_r2b_core.py', 'h_prefix_r2_core': 'srcfield/handoff/session5_state/h_prefix_r2_core.py',
            'h_prefix_core': 'srcfield/handoff/session5_state/h_prefix_core.py', 'prefix_state_core_v2': 'srcfield/handoff/session5_state/prefix_state_core_v2.py',
            'clean_fm_target': 'srcfield/handoff/session3_B/clean_fm_target_v1/clean_fm_target.py', 'clean_video_prefix': 'srcfield/handoff/session3_B/clean_video_prefix_v1/clean_video_prefix.py',
            'clean_fm_encode_r2': 'srcfield/handoff/session3_B/clean_fm_encode_v1/clean_fm_encode_r2.py',
            'clean_geometry_loader': 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry_loader.py', 'clean_geometry': 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry.py',
            'clean_geometry_idcheck': 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry_idcheck.py', 'clean_ph_ref': 'srcfield/handoff/session2_A/clean_ph_ref_smoke_v1/clean_ph_ref.py',
            'gt_tracks': 'srcfield/lpd/gt_tracks.py', 'h3rig': 'srcfield/lpd/h3rig.py', 'cache_lat': 'srcfield/lpd/cache_lat.py', 'lora_render': 'srcfield/lpd/lora_render.py',
            'train_dyn': 'srcfield/lpd/train_dyn.py', 'model': 'srcfield/lpd/model.py', 'nvtime': 'probe_prep/scripts/nvtime.py', 'h3e_core': 'mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py'}
DWR = os.path.realpath(DW)                                                                       # the audit compares resolved paths on both sides
PROJECT_ROOTS = tuple(DWR + p + '/' for p in ('/srcfield', '/mt3-motion-inference-20261124', '/probe_prep'))
CODE = [SELF] + sorted(set(EXPECTED.values()))


class Refused(Exception):
    def __init__(self, msg, stage='run', ev=None): super().__init__(msg); self.stage, self.ev = stage, ev


class MissingDependency(Refused):
    pass


class EnvRefused(Refused):
    """the environment does not match (threads): exit 5"""


class StorageRefused(Refused):
    """not enough free space for a large write: stopped before writing (exit 9, evidence in the FAIL json)"""


DISK = shutil.disk_usage                                                                          # the free-space probe (a self-test may replace it)


def jsha(x): return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def hex64(x): return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def cpu_unit(n, *tag):
    """v6: a fixed unit-rms direction drawn AND normalised on the CPU (CPU generator, seed u32(SEED_TAG, *tag)): the same numbers on every device.
    It stays on the CPU: the caller places it (.to(device)) before using it with model tensors (job 1542471)"""
    d = torch.randn(int(n), generator=torch.Generator().manual_seed(u32(SEED_TAG, *tag))); return d / d.pow(2).mean().sqrt()


def norm(x): return json.loads(json.dumps(x))                                        # tuples -> lists, for comparisons of configurations


def code_hashes(dw=DW):
    return {p: (sha256_file(os.path.join(dw, p)) if os.path.isfile(os.path.join(dw, p)) else None) for p in CODE}


def write_json_new(path, obj):
    """atomic write of a NEW file (refused if it exists)"""
    if os.path.exists(path): raise Refused('output exists (never overwritten): %s' % path, 'output')
    tmp = '%s.tmp.%d' % (path, os.getpid())
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path); return sha256_file(path)


def run_config(cfg):
    """the run configuration -> completed; unknown keys refused; the arm part checked by clean_arms_v3.check_config"""
    unknown = sorted(set(cfg) - set(RUN))
    if unknown: raise Refused('unknown run configuration keys %s (no posterior or teacher option exists here)' % unknown, 'config')
    c = dict(RUN, **cfg); c['read'] = tuple(int(x) for x in c['read']); c['ckpt_steps'] = tuple(int(x) for x in c['ckpt_steps'])
    ks = c['ckpt_steps']; ok_k = bool(ks) and list(ks) == sorted(set(ks)) and ks[0] >= 1 and ks[-1] == int(c['steps'])
    if not 0.0 <= float(c['p_none']) < 1.0 or float(c['lam_obj']) <= 0 or int(c['steps']) < 1 or not ok_k or float(c['min_free_gb']) < 0 or int(c['gate_steps']) < 2:
        raise Refused('p_none in [0, 1), lam_obj > 0, steps >= 1, ckpt_steps strictly increasing within 1..steps and ending at steps, min_free_gb >= 0 and gate_steps >= 2 are required', 'config')
    CA.check_config(arm_cfg(c)); return c


def arm_cfg(c): return {k: c[k] for k in ARM_KEYS}


def thread_gate():
    """torch threads = SLURM_CPUS_PER_TASK, read back (the loader's kin refit is compared with its record at 1e-5 and depends on the thread count)"""
    n = os.environ.get('SLURM_CPUS_PER_TASK', '')
    if not n.isdigit() or int(n) < 1: raise EnvRefused('SLURM_CPUS_PER_TASK is not set (%r): compute nodes only' % n, 'environment')
    torch.set_num_threads(int(n))
    if torch.get_num_threads() != int(n): raise EnvRefused('torch threads %d != SLURM_CPUS_PER_TASK %s' % (torch.get_num_threads(), n), 'environment')
    return int(n)


def set_flags():
    """the determinism flags (h_prefix_r2b_core stage 'A': TF32 off for float32 matmuls, cudnn deterministic, no benchmark), read back"""
    import h_prefix_r2b_core as R2B                                                                 # v5: R2B.R2 is h_prefix_r2_core (no direct import)
    try: got = R2B.set_flags(torch.backends, 'A')                                                  # returns the READ-BACK flags; raises R2.Refused itself on a mismatch
    except R2B.R2.Refused as e: raise EnvRefused('determinism flags did not read back: %s' % e, 'environment')
    if got != R2B.STAGE_FLAGS['A']: raise EnvRefused('determinism flags read back %s, expected %s' % (got, R2B.STAGE_FLAGS['A']), 'environment')
    return dict(got)


# ---------------------------------------------------------------- noise and the stateless schedule
def mirror_offset(ident): return u32(MIRROR_TAG, ident['dataset'], ident['run'], ident['camera'], ident['stem'])


def mirror_noise(rig, ident):
    """the clip's mirror noise from its identity key in this file's namespace: pst_data.mirror_noise (Generator(rig.dev).manual_seed(MSEED + offset),
    drawn as h3rig.Rig.draw) -> (eps_m (NL P, 96), na_m)"""
    return PD.mirror_noise(rig, mirror_offset(ident))


def sig_of_u(u):
    import h3rig as H3
    return H3.sig_of_u(u, H3.VSHIFT)


def schedule(c, train_runs, step):
    """step -> (run, mode, rounds, sigma, FM-noise seed, identity-code seed): a pure function of (seed, step, training runs); the same for every arm"""
    n = len(train_runs); e, i = divmod(int(step), n)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(u32(SCHED_TAG, 'order', c['seed'], e))).tolist()
    g = torch.Generator().manual_seed(u32(SCHED_TAG, 'step', c['seed'], int(step)))
    u_none = float(torch.rand((), generator=g)); rounds = 1 + int(torch.randint(int(c['nref']), (1,), generator=g)); u_sig = float(torch.rand((), generator=g))
    return dict(step=int(step), run=train_runs[order[i]], mode='none' if u_none < float(c['p_none']) else 'prior', rounds=rounds,
                sig=float(sig_of_u(min(max(u_sig, 0.02), 0.98))), fm_seed=u32(SCHED_TAG, 'fm', c['seed'], int(step)), perm_seed=u32(SCHED_TAG, 'perm', c['seed'], int(step)))


def schedule_sha(c, train_runs, steps): return jsha([schedule(c, train_runs, s) for s in range(int(steps))])


# ---------------------------------------------------------------- inputs (external dependencies)
def need(ext, write_mode):
    """the missing external inputs, named (checked before anything is loaded)"""
    miss = []
    for k, what in (('prefix_index', 'session 3 clean_video_prefix_gpu_r2 prefix index (index.json)'), ('target_index', 'session 3 clean_fm_encode_r2 target index (index.json)')):
        if not ext.get(k): miss.append('%s: %s path' % (k, what))
        if not hex64(ext.get(k + '_sha')): miss.append('%s_sha: trusted sha256 of the %s' % (k, what))
    if write_mode == 'A' and not hex64(ext.get('ph_ref_sha')): miss.append('ph_ref_sha: sha256 of session 2 clean_ph_ref_smoke_v1 ph_ref.npz (write mode A)')
    return miss


def _segs(identity): return [dict(label=x['label'], dataset=x['dataset'], run=x['run'], camera=x['camera'], stem=x['stem']) for x in identity]


def no_stop(index_path, what):
    if os.path.lexists(os.path.join(os.path.dirname(os.path.realpath(index_path)), 'STOP.json')): raise Refused('%s: a STOP.json lies beside the index (a failed or partial run)' % what, 'inputs')


def read_prefix_index(path, sha, segs, lock_pins):
    """session 3's accepted r2 reader (trusted sha, status OK, identity and order, encoder identity, npz sha in the record) + what it lacks: no STOP.json,
    every lock pin, and BOTH the npz and the json sha256 of each record against the index -> (index, {run: rows (1260, 96) float32}, {run: meta})"""
    import clean_fm_encode_r2 as CFE
    no_stop(path, 'prefix index')
    I, ent, pdir = CFE.check_prefix_index(path, sha, segs, lock={k: lock_pins[k] for k in ('split_sha256', 'smoke_sha256', 'content_sha256')})
    bad = sorted(k for k, v in lock_pins.items() if (I.get('lock') or {}).get(k) != v)
    if bad: raise Refused('prefix index lock differs from the clean_split pins in %s' % bad, 'inputs')
    rows, meta = {}, {}
    for s in segs:
        e = ent[s['stem']]; base = os.path.join(pdir, '%s__%s' % (s['dataset'], s['stem']))
        for sfx, k in (('.npz', 'npz_sha256'), ('.json', 'json_sha256')):
            if not hex64(e.get(k)) or not os.path.isfile(base + sfx) or sha256_file(base + sfx) != e[k]: raise Refused('%s: prefix %s differs from the index %s' % (s['stem'], sfx, k), 'inputs')
        rows[s['run']], meta[s['run']] = CFE.prefix_record(pdir, s, e, I['encoder_identity_sha256'], torch)
    return I, rows, meta


def read_targets(path, sha, segs, prefix_sha, prefix_meta, lock_pins):
    """session 3's accepted r2 consume (trusted sha, index.json, status OK, identity, order, npz sha) + clean_fm_target.load_future_target (source,
    encoder identity and video sha = the prefix record's, latent frames 5..31) + what they lack: no STOP.json, the lock pins, the index built from THIS
    prefix index, each json sha256 against the index, and prefix_frames_sha256 = the prefix record's frames_sha256 -> (index, {run: rows (6804, 96)})"""
    import clean_fm_encode_r2 as CFE
    no_stop(path, 'target index'); pairs = CFE.consume(path, sha, segs); I = json.load(open(path))
    if I.get('prefix_index_sha256') != prefix_sha: raise Refused('the target index was built from prefix index %r, not %s' % (I.get('prefix_index_sha256'), prefix_sha), 'inputs')
    bad = sorted(k for k, v in lock_pins.items() if (I.get('lock') or {}).get(k) != v)
    if bad: raise Refused('target index lock differs from the clean_split pins in %s' % bad, 'inputs')
    fut = {}
    for (s, npz, js), e in zip(pairs, I['segments']):
        if not hex64(e.get('json_sha256')) or sha256_file(js) != e['json_sha256']: raise Refused('%s: target .json differs from the index json_sha256' % s['stem'], 'inputs')
        f, m = CFT.load_future_target(npz, js, s, prefix_meta[s['run']], torch)
        if m.get('prefix_frames_sha256') != prefix_meta[s['run']].get('frames_sha256'): raise Refused('%s: target not bound to this prefix record (prefix_frames_sha256)' % s['stem'], 'inputs')
        fut[s['run']] = f
    return I, fut


class RealData:
    """the accepted adapters only; every refusal of an adapter or of an added check stops the run"""
    def __init__(self, ext, write_mode):
        miss = need(ext, write_mode)
        if miss: raise MissingDependency('missing external inputs: ' + '; '.join(miss), 'inputs', miss)
        import clean_geometry_loader as GL
        self._P = GL.open_prefix(); self._L = GL.open_loss()
        self.identity = [dict(label=x['label'], run=x['run'], stem=x['stem'], dataset=x['dataset'], camera=x['camera']) for x in self._P.identity]
        self.train_runs = list(self._P.train_runs); self.kin_mu, self.kin_sd = self._P.kin_mu.float(), self._P.kin_sd.float(); self._id = {x['run']: x for x in self.identity}
        if [x['label'] for x in self.identity] != ['train'] * 64 + ['val'] * 8 or self.train_runs != [x['run'] for x in self.identity if x['label'] == 'train']: raise Refused('identity is not 64 train + 8 val in smoke order', 'inputs')
        segs = _segs(self.identity); PI, self._rows, self._pmeta = read_prefix_index(ext['prefix_index'], ext['prefix_index_sha'], segs, LOCK_PINS)
        TI, self._fut = read_targets(ext['target_index'], ext['target_index_sha'], segs, ext['prefix_index_sha'], self._pmeta, LOCK_PINS)
        if not (set(self._fut) == set(self._rows) == set(self._id)): raise Refused('prefix rows / targets do not cover the 72 runs', 'inputs')
        self._ph = None
        if write_mode == 'A':
            import clean_ph_ref as PH
            self._ph = PH.open_ph_ref(ext['ph_ref_sha'])
        self._h = dict(identity_sha256=GL.IDENTITY_SHA, geometry_receipt_sha256=GL.RECEIPT_SHA, prefix_index_sha256=ext['prefix_index_sha'], target_index_sha256=ext['target_index_sha'],
                       encoder_identity_sha256=PI['encoder_identity_sha256'], ph_ref_sha256=ext.get('ph_ref_sha') if write_mode == 'A' else None, lock=dict(LOCK_PINS),
                       model_identity_sha256=MODEL_IDENT[1], identity_jsha=jsha(self.identity))

    def ident(self, run): return self._id[run]
    def prefix(self, run): return self._P[run]
    def prefix_rows(self, run): return self._rows[run]
    def future_rows(self, run): return self._fut[run]
    def ph_ref(self, run, rows, q): return torch.from_numpy(self._ph.get(run, rows, q))
    def object_loss(self, run, body_ids, preds, w): return self._L.object_loss(run, body_ids, preds, w)
    def n_obj(self, run): return self._L.n_obj(run)
    def hashes(self): return dict(self._h)


def import_audit(extra=None):
    """every loaded project module (a file under srcfield / mt3-motion-inference / probe_prep) must be EXPECTED at its path, this file, or an allowed
    extra (the self-test's own modules) -> dict(modules={name: path, sha256}, problems, ok)"""
    allow = dict(EXPECTED); allow.update(extra or {}); mods, bad, alias = {}, [], []
    for name, mod in sorted(sys.modules.items()):
        if name == '__mp_main__' and mod is sys.modules.get('__main__'): alias.append('__mp_main__ is __main__'); continue   # v5: stdlib alias (multiprocessing/__init__.py)
        f = getattr(mod, '__file__', None)
        if not f: continue
        rp = os.path.realpath(f)
        if not rp.startswith(PROJECT_ROOTS): continue
        rel = os.path.relpath(rp, DWR); mods[name] = dict(path=rel, sha256=sha256_file(rp))
        if rel == SELF and name in ('__main__', 'train_short'): continue
        if name not in allow: bad.append('unexpected project module %s (%s)' % (name, rel))
        elif allow[name] != rel: bad.append('%s loaded from %s, expected %s' % (name, rel, allow[name]))
    return dict(modules=mods, problems=bad, ok=not bad, aliases=alias)


TAMPER_REASONS = dict(prefix_npz='prefix .npz differs', prefix_json='prefix .json differs', prefix_order_repinned='segments differ', prefix_order_original_pin='not the trusted',
                      prefix_stop_json='STOP.json', prefix_lock_repinned='lock differs', target_npz='target npz differs', target_json='target .json differs',
                      target_order_repinned='order / key differs', target_binding_forged_repinned='not bound', target_prefix_index_forged_repinned='built from prefix index',
                      target_stop_json='STOP.json')


def tamper_tests(pidx, psha, tidx, tsha, segs, lock_pins, tmp):
    """copies of the prefix / target record trees under tmp (the originals are only read), each with ONE change; every copy must be refused by the
    readers above with ITS reason (TAMPER_REASONS; v3: a crash or another exception type is not a refusal). Re-pinned forgeries (the forged index's own
    sha256 passed as trusted) isolate the semantic checks from the index hash. r2_alone: does session 3's r2 reader by itself accept the json tamper?"""
    import shutil, numpy as np, clean_fm_encode_r2 as CFE
    CVP0 = CFE.CVP                                                                                  # v5: clean_video_prefix as clean_fm_encode_r2 imports it (no direct import)
    pdir0, tdir0 = os.path.dirname(os.path.realpath(pidx)), os.path.dirname(os.path.realpath(tidx)); s0 = segs[0]; kinds = (Refused, CVP0.Refused)
    def copy(src, name):
        d = os.path.join(tmp, name); shutil.copytree(src, d); return d
    def rec(d, sub): return os.path.join(d, sub, '%s__%s' % (s0['dataset'], s0['stem']))
    def rejson(p, f):
        m = json.load(open(p)); f(m)
        with open(p, 'w') as fh: json.dump(m, fh, indent=1, sort_keys=True)
    def renpz(p, key):
        with np.load(p, allow_pickle=False) as z: a = z[key].copy()
        a.flat[0] = a.flat[0] + np.float32(1.0); t = p[:-4] + '.tamper.npz'; np.savez(t, **{key: a}); os.replace(t, p)
    def reindex(d, f):
        p = os.path.join(d, 'index.json'); rejson(p, f); return p, sha256_file(p)
    def swap(I): I['segments'][0], I['segments'][1] = I['segments'][1], I['segments'][0]
    def try_(key, f):
        try: f(); return dict(refused=False, reason=None, reason_ok=False, crashed=False)
        except kinds as e: r = '%s: %s' % (type(e).__name__, e); return dict(refused=True, reason=r, reason_ok=TAMPER_REASONS[key] in r, crashed=False)
        except Exception as e: return dict(refused=False, reason='%s: %s' % (type(e).__name__, e), reason_ok=False, crashed=True)
    def accepts(f):
        try: f(); return True
        except Exception: return False
    I0, rows0, meta0 = read_prefix_index(pidx, psha, segs, lock_pins); TI0, fut0 = read_targets(tidx, tsha, segs, psha, meta0, lock_pins)
    rp = lambda p, h: (lambda: read_prefix_index(p, h, segs, lock_pins)); rt = lambda p, h: (lambda: read_targets(p, h, segs, psha, meta0, lock_pins)); C = {}; gap = {}
    d = copy(pdir0, 'p_npz'); renpz(rec(d, 'prefix_rows') + '.npz', 'rows'); C['prefix_npz'] = try_('prefix_npz', rp(os.path.join(d, 'index.json'), psha))
    d = copy(pdir0, 'p_json'); rejson(rec(d, 'prefix_rows') + '.json', lambda m: m.__setitem__('reading', '%s (tampered)' % m.get('reading'))); C['prefix_json'] = try_('prefix_json', rp(os.path.join(d, 'index.json'), psha))
    def r2_prefix():
        I, ent, pd = CFE.check_prefix_index(os.path.join(d, 'index.json'), psha, segs); CFE.prefix_record(pd, s0, ent[s0['stem']], I['encoder_identity_sha256'], torch)
    gap['prefix_json_accepted_by_r2_alone'] = accepts(r2_prefix)
    d = copy(pdir0, 'p_order'); p, h = reindex(d, swap); C['prefix_order_repinned'] = try_('prefix_order_repinned', rp(p, h)); C['prefix_order_original_pin'] = try_('prefix_order_original_pin', rp(p, psha))
    d = copy(pdir0, 'p_stop'); open(os.path.join(d, 'STOP.json'), 'w').write('{"status": "STOP"}\n'); C['prefix_stop_json'] = try_('prefix_stop_json', rp(os.path.join(d, 'index.json'), psha))
    d = copy(pdir0, 'p_lock'); p, h = reindex(d, lambda I: I['lock'].__setitem__('assignment_sha256', '0' * 64)); C['prefix_lock_repinned'] = try_('prefix_lock_repinned', rp(p, h))
    d = copy(tdir0, 't_npz'); renpz(rec(d, 'future_rows') + '.npz', 'future_rows'); C['target_npz'] = try_('target_npz', rt(os.path.join(d, 'index.json'), tsha))
    d = copy(tdir0, 't_json'); rejson(rec(d, 'future_rows') + '.json', lambda m: m.__setitem__('rows_layout', '%s (tampered)' % m.get('rows_layout'))); C['target_json'] = try_('target_json', rt(os.path.join(d, 'index.json'), tsha))
    def r2_target():
        for s, npz, js in CFE.consume(os.path.join(d, 'index.json'), tsha, segs): CFT.load_future_target(npz, js, s, meta0[s['run']], torch)
    gap['target_json_accepted_by_r2_alone'] = accepts(r2_target)
    d = copy(tdir0, 't_order'); p, h = reindex(d, swap); C['target_order_repinned'] = try_('target_order_repinned', rt(p, h))
    d = copy(tdir0, 't_bind'); jp = rec(d, 'future_rows') + '.json'; rejson(jp, lambda m: m.__setitem__('prefix_frames_sha256', 'f' * 64))
    p, h = reindex(d, lambda I: I['segments'][0].__setitem__('json_sha256', sha256_file(jp))); C['target_binding_forged_repinned'] = try_('target_binding_forged_repinned', rt(p, h))
    d = copy(tdir0, 't_prefix'); p, h = reindex(d, lambda I: I.__setitem__('prefix_index_sha256', '0' * 64)); C['target_prefix_index_forged_repinned'] = try_('target_prefix_index_forged_repinned', rt(p, h))
    d = copy(tdir0, 't_stop'); open(os.path.join(d, 'STOP.json'), 'w').write('{"status": "STOP"}\n'); C['target_stop_json'] = try_('target_stop_json', rt(os.path.join(d, 'index.json'), tsha))
    return dict(positive=dict(prefix=len(rows0), targets=len(fut0)), cases=C, all_refused=sorted(C) == sorted(TAMPER_REASONS) and all(v['refused'] and v['reason_ok'] for v in C.values()),
                crashed=sorted(k for k, v in C.items() if v['crashed']), r2_alone=gap)


def verify_inputs(ext, cfg, tmp):
    """CPU, real data: the RealData entry reads all 72 prefix and target records with every check, the loaders, ph_ref and the model listing; tampered
    copies are refused one by one; the imported project modules are the expected files"""
    t0 = time.time(); write_mode = cfg['write_mode']; data = RealData(ext, write_mode); segs = _segs(data.identity); per = []
    for x in data.identity:
        r = x['run']; pre = data.prefix(r); ok = tuple(data.prefix_rows(r).shape) == (NC * P, 96) and tuple(data.future_rows(r).shape) == ((NL - NC) * P, 96)
        if write_mode == 'A': ok = ok and tuple(data.ph_ref(r, pre['rows'], pre['q']).shape) == (len(pre['rows']), NK, 2)
        per.append(dict(run=r, label=x['label'], bodies=int(len(pre['rows'])), n_obj=int(data.n_obj(r)), ok=bool(ok)))
    ml = model_gate(ext['model_dir']); tam = tamper_tests(ext['prefix_index'], ext['prefix_index_sha'], ext['target_index'], ext['target_index_sha'], segs, LOCK_PINS, tmp); aud = import_audit()
    checks = dict(records_72=len(per) == 72 and all(p['ok'] for p in per), positives_72=tam['positive'] == dict(prefix=72, targets=72), every_tamper_refused_with_its_reason=tam['all_refused'], no_tamper_crash=not tam['crashed'],
                  imports_as_expected=aud['ok'], model_listing=bool(ml))
    bind = bind_record(cfg); cons = audit_consistent(aud, bind['code_hashes']); checks['imports_are_bound_files'] = cons['ok']
    return dict(version=VERSION, checks=checks, ok=all(checks.values()), per_run=per, tamper=tam, imports=aud, binding=bind, hashes=data.hashes(), model_listing_jsha=ml, sec=round(time.time() - t0, 1))


def model_gate(model_dir, ident_path=None, ident_sha=None):
    """stage 1's model check (prefix_video_stage1_r3): the pinned extraction identity.json; its transformer_listing must equal the live listing"""
    import h_prefix_r2b_core as R2B
    ident_path = ident_path or os.path.join(DW, MODEL_IDENT[0]); ident_sha = ident_sha or MODEL_IDENT[1]
    if not os.path.isfile(ident_path) or sha256_file(ident_path) != ident_sha: raise Refused('the model identity file is missing or not the pinned one: %s' % ident_path, 'model')
    want = json.load(open(ident_path)).get('transformer_listing'); got = R2B.folder_listing(os.path.join(model_dir, 'transformer'))
    if not want or got != want: raise Refused('the H3 transformer listing differs from the pinned identity (%d vs %d files)' % (len(got), len(want or {})), 'model')
    return jsha(got)


def real_rig(ext):
    model_gate(ext['model_dir'])
    import h3rig as H3
    return H3.Rig(ext['model_dir'], torch.device('cuda'), act_ckpt=True)


# ---------------------------------------------------------------- model
class Model:
    """one arm: fresh render adapter + RenderH3 + ArmSPath + Injector, AdamW and the train_p schedule; no data object is kept here"""
    def __init__(self, rig, cfg):
        c = run_config(cfg); self.cfg, self.rig, self.T, self.dev = c, rig, rig.T, rig.dev
        self.lay = dict(rig.lay, vs=rig.vs, vi_cpu=rig.vi, ai_cpu=rig.ai); self.geo = PC.geometry(rig.lay, rig.vs); self.T.requires_grad_(False)
        if c['render_lora']:
            import lora_render as LR
            torch.manual_seed(u32(SEED_TAG, 'render_lora', c['seed'])); self.lmods = LR.inject(self.T, RENDER_LORA['pattern'], RENDER_LORA['rank'], RENDER_LORA['alpha'])
        else: self.lmods = {}
        self.R = PR.RenderH3(rig); self.sp = CA.build_state(self.T, arm_cfg(c))
        self.inj = CA.Injector(c['arm'], int(rig.HD), dh=c['dh'], init=c['ur_init'], std=c['ur_std'], seed=c['seed']).to(self.dev)
        rl = [p for k in sorted(self.lmods) for p in (self.lmods[k].A, self.lmods[k].B)] + [self.R.typ]; gl = list(self.sp.lora.parameters()); ig = set(map(id, gl))
        go = [p for p in self.sp.parameters() if id(p) not in ig] + list(self.inj.parameters())
        for p in rl + gl + go: p.requires_grad_(True)
        self.groups = dict(render=rl, lora_s=gl, other=go); self.params = rl + gl + go
        self.opt = torch.optim.AdamW([dict(params=rl, lr=c['lr'], weight_decay=0.0), dict(params=gl, lr=c['lr_s'], weight_decay=0.0), dict(params=go, lr=c['lr_h'], weight_decay=c['wd_h'])])
        warm = min(100, max(1, int(c['steps']) // 10)); S = int(c['steps'])
        self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, S)))))
        self.step = 0

    def trainables(self):
        cp = lambda t: t.detach().cpu().clone()
        return dict(lora={k: dict(A=cp(m.A), B=cp(m.B)) for k, m in self.lmods.items()}, typ=cp(self.R.typ), sp={k: cp(v) for k, v in self.sp.state_dict().items()},
                    inj={k: cp(v) for k, v in self.inj.state_dict().items()})

    def load_trainables(self, d):
        with torch.no_grad():
            if sorted(d['lora']) != sorted(self.lmods): raise Refused('render adapter keys differ', 'checkpoint')
            for k, m in self.lmods.items(): m.A.copy_(d['lora'][k]['A']); m.B.copy_(d['lora'][k]['B'])
            self.R.typ.copy_(d['typ'])
        self.sp.load_state_dict(d['sp'], strict=True); self.inj.load_state_dict(d['inj'], strict=True)

    def digests(self):
        t = self.trainables(); flat = lambda pre, d: {'%s.%s' % (pre, k): v for k, v in d.items()}
        ren = dict(flat('typ', dict(typ=t['typ'])), **{'render.%s.%s' % (k, x): t['lora'][k][x] for k in t['lora'] for x in ('A', 'B')})
        sp_init = {k: v for k, v in flat('sp', t['sp']).items() if k.split('.', 1)[1] not in CA.STATIC}
        return dict(render=tensor_digest(ren), sp=tensor_digest(flat('sp', t['sp'])), sp_init=tensor_digest(sp_init), inj=tensor_digest(flat('inj', t['inj'])),
                    shared=tensor_digest(dict(ren, **flat('sp', t['sp']))), all=tensor_digest(dict(ren, **flat('sp', t['sp']), **flat('inj', t['inj']))))


def tensor_digest(named):
    h = hashlib.sha256()
    for k in sorted(named):
        v = named[k].detach().cpu().contiguous(); h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode()); h.update(v.numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- state entry, batch, losses, one step
def state_entry(model, data, run):
    """the ONLY way into the state path: the prefix rows (assert_state_input), the loader's prefix fields and the mirror noise; no x0, no label"""
    with Role(data, 'state'):                                                                    # short v1: read audit role
        x0p = CFT.assert_state_input(data.prefix_rows(run), torch); pre = data.prefix(run); eps_m, na_m = mirror_noise(model.rig, data.ident(run))
        old = PC.render_lora_scale(model.T, 0.0)
        try: m = PC.mirror(model.T, model.lay, x0p.to(model.dev), eps_m, na_m, model.rig.prm, 's1', model.sp.nblk)
        finally: PC.restore_scale(old)
        q = torch.from_numpy(pre['q']).to(model.dev); kin = torch.from_numpy(pre['kin_raw']).to(model.dev)
        return dict(m=m, q=q, q_np=pre['q'], kin=kin, base=CA.base_b0(m, q), carrier=torch.from_numpy(pre['carrier_b0']), body_ids=pre['rows'], eps_m=eps_m, B=int(len(pre['rows'])))


def batch(model, data, sc, e):
    with Role(data, 'fm'):                                                                    # short v1: read audit role
        g = torch.Generator(device=model.dev); g.manual_seed(int(sc['fm_seed'])); b = CFT.fm_batch(model.rig, data.prefix_rows(sc['run']), data.future_rows(sc['run']), g, sc['sig'], torch)
        if torch.equal(b['eps'], e['eps_m']): raise Refused('the flow-matching noise equals the mirror noise (%s)' % sc['run'], 'noise')
        return b


def losses(model, data, sc, e, b):
    """the arm-independent loss construction of one step (no backward): clean_arms_v3.step_losses, or FM only when the clip has no valid body"""
    with Role(data, 'loss'):                                                                    # short v1: read audit role
        c = model.cfg; run = sc['run']
        if e['B'] == 0:
            L = CA.fm_err(model.R, b['video'], b['aud'], b['sig'], b['sa'], None, b['x0'], b['eps']).mean()
            return dict(L_fm=L, L_obj=None, info=dict(n_obj=0, note='no valid body: no state rows, no object term'), nR=0, mode='no_bodies', grad_policy=None, rows_digest_full=None)
        perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
        ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None
        out = CA.step_losses(model.sp, model.inj, model.R, model.geo, e['m'], e['base'], e['kin'], e['q'], perm, sc['rounds'], b['video'], b['aud'], b['sig'], b['sa'], b['x0'], b['eps'],
                             obj_loss=lambda pr: data.object_loss(run, e['body_ids'], pr, TP.W), mode=sc['mode'], write_mode=c['write_mode'], ph_ref=ph_ref, carrier=e['carrier'], cfg=arm_cfg(c))
        return dict(L_fm=out['L_fm'], L_obj=out['L_state'], info=out['state_info'], nR=out['nR'], mode=sc['mode'], grad_policy=out['st']['grad_policy'],
                    rows_digest_full=rows_digest_full(out['R']) if out['R'] is not None else None)                     # short v1: M135 item 2


def peak_GiB(dev): return round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2) if dev.type == 'cuda' else None


def train_step(model, data):
    """ONE optimiser step of the arm on schedule(step): the gate, the resume check and the smoke all call this"""
    c = model.cfg; s = model.step; sc = schedule(c, data.train_runs, s); t0 = time.time()
    if model.dev.type == 'cuda': torch.cuda.reset_peak_memory_stats(model.dev)
    take = getattr(data, 'take', None); take and take()                                               # short v1: drop the reads of the diagnostics before
    with Expect(data, sc['run']): e = state_entry(model, data, sc['run']); b = batch(model, data, sc, e); model.opt.zero_grad(set_to_none=True); f = losses(model, data, sc, e, b)
    if not bool(torch.isfinite(f['L_fm'])) or (f['L_obj'] is not None and not bool(torch.isfinite(f['L_obj']))): raise Refused('non-finite loss at step %d (%s)' % (s, sc['run']), 'loss')
    L = f['L_fm'] + (float(c['lam_obj']) * f['L_obj'] if f['L_obj'] is not None else 0.0); L.backward()
    gg = {k: float(torch.stack([p.grad.detach().float().norm() for p in v if p.grad is not None]).norm()) if any(p.grad is not None for p in v) else 0.0 for k, v in model.groups.items()}
    gn = float(torch.nn.utils.clip_grad_norm_(model.params, float(c['clip'])))
    if not math.isfinite(gn) or not all(math.isfinite(x) for x in gg.values()): raise Refused('non-finite gradient at step %d (%s)' % (s, sc['run']), 'gradient')
    before = {k: [p.detach().clone() for p in v] for k, v in model.groups.items()}                    # v2: the per-group parameter change of this step
    model.opt.step(); model.sch.step(); model.step += 1; info = f['info'] or {}
    pchg = {k: float(torch.stack([(p.detach() - b0).float().norm() for p, b0 in zip(v, before[k])]).norm()) for k, v in model.groups.items()}; del before
    return dict(step=s, run=sc['run'], mode=f['mode'], rounds=sc['rounds'], sig=sc['sig'], B=e['B'], nR=f['nR'], L_fm=float(f['L_fm']), L_obj=None if f['L_obj'] is None else float(f['L_obj']),
                obj_parts={k: info[k] for k in ('traj', 'left', 'vel', 'dep') if k in info}, n_obj=int(info.get('n_obj', 0)), grad_norm=gn, group_grad_norm=gg,
                lr=[g_['lr'] for g_ in model.opt.param_groups], param_change=pchg, sec=round(time.time() - t0, 3), peak_GiB=peak_GiB(model.dev), grad_policy=f['grad_policy'],
                rows_digest_full=f.get('rows_digest_full'), audit=take() if take else None)                                     # short v1: M135 items 2 and 1


# ---------------------------------------------------------------- calibration, checkpoints
def calibrate(model, data):
    """SPath statics from TRAINING prefixes only, with N's mask (prep runs arm N); emb_rms as train_p.py:262, taps at the starting parameters"""
    c = model.cfg
    if c['arm'] != 'N': raise Refused('the calibration runs once with arm N (its mask) and is shared', 'calibration')
    tr = list(data.train_runs); cal = [tr[i] for i in torch.randperm(len(tr), generator=torch.Generator().manual_seed(7))[:int(c['n_cal'])].tolist()]
    init = model.digests()['sp_init']; rms = []
    for r in cal: rms.append(float(state_entry(model, data, r)['m']['h0'].float().pow(2).mean().sqrt()))
    sp = model.sp; sp.set_static(float(np.mean(rms)), data.kin_mu.to(model.dev), data.kin_sd.to(model.dev)); taps = []
    for r in cal:
        e = state_entry(model, data, r)
        if e['B'] == 0: continue
        with torch.no_grad(): taps.append([t.detach() for t in sp.s_pass(e['m'], e['base'], e['kin'], torch.arange(e['B'], device=model.dev), None, e['q'][:, None].expand(e['B'], NK, 2).contiguous(), model.geo, ret_taps=True)])
    if not taps: raise Refused('no calibration run has a valid body', 'calibration')
    sp.calibrate(taps)
    return dict(version=VERSION, static={n: getattr(sp, n).detach().cpu().clone() for n in CA.STATIC}, cal_runs=cal, n_taps=len(taps), sp_init_digest=init, calib_cfg={k: norm(c[k]) for k in CALIB_KEYS})


def save_calib(out_dir, cal, data):
    p = os.path.join(out_dir, 'calib.pt')
    if os.path.exists(p): raise Refused('output exists (never overwritten): %s' % p, 'output')
    tmp = '%s.tmp.%d' % (p, os.getpid()); torch.save(cal, tmp); os.replace(tmp, p); sha = sha256_file(p)
    write_json_new(os.path.join(out_dir, 'calib.json'), dict(sha256=sha, cal_runs=cal['cal_runs'], n_taps=cal['n_taps'], sp_init_digest=cal['sp_init_digest'], calib_cfg=cal['calib_cfg'], data_hashes=data.hashes()))
    return sha


def load_calib(model, path, sha):
    if not hex64(sha): raise MissingDependency('the calibration file sha256 (64 hex) is required', 'calibration', ['calib_sha'])
    if not os.path.isfile(path) or sha256_file(path) != sha: raise Refused('calibration file missing or not the pinned one: %s' % path, 'calibration')
    d = torch.load(path, map_location='cpu', weights_only=True)
    if d.get('version') != VERSION or d.get('sp_init_digest') != model.digests()['sp_init'] or d.get('calib_cfg') != {k: norm(model.cfg[k]) for k in CALIB_KEYS}:
        raise Refused('the calibration was made for another starting state pathway or configuration', 'calibration')
    with torch.no_grad():
        for n in CA.STATIC: getattr(model.sp, n).copy_(d['static'][n].to(getattr(model.sp, n).device))
    return d


def ckpt_bytes_estimate(model):
    """one full checkpoint: the trainables + AdamW's two moments of each (all float32) + 64 MiB for buffers, scheduler, RNG and metadata"""
    return int(3 * sum(p.numel() * p.element_size() for p in model.params) + 64 * 2 ** 20)


def storage_check(path, need_bytes, min_free_gb, what):
    """before a large write: the filesystem holding path must keep min_free_gb free AFTER writing need_bytes -> evidence; StorageRefused otherwise"""
    u = DISK(path); ev = dict(path=os.path.realpath(path), total=int(u.total), used=int(u.used), free=int(u.free), need=int(need_bytes), reserve=int(float(min_free_gb) * 2 ** 30))
    if ev['free'] - ev['need'] < ev['reserve']: raise StorageRefused('%s: %d bytes free, %d needed, %d must stay free -- nothing written' % (what, ev['free'], ev['need'], ev['reserve']), 'storage', ev)
    return ev


def save_ckpt(model, data, out_dir):
    """atomic, step-numbered, never overwritten: <out>/ckpt_<arm>/step_%06d.pt + .json (sha256, digests, hashes, bytes, timings, free space); v3: the
    storage is checked first, the file and its folder are fsynced"""
    d = os.path.join(out_dir, 'ckpt_%s' % model.cfg['arm']); os.makedirs(d, exist_ok=True); p = os.path.join(d, 'step_%06d.pt' % model.step)
    if os.path.exists(p) or os.path.exists(p + '.json'): raise Refused('checkpoint exists (never overwritten): %s' % p, 'checkpoint')
    pre = storage_check(d, ckpt_bytes_estimate(model), model.cfg['min_free_gb'], 'checkpoint %s' % p)
    c = model.cfg; meta = dict(version=VERSION, step=model.step, cfg=norm(c), schedule_sha256=schedule_sha(c, data.train_runs, max(int(c['steps']), model.step + 1)),
                               data_hashes=data.hashes(), code_hashes=code_hashes(), digests=model.digests())
    payload = dict(meta, trainables=model.trainables(), opt=model.opt.state_dict(), sch=model.sch.state_dict(),
                   rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = '%s.tmp.%d' % (p, os.getpid()); t0 = time.time(); torch.save(payload, tmp)
    with open(tmp, 'rb') as fh: os.fsync(fh.fileno())
    t1 = time.time(); os.replace(tmp, p); fd = os.open(d, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    t2 = time.time(); sha = sha256_file(p); t3 = time.time(); post = DISK(d)
    write_json_new(p + '.json', dict(meta, path=p, sha256=sha, bytes=int(os.path.getsize(p)), estimate_bytes=pre['need'], write_sec=round(t1 - t0, 3), replace_fsync_sec=round(t2 - t1, 3),
                                     sha_sec=round(t3 - t2, 3), free_before=pre['free'], free_after=int(post.free), reserve=pre['reserve'])); return p, sha


def load_ckpt(model, data, path, sha):
    if not hex64(sha): raise MissingDependency('the checkpoint sha256 (64 hex) is required', 'checkpoint', ['ckpt_sha'])
    if not os.path.isfile(path) or sha256_file(path) != sha: raise Refused('checkpoint missing or not the pinned one: %s' % path, 'checkpoint')
    ck = torch.load(path, map_location='cpu', weights_only=False); c = model.cfg
    want = dict(version=VERSION, cfg=norm(c), data_hashes=data.hashes(), code_hashes=code_hashes(), schedule_sha256=schedule_sha(c, data.train_runs, max(int(c['steps']), int(ck.get('step', 0)) + 1)))
    bad = sorted(k for k in want if norm(ck.get(k)) != norm(want[k]))
    if bad: raise Refused('checkpoint does not belong to this run: %s differ' % bad, 'checkpoint')
    model.load_trainables(ck['trainables']); model.opt.load_state_dict(ck['opt']); model.sch.load_state_dict(ck['sch']); model.step = int(ck['step'])
    torch.set_rng_state(ck['rng']['torch'])
    if ck['rng']['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(ck['rng']['cuda'])
    if model.digests() != ck['digests']: raise Refused('the loaded trainables do not reproduce the saved digests', 'checkpoint')
    return ck


# ---------------------------------------------------------------- the integration gate and the resume check
def probe_clip(model, data):
    """the first schedule step whose clip has a valid body (deterministic): the fixed clip of every gate measurement"""
    c = model.cfg
    for s in range(len(data.train_runs) * 4):
        sc = schedule(c, data.train_runs, s)
        if len(data.prefix(sc['run'])['rows']): return dict(sc, mode='prior', rounds=int(c['nref']))
    raise Refused('no training clip has a valid body', 'gate')


def three_states(model, data, sc):
    """R = None / the same rows with add = 0 / the full content, under the same noise (no gradient)"""
    c = model.cfg; e = state_entry(model, data, sc['run']); b = batch(model, data, sc, e)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
    ph_ref = data.ph_ref(sc['run'], e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None
    with torch.no_grad():
        st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], sc['rounds'], perm)
        Rf = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier']); Rz = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier'], content='zero')
        a = (b['video'], b['aud'], b['sig'], b['sa']); pn, pz, pf = model.R(*a, None, None, False), model.R(*a, Rz, None, False), model.R(*a, Rf, None, False)
    return dict(nR=int(len(Rf['src'])), add_all_zero=bool(Rf['add'] is not None and (Rf['add'] == 0).all()), zero_vs_none=float((pz - pn).abs().max()),
                full_vs_zero=float((pf - pz).abs().max()), full_equals_zero=bool(torch.equal(pf, pz)), rows_digest=jsha([Rf['src'].tolist(), Rf['ki'].tolist()]))


def grad_probe(model, data, sc):
    c = model.cfg; e = state_entry(model, data, sc['run']); b = batch(model, data, sc, e)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
    ph_ref = data.ph_ref(sc['run'], e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None
    r = CA.fm_grad_probe(model.sp, model.inj, model.R, model.geo, e['m'], e['base'], e['kin'], e['q'], perm, sc['rounds'], b['video'], b['aud'], b['sig'], b['sa'], b['x0'], b['eps'],
                         c['write_mode'], ph_ref, cfg=arm_cfg(c))
    s = lambda t: {k: r[t][k] for k in ('lora_s', 'readout', 'U_R', 'head', 'loss')}
    return dict(gate_ok=bool(r['gate_ok']), expected_lora_s=r['expected_lora_s'], n_missing=len(r['missing_lora_s']), missing_first=r['missing_lora_s'][:8], attached=s('attached'), detached=s('detached'))


def coupling_profile(model, data, sc, k0=5, dmin=-2, dmax=10):
    """effective coupling vs physical-time distance in the REAL model (its own precision): for D in dmin..dmax the norm of d(sum_b h[b, k0 + D] . w) /
    d(input rows (b', k0)) of the last refinement round (gradient, so the structure is exact: D < 0 must be 0 for every arm; N must be 0 for D != 0)"""
    c = model.cfg; e = state_entry(model, data, sc['run']); perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
    leaf = {}; orig = model.sp.s_input
    def si(base, kin, hprev, perm_):
        z = orig(base, kin, hprev, perm_)
        if torch.is_grad_enabled(): z = z.detach().requires_grad_(True); leaf['z'] = z
        return z
    model.sp.s_input = si
    try:
        st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], sc['rounds'], perm, grad_last=True); h = st['h']
        w = torch.randn(h.shape[-1], generator=torch.Generator().manual_seed(u32(SEED_TAG, 'coupling'))).to(h.device, h.dtype); prof = {}
        for dl in range(dmin, dmax + 1):
            k = k0 + dl
            if not 0 <= k < NK: continue
            g, = torch.autograd.grad((h[:, k] * w).sum(), leaf['z'], retain_graph=True); prof[dl] = float(g[0].reshape(e['B'], NK, -1)[:, k0].float().norm())
    finally: del model.sp.s_input
    past = CA.MASK_OF[c['arm']] == 'past'
    ok = all(v == 0.0 for d, v in prof.items() if d < 0) and prof.get(0, 0.0) > 0 and (all(prof.get(d, 0.0) > 0 for d in (1, 2)) if past else all(v == 0.0 for d, v in prof.items() if d != 0))
    return dict(k0=k0, profile={str(d): v for d, v in prof.items()}, structure_ok=ok, rule='D < 0 zero (no future -> past); N: only D = 0; V / E: D = 1, 2 non-zero (adjacent rows respond)')


def forward_response(model, data, sc, k0=5, dmin=-2, dmax=10, scales=(1.0, 0.01)):
    """what a change of the state can do in the REAL model at its own precision, on a fixed training clip and the same noise (no gradient):
    repeat   the same inputs twice: h and the rendered output must be identical (determinism)
    state    rows (b, k0) of every body perturbed in round 0 (rms = scale x the row's rms, a fixed direction): relative change of h at k0 + D
             (D < 0 must be exactly 0 for every arm; for N every D != 0 as well)
    video    the rendered output with the arm's R rows, same noise: relative change of the future latent of physical time k0 + D (the render
             attends over all times, so D < 0 is reported, not forbidden). 'differentiable' (coupling_profile) is not 'affects the video' (this)"""
    c = model.cfg; e = state_entry(model, data, sc['run']); b = batch(model, data, sc, e); sp = model.sp; orig = sp.s_input
    perm = torch.randperm(sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
    ph_ref = data.ph_ref(sc['run'], e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None; rows = [bb * NK + k0 for bb in range(e['B'])]
    def go(delta):
        n = [0]
        def si(base, kin, hprev, perm_):
            z = orig(base, kin, hprev, perm_)
            if delta is not None and n[0] == 0: z = z.clone(); z[0, rows] = z[0, rows] + delta.to(z.dtype)
            n[0] += 1; return z
        sp.s_input = si
        try:
            with torch.no_grad():
                st = CA.rollout(sp, model.geo, e['m'], e['base'], e['kin'], e['q'], sc['rounds'], perm)
                R = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier']); pv = model.R(b['video'], b['aud'], b['sig'], b['sa'], R, None, False)
        finally: del sp.s_input
        return st['h'], pv
    h0, v0 = go(None); h1, v1 = go(None); rep = dict(h=float((h0 - h1).abs().max()), video=float((v0 - v1).abs().max()))
    with torch.no_grad(): z0 = orig(e['base'], e['kin'], None, perm)[0, rows].float()
    dirn = cpu_unit(z0.shape[-1], 'response').to(z0.device)                                         # v6: placed before use (1542471: cuda:0 vs cpu)
    out = dict(k0=k0, repeat=rep, state={}, video={}); fz = True; past = CA.MASK_OF[c['arm']] == 'past'
    for scale in scales:
        delta = (scale * z0.pow(2).mean(-1, keepdim=True).sqrt() * dirn[None]).to(model.dev); hp, vp = go(delta); st_, vd = {}, {}
        for dl in range(dmin, dmax + 1):
            k = k0 + dl
            if 0 <= k < NK: st_[str(dl)] = float((hp[:, k] - h0[:, k]).abs().max() / h0[:, k].abs().max().clamp(min=1e-30))
            t = NC - 1 + k
            if NC <= t < NL: vd[str(dl)] = float((vp[t * P:(t + 1) * P] - v0[t * P:(t + 1) * P]).abs().max() / v0[t * P:(t + 1) * P].abs().max().clamp(min=1e-30))
        out['state'][str(scale)], out['video'][str(scale)] = st_, vd
        fz = fz and all(v == 0.0 for d, v in st_.items() if int(d) < 0) and (past or all(v == 0.0 for d, v in st_.items() if int(d) != 0))
    out['repeat_identical'] = rep['h'] == 0.0 and rep['video'] == 0.0; out['state_forbidden_zero'] = fz; out['video_any'] = any(v > 0 for vd in out['video'].values() for v in vd.values())
    return out


def gate(model, data, out_dir, audit_extra=None):
    """the minimal integration gate of one arm (before the smoke): three R states, the FM -> LoRA_S gate at the start and after each real update,
    when LoRA_S first moves, finite losses and gradients, the object terms reported apart, a step-numbered checkpoint and the next step's record"""
    c = model.cfg; t0 = time.time(); aud = import_audit(audit_extra); sc = probe_clip(model, data); B0 = [x.detach().clone() for x in model.sp.lora.B]; dig0 = model.digests()
    T0 = three_states(model, data, sc); probes = [grad_probe(model, data, sc)]; cp0 = coupling_profile(model, data, sc); fr0 = forward_response(model, data, sc); recs, moved = [], []
    for _ in range(int(c['gate_steps'])):
        recs.append(train_step(model, data)); probes.append(grad_probe(model, data, sc)); moved.append(any(not torch.equal(x, x0) for x, x0 in zip(model.sp.lora.B, B0)))
    T1 = three_states(model, data, sc); cp1 = coupling_profile(model, data, sc); fr1 = forward_response(model, data, sc); ck, ck_sha = save_ckpt(model, data, out_dir); nxt = train_step(model, data); nxt['digest_after'] = model.digests()['all']
    ckj = json.load(open(ck + '.json')); ckrec = dict(path=ck, sha256=ck_sha, step=nxt['step'], **{k: ckj[k] for k in ('bytes', 'estimate_bytes', 'write_sec', 'replace_fsync_sec', 'sha_sec', 'free_before', 'free_after', 'reserve')})
    nck = 3 * len(c['ckpt_steps']); store = dict(per_ckpt_bytes=ckj['bytes'], short_run_ckpts=nck, short_run_bytes=nck * ckj['bytes'], write_and_fsync_sec_each=round(ckj['write_sec'] + ckj['replace_fsync_sec'], 3),
                 free_after_gate_ckpt=ckj['free_after'], note='3 arms x ckpt_steps full checkpoints; every step otherwise writes one light JSON line')
    rows_updates = [i + 1 for i, r in enumerate(recs) if r['nR'] > 0]
    first_open = next((i for i, p in enumerate(probes) if p['gate_ok']), None); first_move = next((i + 1 for i, m in enumerate(moved) if m), None)
    checks = dict(rows_present=T0['nR'] > 0, zero_U_R_add_is_zero=T0['add_all_zero'], zero_U_R_equals_add0=T0['full_equals_zero'], add0_differs_from_none=T0['zero_vs_none'] > 0,
                  start_gate_closed=not probes[0]['gate_ok'], gate_opens_within_steps=first_open is not None, lora_s_moves_within_steps=first_move is not None,
                  content_after_updates=T1['full_vs_zero'] > 0, object_terms_reported=all(set(r['obj_parts']) == {'traj', 'left', 'vel', 'dep'} for r in recs if r['n_obj'] > 0),
                  rows_geometry_fixed=T0['rows_digest'] == T1['rows_digest'] if c['write_mode'] == 'A' else True, coupling_structure=cp0['structure_ok'] and cp1['structure_ok'],
                  an_update_had_rows=bool(rows_updates), repeat_identical=fr0['repeat_identical'] and fr1['repeat_identical'], state_forbidden_zero=fr0['state_forbidden_zero'] and fr1['state_forbidden_zero'],
                  video_unaffected_at_zero_U_R=not fr0['video_any'], imports_as_expected=aud['ok'])
    res = dict(version=VERSION, arm=c['arm'], cfg=norm(c), probe_clip=sc, three_states=dict(start=T0, after=T1), probes=probes, lora_s_moved=moved,
               first_update_gate_open=first_open, first_update_lora_s_moved=first_move, rows_updates=rows_updates, coupling=dict(start=cp0, after=cp1), response=dict(start=fr0, after=fr1),
               expected=dict(first_update_gate_open='after the first update with R rows (V / N); E also needs its head moved', first_update_lora_s_moved='the update after U_R (and for E the head) moved'),
               imports=aud, throughput=dict(sec_per_step=round(sum(r['sec'] for r in recs + [nxt]) / len(recs + [nxt]), 3), steps_per_hour=round(3600.0 * len(recs + [nxt]) / max(1e-9, sum(r['sec'] for r in recs + [nxt])), 1)),
               steps=recs, next_step=nxt, checkpoint=ckrec, storage_estimate=store, checks=checks, ok=all(checks.values()),
               schedule_sha256=schedule_sha(c, data.train_runs, int(c['steps'])), digests_start=dig0, data_hashes=data.hashes(), code_hashes=code_hashes(), sec=round(time.time() - t0, 1), gpu_hours=round((time.time() - t0) / 3600.0, 4),
               peak_GiB_max=max([r['peak_GiB'] or 0 for r in recs + [nxt]]) if model.dev.type == 'cuda' else None,
               readings='V vs N: cross-physical-time interaction at equal capacity; V vs E: representation and capacity change together (1,311,744 more U_R parameters); E is not simulator truth; geometry A is structural only')
    return res


def resume_check(model, data, ckpt, ckpt_sha, gate_json):
    """a fresh process: load the gate's checkpoint, run the next step, compare with the gate's record (forward losses exactly; the post-step digest
    is reported -- a GPU backward need not be bitwise reproducible)"""
    G = json.load(open(gate_json)); ref = G['next_step']; load_ckpt(model, data, ckpt, ckpt_sha)
    if model.step != ref['step']: raise Refused('checkpoint step %d is not the gate\'s next step %d' % (model.step, ref['step']), 'resume')
    r = train_step(model, data); post = model.digests()['all']
    fwd = r['run'] == ref['run'] and r['L_fm'] == ref['L_fm'] and r['L_obj'] == ref['L_obj'] and r['nR'] == ref['nR']
    return dict(version=VERSION, arm=model.cfg['arm'], step=r['step'], forward_equal=fwd, post_digest_equal=post == ref['digest_after'], record=r, reference=ref, ok=fwd)


def train(model, data, out_dir, budget_min=0.0):
    """the short run (v3 storage rules) -- clean_train_short_v1 (M135): the data object is wrapped by the runtime read audit (every step line
    carries its reader calls by role and run); every step line carries the digest of the written rows (src, pos, bi, ki); the update right after
    each checkpoint (the 101st after step 100) carries the full post-update digest; before the first step the pre-registered start curves and the
    causal future check (step line 0, key 'start'); at every checkpoint, in its one coupling line, the v6 records plus the response against the
    repeat floor, the causal future check and, at the middle and the end, the curves. Diagnostics leave the global random state untouched. The
    files stay: steps_<arm>.jsonl, coupling_<arm>.jsonl, the step-numbered checkpoints; nothing is deleted or overwritten"""
    c = model.cfg; t0 = time.time(); logp = os.path.join(out_dir, 'steps_%s.jsonl' % c['arm']); status = 'done'; ks = [k for k in c['ckpt_steps'] if k > model.step]; secs = []
    storage_check(out_dir, len(ks) * ckpt_bytes_estimate(model), c['min_free_gb'], 'the %d remaining checkpoints of arm %s' % (len(ks), c['arm']))
    data = data if isinstance(data, Audited) else Audited(data); cs = curve_steps(c); start = None
    if model.step == 0:
        with RngKeep(): start = dict(curves=curves(model, data), future_probe=future_probe(model, data, probe_clip(model, data)))
    while model.step < int(c['steps']):
        s0 = model.step; r = train_step(model, data); r['schedule'] = schedule(c, data.train_runs, r['step']); secs.append(r['sec'])
        if s0 in c['ckpt_steps']: r['digest_after'] = model.digests()                                    # M135 item 3: the update after a checkpoint
        if start is not None: r['start'], start = start, None
        with open(logp, 'a') as f: f.write(json.dumps(r, sort_keys=True) + '\n')
        if model.step in c['ckpt_steps']:
            save_ckpt(model, data, out_dir)
            with RngKeep(): rec = checkpoint_diagnostics(model, data, cs)
            with open(os.path.join(out_dir, 'coupling_%s.jsonl' % c['arm']), 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
            nk = [k for k in c['ckpt_steps'] if k > model.step]
            if budget_min and nk and (time.time() - t0 + 1.2 * (nk[0] - model.step) * sum(secs) / len(secs)) / 60.0 > budget_min: status = 'budget'; break
    return dict(status=status, step=model.step, sec=round(time.time() - t0, 1))


def bind_record(cfg):
    """what the accepted CPU report binds: this version, the sha256 of every CODE file, and the run configuration without the arm"""
    ch = code_hashes(); return dict(version=VERSION, code_hashes=ch, code_jsha=jsha(ch), cfg_jsha=jsha(norm({k: v for k, v in cfg.items() if k != 'arm'})))


def bind_check(path, sha, cfg):
    """the GPU stages run only the code and configuration the accepted CPU report (verify_inputs.json) bound: its pinned sha256, ok = true, the same version,
    every CODE file's sha256 and the configuration hash recomputed now and equal -> the binding; Refused('binding') otherwise (exit 7)"""
    if not hex64(sha): raise MissingDependency('the accepted CPU report (verify_inputs.json) and its sha256 are required', 'binding', ['verify_sha'])
    if not path or not os.path.isfile(path) or sha256_file(path) != sha: raise Refused('the CPU report is missing or not the pinned one: %s' % path, 'binding')
    R = json.load(open(path)); B = R.get('binding') or {}; now = bind_record(cfg); bad = [k for k in ('version', 'code_jsha', 'cfg_jsha') if B.get(k) != now[k]]
    if R.get('ok') is not True: bad.append('report not ok')
    job = str(B.get('job') or ''); rpth = os.path.realpath(path)
    if B.get('report_path') != rpth: bad.append('report path %r != recorded %r' % (rpth, B.get('report_path')))
    if not job.isdigit() or os.path.basename(os.path.dirname(rpth)) != 'verify_%s' % job: bad.append('job id %r does not name the report folder' % job)
    old = B.get('code_hashes') or {}; files = sorted(p for p in set(old) | set(now['code_hashes']) if old.get(p) != now['code_hashes'].get(p))
    if bad or files: raise Refused('code / configuration differ from the accepted CPU report: %s; files %s' % (bad, files[:8]), 'binding', dict(fields=bad, files=files))
    return now, R


def imports_match(cpu_aud, gpu_aud):
    """the import audit recomputed at a GPU start equals the CPU report's on every module both loaded (resolved path and sha256)"""
    a, b = (cpu_aud or {}).get('modules') or {}, (gpu_aud or {}).get('modules') or {}
    bad = sorted(n for n in set(a) & set(b) if a[n] != b[n]); return dict(ok=bool(a) and not bad, mismatch=bad, common=len(set(a) & set(b)))


def audit_consistent(aud, code_h):
    """every loaded project module is EXPECTED (import_audit ok) and is byte for byte the file the binding hashed"""
    bad = sorted(n for n, m in aud['modules'].items() if m['path'] in code_h and m['sha256'] != code_h[m['path']])
    return dict(ok=bool(aud['ok']) and not bad, sha_mismatch=bad, problems=list(aud['problems']))


def compare(paths):
    """the three arms' gate records: one stream, one calibration, one starting point (U_R aside), the same budget"""
    G = {g['arm']: g for g in (json.load(open(p)) for p in paths)}
    if sorted(G) != ['E', 'N', 'V']: raise Refused('need the gate records of E, N and V', 'compare')
    same = lambda f: len({json.dumps(f(g), sort_keys=True) for g in G.values()}) == 1
    budget = lambda g: {k: v for k, v in g['cfg'].items() if k != 'arm'}
    checks = dict(schedule=same(lambda g: g['schedule_sha256']), data=same(lambda g: g['data_hashes']), code=same(lambda g: g['code_hashes']), budget=same(budget),
                  probe_clip=same(lambda g: g['probe_clip']), start_render_and_state=same(lambda g: (g['digests_start']['render'], g['digests_start']['sp'])),
                  start_U_R_V_equals_N=G['V']['digests_start']['inj'] == G['N']['digests_start']['inj'], rows_geometry_A=same(lambda g: g['three_states']['start']['rows_digest']) if G['V']['cfg']['write_mode'] == 'A' else True,
                  all_gates_ok=all(g['ok'] for g in G.values()))
    return dict(version=VERSION, checks=checks, ok=all(checks.values()), first_update_gate_open={a: g['first_update_gate_open'] for a, g in G.items()},
                first_update_lora_s_moved={a: g['first_update_lora_s_moved'] for a, g in G.items()}, peak_GiB={a: g['peak_GiB_max'] for a, g in G.items()})


# ---------------------------------------------------------------- entry

# ======================================================================== clean_train_short_v1 (M135): audit, rows, curves, response floor, replay, acceptance
CURVE_TAG, CURVE_N, CURVE_U = 'clean_train/curves_v1', 8, (0.2, 0.5, 0.8)           # pre-registered (PREREG_clean_train_short_v1.md); fixed, not tied to VERSION


class Audited:
    """the runtime read audit around the data object (RealData or a test double): every reader call is logged with the active role and run, and
    refused at once when it breaks a rule -- a reader outside its role's whitelist (above all a future / label reader inside the state role), a
    prefix array of another extent than the NC x P prefix rows (prefix out of bounds) or other prefix fields, a call for another run than the
    training step's. take() returns the calls since the previous take, by role"""
    ALLOWED = dict(state=('ident', 'prefix', 'prefix_rows'), fm=('prefix_rows', 'future_rows'), loss=('ph_ref', 'object_loss', 'n_obj'))
    PREFIX_KEYS = ('carrier_b0', 'kin_raw', 'q', 'rows')

    def __init__(self, data): self._d, self._role, self._expect, self._log = data, [], None, []

    def __getattr__(self, k):
        if k.startswith('_'): raise AttributeError(k)
        return getattr(self._d, k)                                                                 # identity, train_runs, kin statistics, hashes: no per-run content

    def _rec(self, meth, run):
        role = self._role[-1] if self._role else None
        if role is not None and meth not in self.ALLOWED.get(role, ()):
            raise Refused('read audit: %s(%s) inside role %s (allowed: %s)%s' % (meth, run, role, ', '.join(self.ALLOWED.get(role, ())),
                                                                                 '; a future / label read in the state path' if role == 'state' else ''), 'audit')
        if self._expect is not None and run != self._expect: raise Refused('read audit: %s(%s) during the step of %s' % (meth, run, self._expect), 'audit')
        self._log.append((role, meth, run))

    def ident(self, run): self._rec('ident', run); return self._d.ident(run)

    def prefix(self, run):
        self._rec('prefix', run); p = self._d.prefix(run)
        if sorted(p) != list(self.PREFIX_KEYS) or len({len(p[k]) for k in self.PREFIX_KEYS}) != 1: raise Refused('read audit: the prefix fields of %s are %s' % (run, sorted(p)), 'audit')
        return p

    def prefix_rows(self, run):
        self._rec('prefix_rows', run); x = self._d.prefix_rows(run)
        if tuple(x.shape)[:1] != (NC * P,): raise Refused('read audit: the prefix rows of %s have shape %s, not %d rows (prefix out of bounds)' % (run, tuple(x.shape), NC * P), 'audit')
        return x

    def future_rows(self, run):
        self._rec('future_rows', run); x = self._d.future_rows(run)
        if tuple(x.shape)[:1] != ((NL - NC) * P,): raise Refused('read audit: the future rows of %s have shape %s, not %d rows' % (run, tuple(x.shape), (NL - NC) * P), 'audit')
        return x

    def ph_ref(self, run, rows, q): self._rec('ph_ref', run); return self._d.ph_ref(run, rows, q)
    def object_loss(self, run, body_ids, preds, w): self._rec('object_loss', run); return self._d.object_loss(run, body_ids, preds, w)
    def n_obj(self, run): self._rec('n_obj', run); return self._d.n_obj(run)

    def take(self):
        L, self._log = self._log, []; calls = {}
        for role, meth, run in L: d = calls.setdefault(str(role), {}); d[meth] = d.get(meth, 0) + 1
        return dict(calls=calls, runs=sorted({run for _, _, run in L}), n=len(L))


class Role:
    """marks the reader role for the audit; a no-op for an unaudited data object"""
    def __init__(self, data, name): self.stack, self.name = getattr(data, '_role', None), name

    def __enter__(self):
        if self.stack is not None: self.stack.append(self.name)
        return self

    def __exit__(self, *exc):
        if self.stack is not None: self.stack.pop()
        return False


class Expect:
    """during a training step every reader call must be for the step's run"""
    def __init__(self, data, run): self.d, self.run, self.prev = (data if isinstance(data, Audited) else None), run, None

    def __enter__(self):
        if self.d is not None: self.prev, self.d._expect = self.d._expect, self.run
        return self

    def __exit__(self, *exc):
        if self.d is not None: self.d._expect = self.prev
        return False


class RngKeep:
    """diagnostics leave the global random state (CPU and every CUDA device) as they found it"""
    def __enter__(self):
        self.cpu = torch.get_rng_state(); self.gpu = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None; return self

    def __exit__(self, *exc):
        torch.set_rng_state(self.cpu)
        if self.gpu is not None: torch.cuda.set_rng_state_all(self.gpu)
        return False


def rows_digest_full(R):
    """M135 item 2: sha256 over the written rows' src, pos, bi and ki (dtype, shape and bytes of each; pos bit for bit)"""
    h = hashlib.sha256()
    for k in ('src', 'pos', 'bi', 'ki'):
        v = R[k]; a = v.detach().cpu().contiguous().numpy() if torch.is_tensor(v) else np.ascontiguousarray(v)
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def curve_steps(c):
    """the pre-registered start / middle / end: 0, the checkpoint nearest to steps / 2 (the smaller on a tie), steps -> (0, 100, 200)"""
    ks = c['ckpt_steps']; return (0, min(ks, key=lambda k: (abs(2 * k - int(c['steps'])), k)), int(c['steps']))


def curve_set(data):
    """pre-registered: the training runs with >= 1 valid prefix body, ordered by u32(CURVE_TAG, run), the first CURVE_N (the same for every arm)"""
    return sorted([r for r in data.train_runs if len(data.prefix(r)['rows'])], key=lambda r: u32(CURVE_TAG, r))[:CURVE_N]


def curves(model, data):
    """M135 item 4: per-term losses on the fixed training samples with the same noise every time (no gradient, no update): every run of
    curve_set x every u of CURVE_U, mode prior, nref rounds, sigma = sig_of_u(u), FM-noise and permutation seeds from (CURVE_TAG, run, u index)"""
    c = model.cfg; out = []
    for run in curve_set(data):
        for iu, u in enumerate(CURVE_U):
            sc = dict(step=-1, run=run, mode='prior', rounds=int(c['nref']), sig=float(sig_of_u(u)), fm_seed=u32(CURVE_TAG, 'fm', run, iu), perm_seed=u32(CURVE_TAG, 'perm', run, iu))
            with torch.no_grad(): e = state_entry(model, data, run); b = batch(model, data, sc, e); f = losses(model, data, sc, e, b)
            info = f['info'] or {}
            out.append(dict(run=run, u=u, sig=sc['sig'], L_fm=float(f['L_fm']), L_obj=None if f['L_obj'] is None else float(f['L_obj']),
                            obj_parts={k: float(info[k]) for k in ('traj', 'left', 'vel', 'dep') if k in info}, n_obj=int(info.get('n_obj', 0)), nR=int(f['nR'])))
    val = lambda x, k: x[k] if k in ('L_fm', 'L_obj') else x['obj_parts'].get(k)
    mean = {}
    for k in ('L_fm', 'L_obj', 'traj', 'left', 'vel', 'dep'):
        v = [val(x, k) for x in out if val(x, k) is not None]; mean[k] = dict(mean=sum(v) / len(v), n=len(v)) if v else None
    return dict(set=[x['run'] for x in out[::len(CURVE_U)]], u=list(CURVE_U), samples=out, mean=mean)


def classify_response(change, floor, past):
    """pre-registered (PREREG_clean_train_short_v1.md). State edges -- forbidden (D < 0; for N every D != 0): 'zero' when exactly 0, otherwise
    'not_determinable' when the repeat floor of that D is non-zero, else 'FORBIDDEN_NONZERO'; allowed: 'above_floor' when the change exceeds the
    floor of that D (zero floor: any non-zero change), else 'not_resolved'. Video edges: 'above_floor' / 'not_resolved' only (the render attends
    over all times). change / eps(dtype) is never used to call a change invisible"""
    fl = lambda part, d: ((floor or {}).get(part) or {}).get(d, 0.0); classes, forb = {}, []
    for key, parts in change.items():
        cs_ = {}
        for d, v in parts['state'].items():
            if int(d) < 0 or (not past and int(d) != 0):
                cl = 'zero' if v == 0.0 else ('not_determinable' if fl('state', d) > 0 else 'FORBIDDEN_NONZERO'); forb.append(cl == 'zero')
            else: cl = 'above_floor' if v > fl('state', d) else 'not_resolved'
            cs_['state:' + d] = cl
        for d, v in parts['video'].items(): cs_['video:' + d] = 'above_floor' if v > fl('video', d) else 'not_resolved'
        classes[key] = cs_
    fz = floor is not None and all(x == 0.0 for part in floor.values() for x in part.values())
    above = {key: sorted(int(k.split(':')[1]) for k, cl in cs_.items() if k.startswith('state:') and cl == 'above_floor') for key, cs_ in classes.items()}
    return dict(classes=classes, forbidden_exact=bool(forb) and all(forb), floor_zero=fz, above_floor=above)


def forward_response_floor(model, data, sc, k0=5, dmin=-2, dmax=10, scales=(1.0, 0.01), reps=3):
    """M135 item 5 / the lead's erratum: the forward change of h and of the rendered video when rows (b, k0) of every body are perturbed in round
    0 with both signs at two scales, against the same-input repeat floor (reps identical runs) in the model's actual dtype (recorded); no
    gradient. Classes by classify_response"""
    c = model.cfg; e = state_entry(model, data, sc['run']); b = batch(model, data, sc, e); sp = model.sp; orig = sp.s_input
    perm = torch.randperm(sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
    ph_ref = data.ph_ref(sc['run'], e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None; rows = [bb * NK + k0 for bb in range(e['B'])]

    def go(delta):
        n = [0]
        def si(base, kin, hprev, perm_):
            z = orig(base, kin, hprev, perm_)
            if delta is not None and n[0] == 0: z = z.clone(); z[0, rows] = z[0, rows] + delta.to(z.dtype)
            n[0] += 1; return z
        sp.s_input = si
        try:
            with torch.no_grad():
                st = CA.rollout(sp, model.geo, e['m'], e['base'], e['kin'], e['q'], sc['rounds'], perm)
                R = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier']); pv = model.R(b['video'], b['aud'], b['sig'], b['sa'], R, None, False)
        finally: del sp.s_input
        return st['h'], pv

    base = [go(None) for _ in range(int(reps))]; h0, v0 = base[0]

    def per_d(h, v):
        st_, vd = {}, {}
        for dl in range(dmin, dmax + 1):
            k = k0 + dl
            if 0 <= k < NK: st_[str(dl)] = float((h[:, k] - h0[:, k]).abs().max() / h0[:, k].abs().max().clamp(min=1e-30))
            t = NC - 1 + k
            if NC <= t < NL: vd[str(dl)] = float((v[t * P:(t + 1) * P] - v0[t * P:(t + 1) * P]).abs().max() / v0[t * P:(t + 1) * P].abs().max().clamp(min=1e-30))
        return dict(state=st_, video=vd)

    rep = [per_d(h, v) for h, v in base[1:]]
    floor = {part: {d: max(r_[part][d] for r_ in rep) for d in rep[0][part]} for part in ('state', 'video')} if rep else None
    with torch.no_grad(): z0 = orig(e['base'], e['kin'], None, perm)[0, rows].float()
    dirn = cpu_unit(z0.shape[-1], 'response').to(z0.device); amp = z0.pow(2).mean(-1, keepdim=True).sqrt(); change = {}
    for scale in scales:
        for sign in (1.0, -1.0):
            h, v = go((sign * scale * amp * dirn[None]).to(model.dev)); change['%+g' % (sign * scale)] = per_d(h, v)
    cls = classify_response(change, floor, CA.MASK_OF[c['arm']] == 'past')
    return dict(k0=k0, reps=int(reps), dtype=dict(h=str(h0.dtype), video=str(v0.dtype), eps_h=float(torch.finfo(h0.dtype).eps), eps_video=float(torch.finfo(v0.dtype).eps)),
                floor=floor, change=change, **cls)


class _FutureSwapped:
    """the same data with every future / label reader replaced: the future rows -> a constant field (same shape and type), the object labels
    and count -> refused; a state path that used them would change or fail"""
    def __init__(self, data): self._d, self._role = data, getattr(data, '_role', None)

    def __getattr__(self, k):
        if k.startswith('_'): raise AttributeError(k)
        return getattr(self._d, k)

    def future_rows(self, run): x = self._d.future_rows(run); return x * 0 + 7.0
    def object_loss(self, run, body_ids, preds, w): raise Refused('future probe: the object labels of %s were read' % run, 'audit')
    def n_obj(self, run): raise Refused('future probe: the object count of %s was read' % run, 'audit')


def future_probe(model, data, sc):
    """M135 item 1, causal part: h, ph and the written rows (src, pos, bi, ki and the added content) of the probe clip computed with the real
    data and with every future / label reader replaced must be identical bit for bit (the read audit sees the calls; this sees the values)"""
    c = model.cfg

    def state(d):
        with torch.no_grad():
            e = state_entry(model, d, sc['run'])
            perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(sc['perm_seed'])))[:e['B']].to(model.dev)
            ph_ref = d.ph_ref(sc['run'], e['body_ids'], e['q_np']).to(model.dev) if c['write_mode'] == 'A' else None
            st = CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], sc['rounds'], perm)
            R = CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier'])
        return dict(h=tensor_digest(dict(h=st['h'])), ph=tensor_digest(dict(ph=st['ph'])), rows=rows_digest_full(R), add=None if R['add'] is None else tensor_digest(dict(add=R['add'])))

    a = state(data); b = state(_FutureSwapped(data)); return dict(real=a, swapped=b, identical=a == b)


def checkpoint_diagnostics(model, data, cs):
    """the checkpoint record; the run and the replay call this same function in the same order (the caller keeps the random state)"""
    pc = probe_clip(model, data)
    return dict(step=model.step, coupling=coupling_profile(model, data, pc), response=forward_response(model, data, pc), response_floor=forward_response_floor(model, data, pc),
                future_probe=future_probe(model, data, pc), curves=curves(model, data) if model.step in cs else None)


def replay(model, data, run_dir, ckpt, ckpt_sha):
    """M135 item 3: a fresh process from a short-run checkpoint (the middle one, step 100) re-runs, in the run's order, the checkpoint
    diagnostics and the next update (the 101st). Gated: the schedule entry and every forward quantity of that update equal the run's step line bit
    for bit, and every forward diagnostic equals the run's checkpoint line. Reported only: the gradient coupling, the update summary (gradient
    norms, per-group change) and the post-update digest against the run's digest_after -- a GPU backward need not be bitwise reproducible"""
    c = model.cfg; data = data if isinstance(data, Audited) else Audited(data); load_ckpt(model, data, ckpt, ckpt_sha); s = model.step; cs = curve_steps(c)
    rd = lambda p: [json.loads(x) for x in open(p)]
    ref = [x for x in rd(os.path.join(run_dir, 'steps_%s.jsonl' % c['arm'])) if x['step'] == s]; refc = [x for x in rd(os.path.join(run_dir, 'coupling_%s.jsonl' % c['arm'])) if x['step'] == s]
    if len(ref) != 1 or len(refc) != 1: raise Refused('the run has %d step lines and %d checkpoint lines for step %d (one each needed)' % (len(ref), len(refc), s), 'replay')
    ref, refc = ref[0], refc[0]
    with RngKeep(): rec = norm(checkpoint_diagnostics(model, data, cs))
    diag = {k: rec[k] == refc.get(k) for k in ('step', 'response', 'response_floor', 'future_probe', 'curves')}
    pa, pb = rec['coupling']['profile'], refc['coupling']['profile']; rel = lambda x, y: abs(x - y) / max(abs(y), 1e-30)
    cpl = dict(equal=rec['coupling'] == refc['coupling'], max_rel=max([rel(pa[d], pb[d]) for d in pb if d in pa] or [0.0]))
    r = train_step(model, data); r['schedule'] = schedule(c, data.train_runs, r['step']); post = norm(model.digests()); rn = norm(r)
    fwd = {k: rn.get(k) == ref.get(k) for k in ('step', 'run', 'mode', 'rounds', 'sig', 'B', 'nR', 'L_fm', 'L_obj', 'obj_parts', 'n_obj', 'rows_digest_full', 'schedule')}
    upd = dict(grad_norm_rel=rel(rn['grad_norm'], ref['grad_norm']), group_grad_norm_rel={k: rel(rn['group_grad_norm'][k], v) for k, v in ref['group_grad_norm'].items()},
               param_change_rel={k: rel(rn['param_change'][k], v) for k, v in ref['param_change'].items()}, digest_after_equal=(post == ref['digest_after']) if 'digest_after' in ref else None)
    return dict(version=VERSION, arm=c['arm'], step=s, forward=fwd, diagnostics_forward=diag, coupling_gradient=cpl, update=upd, ok=all(fwd.values()) and all(diag.values()), record=rn)


def accept(run_dir, replay_paths, c):
    """the structural acceptance of a 3-arm short run from its own records (no model, no data; PLAN_clean_train_short_acceptance + M135):
    complete lines and checkpoints, one schedule bound to the checkpoints, equal data / code / configuration, equal write rows in every arm
    (geometry A), the read audit of every step, forbidden edges, repeat identity, the causal future check, the pre-registered curves and the
    three replays. Descriptive tables beside it; gradients, losses and render responses carry no film conclusion"""
    arms = ('E', 'N', 'V'); steps = int(c['steps']); ks = tuple(c['ckpt_steps']); cs = curve_steps(c); rd = lambda p: [json.loads(x) for x in open(p)]
    L = {a: rd(os.path.join(run_dir, 'steps_%s.jsonl' % a)) for a in arms}; C = {a: rd(os.path.join(run_dir, 'coupling_%s.jsonl' % a)) for a in arms}
    ckp = lambda a, k: os.path.join(run_dir, 'ckpt_%s' % a, 'step_%06d.pt' % k)
    K = {a: {k: json.load(open(ckp(a, k) + '.json')) for k in ks} for a in arms}; R = {r['arm']: r for r in (json.load(open(p)) for p in replay_paths)}
    same = lambda vals: len({json.dumps(v, sort_keys=True) for v in vals}) == 1; chk = {}
    chk['lines_complete'] = all([l['step'] for l in L[a]] == list(range(steps)) for a in arms)
    chk['checkpoints_complete'] = all([x['step'] for x in C[a]] == list(ks) for a in arms) and all(sha256_file(ckp(a, k)) == K[a][k]['sha256'] for a in arms for k in ks)
    chk['schedule_same_all_arms'] = chk['lines_complete'] and all(same([L[a][s]['schedule'] for a in arms]) for s in range(steps))
    chk['schedule_bound_to_checkpoints'] = all(jsha([l['schedule'] for l in L[a]]) == K[a][k]['schedule_sha256'] for a in arms for k in ks if k < steps) and all(same([K[a][k]['schedule_sha256'] for a in arms]) for k in ks)   # the last checkpoint's hash covers steps + 1 entries
    chk['hashes_same_all_arms'] = (same([K[a][k]['data_hashes'] for a in arms for k in ks]) and same([K[a][k]['code_hashes'] for a in arms for k in ks])
                                   and same([{x: y for x, y in K[a][k]['cfg'].items() if x != 'arm'} for a in arms for k in ks]))
    chk['rows_same_all_arms'] = c['write_mode'] != 'A' or (chk['lines_complete'] and all(same([L[a][s].get('rows_digest_full') for a in arms]) for s in range(steps)))
    chk['rows_recorded'] = all(l.get('rows_digest_full') is not None for a in arms for l in L[a] if l['nR'] > 0)
    chk['digest_after_present'] = all([l['step'] for l in L[a] if 'digest_after' in l] == [k for k in ks if k < steps] for a in arms)
    ALW = Audited.ALLOWED

    def aud_ok(l):
        x = l.get('audit') or {}; cl = x.get('calls') or {}
        return bool(cl) and set(cl) <= set(ALW) and all(set(cl[r]) <= set(ALW[r]) for r in cl) and x.get('runs') == [l['run']] and 'prefix_rows' in cl.get('state', {})
    chk['read_audit'] = all(aud_ok(l) for a in arms for l in L[a])
    cl = [x for a in arms for x in C[a]]
    chk['forbidden_edges_exact'] = bool(cl) and all(x['response_floor']['forbidden_exact'] and x['response']['state_forbidden_zero'] and x['coupling']['structure_ok'] for x in cl)
    chk['repeat_identical'] = bool(cl) and all(x['response']['repeat_identical'] for x in cl)
    chk['future_probe_identical'] = bool(cl) and all(x['future_probe']['identical'] for x in cl) and all(((L[a][0].get('start') or {}).get('future_probe') or {}).get('identical') is True for a in arms)
    cv = {a: {0: (L[a][0].get('start') or {}).get('curves'), **{x['step']: x.get('curves') for x in C[a]}} for a in arms}
    chk['curves_pre_registered'] = all(cv[a].get(s) is not None for a in arms for s in cs) and same([(cv[a][s]['set'], cv[a][s]['u']) for a in arms for s in cs])
    chk['replays_ok'] = sorted(R) == sorted(arms) and all(R[a]['ok'] and R[a]['step'] == cs[1] for a in arms)
    ratio = lambda p: {d: (v / p['0'] if p.get('0') else None) for d, v in p.items()}
    desc = dict(curves={a: {str(s): (cv[a].get(s) or {}).get('mean') for s in cs} for a in arms}, coupling_ratio_to_D0_V={str(x['step']): ratio(x['coupling']['profile']) for x in C['V']},
                response_above_floor={a: {str(x['step']): x['response_floor']['above_floor'] for x in C[a]} for a in arms}, response_floor_zero={a: all(x['response_floor']['floor_zero'] for x in C[a]) for a in arms},
                response_dtype=C['V'][0]['response_floor']['dtype'] if C['V'] else None, replay_update={a: R[a]['update'] for a in R}, replay_coupling_gradient={a: R[a]['coupling_gradient'] for a in R},
                peak_GiB={a: max([l['peak_GiB'] or 0 for l in L[a]] or [0]) for a in arms}, sec_per_step={a: round(sum(l['sec'] for l in L[a]) / max(1, len(L[a])), 3) for a in arms},
                note='gradients, losses and render responses carry no film conclusion (M135); the time mapping is unresolved')
    return dict(version=VERSION, checks=chk, ok=all(chk.values()), descriptive=desc)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('prep', 'gate', 'resume-check', 'train', 'compare', 'verify-inputs', 'replay', 'accept')); ap.add_argument('--out', required=True); ap.add_argument('--arm')
    ap.add_argument('--write-mode', default='A'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--ckpt-steps', default='50,100,150,200'); ap.add_argument('--min-free-gb', type=float, default=200.0); ap.add_argument('--gate-steps', type=int, default=4)
    ap.add_argument('--budget-min', type=float, default=0.0); ap.add_argument('--verify-json'); ap.add_argument('--verify-sha')
    ap.add_argument('--calib'); ap.add_argument('--calib-sha'); ap.add_argument('--ckpt'); ap.add_argument('--ckpt-sha'); ap.add_argument('--gate-json', nargs='*'); ap.add_argument('--run-dir'); ap.add_argument('--replay-json', nargs='*')
    ap.add_argument('--model-dir', default=MODEL_DIR); ap.add_argument('--prefix-index', default=PREFIX_INDEX); ap.add_argument('--prefix-index-sha', default=PREFIX_INDEX_SHA)
    ap.add_argument('--target-index', default=TARGET_INDEX); ap.add_argument('--target-index-sha', default=TARGET_INDEX_SHA); ap.add_argument('--ph-ref-sha', default=PH_REF_SHA); ap.add_argument('--tmp')
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); tag = '%s_%s' % (a.mode, a.arm or 'all')
    try:
        if a.mode == 'compare': res = compare(a.gate_json or []); sha = write_json_new(os.path.join(a.out, 'compare.json'), res); print('CTS_DONE %s compare ok=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', res['ok'], sha), flush=True); return 0 if res['ok'] else 7
        if a.mode == 'accept':                                                                      # short v1: CPU only, the run's own records
            c0 = run_config(dict(arm='N', write_mode=a.write_mode, seed=a.seed, steps=a.steps, ckpt_steps=tuple(int(x) for x in a.ckpt_steps.split(',')), min_free_gb=a.min_free_gb, gate_steps=a.gate_steps))
            if not a.run_dir or len(a.replay_json or []) != 3: raise MissingDependency('accept needs --run-dir and the three --replay-json files', 'inputs', ['run_dir', 'replay_json'])
            if not os.path.realpath(a.out).startswith(DWR + '/runs/lpd-s5/'): raise Refused('outputs go to a new folder under runs/lpd-s5/, not %s' % a.out, 'output')
            res = accept(a.run_dir, a.replay_json, c0); sha = write_json_new(os.path.join(a.out, 'accept.json'), res)
            print('CTS_DONE %s accept ok=%s checks=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', res['ok'], json.dumps(res['checks'], sort_keys=True), sha), flush=True); return 0 if res['ok'] else 7
        flags = set_flags(); nthr = thread_gate(); cfg = run_config(dict(arm='N' if a.mode in ('prep', 'verify-inputs') else a.arm, write_mode=a.write_mode, seed=a.seed, steps=a.steps, ckpt_steps=tuple(int(x) for x in a.ckpt_steps.split(',')), min_free_gb=a.min_free_gb, gate_steps=a.gate_steps))
        ext = dict(model_dir=a.model_dir, prefix_index=a.prefix_index, prefix_index_sha=a.prefix_index_sha, target_index=a.target_index, target_index_sha=a.target_index_sha, ph_ref_sha=a.ph_ref_sha)
        miss = need(ext, cfg['write_mode']) + ([] if a.mode in ('prep', 'verify-inputs') or hex64(a.calib_sha) else ['calib_sha']) + ([] if a.mode == 'verify-inputs' or hex64(a.verify_sha) else ['verify_sha'])
        if miss: raise MissingDependency('missing external inputs: ' + '; '.join(miss), 'inputs', miss)
        if not os.path.realpath(a.out).startswith(DWR + '/runs/lpd-s5/'): raise Refused('outputs go to a new folder under runs/lpd-s5/, not %s' % a.out, 'output')
        if a.mode == 'verify-inputs':
            import tempfile
            with tempfile.TemporaryDirectory(dir=a.tmp or os.environ.get('TMPDIR')) as tmp: res = verify_inputs(ext, cfg, tmp)
            res['binding'].update(job=os.environ.get('SLURM_JOB_ID'), report_path=os.path.realpath(os.path.join(a.out, 'verify_inputs.json')), threads=nthr)
            sha = write_json_new(os.path.join(a.out, 'verify_inputs.json'), res)
            print('CTS_DONE %s verify-inputs ok=%s checks=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', res['ok'], json.dumps(res['checks'], sort_keys=True), sha), flush=True)
            return 0 if res['ok'] else 7
        bind, report = bind_check(a.verify_json, a.verify_sha, cfg)                                 # v3: before any input is read or the model is built
        data = RealData(ext, cfg['write_mode']); model = Model(real_rig(ext), cfg); aud = import_audit(); cons = audit_consistent(aud, bind['code_hashes']); im = imports_match(report.get('imports'), aud)
        print('CTS_START %s arm %s threads %d flags %s bound code %s imports_bound %s imports_match_cpu %s' % (a.mode, cfg['arm'], nthr, json.dumps(flags, sort_keys=True), bind['code_jsha'][:16], cons['ok'], im['ok']), flush=True)
        if not (cons['ok'] and im['ok']): raise Refused('loaded project modules are not the bound / CPU-verified files: %s %s %s' % (cons['problems'], cons['sha_mismatch'], im['mismatch']), 'binding')
        if a.mode == 'prep':
            sha = save_calib(a.out, calibrate(model, data), data); print('CTS_DONE OK prep calib_sha256=%s' % sha, flush=True); return 0
        load_calib(model, a.calib, a.calib_sha)
        if a.mode == 'gate':
            res = gate(model, data, a.out); sha = write_json_new(os.path.join(a.out, 'gate_%s.json' % cfg['arm']), res)
            print('CTS_DONE %s gate arm=%s ok=%s gate_open_after=%s lora_s_moved_after=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', cfg['arm'], res['ok'], res['first_update_gate_open'], res['first_update_lora_s_moved'], sha), flush=True)
            return 0 if res['ok'] else 7
        if a.mode == 'resume-check':
            res = resume_check(model, data, a.ckpt, a.ckpt_sha, (a.gate_json or [None])[0]); sha = write_json_new(os.path.join(a.out, 'resume_%s.json' % cfg['arm']), res)
            print('CTS_DONE %s resume arm=%s forward_equal=%s post_digest_equal=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', cfg['arm'], res['forward_equal'], res['post_digest_equal'], sha), flush=True)
            return 0 if res['ok'] else 7
        if a.mode == 'replay':                                                                      # short v1: M135 item 3
            if not a.run_dir: raise MissingDependency('replay needs --run-dir (the short run folder, read only)', 'inputs', ['run_dir'])
            res = replay(model, data, a.run_dir, a.ckpt, a.ckpt_sha); sha = write_json_new(os.path.join(a.out, 'replay_%s.json' % cfg['arm']), res)
            print('CTS_DONE %s replay arm=%s step=%d forward_equal=%s diagnostics_equal=%s digest_after_equal=%s sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', cfg['arm'], res['step'],
                  all(res['forward'].values()), all(res['diagnostics_forward'].values()), res['update']['digest_after_equal'], sha), flush=True)
            return 0 if res['ok'] else 7
        if a.ckpt: load_ckpt(model, data, a.ckpt, a.ckpt_sha)
        res = train(model, data, a.out, a.budget_min); print('CTS_DONE %s train arm=%s step=%d sec=%s' % ('OK' if res['status'] == 'done' else 'BUDGET', cfg['arm'], res['step'], res['sec']), flush=True)
        return 0 if res['status'] == 'done' else 3
    except EnvRefused as e:
        write_fail(a.out, tag, e, 5); print('CTS_ENVIRONMENT %s' % e, flush=True); return 5
    except StorageRefused as e:
        write_fail(a.out, tag, e, 9); print('CTS_STORAGE_REFUSED %s' % e, flush=True); return 9
    except MissingDependency as e:
        write_fail(a.out, tag, e, 6); print('CTS_MISSING_DEPENDENCY %s' % e, flush=True); return 6
    except Exception as e:
        write_fail(a.out, tag, e, 7); traceback.print_exc(); print('CTS_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


def write_fail(out, tag, e, code):
    p = os.path.join(out, 'FAIL_%s.json' % tag)
    if not os.path.exists(p): write_json_new(p, dict(version=VERSION, code=code, error=type(e).__name__, message=str(e), stage=getattr(e, 'stage', None), evidence=getattr(e, 'ev', None)))


if __name__ == '__main__': sys.exit(main())

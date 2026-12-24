#!/usr/bin/env python3
"""clean_film_v2/film.py -- session 5: v2 = v1 (kept as evidence) + session 1's review: (B1) the six videos of a blind unit are created in letter
order A..F (v1 created them in arm / condition order, so inode numbers or creation times gave the key away); the step-200 checkpoint sha256 is
pinned from outside (the short run's sha256sum on the compute node) and must equal both the file and its record; the script binds to its CPU
self-test report (its own sha256 and the imported modules, as train_short binds to its CPU report); the prefix-row digest joins the first-step
keys and the cross-arm check; assemble re-checks that the three arm records share accept, calibration, self, self-test report, bound code and
checkpoint step, and can be re-run alone on CPU into a new --out from stage/. Everything else is v1 (header follows).
(v1) clean_film_v1/film.py -- session 5: the PAIRED FILM of the clean short run (the lead via session 1, 2026-12-13; PREREG_clean_film_v1.md, written
before any film). Static; session 1 submits after review.
Locked: the step-200 checkpoint of each arm of the ACCEPTED short run (its accept.json pinned, ok, all 14 checks true), all 8 validation runs of the
smoke split, and for the three arms the same prefix rows, mirror noise, sample noise, permutation, sampler (the frozen Rig.sample, 30 steps) and
frozen geometry A (ph_ref). Two conditions per arm and run: full (the arm's state rows written) and nowrite (the same weights, R = None), so the
whole-arm difference (V full vs N full; E full the reference) stands apart from the write effect (full vs nowrite within one arm).
No future target enters inference: the film's data object opens NO target index and refuses every future / label reader (FutureBlocked); the state
path runs under clean_train_short_v1's read audit; the real clip is read only by the CPU assembly, after every video exists.
Modes (one fresh process each; GPU memory is released between arms by process isolation, and before every decode by gc + empty_cache):
  arm       build, the calibration and the step-200 checkpoint (pins; load_ckpt checks version, configuration, data / code / schedule hashes and
            digests); the FIRST STEP of all 16 runs x conditions twice (identical required; sample / mirror noise, written rows, state, first
            forward), against the reference arm's first steps when given (same noise and, for full, the same row geometry); only then the 16 full
            samples, their VAE decodes and mp4 files in the staging folder (neutral names) -> arm_<arm>.json
  assemble  CPU: the three arm records clean -> blind/ (one unit per run under a random id: REAL = session 3's accepted full decode of the original
            clip, checked against the prefix record, plus the six videos under random letters A..F), sealed/key.json, sealed/frame_stats.json, the
            rating rules and an empty rating sheet; otherwise every video labelled to nonreview/ and nothing released; blind/ is renamed LAST
The validation set has few struck targets: the result is a process diagnostic, never a claim of generalisation; gradients and losses carry no film
conclusion; the time mapping is unresolved."""
import os, sys, json, time, gc, secrets, shutil, hashlib, argparse, traceback
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); S5 = os.path.dirname(HERE); sys.path.insert(0, os.path.join(S5, 'clean_train_short_v1'))
import train_short as TS
from pst_core import NC, NL, P

VERSION = 'clean_film_v2'
SELF = 'srcfield/handoff/session5_state/clean_film_v2/film.py'
SHORT_VERSION = 'clean_train_short_v1'
FILM_TAG = 'clean_film/v1'                                                                       # the film's seeds: fixed, not tied to VERSION
STEPS, NFRAMES, PREFIX_LAST, FPS, HW, NEAR_BLACK = 30, 107, 16, 30, (384, 672), 2.0
ARMS, CONDS, LETTERS = ('E', 'N', 'V'), ('full', 'nowrite'), 'ABCDEF'
FIRST_KEYS = ('noise', 'mirror', 'x0', 'rows', 'add', 'nR', 'B', 'h', 'pv')                          # v2: x0 = the prefix rows
Refused, MissingDependency = TS.Refused, TS.MissingDependency


class FutureBlocked(Refused):
    """a future / label reader was called in the film (never allowed)"""


class _Stop(Exception):
    pass


class FilmData:
    """prefix-only data for inference: the accepted prefix index (npz and json sha256, lock, STOP refusal: train_short.read_prefix_index),
    session 2's prefix loader and the frozen ph_ref. NO target index is opened. Every future / label reader refuses (FutureBlocked) and is
    counted. hashes() reproduces the training data record from the same pins (the target index sha256 is its pin; the file is not read), so that
    load_ckpt can check the checkpoint belongs to these inputs"""
    def __init__(self, ext):
        import clean_geometry_loader as GL, clean_ph_ref as PH
        miss = [k for k in ('prefix_index_sha', 'ph_ref_sha') if not TS.hex64(ext.get(k))]
        if miss: raise MissingDependency('missing input pins: %s' % miss, 'inputs', miss)
        self._P = GL.open_prefix()
        self.identity = [dict(label=x['label'], run=x['run'], stem=x['stem'], dataset=x['dataset'], camera=x['camera']) for x in self._P.identity]
        self.train_runs = list(self._P.train_runs); self.kin_mu, self.kin_sd = self._P.kin_mu.float(), self._P.kin_sd.float(); self._id = {x['run']: x for x in self.identity}
        if [x['label'] for x in self.identity] != ['train'] * 64 + ['val'] * 8: raise Refused('identity is not 64 train + 8 val in smoke order', 'inputs')
        PI, self._rows, self._meta = TS.read_prefix_index(ext['prefix_index'], ext['prefix_index_sha'], TS._segs(self.identity), TS.LOCK_PINS)
        self._ph = PH.open_ph_ref(ext['ph_ref_sha']); self.future_attempts = []
        self.val_runs = [x['run'] for x in self.identity if x['label'] == 'val']
        self._h = dict(identity_sha256=GL.IDENTITY_SHA, geometry_receipt_sha256=GL.RECEIPT_SHA, prefix_index_sha256=ext['prefix_index_sha'], target_index_sha256=TS.TARGET_INDEX_SHA,
                       encoder_identity_sha256=PI['encoder_identity_sha256'], ph_ref_sha256=ext['ph_ref_sha'], lock=dict(TS.LOCK_PINS), model_identity_sha256=TS.MODEL_IDENT[1],
                       identity_jsha=TS.jsha(self.identity))

    def ident(self, run): return self._id[run]
    def prefix(self, run): return self._P[run]
    def prefix_rows(self, run): return self._rows[run]
    def ph_ref(self, run, rows, q): return torch.from_numpy(self._ph.get(run, rows, q))
    def meta(self, run): return self._meta[run]
    def hashes(self): return dict(self._h)

    def future_rows(self, run): self.future_attempts.append(('future_rows', run)); raise FutureBlocked('film: the future rows of %s were requested' % run, 'future')
    def object_loss(self, run, body_ids, preds, w): self.future_attempts.append(('object_loss', run)); raise FutureBlocked('film: the object labels of %s were requested' % run, 'future')
    def n_obj(self, run): self.future_attempts.append(('n_obj', run)); raise FutureBlocked('film: the object count of %s was requested' % run, 'future')


def rows_digest(R):
    """sha256 over the written rows' (src, pos, bi, ki); an absent bi / ki (no row inside the frame) counts as an empty int64 array (the boundary of
    clean_train_short_v1 ADD1 item 3 is closed here); None when no rows are written"""
    if R is None: return None
    h = hashlib.sha256()
    for k in ('src', 'pos', 'bi', 'ki'):
        v = R[k]; a = np.zeros(0, np.int64) if v is None else (v.detach().cpu().contiguous().numpy() if torch.is_tensor(v) else np.ascontiguousarray(v))
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def tdig(t): return None if t is None else TS.tensor_digest(dict(t=t))


def sample_run(model, data, run, cond, full):
    """one run x condition: the state from the prefix only (train_short.state_entry under the audit's state role), the arm's rows (full) or none
    (nowrite), then the frozen sampler with the SAME sample noise for every arm and condition (seed from FILM_TAG and the run); full=False stops
    after the first forward"""
    c = model.cfg; e = TS.state_entry(model, data, run)
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(TS.u32(FILM_TAG, 'perm', run)))[:e['B']].to(model.dev); R = None
    with torch.no_grad():
        st = TS.CA.rollout(model.sp, model.geo, e['m'], e['base'], e['kin'], e['q'], int(c['nref']), perm)
        if cond == 'full' and e['B'] > 0:
            ph_ref = data.ph_ref(run, e['body_ids'], e['q_np']).to(model.dev); R = TS.CA.make_rows(model.inj, st, e['q'], model.geo, c['write_mode'], ph_ref, e['carrier'])
    x0 = TS.CFT.assert_state_input(data.prefix_rows(run), torch).float().to(model.dev); cap = {}; rig = model.rig

    def fwd(video, audio, sig_v, sig_a, grad=False):
        first = 'pv' not in cap
        if first: cap['noise'] = tdig(video[NC * P:])                                             # the future rows of the first forward = the sample noise
        pv = model.R(video, audio, sig_v, sig_a, R, None, False)
        if first:
            cap['pv'] = tdig(pv)
            if not full: raise _Stop()
        return pv, None
    gen = torch.Generator(device=model.dev); gen.manual_seed(TS.u32(FILM_TAG, 'sample', run)); rig.forward = fwd; x = None
    try: x = rig.sample(x0, gen, STEPS)
    except _Stop: pass
    finally: del rig.forward
    return dict(noise=cap['noise'], mirror=tdig(e['eps_m']), rows=rows_digest(R), add=None if R is None or R.get('add') is None else tdig(R['add']), nR=0 if R is None else int(len(R['src'])),
                B=int(e['B']), h=tdig(st['h']), pv=cap['pv'], x=x, x0t=x0, x0=tdig(x0))


def first_steps(model, data, runs):
    """the first forward of every run x condition, twice (identical required), before any video"""
    F = {}
    for run in runs:
        for cond in CONDS:
            a, b = sample_run(model, data, run, cond, False), sample_run(model, data, run, cond, False)
            F['%s|%s' % (run, cond)] = dict({k: a[k] for k in FIRST_KEYS}, repeat_identical=all(a[k] == b[k] for k in FIRST_KEYS))
    return F


def first_step_flags(F, ref=None):
    """flags: a first step not repeatable; rows in nowrite; no rows in full although bodies exist; full and nowrite of a run with another sample or
    mirror noise; against the reference arm (when given): another set of runs, another sample / mirror noise or body count, or (full) another
    written-row geometry or row count"""
    f = []
    for k in sorted(F):
        run, cond = k.split('|'); v = F[k]
        if not v['repeat_identical']: f.append('%s: first step not repeatable' % k)
        if cond == 'nowrite' and v['rows'] is not None: f.append('%s: rows written in nowrite' % k)
        if cond == 'full' and v['B'] > 0 and v['rows'] is None: f.append('%s: no rows in full although %d bodies' % (k, v['B']))
        o = F.get('%s|%s' % (run, 'nowrite' if cond == 'full' else 'full'))
        if o is None or (o['noise'], o['mirror'], o['x0']) != (v['noise'], v['mirror'], v['x0']): f.append('%s: full and nowrite differ in noise or prefix rows' % k)
        if ref is not None:
            r = ref.get(k)
            if r is None: f.append('%s: absent from the reference arm' % k); continue
            for x in ('noise', 'mirror', 'x0', 'B') + (('rows', 'nR') if cond == 'full' else ()):
                if v[x] != r[x]: f.append('%s: %s differs from the reference arm' % (k, x))
    if ref is not None and sorted(ref) != sorted(F): f.append('the reference arm has other runs / conditions')
    return f


def as_uint8(fr):
    fr = fr.detach().cpu().numpy() if torch.is_tensor(fr) else np.asarray(fr)
    return fr if fr.dtype == np.uint8 else np.clip(fr, 0, 255).astype(np.uint8)


def frame_flags(fr, x, x0):
    """run checks on a decoded video: shape and dtype, no blank frame, not all frames identical, the sample finite and its context rows exactly the
    given prefix rows"""
    f = []
    if not isinstance(fr, np.ndarray) or fr.shape != (NFRAMES,) + HW + (3,): return ['frames of shape %s' % (getattr(fr, 'shape', None),)]
    if fr.dtype != np.uint8: f.append('frames dtype %s' % fr.dtype)
    sd = fr.reshape(NFRAMES, -1).std(1)
    if (sd == 0).any(): f.append('blank frames %s' % np.nonzero(sd == 0)[0].tolist()[:5])
    if all(np.array_equal(fr[0], fr[i]) for i in range(1, NFRAMES)): f.append('all frames identical')
    if x is None or not bool(torch.isfinite(x.float()).all()): f.append('sample missing or non-finite')
    elif not torch.equal(x[:NC * P].float().cpu(), x0.float().cpu()): f.append('the context rows of the sample differ from the prefix rows')
    return f


def quality_flags(fr):
    """pre-registered generation-quality flags (recorded; a flagged video is never withheld, deleted or redrawn): generated frames 17..106 all
    identical; a near-black generated frame (mean < 2 on 0..255)"""
    if not isinstance(fr, np.ndarray) or fr.shape != (NFRAMES,) + HW + (3,): return []
    g = fr[PREFIX_LAST + 1:]; f = []
    if all(np.array_equal(g[0], g[i]) for i in range(1, len(g))): f.append('generated frames static (17..106 identical)')
    dark = np.nonzero(g.reshape(len(g), -1).mean(1) < NEAR_BLACK)[0]
    if len(dark): f.append('near-black generated frames %s' % (dark + PREFIX_LAST + 1).tolist()[:5])
    return f


def frame_stats(fr):
    """descriptive, sealed (never given to raters): mean per frame and mean |frame t+1 - frame t| (int16, no uint8 wrap)"""
    a = fr.astype(np.int16)
    return dict(frame_mean=[round(float(v), 3) for v in fr.reshape(len(fr), -1).mean(1)], adjacent_change=[round(float(np.abs(a[t + 1] - a[t]).mean()), 3) for t in range(len(a) - 1)])


def write_mp4(path, frames, fps=FPS):
    """H.264 / yuv420p, crf 21 (as viz_videos.write); written to a temporary name, then renamed; never overwrites"""
    import av
    if os.path.lexists(path): raise Refused('exists (never overwritten): %s' % path, 'write')
    tmp = path + '.tmp.mp4'; o = av.open(tmp, 'w'); s = o.add_stream('libx264', rate=fps); s.width, s.height, s.pix_fmt = frames.shape[2], frames.shape[1], 'yuv420p'
    s.options = {'crf': '21', 'preset': 'slow', 'movflags': '+faststart'}
    for im in frames:
        for pk in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(im), format='rgb24')): o.mux(pk)
    for pk in s.encode(): o.mux(pk)
    o.close(); os.replace(tmp, path)
    if not os.path.isfile(path) or os.path.getsize(path) == 0: raise Refused('video not written: %s' % path, 'write')
    return TS.sha256_file(path)


def mem_GiB(): return round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None


def generate(model, data, runs, F, stage_dir, arm, decode, writer=write_mp4):
    """the 16 full samples of the arm after the accepted first steps; each one locked to its own first step, decoded with the cached memory
    released first, checked, written under a neutral name -> (records, sealed frame statistics)"""
    recs, stats = [], {}; d = os.path.join(stage_dir, arm); os.makedirs(d, exist_ok=True)
    for run in runs:
        for cond in CONDS:
            k = '%s|%s' % (run, cond); ts = time.time(); o = sample_run(model, data, run, cond, True); t_s = time.time() - ts
            lock = {x: o[x] == F[k][x] for x in FIRST_KEYS}; x, x0 = o['x'], o['x0t']; o = None; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            m0 = mem_GiB(); td = time.time(); fr = as_uint8(decode(x)); t_d = time.time() - td
            ff, qf = frame_flags(fr, x, x0), quality_flags(fr); name = '%s__%s.mp4' % (run, cond); vsha = writer(os.path.join(d, name), fr) if fr.ndim == 4 else None
            recs.append(dict(arm=arm, run=run, condition=cond, first_step_lock=lock, lock_ok=all(lock.values()), sample_digest=tdig(x), frames_sha256=hashlib.sha256(np.ascontiguousarray(fr).tobytes()).hexdigest(),
                             frame_flags=ff, quality_flags=qf, file=os.path.join(arm, name), file_sha256=vsha, sec=dict(sample=round(t_s, 1), decode=round(t_d, 1)),
                             mem_GiB=dict(before_decode=m0, after_decode=mem_GiB(), peak=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)))
            if fr.ndim == 4: stats['%s|%s|%s' % (arm, run, cond)] = frame_stats(fr)
            x = x0 = fr = None
    return recs, stats


def lock_accept(path, sha, run_dir):
    """the short run's acceptance: the pinned accept.json in <run_dir>/accept/, of clean_train_short_v1, ok and all 14 checks true"""
    if not TS.hex64(sha): raise MissingDependency('the sha256 of the short run\'s accept.json is required', 'inputs', ['accept_sha'])
    if not path or not os.path.isfile(path) or TS.sha256_file(path) != sha: raise Refused('accept.json missing or not the pinned one: %s' % path, 'accept')
    if os.path.realpath(os.path.dirname(os.path.dirname(path))) != os.path.realpath(run_dir): raise Refused('accept.json is not the acceptance of %s' % run_dir, 'accept')
    A = json.load(open(path)); ch = A.get('checks') or {}
    if A.get('version') != SHORT_VERSION or A.get('ok') is not True or len(ch) != 14 or not all(v is True for v in ch.values()):
        raise Refused('the short run is not accepted (version %s, ok %s, checks not true %s)' % (A.get('version'), A.get('ok'), sorted(k for k, v in ch.items() if v is not True)), 'accept')
    return A


def final_ckpt(run_dir, arm, c, pin):
    """the step-200 (cfg steps) checkpoint of the arm: v2 -- its sha256 pinned from outside (the short run's sha256sum on the compute node) must
    equal the file AND the checkpoint's own record"""
    if not TS.hex64(pin): raise MissingDependency('the pinned sha256 of the final checkpoint of %s is required' % arm, 'inputs', ['ckpt_sha'])
    p = os.path.join(run_dir, 'ckpt_%s' % arm, 'step_%06d.pt' % int(c['steps']))
    if not os.path.isfile(p) or not os.path.isfile(p + '.json'): raise Refused('the final checkpoint of %s is missing: %s' % (arm, p), 'checkpoint')
    if TS.sha256_file(p) != pin: raise Refused('the final checkpoint of %s is not the pinned file' % arm, 'checkpoint')
    if json.load(open(p + '.json')).get('sha256') != pin: raise Refused('the final checkpoint of %s differs from its record' % arm, 'checkpoint')
    return p, pin


def bind_selftest(path, sha, kind):
    """v2: the CPU self-test's report (pinned): ok, of this version and kind, at its own resolved path in the folder selftest_<job> of the job that
    wrote it, with this script's sha256 -> the report (its imports are compared after the model is built, match_imports)"""
    if not TS.hex64(sha): raise MissingDependency('the sha256 of the self-test report is required', 'inputs', ['selftest_sha'])
    if not path or not os.path.isfile(path) or TS.sha256_file(path) != sha: raise Refused('the self-test report is missing or not the pinned one: %s' % path, 'binding')
    R = json.load(open(path)); job = str(R.get('job') or '')
    if R.get('ok') is not True or R.get('version') != VERSION or R.get('kind') != kind: raise Refused('the self-test report is not an ok %s report of %s' % (kind, VERSION), 'binding')
    if R.get('report_path') != os.path.realpath(path) or not job.isdigit() or os.path.basename(os.path.dirname(os.path.realpath(path))) != 'selftest_%s' % job:
        raise Refused('the self-test report is not where its job wrote it', 'binding')
    if (R.get('self') or {}).get(SELF) != TS.sha256_file(os.path.join(TS.DW, SELF)): raise Refused('this script differs from the self-tested file', 'binding')
    return R


def match_imports(rep, aud, name):
    """v2: the modules loaded now equal the self-test's on every module both loaded; the self-test imported this script as <name>, this run runs
    it as __main__ (the self-test's own __main__ is left out)"""
    a, b = dict((rep or {}).get('modules') or {}), dict((aud or {}).get('modules') or {}); me, mine = a.pop(name, None), b.pop('__main__', None); a.pop('__main__', None)
    bad = sorted(n for n in set(a) & set(b) if a[n] != b[n]) + ([] if me is not None and me == mine else ['%s (self-test) vs __main__ (this run)' % name])
    return dict(ok=bool(a) and not bad, mismatch=bad, common=len(set(a) & set(b)))


def run_arm(model, data, arm, runs, stage_dir, decode, ref=None, writer=write_mp4):
    """first steps (all 16) -> flags (against the reference arm when given) -> only when clean, the 16 videos"""
    t0 = time.time(); a0 = mem_GiB(); F = first_steps(model, data, runs); fl = first_step_flags(F, ref); recs, stats = [], {}
    if not fl and not data.future_attempts: recs, stats = generate(model, data, runs, F, stage_dir, arm, decode, writer)
    take = getattr(data, 'take', None)
    clean = (not fl and not data.future_attempts and len(recs) == len(runs) * len(CONDS) and all(r['lock_ok'] and not r['frame_flags'] and r['file_sha256'] for r in recs))
    return dict(version=VERSION, arm=arm, runs=list(runs), first_steps=F, first_step_flags=fl, videos=recs, frame_stats=stats, future_attempts=list(data.future_attempts),
                read_audit=take() if take else None, allocated_at_start_GiB=a0, peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None,
                sec=round(time.time() - t0, 1), generated=bool(recs), ok=bool(clean))


def rand_perm(xs):
    """a uniformly random permutation from the operating system's randomness (secrets): never derivable from any label"""
    xs = list(xs)
    for i in range(len(xs) - 1, 0, -1):
        j = secrets.randbelow(i + 1); xs[i], xs[j] = xs[j], xs[i]
    return xs


RATING_RULES = dict(
    unit='one validation run: REAL (the original clip, frames 0..106) and six generated videos A..F (frames 0..16 are the reconstruction of the same real prefix; 17..106 generated)',
    order='rate every lettered video against REAL on its own; letters are assigned at random per unit; never infer a label; never compare letters to decide',
    targets='before rating, list once per unit from REAL every object that starts to move after frame 16 (T1..Tn, by position / colour at frame 16) and every object that stays still over 17..106 (their count): these are the denominators',
    categories=dict(
        onset=dict(per='target', values=['on_time', 'early', 'late', 'never', 'uncertain'], rule='on_time = within +-3 frames of REAL\'s first visible motion'),
        post_position=dict(per='target', values=['match', 'displaced', 'missing', 'uncertain'], rule='at frame 106 (or where REAL\'s target rests): match = overlapping REAL\'s location'),
        static_false_motion=dict(per='video', values='count of REAL-static objects that move, of the listed static count; plus the count rated uncertain'),
        identity_occlusion=dict(per='video', values='counts of swap / vanish / appear / occlusion_error events; plus uncertain'),
        quality=dict(per='video', values=[1, 2, 3, 4, 5, 'uncertain'], flags=['blur', 'artifacts', 'flicker', 'colour_shift'])),
    keep='every rating, every denominator and every uncertain is kept; nothing is dropped, imputed or merged across categories')
ANALYSIS = dict(unblinding='session 1, from sealed/key.json, after every rating sheet is returned', paired_by='validation run',
                primary='V full vs N full', reference='E full', write_effect='full vs nowrite within each arm (same weights)',
                report='counts with their denominators per category; uncertain reported apart, never imputed; no aggregate score',
                scope='a process diagnostic only: few struck targets in the validation clips; no claim of generalisation; no significance test')   # never given to raters


def real_clip(ds, stem, video_sha, frames_sha):
    """session 3's accepted independent full decode of the original clip, checked against the prefix record (file sha256 and frames 0..16)"""
    import clean_fm_encode_r2 as CFE
    path = os.path.join(TS.DW, CFE.CVP.SETS[ds], 'clips', stem + '.mp4')
    if not os.path.isfile(path) or TS.sha256_file(path) != video_sha: raise Refused('the original clip of %s is missing or not the prefix record\'s video' % stem, 'real')
    fr, m = CFE.read_full_clip(path)
    if m['first17_sha256'] != frames_sha: raise Refused('frames 0..16 of %s differ from the prefix record' % stem, 'real')
    return fr


def assemble(stage_dir, arm_paths, out, real=real_clip, writer=write_mp4, steps=200):
    """CPU: the three arm records -> released blind units + sealed key, or every video labelled in nonreview/ -> (code, result)"""
    A, PA, bad = {}, {}, []
    for p in arm_paths:
        r = json.load(open(p)); A[r['arm']], PA[r['arm']] = r, p
    if len(arm_paths) != 3 or sorted(A) != sorted(ARMS): raise Refused('need the arm records of E, N and V, got %s' % sorted(A), 'assemble')
    runs = A['E']['runs']; info = A['E'].get('val_info') or {}; esha = TS.sha256_file(PA['E'])
    for a in ARMS:
        r = A[a]
        if r['version'] != VERSION or not r['ok'] or r['runs'] != runs: bad.append('%s: record not clean (ok %s, flags %s)' % (a, r['ok'], r['first_step_flags'][:3]))
        if a != 'E' and r.get('reference_sha256') != esha: bad.append('%s: not checked against the first steps of E' % a)
        if sorted(info) != sorted(runs) or r.get('val_info') != info: bad.append('%s: other validation clip records' % a)
        if (r.get('ckpt') or {}).get('step') != steps: bad.append('%s: checkpoint step %s, not %d' % (a, (r.get('ckpt') or {}).get('step'), steps))
    for fld in ('accept_sha256', 'calib_sha256', 'self_sha256', 'selftest_sha256'):                  # v2: one acceptance, calibration, script, self-test
        if A['E'].get(fld) is None or len({A[a].get(fld) for a in ARMS}) != 1: bad.append('the arm records differ in (or lack) %s' % fld)
    if None in {(A[a].get('binding') or {}).get('code_jsha') for a in ARMS} or len({(A[a].get('binding') or {}).get('code_jsha') for a in ARMS}) != 1: bad.append('the arm records are bound to different code')
    bad += ['%s: %s' % (a, f) for a, f in [(a, f) for a in ('N', 'V') for f in first_step_flags(A[a]['first_steps'], A['E']['first_steps'])]]
    vids = {(a, v['run'], v['condition']): v for a in ARMS for v in A[a]['videos']}
    for k, v in sorted(vids.items()):
        p = os.path.join(stage_dir, v['file'])
        if not os.path.isfile(p) or TS.sha256_file(p) != v['file_sha256']: bad.append('%s: staged video missing or changed' % (k,))
    if len(vids) != len(ARMS) * len(runs) * len(CONDS): bad.append('%d videos, not %d' % (len(vids), len(ARMS) * len(runs) * len(CONDS)))
    stg = os.path.join(out, '.staging'); os.makedirs(os.path.join(stg, 'sealed')); t0 = time.time()
    TS.write_json_new(os.path.join(stg, 'sealed', 'frame_stats.json'), dict(note='labelled per-video statistics: never given to raters', videos={k: v for a in ARMS for k, v in A[a]['frame_stats'].items()}))
    res = dict(version=VERSION, arms={a: dict(sha256=TS.sha256_file(PA[a]), ok=A[a]['ok']) for a in ARMS}, problems=bad, analysis=ANALYSIS)
    if not bad:
        key, index = {}, []
        bd = os.path.join(stg, 'blind'); os.makedirs(bd)
        for run in rand_perm(runs):
            uid = secrets.token_hex(4)
            while uid in key: uid = secrets.token_hex(4)
            os.makedirs(os.path.join(bd, uid)); m = info[run]
            rsha = writer(os.path.join(bd, uid, 'REAL.mp4'), real(m['dataset'], m['stem'], m['video_sha256'], m['frames_sha256']))
            pairs = [(a, c) for a in ARMS for c in CONDS]; by_letter = dict(zip(rand_perm(LETTERS), pairs)); key[uid] = dict(run=run, dataset=m['dataset'], stem=m['stem'], real_sha256=rsha, letters={})
            for L in LETTERS:                                                                    # v2 (B1): files are created in letter order only
                a, c = by_letter[L]; v = vids[(a, run, c)]; dst = os.path.join(bd, uid, L + '.mp4'); shutil.copyfile(os.path.join(stage_dir, v['file']), dst)
                if TS.sha256_file(dst) != v['file_sha256']: raise Refused('blind copy differs: %s' % dst, 'assemble')
                key[uid]['letters'][L] = dict(arm=a, condition=c, file_sha256=v['file_sha256'], quality_flags=v['quality_flags'])
            index.append(dict(unit=uid, files=['REAL.mp4'] + [L + '.mp4' for L in LETTERS]))
        index = sorted(index, key=lambda u: u['unit'])
        TS.write_json_new(os.path.join(bd, 'index.json'), dict(units=index, frames=NFRAMES, fps=FPS, prefix='frames 0..16', generated='frames 17..106', note='no labels; the key is sealed apart'))
        TS.write_json_new(os.path.join(bd, 'RATING_RULES.json'), RATING_RULES)
        TS.write_json_new(os.path.join(bd, 'RATING_SHEET.json'), {u['unit']: dict(targets=None, static_count=None, videos={L: dict(onset=None, post_position=None, static_false_motion=None, identity_occlusion=None, quality=None, notes='') for L in LETTERS}) for u in index})
        tt = time.time()
        for r_, _, fs in os.walk(bd):
            for n in fs: os.utime(os.path.join(r_, n), (tt, tt))
        TS.write_json_new(os.path.join(stg, 'sealed', 'key.json'), key)
        res.update(released=True, n_units=len(index), n_videos=len(vids), blind_index_sha256=TS.sha256_file(os.path.join(bd, 'index.json')), sealed_key_sha256=TS.sha256_file(os.path.join(stg, 'sealed', 'key.json')))
    else:
        nd = os.path.join(stg, 'nonreview'); os.makedirs(nd)
        for (a, run, c), v in sorted(vids.items()):
            p = os.path.join(stage_dir, v['file'])
            if os.path.isfile(p): shutil.copyfile(p, os.path.join(nd, '%s__%s__%s.mp4' % (a, run, c)))
        TS.write_json_new(os.path.join(nd, 'README.json'), dict(status='not released', problems=bad, note='labelled videos; never rated as a blind set'))
        res.update(released=False, n_units=0, n_videos=len(vids))
    res['sec'] = round(time.time() - t0, 1); rp = os.path.join(out, 'result.json'); TS.write_json_new(rp, res)
    for name in ('sealed', 'nonreview'):
        if os.path.isdir(os.path.join(stg, name)): os.rename(os.path.join(stg, name), os.path.join(out, name))
    if res['released']: os.rename(os.path.join(stg, 'blind'), os.path.join(out, 'blind'))                # blind/ LAST
    if os.listdir(stg): raise Refused('the staging folder is not empty: %s' % os.listdir(stg), 'assemble')
    os.rmdir(stg); return (0 if res['released'] else 3), res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('arm', 'assemble')); ap.add_argument('--out', required=True); ap.add_argument('--arm'); ap.add_argument('--run-dir'); ap.add_argument('--accept-json')
    ap.add_argument('--accept-sha'); ap.add_argument('--calib-sha'); ap.add_argument('--verify-json'); ap.add_argument('--verify-sha'); ap.add_argument('--ref-json'); ap.add_argument('--ref-sha')
    ap.add_argument('--stage-dir'); ap.add_argument('--arm-json', nargs='*'); ap.add_argument('--ckpt-sha'); ap.add_argument('--selftest-json'); ap.add_argument('--selftest-sha'); ap.add_argument('--steps', type=int, default=200); ap.add_argument('--ckpt-steps', default='50,100,150,200')
    a = ap.parse_args(argv); os.makedirs(a.out, exist_ok=True); tag = '%s_%s' % (a.mode, a.arm or 'all')
    try:
        if not os.path.realpath(a.out).startswith(TS.DWR + '/runs/lpd-s5/'): raise Refused('outputs go to a new folder under runs/lpd-s5/, not %s' % a.out, 'output')
        if a.mode == 'assemble':
            if not a.stage_dir or len(a.arm_json or []) != 3: raise MissingDependency('assemble needs --stage-dir and the three --arm-json files', 'inputs', ['stage_dir', 'arm_json'])
            code, res = assemble(a.stage_dir, a.arm_json, a.out, steps=a.steps)
            print('FILM_DONE %s assemble released=%s units=%d problems=%d' % ('OK' if code == 0 else 'NOT_RELEASED', res['released'], res['n_units'], len(res['problems'])), flush=True); return code
        flags = TS.set_flags(); nthr = TS.thread_gate()
        cfg = TS.run_config(dict(arm=a.arm, write_mode='A', seed=0, steps=a.steps, ckpt_steps=tuple(int(x) for x in a.ckpt_steps.split(','))))
        ext = dict(model_dir=TS.MODEL_DIR, prefix_index=TS.PREFIX_INDEX, prefix_index_sha=TS.PREFIX_INDEX_SHA, ph_ref_sha=TS.PH_REF_SHA)
        miss = [k for k, v in (('run_dir', a.run_dir), ('calib_sha', a.calib_sha), ('verify_sha', a.verify_sha), ('accept_sha', a.accept_sha), ('ckpt_sha', a.ckpt_sha), ('selftest_sha', a.selftest_sha)) if not v]
        if miss: raise MissingDependency('missing inputs: %s' % miss, 'inputs', miss)
        bind, report = TS.bind_check(a.verify_json, a.verify_sha, cfg)                              # the short run's CPU report: the same train_short code
        ST = bind_selftest(a.selftest_json, a.selftest_sha, 'film_selftest')                         # v2: the script is the self-tested file
        lock_accept(a.accept_json, a.accept_sha, a.run_dir); ck, ck_sha = final_ckpt(a.run_dir, a.arm, cfg, a.ckpt_sha)
        ref = None
        if a.ref_json:
            if not TS.hex64(a.ref_sha) or TS.sha256_file(a.ref_json) != a.ref_sha: raise Refused('the reference arm record is not the pinned one', 'reference')
            ref = json.load(open(a.ref_json))['first_steps']
        fd = FilmData(ext); data = TS.Audited(fd); model = TS.Model(TS.real_rig(dict(model_dir=TS.MODEL_DIR)), cfg)
        aud = TS.import_audit({'__main__': SELF}); cons = TS.audit_consistent(aud, bind['code_hashes']); im = match_imports(ST.get('imports'), aud, 'film')
        if not (cons['ok'] and im['ok']): raise Refused('loaded project modules are not the bound / self-tested files: %s %s %s' % (cons['problems'], cons['sha_mismatch'], im['mismatch']), 'binding')
        TS.load_calib(model, os.path.join(a.run_dir, 'calib.pt'), a.calib_sha); TS.load_ckpt(model, data, ck, ck_sha)
        print('FILM_START arm %s threads %d flags %s ckpt %s step %d' % (a.arm, nthr, json.dumps(flags, sort_keys=True), ck_sha[:16], model.step), flush=True)
        res = run_arm(model, data, a.arm, fd.val_runs, a.stage_dir or os.path.join(a.out, 'stage'), model.rig.decode, ref)
        res.update(ckpt=dict(path=ck, sha256=ck_sha, step=model.step), calib_sha256=a.calib_sha, accept_sha256=a.accept_sha, reference_sha256=a.ref_sha if a.ref_json else None, self_sha256=TS.sha256_file(os.path.join(TS.DW, SELF)), selftest_sha256=a.selftest_sha,
                   val_info={r: dict(dataset=fd.ident(r)['dataset'], stem=fd.ident(r)['stem'], video_sha256=fd.meta(r).get('video_sha256'), frames_sha256=fd.meta(r).get('frames_sha256')) for r in fd.val_runs},
                   imports=aud, binding=dict(code_jsha=bind['code_jsha'], version=bind['version']))
        sha = TS.write_json_new(os.path.join(a.out, 'arm_%s.json' % a.arm), res)
        print('FILM_DONE %s arm=%s generated=%s first_step_flags=%d sha256=%s' % ('OK' if res['ok'] else 'CHECK_FAILED', a.arm, res['generated'], len(res['first_step_flags']), sha), flush=True)
        return 0 if res['ok'] else 7
    except TS.EnvRefused as e:
        TS.write_fail(a.out, tag, e, 5); print('FILM_ENVIRONMENT %s' % e, flush=True); return 5
    except MissingDependency as e:
        TS.write_fail(a.out, tag, e, 6); print('FILM_MISSING_DEPENDENCY %s' % e, flush=True); return 6
    except Exception as e:
        TS.write_fail(a.out, tag, e, 7); traceback.print_exc(); print('FILM_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

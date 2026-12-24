#!/usr/bin/env python3
"""c_formal_r5h.py -- eval chain r5h (session 4, 2026-12-21; user's static review of r5g; c_formal_r5g.py kept unchanged). r5h = r5g with:
  pin        at successful scoring c_score_r5h.sh calls `scorepin`: the folder must pass score_outputs_ok against this attempt's RELEASE; SCORE_PIN_j<job>.json
             (receipt folder, outside the score folder, write-once, read-only) fixes the outputs.sha256 digest + listing, the 198 inputs, every per-view value
             of the run (F80 / F48), the official per-scenario rows, the old-ruler rows and the means. SCORED carries the pin sha; the score job's own Slurm log
             carries 'M21E_CSCORE_PIN job=<j> pin_sha256=<p> ...' and 'M21E_CSCORE_SCORED job=<j> scored_sha256=<s> pin_sha256=<p>' (witness)
  verify     scored_verified = r5g checks + pin file sha == SCORED + pin fields == attempt / RELEASE / SCORED + files == pin (a re-sealed outputs.sha256 fails)
             + witness; report_ok compares the report's measurements with the PINNED means (not the re-readable tables) and needs the pin in records + report
  decision   a bound attempt whose SCORED exists but whose pin / files / witness disagree -> refused (PIN_MISMATCH) in every mode: never report_only (r5g let
             re-seal + delete report + re-report become self-consistent), never a silent new attempt
c_formal_r5g header follows:
c_formal_r5g.py -- eval chain r5g (session 4, 2026-12-21; user's local review of r5f: the last gate could declare 'scored' from receipts alone). c_formal_r5f.py
is kept unchanged. r5g = r5f with:
  score      score_outputs_ok on the REAL score folder (layout from part B's score_j1741728): every outputs.sha256 entry hashes to its file, the required outputs
             are listed (official metrics / csv, per_view F80 + F48, run F80 / F48 tables + metrics, stats, old ruler rows / summary / checks, gen_summary), no path
             leaves the folder; inputs.sha256 = exactly this attempt's 198 protocol files and every scored input symlink resolves into this attempt's proto
             folder with the released sha; per_view F80 and F48 = 198 views matching the descriptions, 66 x 3, finite; gen_summary n_ok 198, this ckpt and folder
  report     report_ok: the report job's records (r5g) select this attempt / score job / SCORED sha; report.json carries records + records_sha256 of exactly that
             file, the selection, run, score folder, and measurements <arm>@5s / @3s equal to the means of the scored per-view tables (old ruler present)
  state      a complete bound attempt is DONE in every mode (--resume never resubmits it); a verified score with a failed / missing report -> report_only
             (one new report job, no rescoring); records bind the current precheck job (see c_records_r5g)
c_formal_r5f header follows:
c_formal_r5f.py -- the formal-chain bindings of eval chain r5f (session 4, 2026-12-21; independent audit of supplement 7). c_formal_r5e.py
(chain r5e, SNAPSHOT_C_r5e) is kept unchanged as evidence. Standard library only. r5f = r5e with:
  binding    BK = the CURRENT formal hand-over bound end to end: arm, full ckpt sha256, hand-over sha256, FROZEN.json sha256 / tag / whitelist / gate (/ fm1k),
             the training run's DONE.json (= dirname(ckpt_path)/DONE.json as session 1's write_handoff_v5 reads it: sha256 == formal_binding.done_sha256,
             final ckpt_step2500.pt with final_sha256 == ckpt, steps 2500, job == formal_binding.done_job) and train_job, the release code_root + manifest,
             registry module + sha, the API sha, and the precheck job J with its gate + PRECHECK sha256. Receipts, BINDING.json (node), RELEASE and the
             completion test all carry BK; an attempt counts only if its BK equals the current one (r5e: an old precheck job / old RELEASE could count)
  complete   score + report jobs COMPLETED 0:0 (terminal evidence), BINDING / TESTCHECK ok, RELEASE_j<score> bound (BK, ckpt, attempt, score job, 198 rows),
             SCORED_j<score> of that job and attempt folder, its inputs.sha256 == the 198 released files, the report job's records selecting exactly this
             attempt + score job + SCORED sha, and its report.json carrying that selection
  states     a job is EXITED only with terminal evidence from sacct (COMPLETED, FAILED, CANCELLED, TIMEOUT, ...); sacct UNKNOWN / empty / error -> squeue; still
             unconfirmed -> UNKNOWN, waited for (bounded) and then refused / reported 'unverified' (r5e treated UNKNOWN as exited)
  preshard   the shard partition is exclusive: every other job that holds the same shard index in this attempt's receipts, every other job's temp folder in the
             partition and the producer of every own sample to complete / regenerate must have terminal evidence; active -> refused; unknown -> wait, refused
  state      exit 2 = DONE verified only; 4 = ACTIVE / UNVERIFIED (keep tracking with --status); 0 = new attempt / resume / status not done; 7 = refused. Attempts
             are matched by the FULL ckpt sha (a receipt with the same 12-hex prefix and another sha = collision, refused), never by progress or short key
Exit codes of the checks as r5e: 0 holds; 7 refused; 8 failed (testcheck / release)."""
import os, sys, re, json, glob, hashlib, argparse, subprocess, csv, time, collections

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HD = DW + '/srcfield/handoff/mix21_eval'
CROOT = DW + '/runs/mix21_eval/C'; GATE_ROOT = CROOT + '/precheck_gate'; HROOT = DW + '/runs/mix21/eval_handoff'; FROZEN = DW + '/runs/mix21/launch/FROZEN.json'
R20OUT = DW + '/runs/plan_ahead_repro20/piq_bidi20/formal_step200'; DESC = DW + '/data/physiq/physics-IQ-benchmark/descriptions/best_practice/descriptions_base.csv'
ARMS = ('bi', 'fm', 'fmalign', 'fm1k', 'pa0', 'paback', 'joint'); FINAL_STEP = 2500; TAG = 'piq_bidi20/v1'; VERSION = 'c_formal_r5h v1'
PIN = dict(c_precheck_r5x5='abe308d457b44d660ec682beecb2314bb86829f51ebc951208ffbe02dfb07251',      # frozen formal precheck (unchanged)
           c_gen_r5c='d778aa40a0a087ce912b7be7f0b0fd058ac066a318215e7513c882625d0d5a08',            # SNAPSHOT_C_r5c (model side)
           c_gen_r5f='0a63956d62035984afceac371448d16fac17abcb93b1eac5b5d264115e25de8e',                                                                     # set by command once c_gen_r5f.py is final
           api='f27713bac8b8c0b876bf9ff1a5322fc36bc45b424ad887e1fede0300e26347da')                 # API r5.1 release
API_MODULE = 'mix21_eval_api_r5'; X5_VERSION = 'c_precheck_r5x5 v1'
REQUIRED = ('setup', 'pilot_prefix_sha', 'prefix_rows_equal_training_rows', 'prefix_encode_repeat', 'context_equal_w1', 'context_equal_w2', 'repeat_bitwise_w1',
            'repeat_bitwise_w2', 'w2_input_encode_repeat', 'finite', 'shapes', 'no_physiq_read', 'no_0dim_digest_failure')
PAIR_REQ = ('name', 'cond_sha256', 'frames17_w1', 'noise_w1', 'noise_w2', 'context_rows_equal_prefix', 'api_video_eps_not_contradicting')
ACTIVE = ('PENDING', 'RUNNING', 'REQUEUED', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'RESIZING', 'SIGNALING', 'STAGE_OUT', 'REQUEUE_HOLD', 'REQUEUE_FED', 'RESV_DEL_HOLD')
TERMINAL = ('COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED', 'SPECIAL_EXIT')
BK_PRECHECK = ('precheck_job', 'precheck_gate_sha256', 'precheck_sha256')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def J(p):
    with open(p) as f: return json.load(f)


def rel(p): return os.path.relpath(os.path.realpath(p), DW)


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def is_int(x): return isinstance(x, int) and not isinstance(x, bool)


# ------------------------------------------------------------------ job states (terminal evidence only)
def sacct_state(job):
    try: p = subprocess.run(['sacct', '-j', str(job), '-X', '-n', '-P', '-o', 'JobID,State,ExitCode'], capture_output=True, text=True, timeout=60)
    except Exception as e: return ('UNKNOWN', 'sacct failed: %s' % e)
    if p.returncode != 0: return ('UNKNOWN', 'sacct rc %d' % p.returncode)
    for l in p.stdout.splitlines():
        q = l.strip().split('|')
        if len(q) == 3 and q[0] == str(job): return (q[1].split()[0], q[2])
    return ('UNKNOWN', 'no sacct row')


def squeue_state(job):
    """the job's state in the queue, '' when squeue answers that it is not queued, None when squeue itself failed"""
    try: p = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%T'], capture_output=True, text=True, timeout=60)
    except Exception: return None
    if p.returncode != 0: return '' if 'Invalid job id' in p.stderr else None
    return p.stdout.strip().split('\n')[0].strip()


def mock_sacct(path):
    M = J(path); return lambda j: tuple(M.get(str(j), ('UNKNOWN', 'no sacct row')))


def mock_squeue(path):
    M = J(path); return lambda j: M.get(str(j), '')


def job_state(job, sacct=sacct_state, squeue=squeue_state):
    """-> ('active' | 'terminal' | 'unknown', detail). EXITED needs a terminal sacct state; an unknown sacct answer never means exited"""
    try: st, ex = sacct(job)
    except Exception as e: st, ex = 'UNKNOWN', 'sacct raised %s' % e
    if st in ACTIVE: return 'active', 'sacct %s' % st
    if st in TERMINAL: return 'terminal', 'sacct %s %s' % (st, ex)
    try: q = squeue(job)
    except Exception as e: q = None
    if q: return 'active', 'sacct %s, squeue %s' % (st, q)
    return 'unknown', 'sacct %s (%s), squeue %s' % (st, ex, 'not queued' if q == '' else 'failed')


def known_states(jobs, sacct=sacct_state, squeue=squeue_state, wait_s=0, interval=30):
    """states of the jobs; unknown ones are re-asked until wait_s has passed"""
    S = {str(j): job_state(j, sacct, squeue) for j in jobs}; t0 = time.time()
    while any(v[0] == 'unknown' for v in S.values()) and time.time() - t0 < wait_s:
        time.sleep(interval)
        for j in [j for j, v in S.items() if v[0] == 'unknown']: S[j] = job_state(j, sacct, squeue)
    return S


def identity_of(raw):
    sp = raw.get('sampler_spec') or {}; re_ = raw.get('registry_entry') or {}; rl = raw.get('release') or {}
    return dict(arm=raw.get('arm'), api=sp.get('api') if isinstance(sp, dict) else None, api_sha256=sp.get('api_sha256') if isinstance(sp, dict) else None,
                code_root=rl.get('code_root'), code_manifest_sha256=rl.get('code_manifest_sha256'), module=re_.get('module'), factory=re_.get('factory'), module_sha256=re_.get('module_sha256'))


def suffix(k): return '' if int(k) == 1 else '_a%d' % int(k)


def gen_path(croot, arm, cksha, tag, k): return os.path.join(croot, ('gen_%s%s' % (cksha[:12], suffix(k))) if tag == 'formal' else ('%s_test_%s%s' % (arm, cksha[:12], suffix(k))))


def ckpt_path_of(raw):
    for k in ('ckpt_path', 'checkpoint_path', 'checkpoint', 'ckpt', 'path'):
        v = raw.get(k)
        if isinstance(v, str) and v.endswith('.pt'): return v if os.path.isabs(v) else os.path.join(DW, v)
    return None


# ------------------------------------------------------------------ binding
def handoff_binding(arm, handoff, frozen=FROZEN):
    """the hand-over level of BK (no precheck job): hand-over, FROZEN, the run's DONE.json, train_job, release, registry, API"""
    why = []; raw = J(handoff); hsha = sha_file(handoff); ck = raw.get('ckpt_sha256'); fb = raw.get('formal_binding')
    BK = dict(arm=arm, ckpt_sha256=ck, handoff=rel(handoff), handoff_sha256=hsha, train_job=raw.get('train_job'), code_root=(raw.get('release') or {}).get('code_root'),
              code_manifest_sha256=(raw.get('release') or {}).get('code_manifest_sha256'), registry_module=(raw.get('registry_entry') or {}).get('module'),
              registry_module_sha256=(raw.get('registry_entry') or {}).get('module_sha256'), api_sha256=(raw.get('sampler_spec') or {}).get('api_sha256'))
    if raw.get('arm') != arm: why.append('hand-over arm %r != %r' % (raw.get('arm'), arm))
    if not (is_int(raw.get('step')) and raw['step'] == FINAL_STEP): why.append('hand-over step %r != %d' % (raw.get('step'), FINAL_STEP))
    if not (isinstance(ck, str) and re.match(r'^[0-9a-f]{64}$', ck)): why.append('hand-over ckpt_sha256 %r is not 64 hex' % ck)
    if raw.get('e2e') is not False: why.append('hand-over e2e = %r, expected false (formal)' % raw.get('e2e'))
    if not raw.get('train_job'): why.append('hand-over has no train_job')
    if not isinstance(fb, dict): why.append('hand-over has no formal_binding (write_handoff_v5)'); return False, why, BK
    if fb.get('done_final_sha256') != ck: why.append('formal_binding.done_final_sha256 %s != hand-over ckpt %s' % (str(fb.get('done_final_sha256'))[:16], str(ck)[:16]))
    if not os.path.isfile(frozen): why.append('FROZEN.json missing: %s' % frozen)
    else:
        Z = J(frozen); BK.update(frozen=rel(frozen), frozen_sha256=sha_file(frozen), frozen_tag=Z.get('tag'), whitelist_sha256=Z.get('whitelist_sha256'), gate_sha256=Z.get('gate_sha256'),
                                 fm1k_sha256=Z.get('fm1k_sha256') if arm == 'fm1k' else None)
        for f, zf in (('frozen_tag', 'tag'), ('frozen_whitelist_sha256', 'whitelist_sha256'), ('frozen_gate_sha256', 'gate_sha256')):
            if fb.get(f) is None or fb.get(f) != Z.get(zf): why.append('formal_binding.%s %r != FROZEN.%s %r' % (f, fb.get(f), zf, Z.get(zf)))
        if arm == 'fm1k' and (fb.get('frozen_fm1k_sha256') is None or fb.get('frozen_fm1k_sha256') != Z.get('fm1k_sha256')): why.append('formal_binding.frozen_fm1k_sha256 != FROZEN.fm1k_sha256')
    cp = ckpt_path_of(raw); dp = os.path.join(os.path.dirname(cp), 'DONE.json') if cp else None
    if not dp or not os.path.isfile(dp): why.append('training DONE.json missing beside the checkpoint: %s' % dp)
    else:
        Dn = J(dp); dsha = sha_file(dp); BK.update(done=rel(dp), done_sha256=dsha, done_job=Dn.get('job'), done_final_sha256=Dn.get('final_sha256'))
        if dsha != fb.get('done_sha256'): why.append('DONE.json sha256 %s != formal_binding.done_sha256 %s' % (dsha[:16], str(fb.get('done_sha256'))[:16]))
        if os.path.basename(str(Dn.get('final'))) != 'ckpt_step2500.pt' or Dn.get('final_sha256') != ck: why.append('DONE final %r / final_sha256 %s != the hand-over checkpoint' % (Dn.get('final'), str(Dn.get('final_sha256'))[:16]))
        if not (str(Dn.get('steps')).isdigit() and int(Dn.get('steps')) == FINAL_STEP): why.append('DONE steps %r != 2500' % Dn.get('steps'))
        if not Dn.get('job') or str(Dn.get('job')) != str(fb.get('done_job')): why.append('DONE job %r != formal_binding.done_job %r' % (Dn.get('job'), fb.get('done_job')))
    return not why, why, BK


def hlevel(BK): return {k: v for k, v in (BK or {}).items() if k not in BK_PRECHECK}


def gate_formal(arm, handoff, job, gate_root=GATE_ROOT, hroot=HROOT, sacct=sacct_state, pin=PIN, frozen=FROZEN, squeue=squeue_state):
    why, info = [], dict(arm=arm, job=str(job), handoff=handoff)
    if arm not in ARMS: return False, ['unknown arm %r' % arm], info
    if not re.match(r'^[0-9]+$', str(job or '')): return False, ['precheck job id %r is not a number' % job], info
    want_h = os.path.join(hroot, arm, 'HANDOFF.json')
    if not os.path.isfile(handoff) or os.path.realpath(handoff) != os.path.realpath(want_h): return False, ['hand-over %s is not the formal %s' % (handoff, want_h)], info
    okh, wh, BK = handoff_binding(arm, handoff, frozen); why += wh; raw = J(handoff); hsha = BK['handoff_sha256']; ck = BK['ckpt_sha256']; info['handoff_sha256'] = hsha
    if not (isinstance(ck, str) and re.match(r'^[0-9a-f]{64}$', ck)): return False, why, info
    st = sacct(job); info['sacct'] = list(st)
    if tuple(st) != ('COMPLETED', '0:0'): why.append('precheck job %s sacct %s, not COMPLETED 0:0' % (job, list(st)))
    gp = os.path.join(gate_root, arm, 'GATE_%s_j%s.json' % (ck[:12], job)); mine = sorted(glob.glob(os.path.join(gate_root, arm, 'GATE_*_j%s.json' % job)))
    if [os.path.realpath(x) for x in mine] != [os.path.realpath(gp)]: why.append('gates written by job %s: %s (expected exactly %s)' % (job, [os.path.basename(x) for x in mine], os.path.basename(gp)))
    if not os.path.isfile(gp): return False, why + ['no gate %s' % rel(gp)], info
    G = J(gp); info.update(gate=rel(gp), gate_sha256=sha_file(gp))
    exp = dict(status='PASS', failed=[], job=str(job), version=X5_VERSION, formal_handoff=True, handoff=rel(handoff), handoff_sha256=hsha, ckpt_sha256=ck, step=FINAL_STEP, arm=arm)
    for k, v in exp.items():
        if G.get(k) != v: why.append('gate %s = %r, expected %r' % (k, G.get(k), v))
    idw = identity_of(raw); idg = G.get('identity') or {}
    for k in idw:
        if idg.get(k) != idw[k]: why.append('gate identity %s = %r, hand-over %r' % (k, idg.get(k), idw[k]))
    code = G.get('code') or {}
    if code.get('self') != pin['c_precheck_r5x5']: why.append('gate precheck code %r != frozen c_precheck_r5x5 %s' % (code.get('self'), pin['c_precheck_r5x5'][:16]))
    if code.get('c_gen_r5c') != pin['c_gen_r5c']: why.append('gate c_gen_r5c %r != pin' % code.get('c_gen_r5c'))
    if code.get('api_pin') != {API_MODULE: pin['api']}: why.append('gate api_pin %r != pin' % code.get('api_pin'))
    pp = os.path.join(DW, G.get('precheck') or '-')
    if not os.path.isfile(pp): return False, why + ['gate names precheck %r, not a file' % G.get('precheck')], info
    psha = sha_file(pp); info.update(precheck=rel(pp), precheck_sha256=psha)
    if psha != G.get('precheck_sha256'): why.append('PRECHECK sha256 %s != gate %s' % (psha[:16], str(G.get('precheck_sha256'))[:16]))
    P = J(pp); M = P.get('model') or {}; C = P.get('checks') or {}
    for k, v in dict(job=str(job), version=X5_VERSION, arm=arm, formal_handoff=True, handoff_sha256=hsha).items():
        if P.get(k) != v: why.append('PRECHECK %s = %r, expected %r' % (k, P.get(k), v))
    if (P.get('gate') or {}).get('status') != 'PASS' or list((P.get('gate') or {}).get('required') or []) != list(REQUIRED): why.append('PRECHECK gate %r / required list differs' % (P.get('gate') or {}).get('status'))
    bad = [k for k in REQUIRED if C.get(k) is not True]
    if bad: why.append('PRECHECK items not true: %s' % bad)
    if M.get('ckpt_sha256') != ck or M.get('step') != FINAL_STEP or M.get('handoff_sha256') != hsha: why.append('PRECHECK model ckpt / step / hand-over %s / %s / %s' % (str(M.get('ckpt_sha256'))[:16], M.get('step'), str(M.get('handoff_sha256'))[:16]))
    cc = P.get('chain_code') or {}
    if cc.get('self') != pin['c_precheck_r5x5'] or cc.get('c_gen_r5c') != pin['c_gen_r5c']: why.append('PRECHECK chain_code differs from the frozen pin')
    BK.update(precheck_job=str(job), precheck_gate_sha256=info['gate_sha256'], precheck_sha256=psha); info.update(ckpt_sha256=ck, binding=BK)
    return not why, why, info


# ------------------------------------------------------------------ items / receipts / attempts
def items(desc=DESC):
    out = []
    with open(desc, newline='') as f:
        for r in csv.DictReader(f):
            sid = int(r['scenario'][:4])
            if sid > 198: continue
            a = r['scenario'][:-4].split('_')
            if len(a) != 4 or a[2] != 'take-1': raise SystemExit('unexpected scenario %r' % r['scenario'])
            out.append(dict(sid=sid, view=a[1], scen=a[3], name=r['generated_video_name']))
    return sorted(out, key=lambda o: o['sid'])


def attempts(cdir, cksha):
    """({K: receipt path} of receipts claiming this FULL ckpt sha, [receipts with the same 12-hex prefix but another sha])"""
    A, coll = {}, []
    for f in glob.glob(os.path.join(cdir, 'RECEIPT_%s*.json' % cksha[:12])):
        m = re.match(r'^RECEIPT_%s(?:_a(\d+))?\.json$' % cksha[:12], os.path.basename(f))
        if not m: continue
        try: claim = J(f).get('ckpt_sha256_claimed')
        except Exception: claim = None
        if claim == cksha: A[int(m.group(1) or 1)] = f
        else: coll.append(os.path.basename(f))
    return dict(sorted(A.items())), sorted(coll)


def receipts(cdir, cksha, k):
    o = os.path.join(cdir, 'RECEIPT_%s%s.json' % (cksha[:12], suffix(k)))
    res = sorted(glob.glob(os.path.join(cdir, 'RECEIPT_%s%s_resume*.json' % (cksha[:12], suffix(k)))), key=lambda p: int(re.search(r'_resume(\d+)\.json$', p).group(1)))
    return (J(o) if os.path.isfile(o) else None), [J(p) for p in res]


def all_jobs(o, res):
    out = []
    for r in ([o] if o else []) + res:
        jb = r.get('jobs') or {}
        for k in ('preflight', 'test', 'score', 'report'):
            if re.match(r'^[0-9]+$', str(jb.get(k))): out.append(str(jb[k]))
        out += [str(x) for x in jb.get('shards') or [] if re.match(r'^[0-9]+$', str(x))]
    return out


def shard_jobs(cdir, cksha, k):
    o, res = receipts(cdir, cksha, k); return {str(j) for r in ([o] if o else []) + res for j in (r.get('jobs') or {}).get('shards', [])}


def same_shard_holders(cdir, cksha, k, shard):
    """every job of this attempt's receipts that was submitted for the same shard index"""
    i, n = (int(x) for x in shard.split('/')); o, res = receipts(cdir, cksha, k); out = []
    for r in ([o] if o else []) + res:
        sh = (r.get('jobs') or {}).get('shards') or []
        if len(sh) == n and re.match(r'^[0-9]+$', str(sh[i])): out.append(str(sh[i]))
    return out


def partition(its, shard):
    i, n = (int(x) for x in shard.split('/')); return its[i::n]


def rec_ok(r, it, arm, cksha, pin=PIN, pair_req=PAIR_REQ):
    bad = []; m = r.get('model') or {}; p = r.get('pair_1723994') or {}
    for k, v in (('sid', it['sid']), ('name', it['name']), ('view', it['view']), ('scenario', it['scen']), ('arm', arm)):
        if r.get(k) != v: bad.append('%s %r != %r' % (k, r.get(k), v))
    if m.get('ckpt_sha256') != cksha: bad.append('ckpt %s' % str(m.get('ckpt_sha256'))[:16])
    if m.get('step') != FINAL_STEP: bad.append('step %r' % m.get('step'))
    if m.get('api_sha256') != pin['api']: bad.append('api %s' % str(m.get('api_sha256'))[:16])
    if not all(p.get(k) is True for k in pair_req): bad.append('pairing %s' % {k: p.get(k) for k in pair_req if p.get(k) is not True})
    return bad


def noise_ok(r, sid, r20out):
    bad = []; q = J(os.path.join(r20out, 'items', '%04d' % sid, 'rec.json'))['arms']['bi']
    for wk in ('w1', 'w2'):
        w = r.get(wk) or {}
        if w.get('seed') != u32(TAG, 'sample', sid, wk): bad.append('%s seed %r' % (wk, w.get('seed')))
        if w.get('noise_sha256') != q['noise_' + wk]: bad.append('%s noise %s != 1723994 %s' % (wk, str(w.get('noise_sha256'))[:12], q['noise_' + wk][:12]))
    return bad


def files_ok(gdir, sid, r):
    bad = []; pp = os.path.join(gdir, 'proto', r.get('name') or '-'); npth = os.path.join(gdir, 'items', '%04d' % sid, 'native.mp4')
    if not os.path.isfile(pp) or sha_file(pp) != r.get('proto_sha256'): bad.append('protocol file missing or sha != record')
    if not os.path.isfile(npth) or sha_file(npth) != r.get('native_mp4_sha256'): bad.append('native file missing or sha != record')
    for n in ('lat_w1.npy', 'lat_w2.npy'):
        if not os.path.isfile(os.path.join(gdir, 'items', '%04d' % sid, n)): bad.append(n + ' missing')
    return bad


def producer_ok(r, sid, its, tag, k, jobs, pin=PIN):
    p = r.get('producer')
    if not isinstance(p, dict): return ['no producer record (not written by c_gen_r5f)']
    bad = []
    if p.get('tag') != tag: bad.append('producer tag %r' % p.get('tag'))
    if p.get('attempt') != int(k): bad.append('producer attempt %r != %d' % (p.get('attempt'), int(k)))
    if str(p.get('job')) not in jobs: bad.append('producer job %r not in this attempt\'s receipts %s' % (p.get('job'), sorted(jobs)))
    try:
        if sid not in {x['sid'] for x in partition(its, p.get('shard') or '')}: bad.append('producer shard %r does not hold sid %d' % (p.get('shard'), sid))
    except Exception: bad.append('producer shard %r unparsable' % p.get('shard'))
    if p.get('c_gen_r5f') != pin['c_gen_r5f']: bad.append('producer c_gen_r5f %s != pin' % str(p.get('c_gen_r5f'))[:16])
    if p.get('c_gen_r5c') != pin['c_gen_r5c']: bad.append('producer c_gen_r5c %s != pin' % str(p.get('c_gen_r5c'))[:16])
    return bad


def write_once(path, D):
    if os.path.lexists(path): raise SystemExit('exists ' + path)
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + '.tmp%d' % os.getpid()
    with open(tmp, 'w') as f: json.dump(D, f, indent=1, sort_keys=True)
    os.link(tmp, path); os.remove(tmp)


# ------------------------------------------------------------------ stage checks
def binding(arm, handoff, job, preflight, gate_root=GATE_ROOT, hroot=HROOT, sacct=sacct_state, pin=PIN, frozen=FROZEN):
    ok, why, info = gate_formal(arm, handoff, job, gate_root, hroot, sacct, pin, frozen)
    P = J(preflight) if os.path.isfile(preflight) else {}
    if P.get('ok') is not True: why.append('PREFLIGHT not ok')
    if P.get('ckpt_sha256') != info.get('ckpt_sha256'): why.append('PREFLIGHT ckpt sha %s != gate / hand-over %s' % (str(P.get('ckpt_sha256'))[:16], str(info.get('ckpt_sha256'))[:16]))
    if P.get('handoff_sha256') != info.get('handoff_sha256'): why.append('PREFLIGHT hand-over sha differs')
    return not why, why, dict(info, preflight=rel(preflight) if os.path.isfile(preflight) else preflight, precheck_job=str(job))


def pretest(arm, cksha, k, croot=CROOT):
    t = gen_path(croot, arm, cksha, 'test', k)
    return (False, ['test folder exists already: %s (a test never reuses an old sample)' % t]) if os.path.lexists(t) else (True, [])


def testcheck(arm, cksha, k, job, croot=CROOT, r20out=R20OUT, its=None, pin=PIN):
    why = []; t = gen_path(croot, arm, cksha, 'test', k); its = its or items(); D = dict(arm=arm, ckpt_sha256=cksha, attempt=int(k), job=str(job), test_dir=t)
    sh = sorted(glob.glob(os.path.join(t, 'shard_*.json'))); mine = os.path.join(t, 'shard_0of1_j%s.json' % job)
    if [os.path.realpath(x) for x in sh] != [os.path.realpath(mine)]: return False, ['test folder shard files %s, expected only %s' % ([os.path.basename(x) for x in sh], os.path.basename(mine))], D
    S = J(mine)
    if S.get('tag') != 'test' or S.get('arm') != arm or (S.get('model') or {}).get('ckpt_sha256') != cksha or S.get('self_sha256') != pin['c_gen_r5f'] or S.get('attempt') != int(k): why.append('shard tag / arm / ckpt / generator / attempt differ')
    done = [d.get('sid') for d in S.get('done') or []]
    if len(done) != 1 or S.get('failed') or S.get('skipped'): return False, why + ['test generated %s, skipped %s, failed %s (exactly one generated sample required)' % (done, S.get('skipped'), S.get('failed'))], D
    sid = done[0]; it = {i['sid']: i for i in its}.get(sid)
    if it is None or sid != its[0]['sid']: why.append('test sample %r is not the first item' % sid)
    r = J(os.path.join(t, 'items', '%04d' % sid, 'rec.json'))
    why += rec_ok(r, it or dict(sid=None, name=None, view=None, scen=None), arm, cksha, pin) + noise_ok(r, sid, r20out) + files_ok(t, sid, r) + producer_ok(r, sid, its, 'test', k, {str(job)}, pin)
    for wk in ('w1', 'w2'):
        rp = (r.get(wk) or {}).get('repeat')
        if not (isinstance(rp, dict) and rp.get('bitwise_equal') is True and rp.get('max_abs_diff') == 0.0): why.append('%s repeat %r (must be bitwise_equal true, max |diff| 0)' % (wk, rp))
    D.update(sid=sid, repeat_w1=(r.get('w1') or {}).get('repeat'), repeat_w2=(r.get('w2') or {}).get('repeat'), noise_w1=(r.get('w1') or {}).get('noise_sha256'), noise_w2=(r.get('w2') or {}).get('noise_sha256'),
             proto_sha256=r.get('proto_sha256'))
    return not why, why, D


def preshard(arm, cksha, cdir, k, shard, job, croot=CROOT, its=None, pin=PIN, sacct=sacct_state, squeue=squeue_state, wait_s=600, interval=30):
    g = gen_path(croot, arm, cksha, 'formal', k); its = its or items(); part = partition(its, shard); D = dict(gen=g, attempt=int(k), shard=shard, partition=len(part))
    why = []; jobs = shard_jobs(cdir, cksha, k); D['chain_shard_jobs'] = sorted(jobs)
    if str(job) not in jobs: why.append('this job %s is not a shard job of attempt %d (its receipt must be registered before the job runs)' % (job, int(k)))
    holders = [j for j in same_shard_holders(cdir, cksha, k, shard) if j != str(job)]; need = {j: 'holds shard %s' % shard for j in holders}
    existing, orph, regen = 0, [], []
    if os.path.isdir(g):
        for f in sorted(glob.glob(os.path.join(g, 'shard_*.json'))):
            S = J(f)
            if str(S.get('job')) not in jobs or S.get('tag') != 'formal' or S.get('arm') != arm or (S.get('model') or {}).get('ckpt_sha256') != cksha or S.get('attempt') != int(k):
                why.append('foreign shard file %s (job %s not in this attempt\'s receipts, or tag / arm / ckpt / attempt differs)' % (os.path.basename(f), S.get('job')))
        for it in part:
            sid = it['sid']; idir = os.path.join(g, 'items', '%04d' % sid); rp = os.path.join(idir, 'rec.json'); pn = os.path.join(g, 'proto', it['name'])
            for tmp in glob.glob(os.path.join(g, 'items', '.%04d.tmp.*' % sid)):
                tj = tmp.rsplit('.', 1)[1]
                if tj != str(job): need[tj] = 'temp folder %s' % os.path.basename(tmp); orph.append(dict(sid=sid, kind='ORPHAN_TMP', job=tj, action='left in place'))
            if os.path.isfile(rp):
                r = J(rp); existing += 1; m = r.get('model') or {}
                if m.get('ckpt_sha256') != cksha or r.get('arm') != arm: why.append('%04d belongs to ckpt %s / arm %s' % (sid, str(m.get('ckpt_sha256'))[:12], r.get('arm'))); continue
                why += ['%04d %s' % (sid, x) for x in producer_ok(r, sid, its, 'formal', k, jobs, pin)]
                npth = os.path.join(idir, 'native.mp4'); pj = str((r.get('producer') or {}).get('job'))
                if not os.path.isfile(npth) or sha_file(npth) != r.get('native_mp4_sha256'): why.append('%04d native file missing or sha != record' % sid)
                inner = os.path.join(idir, 'proto.mp4')
                if os.path.isfile(pn):
                    if sha_file(pn) != r.get('proto_sha256'): why.append('%04d protocol file sha != record (replaced)' % sid)
                elif os.path.isfile(inner) and sha_file(inner) == r.get('proto_sha256'):
                    orph.append(dict(sid=sid, kind='ORPHAN_PROTO', job=pj)); need.setdefault(pj, 'producer of sample %04d to complete' % sid) if pj != str(job) else None
                else:
                    regen.append(sid); need.setdefault(pj, 'producer of sample %04d to regenerate' % sid) if pj != str(job) else None
            elif os.path.isfile(pn): why.append('%04d protocol file %s without a record (foreign)' % (sid, it['name']))
    ST = known_states(sorted(need), sacct, squeue, wait_s, interval)
    for j, (c, d) in sorted(ST.items()):
        if c == 'active': why.append('job %s (%s) is still active: %s (the partition is exclusive)' % (j, need[j], d))
        elif c == 'unknown': why.append('job %s (%s) has no terminal evidence after waiting: %s' % (j, need[j], d))
    D.update(existing=existing, orphans=orph, regenerate=regen, other_jobs={j: dict(role=need[j], state=ST[j][0], evidence=ST[j][1]) for j in ST})
    return not why, why, D


def release(arm, cksha, cdir, k, BKcur, croot=CROOT, r20out=R20OUT, its=None, pin=PIN, sacct=sacct_state, expect=(198, 66, 3), pair_req=PAIR_REQ, check_noise=True):
    why = []; g = gen_path(croot, arm, cksha, 'formal', k); its = its or items(); D = dict(version=VERSION, arm=arm, ckpt_sha256=cksha, attempt=int(k), gen=rel(g) if os.path.isdir(g) else g, binding=BKcur)
    nv, ns, nc = expect
    if len(its) != nv or len({i['sid'] for i in its}) != nv or len({i['name'] for i in its}) != nv: return False, ['the descriptions do not give %d unique views' % nv], D
    sc = collections.defaultdict(set)
    for i in its: sc[i['scen']].add(i['view'])
    views = sorted({v for s in sc.values() for v in s})
    if len(sc) != ns or any(len(v) != nc for v in sc.values()) or len(views) != nc: why.append('scenarios %d, views per scenario %s, view names %s (need %d x %d camera views)' % (len(sc), dict(collections.Counter(len(v) for v in sc.values())), views, ns, nc))
    if not os.path.isdir(g): return False, why + ['no formal generation folder %s (a test alone is not a release)' % g], D
    o, res = receipts(cdir, cksha, k)
    if not o: return False, why + ['no receipt for %s attempt %d' % (cksha[:12], int(k))], D
    if o.get('binding') != BKcur: why.append('receipt binding differs from the current hand-over binding: %s' % sorted(x for x in set(BKcur or {}) | set(o.get('binding') or {}) if (BKcur or {}).get(x) != (o.get('binding') or {}).get(x)))
    jobs = shard_jobs(cdir, cksha, k); JT = str((o.get('jobs') or {}).get('test')); JP = str((o.get('jobs') or {}).get('preflight'))
    tc = os.path.join(cdir, 'TESTCHECK_j%s.json' % JT); bd = os.path.join(cdir, 'preflight_j%s' % JP, 'BINDING.json')
    if not (os.path.isfile(tc) and J(tc).get('ok') is True and J(tc).get('ckpt_sha256') == cksha and J(tc).get('attempt') == int(k)): why.append('TESTCHECK_j%s missing / not ok for this checkpoint and attempt' % JT)
    if not (os.path.isfile(bd) and J(bd).get('ok') is True and J(bd).get('binding') == BKcur): why.append('BINDING of preflight job %s missing / not ok / other binding' % JP)
    foreign = [os.path.basename(f) for f in sorted(glob.glob(os.path.join(g, 'shard_*.json'))) if str(J(f).get('job')) not in jobs or J(f).get('attempt') != int(k) or J(f).get('arm') != arm]
    if foreign: why.append('foreign shard files: %s' % foreign)
    want_names = {i['name'] for i in its}; on = {n for n in os.listdir(os.path.join(g, 'proto')) if n.endswith('.mp4')} if os.path.isdir(os.path.join(g, 'proto')) else set()
    if on != want_names: why.append('protocol files: %d missing, %d extra (%s)' % (len(want_names - on), len(on - want_names), sorted(on - want_names)[:5]))
    dirs = {d for d in os.listdir(os.path.join(g, 'items')) if not d.startswith('.')} if os.path.isdir(os.path.join(g, 'items')) else set()
    if dirs != {'%04d' % i['sid'] for i in its}: why.append('sample folders: %d, expected the %d sids' % (len(dirs), nv))
    D['leftover_tmp'] = sorted(d for d in os.listdir(os.path.join(g, 'items')) if d.startswith('.')) if os.path.isdir(os.path.join(g, 'items')) else []
    rows = []; st = {}
    for it in its:
        sid = it['sid']; rp = os.path.join(g, 'items', '%04d' % sid, 'rec.json')
        if not os.path.isfile(rp): why.append('%04d no record' % sid); continue
        r = J(rp); b = rec_ok(r, it, arm, cksha, pin, pair_req) + (noise_ok(r, sid, r20out) if check_noise else []) + files_ok(g, sid, r) + producer_ok(r, sid, its, 'formal', k, jobs, pin)
        why += ['%04d %s' % (sid, x) for x in b]
        j = str((r.get('producer') or {}).get('job'))
        if j not in st: st[j] = list(sacct(j))
        rows.append(dict(sid=sid, view=it['view'], scenario=it['scen'], name=it['name'], proto_sha256=r.get('proto_sha256'), native_mp4_sha256=r.get('native_mp4_sha256'),
                         noise_w1=(r.get('w1') or {}).get('noise_sha256'), noise_w2=(r.get('w2') or {}).get('noise_sha256'), seed_w1=(r.get('w1') or {}).get('seed'), seed_w2=(r.get('w2') or {}).get('seed'),
                         job=j, shard=(r.get('producer') or {}).get('shard'), ok=not b))
    D.update(n_views=len(its), scenarios=len(sc), view_names=views, samples_ok=sum(x['ok'] for x in rows), producing_jobs_sacct=st, chain_shard_jobs=sorted(jobs), noise_checked=check_noise,
             testcheck=rel(tc) if os.path.isfile(tc) else None, binding_file=rel(bd) if os.path.isfile(bd) else None, per_sample=rows)
    return not why, why, D


def req_outputs(run):
    """the files c_score.sh must have written and listed in outputs.sha256 (from the real part-B score folder layout, score_j1741728)"""
    R = 'out/physics-IQ-benchmark-verified/results/'
    return ['out/check_inputs.json', R + '%s_metrics.json' % run, R + '%s.csv' % run, 'trunc/per_view_F80.csv', 'trunc/per_view_F48.csv', 'trunc/%s_F80.csv' % run, 'trunc/%s_F48.csv' % run,
            'trunc/%s_F80_metrics.json' % run, 'trunc/%s_F48_metrics.json' % run, 'trunc/stats.json', 'oldruler/oldruler_%s.jsonl' % run, 'oldruler/oldruler_summary.json',
            'oldruler/oldruler_checks.json', 'gen_summary.json']


def fnum(x):
    try: v = float(x)
    except Exception: return None
    return v if v == v and abs(v) != float('inf') else None


def scen_key(x):
    """the per-view tables write the scenario with '.mp4' (trimmed-ball-and-block-fall.mp4), items() without it"""
    return re.sub(r'\.mp4$', '', str(x or ''))


def per_view_table(path, run, its):
    """per_view_F80 / F48 of this run: 198 unique sids == the descriptions (sid, view, scenario), 66 scenarios x 3 views, every <run>:final finite -> (ok, why, mean)"""
    why = []
    if not os.path.isfile(path) or os.path.getsize(path) == 0: return False, ['%s missing or empty' % os.path.basename(path)], None
    rows = list(csv.DictReader(open(path, newline=''))); col = run + ':final'
    if not rows or col not in rows[0]: return False, ['%s has no column %s' % (os.path.basename(path), col)], None
    want = {i['sid']: i for i in its}; seen, vals = set(), []
    for r in rows:
        try: sid = int(r['sid'])
        except Exception: why.append('%s non-integer sid %r' % (os.path.basename(path), r.get('sid'))); continue
        it = want.get(sid); v = fnum(r.get(col))
        if it is None or sid in seen: why.append('%s sid %r unexpected / repeated' % (os.path.basename(path), sid)); continue
        if r.get('view') != it['view'] or scen_key(r.get('scenario')) != scen_key(it['scen']): why.append('%s sid %d view / scenario %r / %r != the descriptions' % (os.path.basename(path), sid, r.get('view'), r.get('scenario')))
        if v is None: why.append('%s sid %d %s not a finite number' % (os.path.basename(path), sid, col))
        seen.add(sid); vals.append(v if v is not None else 0.0)
    if seen != set(want): why.append('%s rows %d, missing sids %s' % (os.path.basename(path), len(seen), sorted(set(want) - seen)[:5]))
    sc = collections.defaultdict(set)
    for r in rows:
        if r.get('scenario'): sc[scen_key(r['scenario'])].add(r.get('view'))
    if len(sc) != 66 or any(len(v) != 3 for v in sc.values()): why.append('%s: %d scenarios, views per scenario %s (need 66 x 3)' % (os.path.basename(path), len(sc), dict(collections.Counter(len(v) for v in sc.values()))))
    return not why, why, (sum(vals) / len(vals) if vals else None)


def score_outputs_ok(sdir, run, rel_rows, gdir, cksha, its=None):
    """the real score folder: outputs.sha256 entries hash to the files (required set present, no path outside the folder); inputs = exactly this attempt's 198
    protocol files (inputs.sha256 lines and the symlinks resolve into gdir/proto with the released sha); per_view F80 / F48 = 198 views, 66 x 3; metrics, gen_summary,
    old ruler present and consistent. -> (ok, why, measures)"""
    its = its or items(); why, M = [], {}
    if not os.path.isdir(sdir): return False, ['score folder missing: %s' % sdir], M
    op = os.path.join(sdir, 'outputs.sha256'); listed = {}
    if not os.path.isfile(op) or os.path.getsize(op) == 0: why.append('outputs.sha256 missing or empty')
    else:
        for l in open(op):
            p = l.rstrip('\n').split('  ', 1)
            if len(p) != 2 or not re.match(r'^[0-9a-f]{64}$', p[0]) or p[1].startswith('/') or '..' in p[1].split('/'): why.append('outputs.sha256 bad line %r' % l[:80]); continue
            listed[p[1]] = p[0]
        bad = [f for f, h in listed.items() if not os.path.isfile(os.path.join(sdir, f)) or sha_file(os.path.join(sdir, f)) != h]
        if bad: why.append('outputs.sha256: %d listed files missing / changed (%s)' % (len(bad), bad[:4]))
        miss = [f for f in req_outputs(run) if f not in listed]
        if miss: why.append('outputs.sha256 lacks required outputs %s' % miss[:5])
    want = {x['name']: x['proto_sha256'] for x in rel_rows}; ins = os.path.join(sdir, 'inputs.sha256'); got = {}
    if os.path.isfile(ins):
        for l in open(ins):
            p = l.split()
            if len(p) == 2 and p[1].startswith(run + '/'): got[p[1][len(run) + 1:]] = p[0]
            elif l.strip(): why.append('inputs.sha256 line not under %s/: %r' % (run, l[:80]))
    if got != want or len(got) != 198: why.append('inputs.sha256 (%d) != the 198 released protocol files' % len(got))
    badlink = []
    for n, h in sorted(want.items()):
        lp = os.path.join(sdir, 'inputs', run, n)
        if not os.path.lexists(lp) or os.path.realpath(lp) != os.path.realpath(os.path.join(gdir, 'proto', n)) or not os.path.isfile(lp) or sha_file(lp) != h: badlink.append(n)
    if badlink: why.append('scored input videos not this attempt\'s protocol files: %d (%s)' % (len(badlink), badlink[:3]))
    for tag, f in (('F80', 'trunc/per_view_F80.csv'), ('F48', 'trunc/per_view_F48.csv')):
        ok, w, m = per_view_table(os.path.join(sdir, f), run, its); why += w; M['mean_' + tag] = m
    mt = os.path.join(sdir, 'out', 'physics-IQ-benchmark-verified', 'results', '%s_metrics.json' % run)
    fs = fnum((J(mt) if os.path.isfile(mt) else {}).get('final_score_view')); M['final_score_view'] = fs
    if fs is None: why.append('official metrics final_score_view missing / not finite')
    for tag in ('F80', 'F48'):
        tp = os.path.join(sdir, 'trunc', '%s_%s_metrics.json' % (run, tag))
        if fnum((J(tp) if os.path.isfile(tp) else {}).get('final_score_raw')) is None: why.append('trunc %s metrics final_score_raw missing / not finite' % tag)
    gs = os.path.join(sdir, 'gen_summary.json'); G = J(gs) if os.path.isfile(gs) else {}
    if not (G.get('n_ok') == 198 and G.get('n_missing') == 0 and G.get('n_inconsistent') == 0 and G.get('ckpt_sha256') == [cksha] and G.get('gen_dir') == rel(gdir)):
        why.append('gen_summary n_ok %r / missing %r / inconsistent %r / ckpt %r / gen_dir %r' % (G.get('n_ok'), G.get('n_missing'), G.get('n_inconsistent'), str(G.get('ckpt_sha256'))[:20], G.get('gen_dir')))
    oj = os.path.join(sdir, 'oldruler', 'oldruler_%s.jsonl' % run); osum = os.path.join(sdir, 'oldruler', 'oldruler_summary.json')
    nlines = sum(1 for l in open(oj) if l.strip()) if os.path.isfile(oj) else 0; OS = (J(osum) if os.path.isfile(osum) else {}).get(run, {}).get('summary', {})
    if nlines != 198 or OS.get('n') != 198 or fnum(OS.get('score')) is None: why.append('old ruler rows %d / summary n %r / score %r' % (nlines, OS.get('n'), OS.get('score')))
    M['port3s'] = fnum(OS.get('score'))
    return not why, why, M


# ------------------------------------------------------------------ r5h: the score pin (the independent original table)
SLURM_DIR = DW + '/runs/mix21_eval/slurm'; PIN_VERSION = 'c_formal_r5h scorepin v1'


def slurm_of(croot):
    """the Slurm log folder of a receipt root: its sibling 'slurm' (CROOT runs/mix21_eval/C -> runs/mix21_eval/slurm = SLURM_DIR, where every stage job logs)"""
    return os.path.join(os.path.dirname(os.path.abspath(croot)), 'slurm')


def run_values(path, run):
    """{sid: {column: raw string}} of this run's columns in a per-view table, exactly as c_score wrote them"""
    out = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f): out[str(r.get('sid'))] = {k: r[k] for k in sorted(x for x in r if x and x.startswith(run + ':'))}
    return out


def official_rows(path):
    """{scenario: sha256 of [header, row]} of the official per-scenario results CSV (every perspective's raw per-view values)"""
    out = {}
    with open(path, newline='') as f:
        rd = csv.reader(f); hdr = next(rd, None)
        for row in rd:
            if row: out[row[0]] = hashlib.sha256(json.dumps([hdr, row]).encode()).hexdigest()
    return out


def listed_outputs(sdir):
    out = {}
    for l in open(os.path.join(sdir, 'outputs.sha256')):
        p = l.rstrip('\n').split('  ', 1)
        if len(p) == 2: out[p[1]] = p[0]
    return out


def pin_content(sdir, run):
    """what a pin fixes, read from the score folder as it is now"""
    R = os.path.join(sdir, 'out', 'physics-IQ-benchmark-verified', 'results')
    return dict(outputs_sha256_file=sha_file(os.path.join(sdir, 'outputs.sha256')), outputs=listed_outputs(sdir), inputs_sha256_file=sha_file(os.path.join(sdir, 'inputs.sha256')),
                per_view={t: run_values(os.path.join(sdir, 'trunc', 'per_view_%s.csv' % t), run) for t in ('F80', 'F48')},
                official_rows=official_rows(os.path.join(R, '%s.csv' % run)),
                oldruler_rows=[hashlib.sha256(l.encode()).hexdigest() for l in open(os.path.join(sdir, 'oldruler', 'oldruler_%s.jsonl' % run)) if l.strip()])


def pin_measures(per_view, run):
    """means of <run>:final over the pinned views (F80 = 5 s, F48 = 3 s)"""
    M = {}
    for t in ('F80', 'F48'):
        v = [fnum(x.get(run + ':final')) for x in (per_view.get(t) or {}).values()]
        M['mean_' + t] = (sum(v) / len(v)) if v and all(x is not None for x in v) else None
    return M


def make_pin(arm, cksha, k, js, cdir, sdir, run, gdir, croot=CROOT, its=None):
    """scorepin, called by c_score_r5h.sh after the hashes and before SCORED: the folder must pass score_outputs_ok against this attempt's RELEASE of this score
    job; the pin fixes the outputs.sha256 digest + listing, the inputs, every per-view value of the run (F80 / F48), the official per-scenario rows, the
    old-ruler rows and the means -> (ok, why, pin)"""
    rp = os.path.join(cdir, 'RELEASE_j%s.json' % js)
    if not os.path.isfile(rp): return False, ['RELEASE_j%s missing' % js], {}
    RL = J(rp); rows = RL.get('per_sample') or []
    if not (RL.get('ok') is True and RL.get('ckpt_sha256') == cksha and RL.get('attempt') == int(k) and RL.get('arm') == arm and str(RL.get('score_job')) == str(js)):
        return False, ['RELEASE_j%s not ok / other ckpt / attempt / arm / score job' % js], {}
    if os.path.realpath(gdir) != os.path.realpath(gen_path(croot, arm, cksha, 'formal', k)): return False, ['gen folder %s is not attempt %d\'s' % (gdir, int(k))], {}
    if run != 'c-%s-a%d' % (cksha[:12], int(k)): return False, ['run %r is not c-<ckpt12>-a%d' % (run, int(k))], {}
    if os.path.realpath(os.path.dirname(os.path.abspath(sdir))) != os.path.realpath(gdir) or os.path.basename(os.path.abspath(sdir)) != 'score_j%s' % js: return False, ['score folder is not <gen>/score_j%s' % js], {}
    ok, why, M = score_outputs_ok(sdir, run, rows, gdir, cksha, its)
    if not ok: return False, why, {}
    P = dict(version=PIN_VERSION, arm=arm, attempt=int(k), job=str(js), run=run, ckpt_sha256=cksha, gen_dir=rel(gdir), score_dir=rel(sdir), release=rel(rp), release_sha256=sha_file(rp),
             inputs={x['name']: x['proto_sha256'] for x in rows}, final_score_view=M.get('final_score_view'), port3s=M.get('port3s'), **pin_content(sdir, run))
    P['measures'] = pin_measures(P['per_view'], run)
    return True, [], P


def write_pin(cdir, js, P):
    """write-once (temp + link, no overwrite), read-only -> (path, sha)"""
    p = os.path.join(cdir, 'SCORE_PIN_j%s.json' % js); write_once(p, P); os.chmod(p, 0o444); return p, sha_file(p)


def pin_files_ok(P, sdir, run):
    """the score folder as it is now against its pin: every difference is a PIN_MISMATCH (a re-sealed outputs.sha256 included)"""
    why = []
    try: now = pin_content(sdir, run)
    except Exception as e: return ['PIN_MISMATCH score folder unreadable against the pin: %s: %s' % (type(e).__name__, e)]
    for k in ('outputs_sha256_file', 'outputs', 'inputs_sha256_file', 'per_view', 'official_rows', 'oldruler_rows'):
        if now.get(k) != P.get(k): why.append('PIN_MISMATCH %s differs from the pin written at scoring time' % k)
    bad = [f for f, h in (P.get('outputs') or {}).items() if not os.path.isfile(os.path.join(sdir, f)) or sha_file(os.path.join(sdir, f)) != h]
    if bad: why.append('PIN_MISMATCH %d pinned outputs missing / changed (%s)' % (len(bad), bad[:3]))
    if pin_measures(P.get('per_view') or {}, run) != P.get('measures'): why.append('PIN_MISMATCH the pin\'s own means do not follow from its per-view values')
    return why


def witness_ok(js, pin_sha, scored_sha, slurm_dir=None):
    """the score job's own Slurm log (written by Slurm, outside the receipt and score folders) names the pin sha and the SCORED sha"""
    L = glob.glob(os.path.join(slurm_dir or SLURM_DIR, '*-%s.out' % js))
    if len(L) != 1: return ['PIN_MISMATCH score job %s log: %d files (need 1)' % (js, len(L))]
    T = open(L[0], errors='replace').read().splitlines()
    a = [l for l in T if l.startswith('M21E_CSCORE_PIN job=%s ' % js)]; b = [l for l in T if l.startswith('M21E_CSCORE_SCORED job=%s ' % js)]
    why = []
    if len(a) != 1 or not a[0].startswith('M21E_CSCORE_PIN job=%s pin_sha256=%s ' % (js, pin_sha)): why.append('PIN_MISMATCH score job log does not name this pin (%d PIN lines)' % len(a))
    if len(b) != 1 or b[0].strip() != 'M21E_CSCORE_SCORED job=%s scored_sha256=%s pin_sha256=%s' % (js, scored_sha, pin_sha): why.append('PIN_MISMATCH score job log does not name this SCORED + pin (%d SCORED lines)' % len(b))
    return why


def scored_verified(cdir, cksha, k, js, croot=CROOT, arm=None, its=None, slurm_dir=None):
    """RELEASE_j<js> + SCORED_j<js> of attempt K + the real score outputs + the pin (r5h): -> (ok, why, evidence). E['pin_state']: absent (no SCORED) | ok |
    mismatch (a SCORED exists but its pin is missing, differs from the files, or is not witnessed by the score job's log). The score job's state is the caller's"""
    why = []; rp, sp = os.path.join(cdir, 'RELEASE_j%s.json' % js), os.path.join(cdir, 'SCORED_j%s.json' % js); E = dict(score_job=str(js), pin_state='absent')
    o = receipts(cdir, cksha, k)[0] or {}
    if not os.path.isfile(rp): return False, ['RELEASE_j%s missing' % js], E
    RL = J(rp); E.update(release=rel(rp), release_sha256=sha_file(rp))
    names = [x.get('name') for x in RL.get('per_sample') or []]
    if not (RL.get('ok') is True and RL.get('ckpt_sha256') == cksha and RL.get('attempt') == int(k) and (arm is None or RL.get('arm') == arm)): why.append('RELEASE not ok / other ckpt / attempt / arm')
    if RL.get('binding') != o.get('binding') or not o.get('binding'): why.append('RELEASE binding != receipt binding')
    if str(RL.get('score_job')) != str(js): why.append('RELEASE score_job %r != %s' % (RL.get('score_job'), js))
    if len(names) != 198 or len(set(names)) != 198 or not all(x.get('ok') is True for x in RL.get('per_sample') or []): why.append('RELEASE per-sample table is not 198 unique ok rows')
    if not os.path.isfile(sp): return False, why + ['SCORED_j%s missing' % js], E
    SD = J(sp); E.update(scored=rel(sp), scored_sha256=sha_file(sp), score_dir=SD.get('score_dir'), run=SD.get('run'))
    g = gen_path(croot, '-', cksha, 'formal', k)
    if str(SD.get('job')) != str(js): why.append('SCORED job %r != %s' % (SD.get('job'), js))
    if SD.get('gen_dir') != rel(g): why.append('SCORED gen_dir %r is not attempt %d\'s folder' % (SD.get('gen_dir'), int(k)))
    if SD.get('run') != 'c-%s-a%d' % (cksha[:12], int(k)): why.append('SCORED run %r is not c-<ckpt12>-a%d' % (SD.get('run'), int(k)))
    if not str(SD.get('score_dir') or '').startswith(rel(g) + '/score_j%s' % js): why.append('SCORED score_dir %r is not <attempt folder>/score_j%s' % (SD.get('score_dir'), js))
    sdir = os.path.join(DW, SD.get('score_dir') or '-'); run = SD.get('run') or '-'
    ok, w, M = score_outputs_ok(sdir, run, RL.get('per_sample') or [], g, cksha, its)
    why += w; E.update(measures=M)
    pp = os.path.join(cdir, 'SCORE_PIN_j%s.json' % js); pw = []
    if not SD.get('pin_sha256') or SD.get('pin') != rel(pp) or not os.path.isfile(pp) or sha_file(pp) != SD.get('pin_sha256'): pw.append('PIN_MISMATCH pin file SCORE_PIN_j%s missing or its sha differs from SCORED' % js)
    else:
        P = J(pp); E.update(pin=rel(pp), pin_sha256=SD['pin_sha256'], pin_measures=P.get('measures'))
        want = dict(version=PIN_VERSION, attempt=int(k), job=str(js), run=SD.get('run'), ckpt_sha256=cksha, gen_dir=rel(g), score_dir=SD.get('score_dir'), release=rel(rp), release_sha256=E['release_sha256'],
                    inputs={x.get('name'): x.get('proto_sha256') for x in RL.get('per_sample') or []})
        if arm is not None: want['arm'] = arm
        bad = sorted(x for x in want if P.get(x) != want[x])
        if bad: pw.append('PIN_MISMATCH pin fields %s differ from this attempt / RELEASE / SCORED' % bad)
        pw += pin_files_ok(P, sdir, run); pw += witness_ok(js, SD['pin_sha256'], E['scored_sha256'], slurm_dir or slurm_of(croot))
    E['pin_state'] = 'mismatch' if pw else 'ok'; why += pw
    return not why, why, E


def report_ok(croot, arm, k, js, jr, E):
    """the report job's records (r5h) select attempt K / score job / SCORED sha / pin sha; report.json is bound to those records by sha and carries the selection,
    run, score folder, pin, and measurements equal to the means of the PINNED per-view values (the independent original table, not the re-readable files)"""
    why = []; rec = os.path.join(croot, 'EVAL_RECORDS_r5_j%s.json' % jr); rep = os.path.join(croot, 'report_j%s' % jr, 'report.json')
    if not os.path.isfile(rec): return False, ['records of report job %s missing' % jr]
    R = J(rec); s = (R.get('report_selection') or {}).get(arm) or {}; rsha = sha_file(rec)
    if R.get('version') != 'mix21_eval c_records r5h' or R.get('all_checks_true') is not True: why.append('records of report job %s are not r5h / not all checks true' % jr)
    if s.get('attempt') != int(k) or str(s.get('job')) != str(js) or s.get('scored_sha256') != E.get('scored_sha256') or s.get('pin_sha256') != E.get('pin_sha256'):
        why.append('records of report job %s do not select attempt %d / score job %s / this SCORED file / this pin' % (jr, int(k), js))
    if not os.path.isfile(rep): return False, why + ['report.json of report job %s missing' % jr]
    P = J(rep); M = E.get('pin_measures') or {}
    if P.get('version') != 'mix21_eval c_report r5h': why.append('report.json version %r' % P.get('version'))
    if P.get('records_sha256') != rsha or P.get('records') != rel(rec): why.append('report.json records / records_sha256 != the report job\'s records file')
    if (P.get('selection') or {}).get(arm) != dict(file=E.get('scored'), sha256=E.get('scored_sha256')): why.append('report.json selection for %s != this SCORED file / sha' % arm)
    a = (P.get('arms') or {}).get(arm) or {}
    if a.get('run') != E.get('run') or a.get('score_dir') != E.get('score_dir'): why.append('report.json arms.%s run / score_dir differ' % arm)
    if a.get('pin') != E.get('pin') or a.get('pin_sha256') != E.get('pin_sha256'): why.append('report.json arms.%s pin / pin_sha256 differ from the pin' % arm)
    me = P.get('measurements') or {}
    for key, ref in (('%s@5s' % arm, M.get('mean_F80')), ('%s@3s' % arm, M.get('mean_F48'))):
        v = fnum((me.get(key) or {}).get('score_x100'))
        if v is None or ref is None or abs(v - 100 * ref) > 1e-9: why.append('report.json %s = %r, the pinned per-view values give %r' % (key, v, None if ref is None else 100 * ref))
    if fnum((me.get('%s@port3s' % arm) or {}).get('score_x100')) is None: why.append('report.json %s@port3s missing' % arm)
    return not why, why


def attempt_complete(cdir, cksha, k, BKcur, croot=CROOT, sacct=sacct_state, squeue=squeue_state, arm=None, its=None, slurm_dir=None):
    """COMPLETE only with evidence bound to the current BK (r5h: real score outputs equal to the pin + witness + report against the pin). E carries score_ok /
    report_ok / pin_state for the decisions"""
    why = []; o, res = receipts(cdir, cksha, k); E = dict(attempt=int(k), score_ok=False, report_ok=False, pin_state='absent')
    if not o or o.get('binding_version') != VERSION: return False, ['not an r5h attempt'], E
    if o.get('binding') != BKcur: return False, ['receipt binding differs from the current one: %s' % sorted(x for x in set(BKcur or {}) | set(o.get('binding') or {}) if (BKcur or {}).get(x) != (o.get('binding') or {}).get(x))], E
    last = (res or [o])[-1]; js, jr = str((last.get('jobs') or {}).get('score')), str((last.get('jobs') or {}).get('report')); jp, jt = str((o.get('jobs') or {}).get('preflight')), str((o.get('jobs') or {}).get('test'))
    a = arm or o.get('arm'); sw = []
    if tuple(sacct(js)) != ('COMPLETED', '0:0'): sw.append('score job %s %s (no COMPLETED 0:0 evidence)' % (js, list(sacct(js))))
    bd = os.path.join(cdir, 'preflight_j%s' % jp, 'BINDING.json'); tc = os.path.join(cdir, 'TESTCHECK_j%s.json' % jt)
    if not (os.path.isfile(bd) and J(bd).get('ok') is True and J(bd).get('binding') == BKcur): sw.append('BINDING of preflight job %s missing / not ok / other binding' % jp)
    if not (os.path.isfile(tc) and J(tc).get('ok') is True and J(tc).get('ckpt_sha256') == cksha and J(tc).get('attempt') == int(k)): sw.append('TESTCHECK_j%s missing / not ok' % jt)
    ok, w, ev = scored_verified(cdir, cksha, k, js, croot, a, its, slurm_dir); sw += w; E.update(ev); E['score_ok'] = not sw; why += sw
    rw = []
    if tuple(sacct(jr)) != ('COMPLETED', '0:0'): rw.append('report job %s %s (no COMPLETED 0:0 evidence)' % (jr, list(sacct(jr))))
    if E['score_ok']:
        okr, w2 = report_ok(croot, a, k, js, jr, E); rw += w2
    else: rw.append('report not checked: the score part is not verified')
    E['report_ok'] = not rw; E['report_job'] = jr; why += rw
    return not why, why, E


def resume_check(arm, cksha, cdir, k, BKcur, sacct=sacct_state):
    why = []; o, res = receipts(cdir, cksha, k)
    if not o: return False, ['no receipt for attempt %d' % int(k)]
    if o.get('binding_version') != VERSION: why.append('receipt was not written by chain r5h (binding_version %r)' % o.get('binding_version'))
    if o.get('binding') != BKcur: why.append('receipt binding differs from the current one (precheck job / hand-over / FROZEN / DONE)')
    jp, jt = str((o.get('jobs') or {}).get('preflight')), str((o.get('jobs') or {}).get('test'))
    for nm, j in (('preflight', jp), ('test', jt)):
        s = tuple(sacct(j))
        if s != ('COMPLETED', '0:0'): why.append('%s job %s sacct %s, not COMPLETED 0:0' % (nm, j, list(s)))
    P = os.path.join(cdir, 'preflight_j%s' % jp, 'PREFLIGHT.json'); B = os.path.join(cdir, 'preflight_j%s' % jp, 'BINDING.json'); T = os.path.join(cdir, 'TESTCHECK_j%s.json' % jt)
    if not (os.path.isfile(P) and J(P).get('ok') is True and J(P).get('ckpt_sha256') == cksha): why.append('PREFLIGHT of job %s missing / not ok for this checkpoint' % jp)
    if not (os.path.isfile(B) and J(B).get('ok') is True and J(B).get('binding') == BKcur): why.append('BINDING of job %s missing / not ok / other binding' % jp)
    if not (os.path.isfile(T) and J(T).get('ok') is True and J(T).get('ckpt_sha256') == cksha and J(T).get('attempt') == int(k)): why.append('TESTCHECK_j%s missing / not ok' % jt)
    return not why, why


def submit_state(arm, cksha, cdir, BKcur, mode='submit', croot=CROOT, sacct=sacct_state, squeue=squeue_state, wait_s=60, interval=15, its=None, slurm_dir=None):
    """-> (decision, attempt, reasons). decision: new | resume | report_only | done | active | unverified | not_done | refused. r5g: an attempt bound to the current
    BK that is complete is DONE in every mode (resume never resubmits it); one whose score part is verified but whose report is not gets only a new report job.
    r5h: a bound attempt whose SCORED exists but whose files differ from its pin (or the pin is missing / not witnessed) -> refused with PIN_MISMATCH in
    every mode: never report_only, never a silent new attempt"""
    A, coll = attempts(cdir, cksha)
    if coll: return 'refused', None, ['receipts with the same 12-hex prefix but another ckpt sha (folder collision): %s' % coll]
    jobs = {k: all_jobs(*receipts(cdir, cksha, k)) for k in A}; ST = known_states(sorted({j for v in jobs.values() for j in v}), sacct, squeue, wait_s, interval)
    act = {k: [j for j in v if ST[j][0] == 'active'] for k, v in jobs.items()}; unk = {k: [j for j in v if ST[j][0] == 'unknown'] for k, v in jobs.items()}
    if any(act.values()): return 'active', max(k for k in act if act[k]), ['attempt %d has active jobs %s' % (k, v) for k, v in act.items() if v]
    if any(unk.values()): return 'unverified', max(k for k in unk if unk[k]), ['attempt %d jobs without terminal evidence: %s' % (k, {j: ST[j][1] for j in v}) for k, v in unk.items() if v]
    bound = [k for k in A if (receipts(cdir, cksha, k)[0] or {}).get('binding') == BKcur and (receipts(cdir, cksha, k)[0] or {}).get('binding_version') == VERSION]
    why = []
    for k in bound:
        ok, w, ev = attempt_complete(cdir, cksha, k, BKcur, croot, sacct, squeue, arm, its, slurm_dir)
        if ok: return 'done', k, ['attempt %d complete: score job %s, report job %s' % (k, ev.get('score_job'), ev.get('report_job'))]
        if ev.get('pin_state') == 'mismatch': return 'refused', k, ['PIN_MISMATCH attempt %d: the score outputs differ from the pin written at scoring time (re-sealed / rewritten / pin or witness missing); nothing submitted: %s' % (k, [x for x in w if 'PIN_MISMATCH' in x])]
        if ev.get('score_ok') and mode in ('submit', 'resume'): return 'report_only', k, ['attempt %d: score verified, report not complete -> only a new report job: %s' % (k, w)]
        why.append('attempt %d bound but not complete: %s' % (k, w))
    why += ['attempt %d not bound to the current hand-over / FROZEN / DONE / precheck job' % k for k in A if k not in bound]
    if mode == 'resume':
        if not bound: return 'refused', None, why + ['no r5h attempt bound to the current hand-over + precheck job']
        k = bound[-1]; ok, w = resume_check(arm, cksha, cdir, k, BKcur, sacct)
        return ('resume' if ok else 'refused'), k, w
    return ('not_done' if mode == 'status' else 'new'), (max(A) + 1 if A else 1), why


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('gate', 'binding', 'pretest', 'testcheck', 'preshard', 'release', 'state', 'scorepin'))
    for k in ('arm', 'handoff', 'job', 'cksha', 'cdir', 'preflight', 'out', 'sacct_json', 'squeue_json', 'shard', 'state_mode', 'precheck_job', 'sdir', 'run', 'gdir', 'slurm_dir'): ap.add_argument('--' + k.replace('_', '-'), default='')
    ap.add_argument('--attempt', type=int, default=0); ap.add_argument('--gate-root', default=GATE_ROOT); ap.add_argument('--croot', default=CROOT); ap.add_argument('--hroot', default=HROOT)
    ap.add_argument('--frozen', default=FROZEN); ap.add_argument('--wait', type=int, default=-1); ap.add_argument('--dry', action='store_true'); a = ap.parse_args(argv)
    if (a.sacct_json or a.squeue_json or a.slurm_dir or a.gate_root != GATE_ROOT or a.croot != CROOT or a.hroot != HROOT or a.frozen != FROZEN) and not a.dry:
        print('C_FORMAL_REFUSED --sacct-json / --squeue-json / --gate-root / --croot / --hroot / --frozen only with --dry'); return 7
    sac = mock_sacct(a.sacct_json) if a.sacct_json else sacct_state; sq = mock_squeue(a.squeue_json) if a.squeue_json else squeue_state
    if a.arm not in ARMS: print('C_FORMAL_REFUSED arm %r' % a.arm); return 7
    if a.cdir and not a.dry and os.path.realpath(a.cdir) != os.path.realpath(os.path.join(CROOT, a.arm)): print('C_FORMAL_REFUSED --cdir must be %s/%s outside --dry' % (CROOT, a.arm)); return 7
    if PIN['c_gen_r5f'] == 'PENDING': print('C_FORMAL_REFUSED c_gen_r5f pin not set'); return 7
    t0 = time.strftime('%F %T %Z')
    if a.mode in ('gate', 'state', 'release') or a.mode == 'binding':
        pj = a.precheck_job or a.job
        okg, whyg, info = gate_formal(a.arm, a.handoff, pj, a.gate_root, a.hroot, sac, PIN, a.frozen, sq) if a.handoff else (False, ['--handoff required'], {})
    if a.mode == 'gate':
        print(('C_FORMAL_GATE_OK %s' % json.dumps(info, sort_keys=True)) if okg else ('C_FORMAL_GATE_REFUSED %s %s' % (json.dumps(whyg), json.dumps(info, sort_keys=True))), flush=True); return 0 if okg else 7
    if a.mode == 'binding':
        ok, why, inf = binding(a.arm, a.handoff, a.job, a.preflight, a.gate_root, a.hroot, sac, PIN, a.frozen)
        write_once(a.out, dict(inf, version=VERSION, ok=ok, why=why, date=t0, node_job=os.environ.get('SLURM_JOB_ID'), ckpt_sha256=inf.get('ckpt_sha256')))
        print('C_FORMAL_BINDING_%s %s %s' % ('OK' if ok else 'REFUSED', a.out, why), flush=True); return 0 if ok else 7
    if not re.match(r'^[0-9a-f]{64}$', a.cksha): print('C_FORMAL_REFUSED --cksha must be 64 hex'); return 7
    if a.mode == 'state':
        if not okg: print('C_FORMAL_STATE refused ATTEMPT=None %s' % json.dumps(['binding: %s' % w for w in whyg])); return 7
        BK = info['binding']
        if BK['ckpt_sha256'] != a.cksha: print('C_FORMAL_STATE refused ATTEMPT=None %s' % json.dumps(['--cksha differs from the hand-over'])); return 7
        d, k, why = submit_state(a.arm, a.cksha, a.cdir, BK, a.state_mode or 'submit', a.croot, sac, sq, 60 if a.wait < 0 else a.wait, slurm_dir=a.slurm_dir or None)
        print('C_FORMAL_BINDING %s' % json.dumps(BK, sort_keys=True)); print('C_FORMAL_STATE %s ATTEMPT=%s %s' % (d, k, json.dumps(why, default=str)), flush=True)
        return {'new': 0, 'resume': 0, 'report_only': 0, 'not_done': 0, 'done': 2, 'active': 4, 'unverified': 4}.get(d, 7)
    if a.attempt < 1: print('C_FORMAL_REFUSED --attempt must be >= 1'); return 7
    if a.mode == 'scorepin':                                                        # r5h: called by c_score_r5h.sh in the score job (--job = this score job)
        if not (re.match(r'^[0-9]+$', a.job) and a.cdir and a.sdir and a.run and a.gdir): print('M21E_CSCORE_PIN_REFUSED --job (digits) --cdir --sdir --run --gdir required'); return 6
        ok, why, P = make_pin(a.arm, a.cksha, a.attempt, a.job, a.cdir, a.sdir, a.run, a.gdir, a.croot)
        if not ok: print('M21E_CSCORE_PIN_REFUSED %s' % why[:20], flush=True); return 6
        if os.path.lexists(os.path.join(a.cdir, 'SCORE_PIN_j%s.json' % a.job)): print('M21E_CSCORE_PIN_REFUSED SCORE_PIN_j%s exists (write-once)' % a.job); return 6
        p, s = write_pin(a.cdir, a.job, P); print('M21E_CSCORE_PIN job=%s pin_sha256=%s outputs_sha256=%s' % (a.job, s, P['outputs_sha256_file']), flush=True); return 0
    if a.mode == 'pretest':
        ok, why = pretest(a.arm, a.cksha, a.attempt, a.croot); print('C_FORMAL_PRETEST_%s %s' % ('OK' if ok else 'REFUSED', why), flush=True); return 0 if ok else 7
    if a.mode == 'testcheck':
        ok, why, D = testcheck(a.arm, a.cksha, a.attempt, a.job, a.croot)
        write_once(a.out, dict(D, version=VERSION, ok=ok, why=why, date=t0)); print('C_FORMAL_TESTCHECK_%s %s %s' % ('OK' if ok else 'FAIL', a.out, why[:20]), flush=True); return 0 if ok else 8
    if a.mode == 'preshard':
        ok, why, D = preshard(a.arm, a.cksha, a.cdir, a.attempt, a.shard, a.job, a.croot, sacct=sac, squeue=sq, wait_s=600 if a.wait < 0 else a.wait)
        print('C_FORMAL_PRESHARD_%s attempt %s shard %s existing %s orphans %s regenerate %s other_jobs %s %s' % ('OK' if ok else 'REFUSED', a.attempt, a.shard, D.get('existing'), D.get('orphans'), D.get('regenerate'), D.get('other_jobs'), why[:20]), flush=True)
        return 0 if ok else 7
    if a.mode == 'release':
        if not okg: print('C_FORMAL_RELEASE_FAIL binding of the current hand-over refused: %s' % whyg); return 8
        ok, why, D = release(a.arm, a.cksha, a.cdir, a.attempt, info['binding'], a.croot, sacct=sac)
        write_once(a.out, dict(D, ok=ok, why=why, date=t0, score_job=os.environ.get('SLURM_JOB_ID')))
        print('C_FORMAL_RELEASE_%s %s samples_ok %s problems %d %s' % ('OK' if ok else 'FAIL', a.out, D.get('samples_ok'), len(why), why[:12]), flush=True); return 0 if ok else 8


if __name__ == '__main__':
    sys.exit(main())

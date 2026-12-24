#!/usr/bin/env python3
"""mix21/data_gate.py -- session 1 (2026-12-21, v2 after the user's review of evidence_v2): the independent data-ready ACCEPTANCE (CPU job).
build <out dir>: one acceptance of the CURRENT inputs, all bound by sha256 in GATE.json:
  inputs   LEDGER_v1.jsonl (its sha and line count; later appends do not touch this gate), LEDGER_EXCLUDE.jsonl, LEDGER_TEXT_v2.jsonl (text upgrades,
           each row with its text shard sha), every heldout list (clean_split val / test / ho1, the 64 bidit20 runs, session 6's heldout_new_runs),
           the WISA nat sets, and the common training code + launcher / segment / hand-over scripts (TRAIN_CODE; arm code is pinned per arm) -> inputs_digest (the gate tag).
  whitelist 5,000 NV + 5,000 WISA from the effective ledger (exclusions removed, text upgrades applied); a domain with more is reduced by the
           stratified rule pick() (category x fps stratum, largest remainder, sha256-ordered inside a stratum).
  FM1K     500 + 500 of the whitelist by the same stratified rule with its own key (TRAIN_CONTRACT ADD1 section C); checked to be a proper subset,
           500 distinct sources per domain.
  checks   counts / uniqueness; exclusions; artefacts: EVERY file a whitelist row maps to (text shard, latent shards incl. .prefix/.future npy,
           state shard) must have a recorded sha256 (ledger snapshots or the text-upgrade row) equal to its current sha256 -- an unmapped or missing
           file FAILS (nothing is skipped) -- and the row's id must be inside each shard (content); clip sha256 recomputed; text (prompt sha in
           the shard, <= 256 tokens, reviewed delivery); time base; storage.
  -> <out>/WHITELIST.jsonl, <out>/FM1K.jsonl, <out>/GATE.json (status OK only if every check passes). The launcher (launch.py) freezes the
     first OK gate into runs/mix21/launch/FROZEN.json (write-once); training verifies FROZEN before step 0.
verify(gate_path, gate_sha, W): gate sha, status OK, whitelist sha, counts; and, when FROZEN.json exists, that this gate IS the frozen one."""
import os, sys, json, glob, hashlib, collections, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DW = os.environ.get('MIX21_DW', os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))); R = os.environ.get('MIX21_ROOT', DW + '/runs/mix21'); NEED = 5000; NFM1K = 500   # env: synthetic tests only
SPLIT = DW + '/runs/lpd-s5/clean_split/split_v1/'; WL64 = DW + '/srcfield/handoff/bidit20/TRAIN_WHITELIST_v1.csv'
FROZEN = R + '/launch/FROZEN.json'
# per-arm code dependencies (user: freeze each arm by its own dependencies, so a late arm never breaks the resume identity of a trained one)
CODE_REL = os.path.relpath(os.path.dirname(os.path.abspath(__file__)), DW)                       # srcfield/handoff/mix21 or a frozen release
COMMON_CODE = [CODE_REL + '/%s' % f for f in ('mix21_data.py', 'mix21_env.py', 'mix21_text.py', 'mix21_ddp.py', 'data_gate.py', 'restore.py', 'prefix_pack.py', 'prefix_dis.py')] + \
              ['srcfield/handoff/bidit20/%s.py' % m for m in ('bidit', 'bidit_run', 'bidit_run_r1', 'bidit_cli', 'bidit_cli_r1', 'bidit_cli_r2')] + ['srcfield/lpd/h3rig.py', 'srcfield/handoff/mix21_ddp_core/ddp_core_r5.py', 'srcfield/handoff/mix21_ddp_core/ddp_pinload_r4.py',
              'srcfield/handoff/session5_state/pst_core.py', 'srcfield/handoff/session5_state/clean_film_v2/film.py']
BASE_ENV_CODE = ['probe_prep/scripts/nvtime.py',   # session 11 r4f real entry 1751649: build_env -> bidit_run.setup -> film.TS -> train_short imports nvtime (was unpinned)
                 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry.py', 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry_idcheck.py', 'srcfield/handoff/session2_A/clean_geometry_v1/clean_geometry_loader.py', 'srcfield/handoff/session2_A/clean_ph_ref_smoke_v1/clean_ph_ref.py', 'srcfield/handoff/session3_B/clean_fm_encode_v1/clean_fm_encode_r2.py', 'srcfield/handoff/session3_B/clean_fm_target_v1/clean_fm_target.py', 'srcfield/handoff/session3_B/clean_video_prefix_v1/clean_video_prefix.py', 'srcfield/handoff/session5_state/clean_arms_v3/arms_core.py', 'srcfield/handoff/session5_state/clean_train_short_v1/train_short.py', 'srcfield/handoff/session5_state/h_prefix_core.py', 'srcfield/handoff/session5_state/h_prefix_r2_core.py', 'srcfield/handoff/session5_state/h_prefix_r2b_core.py', 'srcfield/handoff/session5_state/prefix_state_core_v2.py', 'srcfield/handoff/session5_state/pst_data.py', 'srcfield/handoff/session5_state/pst_render.py', 'srcfield/handoff/session5_state/train_p.py', 'srcfield/lpd/cache_lat.py', 'srcfield/lpd/gt_tracks.py', 'srcfield/lpd/lora_render.py', 'srcfield/lpd/model.py', 'srcfield/lpd/train_dyn.py']   # 8-GPU probe 1747508: project modules build_env loads at run time (session 2/3/5 bases, srcfield/lpd); pinned with the common code
COMMON_CODE = COMMON_CODE + BASE_ENV_CODE + [CODE_REL + '/mix21_sched_v3.py']   # session 11 core r5 imports the release's GlobalScheduleV3 (pin sweep)
_FM = ['srcfield/handoff/mix21_fm/%s.py' % m for m in ('arm_fm_v2', 'arm_fm', 'arm_fm_v2_selftest', 'arm_fm_selftest')] + ['srcfield/handoff/session3_B/clean_fm_target_v1/clean_fm_target.py']
_PA = ['srcfield/handoff/mix21_pa/%s.py' % m for m in ('pa_arm_r7', 'pa_textnull_r7', 'pa_stepdiag_r7', 'pa_repro', 'pa_plan', 'pa_read', 'pa_energy')] + ['mt3-motion-inference-20261124/deps/rtc_20261017/h3eval_ctx/h3e_core.py']   # PA r7c (manifest 376d87f1)
ARM_DEPS = dict(bi=[], fm=_FM, fm1k=_FM, fmalign=_FM + ['srcfield/handoff/mix21_align/fmalign.py', 'srcfield/handoff/mix21_align/align_targets.py'], pa0=_FM + _PA, paback=_FM + _PA,
                joint=_FM + ['srcfield/handoff/mix21_joint/arm_joint_v2.py', 'srcfield/handoff/mix21_joint/arm_joint.py'] + ['srcfield/handoff/mix21_pa/%s.py' % m for m in ('pa_textnull_r7', 'pa_plan', 'pa_read', 'pa_energy')])   # Joint v2 runtime import set (manifest d81df8e0)
CONTROL_DEPS = _FM + _PA + ['srcfield/handoff/mix21_pa/pa_ctl_r7.py', CODE_REL + '/mix21_env_ctl.py']   # (release path, as COMMON_CODE: session 11 found the canonical path unpinned in pin_sweep) pa0_openctl / paback_openctl (acceptance only; pins under PINS_DIR/controls/)


def import_coverage(arm):
    """compute node only: import mix21_env and the arm's module, then list every project file in sys.modules that is not in arm_code(arm)
    (the explicit list must cover the real import chain; lazy in-function imports are listed by hand above)"""
    import importlib.util
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mix21_env as V
    rel = V.REGISTRY.get(arm, (None, None))[0]
    if rel:
        p = os.path.join(DW, rel); d_ = os.path.dirname(p)
        if d_ not in sys.path: sys.path.insert(0, d_)
        spec = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p); m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    pinned = set(arm_code(arm)); extra = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None) or ''
        if f.startswith(DW + '/') and '/site-packages/' not in f and f.endswith('.py'):
            r = os.path.relpath(os.path.realpath(f), DW)
            if r not in pinned: extra.add(r)
    return sorted(extra)


TRAIN_CODE = COMMON_CODE + [CODE_REL + '/%s' % f for f in ('launch.py', 'train_arm_v5.sbatch', 'train_complete_v5.sh', 'handoff_v5.sbatch', 'write_handoff_v5.py', 'handoff_v4.sbatch', 'write_handoff_v4.py', 'chain_ticker_v2.sbatch')] + ['srcfield/handoff/mix21_eval/api_r5_rel_f27713bac8b8c0b8/mix21_eval_api_r5.py']   # worker v5 + hand-over v5 (DONE / FROZEN binding) + eval API r5.1 (an inserted comment had swallowed the API entry: test_integration_v1 caught it)


def control_code(name):
    """{path: sha256 or None} for a precheck-only control arm (pa0_openctl / paback_openctl): COMMON_CODE + CONTROL_DEPS (incl. mix21_env_ctl.py).
    A formal arm name is refused: formal arms use arm_code()."""
    if name not in ('pa0_openctl', 'paback_openctl', 'joint_openctl'): raise ValueError('not a control arm: %r' % name)
    deps = CONTROL_DEPS if name != 'joint_openctl' else ARM_DEPS['joint'] + ['srcfield/handoff/mix21_joint/arm_joint_v2_openctl.py', CODE_REL + '/mix21_env_ctl.py']   # session 10 joint open-write control
    return {c: (sha(os.path.join(DW, c)) if os.path.exists(os.path.join(DW, c)) else None) for c in COMMON_CODE + deps}


def arm_code(arm):
    """{path: sha256 or None} of the common code + this arm's own dependencies"""
    return {c: (sha(os.path.join(DW, c)) if os.path.exists(os.path.join(DW, c)) else None) for c in COMMON_CODE + ARM_DEPS[arm]}
ARM_CODE = ['srcfield/handoff/mix21_fm/arm_fm_v2.py', 'srcfield/handoff/mix21_align/fmalign.py', 'srcfield/handoff/mix21_align/align_targets.py',
            'srcfield/handoff/mix21_pa/pa_arm.py', 'srcfield/handoff/mix21_pa/pa_plan.py', 'srcfield/handoff/mix21_joint/arm_joint.py', 'srcfield/handoff/mix21_fm/arm_fm.py']


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def lines(p): return [l.strip() for l in open(p) if l.strip()]


# ---- PAIR_CONTRACT_v1 (user 2026-12-21): second WISA windows only to fill a real gap after singletons
PAIR_GLOBS = dict(windows=('runs/mix21/windows', r'^WINDOWS_v(\d+)\.jsonl$'),
                  timeproof=('runs/mix21/expand_wisa/event_split_v2', r'^PAIR_TIMEPROOF_v(\d+)\.jsonl$'),
                  supersede=('runs/mix21/expand_wisa/event_split_v2', r'^PAIR_SUPERSEDE_v(\d+)\.jsonl$'),
                  event_ids=('runs/mix21/expand_wisa/event_split_v2', r'^EVENT_ID_H(\d+)([a-z]?)\.jsonl$'),
                  multicopy=('runs/mix21/expand_wisa/event_split_v2', r'^MULTICOPY_HOLD_v(\d+)\.jsonl$'))   # session 5: events with several copies held (newest version)   # H8b > H8 (session 5: historical held-out flag)


def pair_file(kind):
    """project-relative path of the newest version of an owner's pair file, or None"""
    import re as _re
    d, rx = PAIR_GLOBS[kind]; best = None
    for f in (os.listdir(os.path.join(DW, d)) if os.path.isdir(os.path.join(DW, d)) else []):
        m = _re.match(rx, f)
        if kind == 'windows' and not os.path.exists(os.path.join(DW, d, f + '.sha256')): continue      # WINDOWS: complete versions only (session 3 writes the .sha256 marker last)
        if m:
            v = (int(m.group(1)), m.group(2) if m.lastindex and m.lastindex >= 2 else '')
            if best is None or v > best[0]: best = (v, os.path.join(d, f))
    return best[1] if best else None


def _jl(p): return [json.loads(l) for l in open(os.path.join(DW, p)) if l.strip()] if p else []


def pair_inputs():
    """-> dict(win={key: row}, win_id={id: row}, tp={frozenset(keys): row}, sup={old_key: row}, ev={key: row}, files={kind: path})"""
    F = {k: pair_file(k) for k in PAIR_GLOBS}
    win = {}; win_id = {}
    for x in _jl(F['windows']): win[x['key']] = x; win_id[x['id']] = x
    tp = {frozenset((x['key_a'], x['key_b'])): x for x in _jl(F['timeproof'])}
    sup = {x['old_key']: x for x in _jl(F['supersede'])}
    ev = {x['key']: x for x in _jl(F['event_ids'])}
    mc = {k for x in _jl(F['multicopy']) for k in (x.get('keys') or []) if isinstance(k, str) and k}   # session 5: ONLY the new second-window keys of a multi-copy event (the parent stays the event's one clip)
    return dict(win=win, win_id=win_id, tp=tp, sup=sup, ev=ev, mc=mc, files=F)


def _annot(r, key, P, role='single', mate=None):
    w = P['win'].get(key) or {}
    return dict(r, key=key, event_id=(P['ev'].get(key) or {}).get('event_id') or w.get('event_id'), pair_role=role, pair_mate=mate, parent_key=w.get('parent_key'),
                raw_source_sha256=w.get('raw_source_sha256'), start_frame=w.get('start_frame'), end_frame=w.get('end_frame'), start_pts=w.get('start_pts'), end_pts=w.get('end_pts'),
                raw_fps=w.get('raw_fps'), n_frames=w.get('n_frames'), window_stride=w.get('stride'), window_clip_sha256=w.get('clip_sha256'))


def legal_pair(f, s, P):
    """None or why: f (first) and s (second) rows with '_key'; WINDOWS rows bound by clip sha; mix21_data.pair_problem on the annotated rows;
    session 5 time proof for exactly this key pair; the event may give a second segment (seg2_eligible_component)."""
    import mix21_data as MD
    fk, sk = f['_key'], s['_key']
    for r, k in ((f, fk), (s, sk)):
        w = P['win'].get(k)
        if not w: return 'no WINDOWS row for %s' % k
        if not w.get('clip_sha256') or w['clip_sha256'] != r.get('clip_sha256'): return 'WINDOWS clip sha differs for %s' % k
    a = _annot(f, fk, P, 'first', s['id']); b = _annot(s, sk, P, 'second', f['id'])
    why = MD.pair_problem(a, b)
    if why: return why
    t = P['tp'].get(frozenset((fk, sk)))
    if not t or t.get('disjoint') is not True: return 'no session 5 time proof (disjoint) for the pair'
    sh = {t.get('key_a'): t.get('clip_sha256_a'), t.get('key_b'): t.get('clip_sha256_b')}               # the proof must be about exactly these two clips of this raw file (no old / foreign proof)
    if sh.get(fk) != a['clip_sha256'] or sh.get(sk) != b['clip_sha256']: return 'time proof not bound to these clip shas'
    if t.get('raw_source_sha256') != a['raw_source_sha256']: return 'time proof raw sha differs'
    tk = {}
    for s_ in ('a', 'b'):                                                                              # session 5 pair_timeproof_v3: exact integer ticks of the raw time base
        v = [t.get('%s_%s' % (f_, s_)) for f_ in ('start_tick', 'end_tick', 'last_dur_ticks')]
        if all(type(x) is int for x in v): tk[t.get('key_' + s_)] = v
    if len(tk) == 2:
        (s1, e1, d1), (s2, e2, d2) = sorted(tk.values())
        if not (e1 + d1 <= s2): return 'time proof ticks overlap (end_tick + last frame duration > next start_tick)'
    else: return 'time proof without integer ticks (v3 required)'
    e = P['ev'].get(fk) or {}
    if e.get('seg2_eligible_component') is not True: return 'event not eligible for a second segment'
    return None


CLOSE_DIR = 'runs/mix21/close'
TERMINAL_STATES = frozenset(('delivered', 'completed', 'superseded', 'withdrawn', 'rejected', 'excluded', 'not_admitted', 'terminal', 'held_final'))


def close_state():
    """user 2026-12-21 16:49 PST: the supplement screen is CLOSED only by the newest runs/mix21/close/SUPPLY_CLOSE_v<N>.json that has its
    .sha256 marker (written last by close_merge), is sealed, lists every owner's terminal-state rows (state in TERMINAL_STATES; in flight /
    waiting / queued / error never count) with their files unchanged since sealing, and is bound to the CURRENT newest EVENT_ID graph,
    newest PIQ_CLEAR and QC selection, with the strict WISA N it saw. -> (manifest, None) or (None, why)"""
    import re as _re
    d = os.path.join(DW, CLOSE_DIR); best = None
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        m = _re.match(r'^SUPPLY_CLOSE_v(\d+)\.json$', f)
        if m and os.path.exists(os.path.join(d, f + '.sha256')) and (best is None or int(m.group(1)) > best[0]): best = (int(m.group(1)), os.path.join(d, f))
    if not best: return None, 'no sealed SUPPLY_CLOSE'
    p = best[1]
    if (open(p + '.sha256').read().split() or [''])[0] != sha(p): return None, 'close marker sha differs'
    M = json.load(open(p))
    if M.get('sealed') is not True: return None, 'close not sealed'
    if not M.get('items'): return None, 'close lists no terminal-state rows'
    for it in M['items']:
        if it.get('state') not in TERMINAL_STATES: return None, 'non-terminal row %r (%s)' % (it.get('row'), it.get('state'))
        fp = os.path.join(DW, it.get('file') or '')
        if not os.path.isfile(fp) or sha(fp) != it.get('sha256'): return None, 'terminal-state file changed or missing: %s' % it.get('file')
    ev = pair_file('event_ids')
    if not ev or M.get('event_ids') != [ev, sha(os.path.join(DW, ev))]: return None, 'graph is not the newest EVENT_ID'
    pc = piq_clear_current()
    if not pc or M.get('piq_clear') != [os.path.relpath(pc[0], DW), sha(pc[0])]: return None, 'PIQ_CLEAR is not the newest'
    cur = os.environ.get('MIX21_QC_SELECT') or ''
    if M.get('qc_select') != cur:                                                                       # select_final (F0 copy) or another name: accepted only with byte-identical tables
        qf = M.get('qc_select_sha256') or {}
        if not qf or any(not os.path.isfile(os.path.join(DW, cur, f)) or sha(os.path.join(DW, cur, f)) != h for f, h in qf.items()): return None, 'QC selection differs (%s vs sealed %s; tables not byte-identical)' % (cur, M.get('qc_select'))
    if type(M.get('wisa_strict_n')) is not int or not 0 < M['wisa_strict_n'] < NEED: return None, 'bad wisa_strict_n'
    return dict(M, _path=os.path.relpath(p, DW)), None


def need_for(d, close=None):
    """rows required per domain: 5,000; WISA after a valid close: the close's bound strict N (all qualified WISA)"""
    return min(NEED, close['wisa_strict_n']) if (d == 'wisa' and close) else NEED


def close_ids_match(c, ids):
    """the close's sealed full strict id list == ids (sorted, one per line)"""
    return hashlib.sha256(('\n'.join(sorted(ids)) + '\n').encode()).hexdigest() == (c.get('strict_ids') or [None, None])[1]


def f0_ready(n, ids=None):
    """F0 / stage 1 / gate trigger on STRICT counts n = {nv, wisa}: NV must have 5,000; WISA 5,000, or (user 16:49 PST) a valid close bound to
    exactly the current strict N AND (when ids are given) exactly the sealed full strict id list. Never from an intermediate list. -> (yes, why)"""
    if n.get('nv', 0) < NEED: return False, 'nv strict %d < %d' % (n.get('nv', 0), NEED)
    if n.get('wisa', 0) >= NEED: return True, 'wisa strict %d >= %d' % (n['wisa'], NEED)
    c, why = close_state()
    if not c: return False, 'wisa strict %d < %d and no valid close (%s)' % (n.get('wisa', 0), NEED, why)
    if c['wisa_strict_n'] != n.get('wisa'): return False, 'close binds N=%d but strict WISA is now %d' % (c['wisa_strict_n'], n.get('wisa', 0))
    if ids is not None and not close_ids_match(c, ids): return False, 'strict id list differs from the sealed CLOSE_STRICT_IDS (re-seal needed)'
    return True, 'closed supplement (%s): all strict WISA N=%d' % (c['_path'], c['wisa_strict_n'])


def final_admissible(rows, P=None):
    """the freeze conditions applied to candidate rows BEFORE any count that can write select_final or a gate (user 2026-12-21: select_final only
    when every final condition passes under the same live screening, so reaching a row count never stops the supply early). WISA: a WINDOWS row
    bound by clip sha; a camera decision use / reserve whose row carries this clip sha; an overlay_text_logo suspect needs a session 11 full-clip
    PASS bound to the clip sha. NV: unchanged. -> rows kept"""
    P = P or pair_inputs(); CS = camera_state(); CH = camera_sha(); sus = overlay_suspects(); ovr, _ = overlay_results(); out = []
    for r in rows:
        if r['domain'] == 'wisa':
            k = r.get('_key'); w = P['win'].get(k) or {}
            if k not in P['ev']: continue                                                              # user 2026-12-21: a WISA row must be in the NEWEST graph; old _comp never admits
            if not w.get('clip_sha256') or w['clip_sha256'] != r.get('clip_sha256'): continue
            if camera_ok_for(k, r.get('clip_sha256'), CS, CH) not in ('use', 'reserve') or CH.get(k) != r.get('clip_sha256'): continue
            if r['id'] in sus and ovr.get(r['id']) != ('pass', r.get('clip_sha256')): continue
        out.append(r)
    return out


def newest_event_id(r, P):
    """the row's event in the NEWEST EVENT_ID graph (all counts / picks / pairs / FM1K / sampler / close use this one graph)"""
    return (P['ev'].get(r.get('_key') or r.get('key')) or {}).get('event_id') or r.get('event_id') or r.get('_comp') or r.get('source_id')


def newest_event_dedup(rows, P):
    """user 2026-12-21: one single per event of the NEWEST graph (H8c merged events after the H8 one-per-component pick: 5 events held two
    selected singles). Keeps the best qualified representative: camera use (bound to the clip sha) > reserve > other, then a fixed hash of the
    id; never drops a whole source without reason (only the extra singles of a merged event). NV unchanged. -> (rows, [(dropped id, event, kept id)])"""
    import collections as _c
    CS, CH = camera_state(), camera_sha(); rk = {'use': 0, 'reserve': 1}; by = _c.defaultdict(list)
    for r in rows:
        if r['domain'] == 'wisa': by[newest_event_id(r, P)].append(r)
    keep, dropped = set(), []
    for e, v in by.items():
        k_ = lambda r: (rk.get(CS.get(r.get('_key')), 2) if CH.get(r.get('_key')) == r.get('clip_sha256') else 2, hashlib.sha256(('mix21/ev_rep|' + r['id']).encode()).hexdigest())
        b = min(v, key=k_); keep.add(b['id']); dropped += [(r['id'], e, b['id']) for r in v if r is not b]
    return [r for r in rows if r['domain'] != 'wisa' or r['id'] in keep], dropped


def event_problems(W, P):
    """every newest-graph event of the whitelist holds exactly one single, or exactly one first + second pair of mates -> [problems]"""
    import collections as _c
    by = _c.defaultdict(list)
    for r in W:
        if r.get('domain') == 'wisa': by[newest_event_id(r, P)].append(r)
    out = []
    for e, v in by.items():
        roles = sorted(r.get('pair_role') or 'single' for r in v)
        if roles == ['single']: continue
        if roles == ['first', 'second'] and v[0].get('pair_mate') == v[1]['id'] and v[1].get('pair_mate') == v[0]['id']: continue
        out.append((e, [r['id'] for r in v], roles))
    return out


FM1K_PAIR_CONVERTED = ('pair_role', 'pair_mate', 'fm1k_from_pair')


def fm1k_select(W):
    """FM1K (unchanged policy): per domain one clip per event (a pair event offers ONE of its clips, hash-chosen), stratified pick of 500. A pair
    member taken into FM1K becomes pair_role 'single', pair_mate None, fm1k_from_pair True -- the ONLY allowed difference from its whitelist row"""
    import collections as _c
    def _one_per_event(rs):                                                                         # user 2026-12-21: 500 different events, one clip each
        by = _c.defaultdict(list)
        for x in rs: by[x.get('event_id') or x['source_id']].append(x)
        return [min(v, key=lambda x: hashlib.sha256(('mix21/fm1k_pair|' + x['id']).encode()).hexdigest()) for v in by.values()]
    return [dict(r, pair_role='single', pair_mate=None, fm1k_from_pair=True) if r.get('pair_role') in ('first', 'second') else r
            for d in ('nv', 'wisa') for r in pick(_one_per_event([x for x in W if x['domain'] == d]), NFM1K, salt='mix21/fm1k_v1')]


def fm1k_row_problem(r, w):
    """FM1K row r vs its whitelist row w -> None or why. Identical, except (exactly) a pair member converted by fm1k_select: w.pair_role in
    {first, second}, r.pair_role == 'single', r.pair_mate is None, r.fm1k_from_pair is True; every other field (source, clip, sha, text, ...) equal"""
    if w is None: return 'not in the whitelist'
    if r.get('fm1k_from_pair') is True:
        if w.get('pair_role') not in ('first', 'second'): return 'fm1k_from_pair on a whitelist row that is not a pair member'
        if r.get('pair_role') != 'single' or r.get('pair_mate') is not None: return 'converted pair member must be single with no mate'
        if 'fm1k_from_pair' in w: return 'whitelist row carries fm1k_from_pair'
        a = {k: v for k, v in r.items() if k not in FM1K_PAIR_CONVERTED}; b = {k: v for k, v in w.items() if k not in FM1K_PAIR_CONVERTED}
        return None if a == b else 'fields differ beyond the pair conversion: %s' % sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))[:6]
    if 'fm1k_from_pair' in r and r['fm1k_from_pair'] is not False: return 'fm1k_from_pair must be True or absent / False'
    rr = {k: v for k, v in r.items() if not (k == 'fm1k_from_pair' and v is False)}
    return None if rr == w else 'row differs from the whitelist row: %s' % sorted(k for k in set(rr) | set(w) if rr.get(k) != w.get(k))[:6]


def select_rows(eff_el, rep, need=None, salt='mix21/whitelist_v1', final=False):
    """THE whitelist selection (build, F0, counts): per domain the stratified singleton pick; for WISA, only when the singletons are fewer than
    NEED, second segments of selected events (a legal pair with the selected clip, or both windows of a PAIR_SUPERSEDE replacing it). Returns
    (rows with pair fields, stats, proofs)."""
    need = need or NEED; P = pair_inputs(); out, proofs = [], []
    stats = dict(files=P['files'], final=final)
    if final:                                                                                          # F0 / build: only rows that pass every freeze condition count
        eff_el = final_admissible(eff_el, P); rep = dict(rep, pair_candidates=final_admissible(rep.get('pair_candidates', []), P))
    eff_el, _evd = newest_event_dedup(eff_el, P); stats['newest_event_dedup'] = dict(dropped=len(_evd), examples=_evd[:10])   # one single per NEWEST-graph event
    for d in ('nv', 'wisa'):
        singles = pick([x for x in eff_el if x['domain'] == d], need, salt)
        if d == 'nv' or len(singles) >= need:
            out += [_annot(r, r.get('_key'), P) for r in singles]; stats[d] = dict(singles=len(singles), pairs=0, replaced=0, events=len(singles), clips=len(singles)); continue
        first = {r.get('_comp'): r for r in singles if r.get('_comp')}
        cands = collections.defaultdict(list)
        for c in rep.get('pair_candidates', []):
            if c.get('_comp') in first: cands[c['_comp']].append(c)
        sel = {r['id']: _annot(r, r['_key'], P) for r in singles}; npairs = nrep = 0; refused = collections.Counter()
        for comp in sorted(cands, key=lambda c: hashlib.sha256((salt + '|pair|' + str(c)).encode()).hexdigest()):
            if len(singles) + npairs >= need: break
            f = first[comp]; cs = {c['_key']: c for c in cands[comp]}; done = False
            su = P['sup'].get(f['_key'])
            if su and len(su.get('new_keys') or []) == 2 and all(k in cs for k in su['new_keys']):
                A, B = cs[su['new_keys'][0]], cs[su['new_keys'][1]]
                if all((P['win'].get(k) or {}).get('parent_key') == f['_key'] for k in su['new_keys']):
                    why = legal_pair(A, B, P)
                    if not why:
                        del sel[f['id']]; sel[A['id']] = _annot(A, A['_key'], P, 'first', B['id']); sel[B['id']] = _annot(B, B['_key'], P, 'second', A['id'])
                        proofs.append(dict(kind='replacement', replaced=f['_key'], first=A['_key'], second=B['_key'])); npairs += 1; nrep += 1; done = True
                    else: refused['replacement:' + why.split(' (')[0]] += 1
            if done: continue
            for k in sorted(cs):
                c = cs[k]
                if (P['win'].get(k) or {}).get('parent_key') != f['_key']: continue
                why = legal_pair(f, c, P)
                if why: refused[why.split(' for ')[0]] += 1; continue
                sel[f['id']] = _annot(f, f['_key'], P, 'first', c['id']); sel[c['id']] = _annot(c, k, P, 'second', f['id'])
                proofs.append(dict(kind='pair', first=f['_key'], second=k)); npairs += 1; break
        rows = list(sel.values()); out += rows
        stats[d] = dict(singles=len(singles) - npairs, pairs=npairs, replaced=nrep, events=len(singles), clips=len(rows), pair_refusals=dict(refused))
    for p in proofs:                                                                                     # full proof rows (both windows, gap)
        a, b = P['win'][p['first']], P['win'][p['second']]; lo, hi = sorted((a, b), key=lambda w: w['start_frame'])
        p.update(event_id=(P['ev'].get(p['first']) or {}).get('event_id'), raw_source_sha256=a.get('raw_source_sha256'),
                 windows={p['first']: {k: a.get(k) for k in ('start_frame', 'end_frame', 'start_pts', 'end_pts', 'stride', 'clip_sha256')},
                          p['second']: {k: b.get(k) for k in ('start_frame', 'end_frame', 'start_pts', 'end_pts', 'stride', 'clip_sha256')}},
                 gap_frames=hi['start_frame'] - lo['end_frame'] - 1, gap_s=round(hi['start_pts'] - lo['end_pts'], 6),
                 timeproof=P['tp'].get(frozenset((p['first'], p['second']))))
    return out, stats, proofs


def pick(rows, n, salt='mix21/whitelist_v1'):
    if len(rows) <= n: return list(rows)
    key = lambda r: hashlib.sha256((salt + '|' + r['id']).encode()).hexdigest()
    st = collections.defaultdict(list)
    for r in rows: st['%s|%.3f/s%d' % (r.get('label') or r.get('scene') or '-', r['clip_fps'], r['stride'])].append(r)
    quota = {k: n * len(v) / len(rows) for k, v in st.items()}; base = {k: int(q) for k, q in quota.items()}; rest = n - sum(base.values())
    for k in sorted(quota, key=lambda k: (-(quota[k] - base[k]), k))[:rest]: base[k] += 1
    out = []
    for k in sorted(st): out += sorted(st[k], key=lambda r: (bool(r.get('_camera_reserve')), key(r)))[:base[k]]   # camera reserve rows only after every other row
    return out


def heldout_files():
    fs = [SPLIT + f for f in ('val_runs.txt', 'test_runs.txt', 'ho1_runs.txt')] + [WL64] + sorted(glob.glob(R + '/expand_nv/*/heldout_new_runs.txt'))
    return fs + [DW + '/data/wisa/nat/%s/wisa_set.jsonl' % b for b in 'abcd']


def effective(led_path=None, ex_path=None, tx_path=None):
    """effective ledger. HARD EXCLUSIONS ARE A UNION: an id is excluded while ANY of its exclusion records is active. A record is cancelled only by
    a LEDGER_RESTORE_v1 row that names exactly that record, whose record reason is text-only (restore.restorable), whose batch equals the ledger row's, which
    carries a blind-verdict sha, a per-row review sha with verdict 'pass', and whose new prompt sha + repair delivery equal the id's LAST text
    record (LEDGER_TEXT_v2). Anything else keeps the id excluded."""
    import collections, restore as RST
    led_path = led_path or R + '/ledger/LEDGER_v1.jsonl'; ex_path = ex_path or R + '/ledger/LEDGER_EXCLUDE.jsonl'; tx_path = tx_path or R + '/ledger/LEDGER_TEXT_v2.jsonl'
    VNPZ, VWL = RST.void_sets(os.path.dirname(led_path))                                             # voided applications (LEDGER_VOID_v1): their rows are ignored
    led = [r for r in (json.loads(l) for l in open(led_path) if l.strip()) if not RST.is_void_row(r, VNPZ)]; ledd = {r['id']: r for r in led}
    exl = collections.defaultdict(list)
    if os.path.exists(ex_path):
        for l in open(ex_path):
            if l.strip():
                x = json.loads(l)
                if not RST.is_void_ex(x, VWL): exl[x['id']].append(x)
    rs_path = os.path.join(os.path.dirname(ex_path), 'LEDGER_RESTORE_v1.jsonl'); rsl = collections.defaultdict(list)
    if os.path.exists(rs_path):
        for l in open(rs_path):
            if l.strip(): x = json.loads(l); rsl[x['id']].append(x)
    up = {}
    if os.path.exists(tx_path):
        for l in open(tx_path):
            if l.strip():
                x = json.loads(l)
                if not RST.is_void_row(x, VNPZ): up[x['id']] = x                                          # the last non-void record per id wins
    rl_path = os.path.join(os.path.dirname(ex_path), 'LEDGER_RELEASE_v1.jsonl'); rll = collections.defaultdict(list)
    if os.path.exists(rl_path):
        for l in open(rl_path):
            if l.strip(): x = json.loads(l); rll[x['id']].append(x)
    relids = _released_ids()
    def cancelled(i, x):
        if releasable(x.get('reason', '')) and i in relids:                                         # a pinned real-frame release names exactly this isolation record
            return any(r.get('released_exclusion') == x and (r.get('release_list'), r.get('release_sha256')) in relids[i] for r in rll.get(i, []))
        if not RST.restorable(x.get('reason', '')) or i not in ledd: return False                     # text-only exclusions only
        t = up.get(i) or {}
        for r in rsl.get(i, []):
            if r.get('restored_exclusion') == x and r.get('batch') == ledd[i]['batch'] and r.get('verdict_sha256') and r.get('row_review_sha256') and \
               (r.get('row_review') or {}).get('verdict') == 'pass' and r.get('new_prompt_sha256') and t.get('prompt_sha256') == r['new_prompt_sha256'] and \
               t.get('caption_delivery') == r.get('repair_delivery'):
                return True
        return False
    excl = {i for i, xs in exl.items() if any(not cancelled(i, x) for x in xs)}
    excl |= reject_hard_ids() & {r['id'] for r in led}                                               # independent hard rejection lists: no restore / release / QC version lifts them
    eff = [dict(r, **{k: up[r['id']][k] for k in ('text_ref', 'text_sha256', 'prompt_sha256', 'n_text_tokens', 'caption_delivery', 'caption_row_sha256') if k in up[r['id']]})
           if r['id'] in up else r for r in led if r['id'] not in excl]
    return led, eff, excl, up


def piq_clear_current():
    """[path] of the newest runs/mix21_eval/piqx/PIQ_CLEAR_v<N>.jsonl (only the newest version counts; older ones are revoked by it); [] if none"""
    import glob as _g, re as _re
    vs = [(int(_re.search(r'_v(\d+)\.jsonl$', p).group(1)), p) for p in _g.glob(DW + '/runs/mix21_eval/piqx/PIQ_CLEAR_v*.jsonl') if _re.search(r'_v(\d+)\.jsonl$', p)]
    return [max(vs)[1]] if vs else []


def reject_hard_ids():
    """runs/mix21/exclusions/REJECT_HARD_v*.jsonl (write-once versions; user 2026-12-21): ids of keys rejected independently of any QC rule
    version (held-out same occasion / doubt, same-recording dedup). Each row's id must equal m21_<domain>_<sha256(key)[:12]>, else refused."""
    import glob as _g
    out = set()
    for p in sorted(_g.glob(os.path.join(DW, 'runs/mix21/exclusions/REJECT_HARD_v*.jsonl'))):
        for l in open(p):
            if not l.strip(): continue
            x = json.loads(l); dom = x['id'].split('_')[1]
            if x['id'] != 'm21_%s_%s' % (dom, hashlib.sha256(x['key'].encode()).hexdigest()[:12]): raise SystemExit('REJECT_HARD id does not match its key: %s' % x['id'])
            out.add(x['id'])
    return out


RELEASE_LISTS = {'runs/mix21/expand_wisa/realframe_final_r3_1743740/release_list_v1.jsonl': 'd318369599efb952d8fd03e3e79a3b40e13f972e7d5e3ee92fb7792c7f248506',
                 'runs/mix21/expand_wisa/visual_review_1743952/handover/visual_release_v1.jsonl': 'b0329e779e959f38d023b175f74aadc77d2de08b7b2e45fa6384d90d939ed0b5'}
RELEASE_VERDICTS = ('release', 'different scene')


def releasable(reason):
    """isolation records (pending a real-frame check) that a pinned release list may cancel; nothing else"""
    import ast
    if reason.startswith(('histconf_isolated:', 'old_audit_isolated:', 'isolate_add_v1b:', 'pending_visual_review:')): return True
    if reason.startswith('not accepted in select_') and ': ' in reason:
        try: return ast.literal_eval(reason.split(': ', 1)[1]) == ['isolated_pending_reverify']
        except Exception: return False
    return False


def _released_ids():
    out = {}
    for rel, h in RELEASE_LISTS.items():
        p = os.path.join(DW, rel)
        if os.path.exists(p) and sha(p) == h:
            for l in open(p):
                if l.strip():
                    x = json.loads(l)
                    if x.get('verdict') in RELEASE_VERDICTS: out.setdefault(x['id'], []).append((rel, h))
    return out


def verdict_v3(batch, delivery, _cache={}):
    """the delivery's blind verdict if it is criterion v3 (eligible-pool sample size, blind_c1_v2), allowing, and bound to the delivery's CURRENT
    ROW_REVIEW sha; else None (user: unsupplemented / old-criterion verdicts never count, even after an application)"""
    import hashlib
    k = (batch, delivery)
    if k not in _cache:
        v = None; vp = os.path.join(DW, 'runs/mix21/review_blind/%s__%s/VERDICT.json' % k); rp = os.path.join(DW, 'runs/mix21/caption_io/%s/%s/ROW_REVIEW.jsonl' % k)
        if os.path.exists(vp) and os.path.exists(rp):
            x = json.load(open(vp))
            if str(x.get('criterion', '')).startswith('v3') and x.get('restore_allowed') is True and not x.get('forbidden') and x.get('rowreview_sha256') == hashlib.sha256(open(rp, 'rb').read()).hexdigest(): v = x
        _cache[k] = v
    return _cache[k]


def usable(eff):
    """rows whose current text is the required caption version (user: soundscape N/A for every row; c1 full check + per-row review) AND whose
    delivery has an allowing criterion-v3 blind verdict that does not list the row as a clear error"""
    req = os.environ.get('MIX21_REQUIRED_CAPTION', 'annot_s2_c1'); out = []
    for x in eff:
        d = str(x.get('caption_delivery') or '')
        if not d.startswith(req): continue                                                             # c1 and its re-attempts (annot_s2_c1r<k>)
        v = verdict_v3(x.get('batch'), d)
        if v and x['id'] not in set(v.get('clear_error_ids', [])) and not text_blocked(x['id'], x.get('batch'), d): out.append(x)
    return out


def text_blocks(_c={}):
    """all text-level blocks, read fresh per process: TEXT_EXCLUDE_c1* body / prompt shas, QUARANTINE exact row shas, and the replacements of
    revoked provenance mappings (user 2026-12-21: full-history rescan of every stored row, not only new appends)"""
    if 'b' in _c: return _c['b']
    import glob as _g
    Q = os.path.join(DW, 'runs/mix21/annot/quarantine'); bodies, prompts, rows, revoked_rep = set(), set(), set(), set()
    for p in sorted(_g.glob(Q + '/TEXT_EXCLUDE_c1*.jsonl')):
        for l in open(p):
            if l.strip():
                y = json.loads(l)
                if y.get('body_sha256'): bodies.add(y['body_sha256'])
                if y.get('prompt_sha256'): prompts.add(y['prompt_sha256'])
    for p in sorted(_g.glob(Q + '/QUARANTINE_*.jsonl')):
        for l in open(p):
            if l.strip():
                y = json.loads(l)
                for k in ('delivered_row_sha256', 'old_row_sha256'):
                    if y.get(k): rows.add(y[k])
    pp = Q + '/TEXT_PROVENANCE_c1.jsonl'
    if os.path.exists(pp):
        ents = [json.loads(l) for l in open(pp) if l.strip()]; rv = {e.get('revokes_entry_sha256') for e in ents if e.get('record') == 'revocation'}
        for e in ents:
            if e.get('entry_sha256') in rv:
                rp = e.get('replacement') or {}; revoked_rep.add((rp.get('body_sha256'), rp.get('prompt_sha256')))
    # user 2026-12-21: a body judged a clear error by a blind v3 verdict never counts again (only a different, independently written and
    # re-reviewed body can); read from every VERDICT_*_v3.json and the delivery it rated
    import hashlib as _hh
    for vp in sorted(_g.glob(os.path.join(DW, 'runs/mix21/review_blind/*/VERDICT_*_v3.json'))):
        v = json.load(open(vp)); ids = set(v.get('clear_error_ids') or [])
        ap = os.path.join(DW, 'runs/mix21/caption_io/%s/%s/annotations.jsonl' % (v.get('batch'), v.get('annot')))
        if not ids or not os.path.exists(ap): continue
        for l in open(ap):
            if l.strip():
                y = json.loads(l)
                if y.get('id') in ids and y.get('body'):
                    bodies |= {_hh.sha256(y['body'].encode()).hexdigest(), _hh.sha256(y['body'].strip().encode()).hexdigest()}
    _c['b'] = (bodies, prompts, rows, revoked_rep); return _c['b']


QFLAGS_C1 = ('watermark_or_logo', 'subtitle_or_overlay_text', 'letterbox_or_border', 'collage_or_split_screen', 'screen_ui_or_recording', 'cut_within_prefix')


def c1_quality_rejected_ids(_c={}):
    """ids whose video any c1 delivery rejected for QUALITY (repair.decision quality_rejected or a quality flag: watermark / overlay text /
    border / split screen / UI / cut): a video-level rejection, never rewritable (user 2026-12-21)"""
    if 'q' in _c: return _c['q']
    import glob as _g
    out = {}
    for ap in _g.glob(os.path.join(DW, 'runs/mix21/caption_io/pool_b*/annot_s2_c1*/annotations.jsonl')):
        for l in open(ap):
            if not l.strip(): continue
            y = json.loads(l); q = y.get('quality') or {}
            why = 'quality_rejected' if (y.get('repair') or {}).get('decision') == 'quality_rejected' else next((f for f in QFLAGS_C1 if q.get(f)), None)
            if why: out.setdefault(y['id'], why)
    _c['q'] = out; return out


def text_blocked(i, batch, delivery, _ann={}):
    """True if the row's CURRENT delivered text (caption_io/<batch>/<delivery>/annotations.jsonl) is blocked by text_blocks()"""
    import hashlib as _h
    k = (batch, delivery)
    if k not in _ann:
        p = os.path.join(DW, 'runs/mix21/caption_io/%s/%s/annotations.jsonl' % k)
        _ann[k] = {json.loads(l)['id']: json.loads(l) for l in open(p) if l.strip()} if os.path.exists(p) else {}
    r = _ann[k].get(i)
    if r is None: return True                                                                         # no delivered text found: fail closed
    import mix21_text as _MT
    body = r.get('body') or ''; bs = {_h.sha256(body.encode()).hexdigest(), _h.sha256(body.strip().encode()).hexdigest()}
    ps = _h.sha256(_MT.assemble_t2va(r.get('style'), r.get('body'), r.get('soundscape')).encode()).hexdigest()
    rs = _h.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()
    bodies, prompts, rows, rev = text_blocks()
    return bool(bs & bodies) or ps in prompts or rs in rows or any(b in bs and p == ps for b, p in rev)


def inputs_digest(code_files=None):
    """the gate tag: a digest of every input of the acceptance (ledger, exclusions, text upgrades, heldout lists, code)"""
    parts = {}
    qs = os.environ.get('MIX21_QC_SELECT')
    qsf = [os.path.join(DW, qs, f) for f in ('accepted_nv.jsonl', 'accepted_wisa.jsonl', 'decisions.jsonl')] if qs else []
    import glob as _g
    extra = sorted(_g.glob(R + '/exclusions/REJECT_HARD_v*.jsonl')) + sorted(_g.glob(R + '/exclusions/REJECT_SOURCE_*.jsonl')) + [R + '/ledger/LEDGER_VOID_v1.jsonl', R + '/qc_v1/select_final/SELECT_FINAL.json'] + sorted(_g.glob(R + '/annot/quarantine/*.json*')) \
        + sorted(os.path.realpath(p) for p in _g.glob(R + '/review_blind/*/VERDICT.json')) + piq_clear_current() + [os.path.join(DW, p) for p, _ in camera_decision_files()] + [os.path.join(DW, p) for p in (pair_file(k) for k in PAIR_GLOBS) if p] + ([hold_review_sources()[1]] if hold_review_sources()[1] else []) + seg2_auth_files() + overlay_results()[1] + [os.path.join(DW, CAMERA_FILES['zr'][0])]   # camera lists (glob) bound into the gate tag; v5 audit: void, verdicts, quarantine; PIQ: the newest PIQ_CLEAR version only (session 4: never the union)
    for p in [R + '/ledger/LEDGER_v1.jsonl', R + '/ledger/LEDGER_EXCLUDE.jsonl', R + '/ledger/LEDGER_TEXT_v2.jsonl', R + '/ledger/LEDGER_RESTORE_v1.jsonl', R + '/ledger/LEDGER_RELEASE_v1.jsonl'] + heldout_files() + qsf + extra:
        parts[os.path.relpath(p, DW)] = sha(p) if os.path.exists(p) else None
    for c in (code_files or TRAIN_CODE):                                                            # arm code is pinned per arm at its own first submission
        p = os.path.join(DW, c); parts[c] = sha(p) if os.path.exists(p) else None
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(), parts


def row_files(r):
    """every file a ledger row maps to, relative to runs/mix21"""
    fs = [r['text_ref'].split('#')[0], r['state_ref'].split('#')[0]]; lp = r['latent_ref'].split('#')[0]
    if lp.endswith('.ids.json'): b = lp[:-len('.ids.json')]; fs += [lp, b + '.prefix.npy', b + '.future.npy']
    else: fs.append(lp)
    return fs


EVENT_AUTH_FILES = [('runs/mix21/expand_wisa/evt_a1_001/EVENT_TRAIN_ELIGIBLE_v2_evt_a1_001.jsonl', 'f7b66218bdcfb477a58ee10eec6b454648f90c7f0708973e11cda0eb82a35222'),
                    ('runs/mix21/expand_wisa/evt_ev_001/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_001.jsonl', 'a7c1e18cf97a47275d587e09c6f3670e78f57d1c80ab8e92167fe42c1c7d924f'),
                    ('runs/mix21/expand_wisa/evt_a1_002/EVENT_TRAIN_ELIGIBLE_v2_evt_a1_002.jsonl', '2fd547476e1f690a86394c556b08d3d2b995e2b1aa36b2ce26a46eea13ddcf0d'),
                    ('runs/mix21/expand_wisa/evt_ev_002/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_002.jsonl', 'e7a1c7c05f008b6fec16a09de0e41d160066feb27161f8d141a95ad18300e081'),
                    # evt_rw3_001 / evt_ev_003 / evt_ev_004 lacked contract fields; superseded by evt_rw3_002 / evt_ev_005 / evt_ev_006 (withdrawn; REJECT_HARD_v17)
                    ('runs/mix21/expand_wisa/evt_rw3_002/EVENT_TRAIN_ELIGIBLE_v2_evt_rw3_002.jsonl', '01712cdf4399d1781c127e6c7310a49629f16508138925ecbbcde19f82190689'),
                    ('runs/mix21/expand_wisa/evt_a1_003/EVENT_TRAIN_ELIGIBLE_v2_evt_a1_003.jsonl', '66f64fc9c9281a48df3ab1d375f5ad8c65def7f0d48f70dc2137b822b262fe13'),
                    ('runs/mix21/expand_wisa/evt_ev_005/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_005.jsonl', '864199954c24a2b3d8911c7994bdfab648c7a79a1f1bbd3a8a2d60d9ffaf09ea'),
                    ('runs/mix21/expand_wisa/evt_ev_006/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_006.jsonl', '5105c435fa71e208c994c1809c4f4818176a288461d66261464b9bf90aec7816'),
                    ('runs/mix21/expand_wisa/evt_a1_004/EVENT_TRAIN_ELIGIBLE_v2_evt_a1_004.jsonl', '118fe5d1472b73a814432a87f21966306636f1f204e87b8ec5a8d0732bd3023b'),
                    ('runs/mix21/expand_wisa/evt_ev_007/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_007.jsonl', '48b3f59a8c22848d9c23d94bf63acc6e1953be2520dc9532715906296c7df803'),
                    ('runs/mix21/expand_wisa/evt_ev_008/EVENT_TRAIN_ELIGIBLE_v2_evt_ev_008.jsonl', '817d5b28f3151a9f019058e6e5c76af57373aacce3b257cfa904eda918b301d6')]   # session 5 OCR pilot (job 1751547)   # withdrawals: REJECT_HARD_v8+
# Session 4's PIQ pre-registry hold (2026-12-21): every row (REVIEW / UNKNOWN / CONFIRMED / GROUP_MEMBER) is blocked until a NEW pinned file from
# REGISTRY_piqx_v2 replaces it in a new release (never row by row). Matching: ledger id, QC key, orig_key, clip path, source path, content sha256.
PIQ_HOLD_FILES = []   # HOLD_PRE_v2b (3dd1ef42...) superseded by session 4's final v2 set below (REGISTRY v2 resolves the hold; never row by row)
PIQ_V2 = dict(clear=('runs/mix21_eval/piqx/PIQ_CLEAR_v12.jsonl', 'b986c15173b14b3e25795c7cf3838f25884bfdba8f3f30bf0a342b2753187330'),   # session 4 FINAL (TERMINAL_s4 a378ee5b; list_v15 1759530: 0 new rows)   # session 4 v10 (job 1753854: v9 + batches 11-12 + residual raws); v9 900c0b6b        # session 4 v9 (job 1753330: v8 + 1,262 seg2 windows of batches 6-9); v8 6eddb271        # session 4 v8 (job 1752704: v7 + 606 seg2 windows); v7 8d93054c        # session 4 v7 (job 1752366: v6 + ev027-039 + 109 seg2 windows; none removed); v6 cdca3411        # session 4 v6 (regroup 1751782: rewin parts / seg2 keys -> source groups; same CLEAR set); v5 80f7d426        # session 4 v5 final (job 1751033: v4 + 500 ev025/ev026 CLEAR, none revoked); v4 a1f34dd1        # session 4 v4 final (job 1750381; list v6); v3 1a7738b3
              isolated=('runs/mix21_eval/piqx/ISOLATED_GROUPS_v12.jsonl', '2e8d4e283a45f070186f478e533d1948b21c6e606ecf74470cca100abfb9bd96'))   # v5 = v4 content   # (name kept: the current PIQ pin set)
PIQ_HOOK_PIN = ('srcfield/handoff/mix21_eval/piqx_rel_v13/PIN_piqx_hook_v13.json', '7073649c61a7df7ceccd5b122c5666d1d6072c9588d3f0f1653a0a495000c21b')   # hook v10 (PIQ v9; test 1753333)   # hook v9 (PIQ v8; test 1752707)   # hook v8 (PIQ v7; test 1752370)   # hook v7 (PIQ v6; test 1751788)   # hook v6 (PIQ v5 tables; test 1751043); v5 was d9fda0fa   # freeze: hook v4 on the WHITELIST


def piq_v2():
    """-> (clear {normpath: sha256}, isolated typed identifiers). Newest complete PIQ_CLEAR only (no union with v1); a row trains only on a CLEAR
    path, with no isolated-group identifier, and with its clip sha (when the row carries one) equal to the CLEAR sha. Fail closed."""
    for p, h in PIQ_V2.values():
        q = os.path.join(DW, p)
        if not os.path.isfile(q) or hashlib.sha256(open(q, 'rb').read()).hexdigest() != h: raise SystemExit('PIQ v2 file missing / changed: %s' % p)
    clear = {}
    for l in open(os.path.join(DW, PIQ_V2['clear'][0])):
        if l.strip():
            x = json.loads(l)
            if x.get('verdict') != 'CLEAR' or not x.get('sha256') or not x.get('clip'): raise SystemExit('PIQ_CLEAR row not CLEAR / without sha: %s' % l[:100])
            clear[os.path.normpath(x['clip'])] = x['sha256']
    iso = set()
    for l in open(os.path.join(DW, PIQ_V2['isolated'][0])):
        if l.strip():
            g = json.loads(l)
            for m in g['members']:
                iso |= _ids(('path', os.path.normpath(m['clip']) if m.get('clip') else None), ('sha', m.get('sha256'))) | _folder_alias(m.get('clip') or '')
                for k in m.get('keys') or []: iso |= _ids(('key', k))
                for i in m.get('ids') or []: iso |= _ids(('id', i))
    if not clear or any(v[1] in ('', None) for v in iso): raise SystemExit('PIQ v2 empty or with an empty identifier')
    return clear, iso
# v2b (session 4, job 1748266): same 146 rows as HOLD_PRE_v2 (record kept), no null / empty values, match_on = the row's non-empty identifiers.
# Bug fixed 2026-12-21 (user, PIPELINE.log 10:31:34 F0 0/0): v2's 46 null sha256 put None into the sha set and every row without a hand-over index
# entry matched on s[1] = None. Rule now: identifiers are typed (kind, value) pairs built ONLY from non-empty strings on both sides; an absent field
# never matches.


def _ids(*kv):
    return {(k, v) for k, v in kv if isinstance(v, str) and v.strip() and v.strip().lower() not in ('none', 'null')}


def _folder_alias(path):
    # runs/mix21/expand_wisa/<tag>/clips/<name> -> wisax|<tag>|<name> (and the name without '.tmp' for files still being written)
    pp = os.path.normpath(path).split('/')
    if len(pp) == 6 and pp[:3] == ['runs', 'mix21', 'expand_wisa'] and pp[4] in ('clips', 'raw'):
        n = pp[5]; return {('key', 'wisax|%s|%s' % (pp[3], n)), ('key', 'wisax|%s|%s' % (pp[3], n.replace('.tmp.mp4', '.mp4')))}
    return set()


def piq_hold():
    H = set(); rows = 0
    if not PIQ_HOLD_FILES: return H
    for p, h in PIQ_HOLD_FILES:
        q = os.path.join(DW, p)
        if not os.path.isfile(q) or hashlib.sha256(open(q, 'rb').read()).hexdigest() != h: raise SystemExit('PIQ hold file missing / changed: %s' % p)
        for l in open(q):
            if not l.strip(): continue
            x = json.loads(l); rows += 1; mo = set(x.get('match_on') or [])
            if not mo or 'clip' not in mo: raise SystemExit('PIQ hold row without match_on / clip: %s' % l[:120])
            got = _ids(('path', os.path.normpath(x['clip'])), ('sha', x.get('sha256') if 'sha256' in mo else None)) | _folder_alias(x['clip'])
            for k in (x.get('keys') or []) if 'keys' in mo else []: got |= _ids(('key', k))
            for i in (x.get('ids') or []) if 'ids' in mo else []: got |= _ids(('id', i))
            H |= got
    if rows == 0 or any(v[1] in ('', None) for v in H): raise SystemExit('PIQ hold empty or holds an empty identifier')
    return H


def current_select():
    """runs/mix21/qc_v1/<select>: THE selection the pipeline uses (pipeline_v6 latest()): the newest select_<tag> of pipeline/TAGS.tsv that has a
    summary.json, unless pipeline/LATEST_SELECT names a consolidated selection whose summary.json is newer; select_final once frozen.
    (user 2026-12-21: read-only exports used LATEST_SELECT alone -- select_v19a -- while F0 used select_a83)"""
    q = os.path.join(R, 'qc_v1'); P_ = os.path.join(R, 'pipeline')
    if os.path.exists(os.path.join(q, 'select_final', 'SELECT_FINAL.json')): return 'runs/mix21/qc_v1/select_final'
    s = None
    tf = os.path.join(P_, 'TAGS.tsv')
    for t in (open(tf).read().split() if os.path.exists(tf) else []):
        if os.path.exists(os.path.join(q, 'select_' + t, 'summary.json')): s = 'select_' + t
    o = open(os.path.join(P_, 'LATEST_SELECT')).read().strip() if os.path.exists(os.path.join(P_, 'LATEST_SELECT')) else ''
    if o and os.path.exists(os.path.join(q, o, 'summary.json')) and (s is None or os.path.getmtime(os.path.join(q, o, 'summary.json')) > os.path.getmtime(os.path.join(q, s, 'summary.json'))): s = o
    if s is None: raise SystemExit('no QC selection found')
    return 'runs/mix21/qc_v1/' + s


def _key_last(s, tag):
    """the last key field of a hand-over row: a seg2 batch row ends with its parent key's last field (key_name), every other row with source_id"""
    return s.get('key_name') if (tag.startswith('seg2') and isinstance(s.get('key_name'), str) and s.get('key_name')) else s['source_id']


def _src_index():
    # QC key (<prefix>|<tag>|<source_id>) -> (source path, sha256, orig_key) over every hand-over sources.jsonl
    idx = {}
    for p in glob.glob(R + '/expand_nv/*/sources.jsonl') + glob.glob(R + '/expand_wisa/*/sources.jsonl'):
        tag = p.split('/')[-2]; pre = 'nvx' if '/expand_nv/' in p else 'wisax'
        for l in open(p):
            if l.strip():
                x = json.loads(l); idx['%s|%s|%s' % (pre, tag, _key_last(x, tag))] = (os.path.normpath(x['path']) if x.get('path') else None, x.get('sha256'), x.get('orig_key'))
    return idx


def row_ids(r, key, idx):
    """Every non-empty identifier of a ledger row: ledger id, QC key, orig_key, clip path, source path, content sha (absent fields add nothing)."""
    s = idx.get(key) or (None, None, None)
    return _ids(('id', r['id']), ('key', key), ('key', s[2]), ('path', os.path.normpath(r['clip']) if r.get('clip') else None), ('path', s[0]),
                ('sha', s[1]), ('sha', r.get('clip_sha256')), ('sha', r.get('sha256')))


def _clip_sha_index():
    # QC key -> clip_sha256 recorded by the hand-over (session 5 / 3 bind every handed clip by sha, re-hashed on disk)
    out = {}
    for p in glob.glob(R + '/expand_nv/*/sources.jsonl') + glob.glob(R + '/expand_wisa/*/sources.jsonl'):
        tag = p.split('/')[-2]; pre = 'nvx' if '/expand_nv/' in p else 'wisax'
        for l in open(p):
            if l.strip():
                x = json.loads(l)
                if isinstance(x.get('clip_sha256'), str) and x['clip_sha256']: out['%s|%s|%s' % (pre, tag, _key_last(x, tag))] = x['clip_sha256']
    return out


def piq_held(r, key, H, idx):
    return bool(row_ids(r, key, idx) & H)


# ---- full-graph exclusion (user 2026-12-21: recompute every hard exclusion against session 5's LATEST full graph at every release -- c and all
# its linked groups, PIQ, new held-out, labelling validation, duplicates -- including old v18a rows, renamed evt keys, source names and new edges;
# not only new hand-over withdrawals). Pinned files; build() refuses when session 5 has published a newer graph version than the pins.
GRAPH_VERSION = 'H8'   # session 5 job 1749561 (node table sha = summary outputs_sha256); H6 1749362; H5 1749201; H4 1749127; H3 1748516; H2 1748368; H1 NOT USED
GRAPH_FILES = dict(
    node_table=('runs/mix21/expand_wisa/event_split_v2/NODE_TABLE_H8.jsonl', '9cfe51d2098121db0e57f9899bb05b36ecf1066cbba226b2f68327b59bcb78d0'),   # H8 (session 5 job 1751222: + ev025/ev026 pilot routing); H7 ec5400b6
    hard_protected=('runs/mix21/expand_wisa/event_split_v2/HARD_EXCLUDE_PROTECTED_H8.jsonl', 'ee5de6208d76ddf11b385b816c2bbc19d034c5f03fc93f3aa21c4e3170d0e104'),   # H8: 540 keys (c 531, PIQ 9); H7 47b20b94   # sha filled below
    c_special=('runs/mix21/expand_wisa/event_split_v2/EVENT_V2_C_SPECIAL_A2c.jsonl', '67d33a2c372640f42aa56dfcdb8a3cef95cb293d38fe4e4c36a936acfe1dd219'),
    piq_nodes=('runs/mix21/expand_wisa/event_split_v2/PIQ_PROTECTED_NODES_v2.jsonl', '38c528f15a87497b639d0b4e2a8e81e81a6781f5d029a915ee4856860d80ba9c'),
    piq_hold5=('runs/mix21/expand_wisa/event_split_v2/PIQ_HOLD_v4.jsonl', '446db1f238b36be3cc5284bfc7eea5a927df979adf5493db83e1d3df9f4e2079'),   # newest only (v3's 2 temp-window holds released by PIQ_HOLD_RELEASE_v1 e556a46e)
    label_val=('runs/mix21/expand_wisa/event_split_v1/EVENT_LABEL_VAL_v1.jsonl', '7d3ed1b65c1b26e1ee71cf73b089002a51c15fae8dcfacd4612dc30742c5acf3'))
PROTECT_CLASSES = ('c', 'ev_heldout', 'ev_labelling_validation', 'piq', 'other_unlisted')   # any member -> whole component isolated (unknown = isolated)
NODE_EXCLUDE = ('ev_excluded', 'ev_excluded_duplicate', 'ev_withdrawn')                      # the node itself never trains


def _src_alias(k):
    # source-name alias: the last '|' field of a key (content-hash file name or wisa_<16 hex>), independent of the folder / renamed evt tag;
    # a rewin part file <name>__p<k>.mp4 maps to its parent <name>.mp4 (session 4 regroup v6: parts are the same source)
    if not (isinstance(k, str) and '|' in k and k.rsplit('|', 1)[-1]): return None
    import re as _re
    return ('src', _re.sub(r'__p\d+(\.mp4)$', r'\1', k.rsplit('|', 1)[-1]))


def _src16(name):
    """16-hex source prefix of a source name / key last field (64-hex name, wisa_<16 hex>, part suffix stripped), or None"""
    import re as _re
    if not isinstance(name, str): return None
    n = _re.sub(r'__p\d+', '', name.rsplit('|', 1)[-1]); n = n[5:] if n.startswith('wisa_') else n
    m = _re.match(r'^([0-9a-f]{16})', n)
    return m.group(1) if m else None


def reject_sources():
    """union of every runs/mix21/exclusions/REJECT_SOURCE_v<N>.jsonl ({src16}): a source rejected under one key is rejected for every window /
    part / key form (hard exclusions are a union). REJECT_SOURCE_ERRATUM_v<N>.jsonl may only NARROW one of session 1's own derived entries to
    second-window keys (scope_after seg2_keys_only), with the owner's evidence; nothing is ever lifted for seg2 keys.
    -> (all-key prefixes, seg2-only prefixes)"""
    allk = set()
    for p in sorted(glob.glob(os.path.join(R, 'exclusions', 'REJECT_SOURCE_v*.jsonl'))):
        for l in open(p):
            if l.strip(): allk.add(json.loads(l)['src16'])
    seg2 = set()
    for p in sorted(glob.glob(os.path.join(R, 'exclusions', 'REJECT_SOURCE_ERRATUM_v*.jsonl'))):
        for l in open(p):
            if l.strip():
                x = json.loads(l)
                if x.get('scope_after') == 'seg2_keys_only' and x['src16'] in allk: allk.discard(x['src16']); seg2.add(x['src16'])
    return allk, seg2


def graph_index():
    """-> (blocked aliases {(kind, value): reason}, component of alias {alias: component_id}). Aliases: ('key', k) and ('src', name)."""
    blk, comp = {}, {}
    def put(k, why):
        for a in (('key', k), _src_alias(k)):
            if a and a[1]: blk.setdefault(a, why)
    for name, (p, h) in GRAPH_FILES.items():
        q = os.path.join(DW, p)
        if not os.path.isfile(q): raise SystemExit('graph file missing: %s' % p)
        if not h or hashlib.sha256(open(q, 'rb').read()).hexdigest() != h: raise SystemExit('graph file unpinned / changed: %s' % p)
    nt = [json.loads(l) for l in open(os.path.join(DW, GRAPH_FILES['node_table'][0])) if l.strip()]
    pcomp = {n['component_id'] for n in nt if set(n.get('component_classes') or {}) & set(PROTECT_CLASSES)}
    for n in nt:
        for a in (('key', n['node']), _src_alias(n['node'])):
            if a and a[1]: comp.setdefault(a, n['component_id'])
        if n['component_id'] in pcomp: put(n['node'], 'graph:protected_component:%s' % n['component_id'])
        elif n.get('cls') in NODE_EXCLUDE: put(n['node'], 'graph:node_%s' % n['cls'])
    for l in open(os.path.join(DW, GRAPH_FILES['c_special'][0])):
        if l.strip():
            c = json.loads(l)
            for k in c['members']: put(k, 'graph:c_special:%s' % c['component_id']); comp.setdefault(('key', k), c['component_id'])
    for l in (open(os.path.join(DW, GRAPH_FILES['hard_protected'][0])) if 'hard_protected' in GRAPH_FILES else []):
        if l.strip(): x = json.loads(l); put(x['key'], 'graph:hard_protected_%s:%s' % (x.get('protected'), x.get('component')))
    for l in open(os.path.join(DW, GRAPH_FILES['piq_nodes'][0])):
        if l.strip(): x = json.loads(l); put(x['node'], 'graph:piq_protected_node')
    ev_hold = set()
    for l in open(os.path.join(DW, GRAPH_FILES['piq_hold5'][0])):
        if not l.strip(): continue
        x = json.loads(l)
        if x.get('kind') == 'handed_key': put(x['key'], 'graph:piq_hold_key'); x.get('orig_key') and put(x['orig_key'], 'graph:piq_hold_key')
        elif x.get('kind') == 'ev_training_event' and x.get('event_id'): ev_hold.add(x['event_id'])
        else: raise SystemExit('unknown PIQ_HOLD row kind: %s' % l[:100])
    for p, _ in EVENT_AUTH_FILES:
        for l in open(os.path.join(DW, p)):
            if l.strip():
                x = json.loads(l)
                if x.get('event_id') in ev_hold: put(x['key'], 'graph:piq_hold_event:%s' % x['event_id']); x.get('orig_key') and put(x['orig_key'], 'graph:piq_hold_event')
    for l in open(os.path.join(DW, GRAPH_FILES['label_val'][0])):
        if l.strip(): x = json.loads(l); put(x['key'], 'graph:label_validation')
    return blk, comp


def graph_newer_than_pins():
    """[] when session 5's newest graph version (tag of the newest hard_exclude_H<n>_summary.json not marked NOT USED) is the pinned GRAPH_VERSION,
    else [that tag]: build() refuses to freeze on a stale graph (user: recompute on the latest full graph at every release)."""
    S = [p for p in glob.glob(R + '/expand_wisa/event_split_v2/hard_exclude_H*_summary.json')]
    tags = [(os.path.getmtime(p), json.load(open(p)).get('tag')) for p in S]
    tags = [t for t in tags if not os.path.exists(R + '/expand_wisa/event_split_v2/%s_NOT_USED.txt' % t[1])]
    if not tags: return ['no graph summary']
    newest = max(tags)[1]
    return [] if newest == GRAPH_VERSION else [newest]


# Session 11's whole-clip text / watermark receipts (OCR + Qwen + eye audit + blind; write-once RESULT.jsonl + DONE): a WISA row whose QC key,
# orig_key or source-name alias was judged pass = false never trains (fail closed). Pinned per file; new receipts are added in new releases.
TEXT_FAIL_FILES = [('runs/mix21/wisa_text/v2a1_ocr/v2a1b01/RESULT.jsonl', 'fb77862c4710f7ed82a8f1360bf16bfdf7347628bd8e543e5e0919235e214d41'),
                   ('runs/mix21/wisa_text/v2a1_ocr/v2a1b02/RESULT.jsonl', '61c31b14a9bcea37cd166c36d4ccfb820898600a03890ddc4d330ae29f15b1ee'),
                   ('runs/mix21/wisa_text/v2a1_ocr/v2a1b03/RESULT.jsonl', '70800dc2ce4354aa0ea25d05464e4ba9d8485f0f91a64261c230d737ea10a4c9'),
                   ('runs/mix21/wisa_text/rw3_v1/rw3b01/RESULT.jsonl', 'e7e5663045cbb0ea3d9b04f5d734c2b4101b3fba6ff2dcb5c54850f4aadc9b7c'),
                   ('runs/mix21/wisa_text/rw3_v1/rw3b02/RESULT.jsonl', 'bc4d3cbeadad19b66f69a2d04e8115555862ab8b9f6d5df7fbc0e88b431e47b2')]


def text_fail_aliases():
    out = {}
    for p, h in TEXT_FAIL_FILES:
        q = os.path.join(DW, p)
        if not os.path.isfile(q) or hashlib.sha256(open(q, 'rb').read()).hexdigest() != h: raise SystemExit('text receipt missing / changed: %s' % p)
        for l in open(q):
            if not l.strip(): continue
            x = json.loads(l)
            if x.get('pass') is True: continue
            if x.get('pass') is not False: raise SystemExit('text receipt row without boolean pass: %s' % l[:100])
            for k in (x.get('id'), x.get('qc_key')):
                if isinstance(k, str) and k:
                    out[('key', k)] = 'text_fail_s11:%s' % x.get('reason'); a = _src_alias(k)
                    if a: out[a] = 'text_fail_s11:%s' % x.get('reason')
    return out


# Re-keyed clips (user 2026-12-21): an event-authorised key (wisax|evt_*|...) inherits every NON-nominal exclusion of its old key (orig_key):
# quality / dedup / same-source PIQ / c / withdrawals / one-per-event, never cancelled by renaming; only the old nominal split is replaced by the
# event decision. A clip enters the ledger once (old key usable -> new key blocked). Old wrong text is NOT inherited (fresh independent text).
NOMINAL_QC = ('heldout_same_occasion', 'isolated_pending_reverify', 'near_dup_of_excluded', 'near_dup_in_pool')
NOMINAL_RH = ('heldout_same_occasion_or_doubt',)


def reject_hard_kinds():
    out = collections.defaultdict(set)
    for p in sorted(glob.glob(os.path.join(DW, 'runs/mix21/exclusions/REJECT_HARD_v*.jsonl'))):
        for l in open(p):
            if l.strip(): x = json.loads(l); out[x['id']].add(x.get('kind') or 'unknown')
    return out


def inherit_reason(orig_key, RHK, DEC, usable_ids):
    """None, or why an event-authorised key must not train because of its old key (pure; tested)"""
    if not isinstance(orig_key, str) or not orig_key: return None
    dom = 'nv' if orig_key.split('|')[0].startswith('nv') else 'wisa'; oid = 'm21_%s_%s' % (dom, hashlib.sha256(orig_key.encode()).hexdigest()[:12])
    k = sorted(RHK.get(oid, set()) - set(NOMINAL_RH))
    if k: return 'inherit:reject_hard:' + k[0]
    d = DEC.get(orig_key)
    q = sorted(set((d or {}).get('failed') or []) - set(NOMINAL_QC))
    if q: return 'inherit:qc:' + q[0]
    if oid in usable_ids: return 'inherit:old_key_usable'
    return None


# Camera stability (user 2026-12-21, session 6 ADD2 section 4): the frozen robust estimator's FLAG_ZR / CAMERA_OTHER clips are HELD until a verified
# decision exists (shake from the validated per-frame background estimator; cut / defocus / strong-vs-smooth from a new anonymous review; unclear
# = hold). Decisions: use -> trains; reserve (smooth slow camera move that passed every original threshold and the independent review) -> trains
# but is picked only after every other row of its stratum; reject (strong shake / violent motion / cut / defocus) and hold -> never train.
CAMERA_FILES = dict(zr=('runs/mix21/wisa_zr/run_v1/zr_results.jsonl', '9c84a314f1d745956a0a47c37d10f70fbc970996524e4a67b3ac7878eda22eaf'))
CAMERA_DECISIONS = None   # None = read session 6's write-once files by glob at run time (user 2026-12-21: camera lists are aggregated outside
                          # the code, no re-release per list); every file's sha enters inputs_digest, so the freeze binds the set present then.
                          # Tests may set an explicit [(path, sha)] list. v1 = 5cb0e653... (55 SHAKE reject, 10 PENDING hold).


def camera_decision_files():
    import re as _re
    if CAMERA_DECISIONS is not None: return list(CAMERA_DECISIONS)
    fs = []
    for p in glob.glob(os.path.join(DW, 'runs/mix21/wisa_zr/CAMERA_DECISIONS_v*.jsonl')):
        m = _re.search(r'CAMERA_DECISIONS_v(\d+)([a-z]?)\.jsonl$', p)          # v1, v1b, v2 ... ordered by (number, letter); newest row per key wins
        if m: fs.append(((int(m.group(1)), m.group(2)), os.path.relpath(p, DW)))
    return [(p, sha(os.path.join(DW, p))) for _, p in sorted(fs)]   # session 6's write-once decision files {key, decision: use|reserve|hold|reject, ...}; newest row per key wins


def camera_state():
    """-> {key: 'hold' | 'reject' | 'reserve' | 'use'} for every estimator-flagged clip (FLAG_ZR / CAMERA_OTHER) and every decided key"""
    out = {}
    CD = camera_decision_files()
    for p, h in [CAMERA_FILES['zr']] + CD:
        q = os.path.join(DW, p)
        if not os.path.isfile(q) or sha(q) != h: raise SystemExit('camera file missing / changed: %s' % p)
    for l in open(os.path.join(DW, CAMERA_FILES['zr'][0])):
        if l.strip():
            x = json.loads(l)
            if x.get('category') in ('FLAG_ZR', 'CAMERA_OTHER'): out[x['key']] = 'hold'
    for p, _ in CD:
        for l in open(os.path.join(DW, p)):
            if l.strip():
                x = json.loads(l); d = x.get('decision')
                if d not in ('use', 'reserve', 'hold', 'reject'): raise SystemExit('camera decision unknown: %s' % l[:100])
                out[x['key']] = d
    return out


def hold_review_sources():
    """user 2026-12-21: sources held for a recheck (e.g. a suspected broadcaster logo): the NEWEST runs/mix21/exclusions/HOLD_REVIEW_v<N>.jsonl
    (write-once versions; a later version lifts a hold only by omitting it, with its evidence). Matched on source_id and on the key's last field
    (so every key form and every second window of the source is held)."""
    import re as _re
    d = os.path.join(R, 'exclusions'); best = None
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        m = _re.match(r'^HOLD_REVIEW_v(\d+)\.jsonl$', f)
        if m and (best is None or int(m.group(1)) > best[0]): best = (int(m.group(1)), os.path.join(d, f))
    return {json.loads(l)['source_id'] for l in open(best[1]) if l.strip()} if best else set(), (best[1] if best else None)


def overlay_results():
    """session 11's full-clip text / watermark verdicts for QC overlay_text_logo suspects (user 2026-12-21: a prefix pass is not enough):
    runs/mix21/wisa_text/overlay_audit/OVERLAY_RESULT_v<N>.jsonl rows {id, clip_sha256, verdict: pass|fail, evidence}; all versions in order,
    the newest row per id wins; every file is bound into the gate digest. -> ({id: (verdict, clip_sha256)}, [files])"""
    import re as _re
    d = os.path.join(R, 'wisa_text', 'overlay_audit'); fs = []
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        m = _re.match(r'^OVERLAY_RESULT_v(\d+)\.jsonl$', f)
        if m: fs.append((int(m.group(1)), os.path.join(d, f)))
    out = {}
    for _, p in sorted(fs):
        for l in open(p):
            if l.strip(): x = json.loads(l); out[x['id']] = (x.get('verdict'), x.get('clip_sha256'))
    return out, [p for _, p in sorted(fs)]


def overlay_suspects():
    """ids whose QC decision carries the overlay_text_logo suspect flag, in the gate's own selection (MIX21_QC_SELECT, as camera_missing;
    the launcher exports select_final), else the pipeline's current selection"""
    out = set()
    for l in open(os.path.join(DW, os.environ.get('MIX21_QC_SELECT') or current_select(), 'decisions.jsonl')):
        if 'overlay_text_logo' in l: x = json.loads(l); out |= {x['id']} if 'overlay_text_logo' in (x.get('suspect') or []) + (x.get('failed') or []) else set()
    return out


def overlay_missing(wl_path):
    """freeze: whitelist WISA ids that are overlay suspects without a session 11 full-clip PASS bound to their clip sha"""
    p = wl_path if os.path.isabs(wl_path) else os.path.join(DW, wl_path)
    items = [json.loads(l) for l in open(p) if l.strip()]
    sus = overlay_suspects(); res, _ = overlay_results()
    return sorted(r['id'] for r in items if r.get('domain') == 'wisa' and r['id'] in sus and res.get(r['id']) != ('pass', r.get('clip_sha256')))


def camera_sha():
    """{key: clip_sha256} of each key's NEWEST camera decision row that carries one (session 6 v4a+; older rows have none). A decision counts only
    for the clip it measured: data_gate treats a key whose newest row's sha differs from the ledger clip sha as undecided (blocked), and a
    second-window key (batch seg2*) needs a row with clip_sha256 at all."""
    out = {}
    for p, _ in camera_decision_files():
        for l in open(os.path.join(DW, p)):
            if l.strip():
                x = json.loads(l); out[x['key']] = x.get('clip_sha256')
    return out


def is_seg2_key(k):
    return isinstance(k, str) and k.count('|') >= 2 and k.split('|')[1].startswith('seg2')


def camera_ok_for(key, clip_sha, CS, CH):
    """'use' / 'reserve' / 'hold' / 'reject' / None after the key+sha rule"""
    d = CS.get(key); h = CH.get(key)
    if d is None: return None
    if h is not None and h != clip_sha: return 'hold'                                                  # measured another file: not a decision for this clip
    if h is None and is_seg2_key(key): return 'hold'                                                   # second windows: sha-bound rows only
    return d


def camera_missing(wl_path):
    """user 2026-12-21: the final freeze confirms every WISA clip by its own camera decision. -> sorted WISA keys of the whitelist (path, abs or
    relative to DW) whose newest camera decision row is not 'use' / 'reserve' (no row at all, or hold / reject). Keys via the QC selection."""
    p = wl_path if os.path.isabs(wl_path) else os.path.join(DW, wl_path)
    items = [json.loads(l) for l in open(p) if l.strip()] if p.endswith('.jsonl') else json.load(open(p))['items']
    qs = os.environ.get('MIX21_QC_SELECT'); acc = {}
    if qs:
        for l in open(os.path.join(DW, qs, 'accepted_wisa.jsonl')):
            if l.strip(): x = json.loads(l); acc[x['id']] = x.get('key')
    CS = camera_state(); CH = camera_sha(); out = []
    for r in items:
        if r.get('domain') != 'wisa': continue
        k = r.get('key') or acc.get(r['id'])
        if not k or camera_ok_for(k, r.get('clip_sha256'), CS, CH) not in ('use', 'reserve') or CH.get(k) != r.get('clip_sha256'): out.append(k or r['id'])   # freeze: key AND clip sha explicit for every row (user 2026-12-21)
    return sorted(out)


def _graph_aliases(key, idx):
    s = idx.get(key) or (None, None, None); out = set()
    for k in (key, s[2]):
        if isinstance(k, str) and k:
            out.add(('key', k)); a = _src_alias(k)
            if a: out.add(a)
    return out


def _wisa_bucket_bad():
    nat = {}
    for b in 'abcd':
        for l in open(DW + '/data/wisa/nat/%s/wisa_set.jsonl' % b): x = json.loads(l); nat[x['video_name']] = (b, x['stem'])
    md5b = lambda st: int(hashlib.md5(st.encode()).hexdigest()[:8], 16) % 10
    return lambda r: (nat.get(r['source_id']) and (nat[r['source_id']][0] == 'c' or md5b(nat[r['source_id']][1]) < 3)) or md5b('wisa_' + r['source_id'][:16]) < 3


def seg2_auth_files():
    """session 5's explicit per-window authorisations of second windows (after its graph approval): runs/mix21/expand_wisa/seg2*/
    EVENT_TRAIN_ELIGIBLE_v2_seg2*.jsonl (write-once; read by glob, every file bound into the gate digest)"""
    return sorted(glob.glob(os.path.join(R, 'expand_wisa', 'seg2*', 'EVENT_TRAIN_ELIGIBLE_v2_seg2*.jsonl')))


def _event_auth():
    keys = set()
    for p, h in EVENT_AUTH_FILES:
        fp = os.path.join(DW, p)
        if sha(fp) != h: raise SystemExit('event authorisation file sha differs: %s' % p)
        keys |= {json.loads(l)['key'] for l in open(fp) if l.strip()}
    for fp in seg2_auth_files():                                                                        # user 2026-12-21: a second window is authorised by its OWN key only
        for l in open(fp):
            if l.strip():
                x = json.loads(l)
                if is_seg2_key(x.get('key')): keys.add(x['key'])
    return keys


def eligible(eff, report=None):
    """THE eligibility used by F0 counting and by build() before any pick (user: one function; intersect first, then pick): usable c1 rows that are
    ACCEPTED in the frozen QC selection (MIX21_QC_SELECT), not on an NV held-out run, not in the old WISA held-out file buckets unless the key is
    event-authorised (EVENT_AUTH_FILES), not on a PIQ / Verified path, not in session 4's PIQ hold, not excluded by the pinned full graph
    (graph_index), and at most one row per graph component (earliest ledger row kept). Hard rejections and text blocks are applied by usable().
    report: optional dict, filled with per-step counts per domain and the blocked ids per reason."""
    qs = os.path.join(DW, os.environ['MIX21_QC_SELECT']); acc = {}
    for d in ('nv', 'wisa'):
        for l in open(os.path.join(qs, 'accepted_%s.jsonl' % d)): x = json.loads(l); acc[x['id']] = x
    held = set()
    for f in heldout_files()[:4]: held |= {l.split(',')[0] for l in lines(f)}
    for hf in glob.glob(R + '/expand_nv/*/heldout_new_runs.txt'): held |= set(lines(hf))
    bucket_bad = _wisa_bucket_bad(); auth = _event_auth()
    PH = piq_hold(); PC, PI = piq_v2(); SIDX = _src_index(); GB, GC = graph_index(); TF = text_fail_aliases(); CSHA = _clip_sha_index()
    HRS, _ = hold_review_sources(); RSRC, RSRC2 = reject_sources(); OVR, _ = overlay_results(); CAM = camera_state(); CAMH = camera_sha(); QREJ = c1_quality_rejected_ids(); RHK = reject_hard_kinds(); DEC = {json.loads(l)['key']: json.loads(l) for l in open(os.path.join(qs, 'decisions.jsonl')) if l.strip()}
    rep = report if report is not None else {}; cnt = collections.defaultdict(lambda: collections.Counter()); ids = collections.defaultdict(list)
    def drop(r, why): cnt[why][r['domain']] += 1; ids[why].append(r['id'])
    out, seen_comp, pair_cands = [], {}, []
    _PI = pair_inputs(); PW = _PI['win']; MC = _PI['mc']; PEV = _PI['ev']
    U = usable(eff)
    USE_IDS = {r['id'] for r in U}
    for r in U:
        cnt['usable'][r['domain']] += 1
        if r['id'] not in acc: drop(r, 'not_accepted_in_select'); continue
        key = acc[r['id']].get('key')
        if r['domain'] == 'nv' and (r['source_id'] in held or r['source_id'].split('/')[-1] in held): drop(r, 'nv_heldout_run'); continue
        pk = (PW.get(key) or {}).get('parent_key') if is_seg2_key(key) else None                  # a second window inherits its parent
        if is_seg2_key(key) and not pk: drop(r, 'seg2_without_window_row'); continue
        if is_seg2_key(key) and key not in auth: drop(r, 'seg2_not_authorised'); continue           # user 2026-12-21: explicit per-window authorisation (session 5), the same criterion as build()
        if r['domain'] == 'wisa' and bucket_bad(r) and key not in auth: drop(r, 'wisa_md5_bucket'); continue
        if pk:
            pid = 'm21_wisa_%s' % hashlib.sha256(pk.encode()).hexdigest()[:12]
            if pid in QREJ or sorted(RHK.get(pid, set()) - set(NOMINAL_RH)): drop(r, 'seg2_parent_excluded'); continue
            ihp = inherit_reason((SIDX.get(pk) or (None, None, None))[2], RHK, DEC, set()) if pk in auth else None
            if ihp and ihp != 'inherit:old_key_usable': drop(r, 'seg2_parent_' + ihp.rsplit(':', 1)[0]); continue
        if any(k in r.get('clip', '').lower() for k in ('physiq', 'physics-iq', 'verified')): drop(r, 'piq_path'); continue
        if r['source_id'] in HRS or (key or '').rsplit('|', 1)[-1] in HRS: drop(r, 'hold_review'); continue
        if MC and key in MC: drop(r, 'multicopy_hold'); continue                                          # session 5 MULTICOPY_HOLD (newest): the listed second-window keys wait
        if _src16(r['source_id']) in RSRC or _src16(key) in RSRC: drop(r, 'reject_hard_source'); continue
        if is_seg2_key(key) and (_src16(r['source_id']) in RSRC2 or _src16(key) in RSRC2): drop(r, 'reject_hard_source_seg2'); continue
        if (OVR.get(r['id']) or (None,))[0] == 'fail': drop(r, 'overlay_text_fail_s11'); continue          # session 11 full-clip text / watermark fail
        if r['id'] in QREJ: drop(r, 'c1_quality_reject'); continue
        rid = row_ids(r, key, SIDX)
        if rid & PH: drop(r, 'piq_hold_v2b'); continue
        cp = os.path.normpath(r['clip']) if r.get('clip') else None
        if cp not in PC: drop(r, 'piq_not_clear_v2'); continue
        if rid & PI: drop(r, 'piq_isolated_v2'); continue
        cs = r.get('clip_sha256') or CSHA.get(key)
        if cs and cs != PC[cp]: drop(r, 'piq_sha_mismatch_v2'); continue
        al = _graph_aliases(key, SIDX)
        cam = camera_ok_for(key, cs, CAM, CAMH) if key in CAM else (None if not is_seg2_key(key) else 'hold')   # key AND clip sha (session 6 / user 2026-12-21)
        if cam in ('hold', 'reject'): drop(r, 'camera_' + cam); continue
        if cam == 'reserve': r = dict(r, _camera_reserve=True)
        if r['domain'] == 'wisa' and (al & set(TF)): drop(r, 'text_fail_s11'); continue
        if key in auth:
            ih = inherit_reason((SIDX.get(key) or (None, None, None))[2], RHK, DEC, USE_IDS)
            if ih: drop(r, ih.rsplit(':', 1)[0]); continue
        g = sorted({GB[a] for a in al if a in GB})
        if g: drop(r, g[0].split(':')[0] + ':' + g[0].split(':')[1]); continue
        c = sorted({GC[a] for a in al if a in GC})
        r = dict(r, _key=key, _comp=c[0] if c else None)
        if c and c[0] in seen_comp:
            if r['domain'] == 'wisa': pair_cands.append(r)                                          # passed every per-clip check: a candidate second window only
            drop(r, 'graph:one_per_component'); continue
        for x in c: seen_comp[x] = r['id']
        cnt['eligible'][r['domain']] += 1; out.append(r)
    rep['pair_candidates'] = pair_cands
    rep.update(counts={k: dict(v) for k, v in cnt.items()}, blocked_ids={k: sorted(v) for k, v in ids.items()}, graph_version=GRAPH_VERSION,
               piq_hold=[p for p, _ in PIQ_HOLD_FILES], hold_identifiers=len(PH), piq_v2={k: v[0] for k, v in PIQ_V2.items()}, piq_clear_paths=len(PC), graph_blocked_aliases=len(GB))
    return out


def build(out):
    import numpy as np
    assert os.environ.get('SLURM_JOB_ID') or os.environ.get('MIX21_GATE_TEST'), 'compute node only'
    if os.path.lexists(out): raise SystemExit('exists')
    dig, parts = inputs_digest()
    led, eff, excl, up = effective(); led_sha = sha(R + '/ledger/LEDGER_v1.jsonl')
    files = {}
    for s in sorted(glob.glob(R + '/ledger/SNAPSHOT_*.json')): files.update(json.load(open(s)).get('files_sha256', {}))
    for x in up.values():
        if x.get('text_sha256'): files[x['text_ref'].split('#')[0]] = x['text_sha256']
    nw = graph_newer_than_pins()
    pc = piq_clear_current()
    if not pc or os.path.relpath(pc[0], DW) != PIQ_V2['clear'][0]: raise SystemExit('BUILD REFUSED: newest PIQ_CLEAR %s is not the pinned %s' % (pc, PIQ_V2['clear'][0]))
    if nw: raise SystemExit('BUILD REFUSED: session 5 published graph version(s) %s after the pinned %s; pin them first' % (nw, GRAPH_VERSION))
    erep = {}; eff = eligible(eff, erep)                                                            # one eligibility (F0 uses the same): intersect first, then select
    W, PST, PPR = select_rows(eff, erep, final=True)
    F1 = fm1k_select(W)                                                                              # unchanged selection, as a function (tested)
    import mix21_data as _MD
    C, E = {}, {}
    try: _pairs = _MD.check_pairs(W); pair_err = None
    except ValueError as e_: _pairs, pair_err = [], str(e_)
    _cl, _clwhy = close_state(); E['close'] = dict(path=(_cl or {}).get('_path'), why=_clwhy, wisa_strict_n=(_cl or {}).get('wisa_strict_n'))   # user 16:49 PST
    if _cl and len([r for r in W if r['domain'] == 'wisa']) < NEED: C['close_strict_ids_match'] = close_ids_match(_cl, [r['id'] for r in W]); E['close']['ids_match'] = C['close_strict_ids_match']
    for d in ('nv', 'wisa'):
        rs = [r for r in W if r['domain'] == d]; fs = [r for r in F1 if r['domain'] == d]
        npair = sum(1 for r in rs if r.get('pair_role') == 'second'); nd = need_for(d, _cl)
        C['count_%s' % d] = len(rs) == nd and len({r['source_id'] for r in rs}) == nd - npair and len({r['group_id'] for r in rs}) == nd - npair and (d == 'wisa' or npair == 0)
        if d == 'wisa': _ep = event_problems(W, pair_inputs()); C['one_per_event_newest_graph'] = not _ep; E['one_per_event_newest_graph'] = dict(problems=len(_ep), examples=_ep[:5], graph=pair_file('event_ids'))
        C['fm1k_%s' % d] = len(fs) == NFM1K and len({r['source_id'] for r in fs}) == NFM1K and len({r.get('event_id') or r['source_id'] for r in fs}) == NFM1K
        E['count_%s' % d] = dict(n=len(rs), sources=len({r['source_id'] for r in rs}), groups=len({r['group_id'] for r in rs}), pairs=npair, independent_events=len(rs) - npair, fm1k=len(fs))
    C['pairs_legal'] = pair_err is None and len(_pairs) == sum(1 for r in W if r.get('pair_role') == 'second'); E['pairs'] = dict(stats=PST, error=pair_err, n=len(_pairs))
    PW_ = pair_inputs()['win']
    nowin = [r['id'] for r in W if r['domain'] == 'wisa' and ((PW_.get(r['key']) or {}).get('clip_sha256') != r.get('clip_sha256'))]
    C['windows_wisa'] = not nowin; E['windows_wisa'] = dict(missing=nowin[:20], n_missing=len(nowin), windows_file=pair_file('windows'))
    wid = {r['id'] for r in W}; C['ids_unique'] = len(wid) == len(W); C['fm1k_proper_subset'] = {r['id'] for r in F1} < wid
    held = set()
    for f in heldout_files()[:4]: held |= {l.split(',')[0] for l in lines(f)}
    for hf in glob.glob(R + '/expand_nv/*/heldout_new_runs.txt'): held |= set(lines(hf))
    bad_nv = [r['id'] for r in W if r['domain'] == 'nv' and (r['source_id'] in held or r['source_id'].split('/')[-1] in held)]
    nat = {}
    for b in 'abcd':
        for l in open(DW + '/data/wisa/nat/%s/wisa_set.jsonl' % b): x = json.loads(l); nat[x['video_name']] = (b, x['stem'])
    md5b = lambda st: int(hashlib.md5(st.encode()).hexdigest()[:8], 16) % 10
    _bb = _wisa_bucket_bad(); _au = _event_auth()
    _acck = {json.loads(l)['id']: json.loads(l).get('key') for d_ in ('nv', 'wisa') for l in open(os.path.join(DW, os.environ['MIX21_QC_SELECT'], 'accepted_%s.jsonl' % d_))}
    bad_w = sorted({r['id'] for r in W if r['domain'] == 'wisa' and _bb(r) and _acck.get(r['id']) not in _au})
    piq = [r['id'] for r in W if any(k in r['clip'].lower() for k in ('physiq', 'physics-iq', 'verified'))]
    # positive admission: every whitelist row must be an ACCEPTED item of the frozen final QC selection (QC_SELECT), with the same id, source_id,
    # group_id and clip path, no failed rule (incl. near-duplicates) in that selection's decisions, and a clip sha equal to the producer's record
    # (local pool: prefix_pack keys.jsonl; hand-overs: the provider's sources.jsonl)
    qs = os.path.join(DW, os.environ['MIX21_QC_SELECT']); acc = {}
    for d in ('nv', 'wisa'):
        for l in open(os.path.join(qs, 'accepted_%s.jsonl' % d)): x = json.loads(l); acc[x['id']] = x
    dec = {json.loads(l)['id']: json.loads(l) for l in open(os.path.join(qs, 'decisions.jsonl'))}
    prov = {}
    for f in glob.glob(R + '/caption_io/*/private/keys.jsonl'):
        for l in open(f): x = json.loads(l); prov[x['id']] = (x['clip'], x['clip_sha256'])
    exp_sha = {}
    for f in glob.glob(R + '/expand_*/*/sources.jsonl') + glob.glob(R + '/expand_*/*/review_frozen.jsonl'):
        for l in open(f): x = json.loads(l); exp_sha[x['clip']] = x['clip_sha256']
    adm = []
    for r in W:
        a = acc.get(r['id']); dd = dec.get(r['id'], {})
        okr = a is not None and a['source_id'] == r['source_id'] and a['group_id'] == r['group_id'] and a['clip'] == r['clip'] and a['domain'] == r['domain'] and not dd.get('failed')
        okr = okr and r['id'] in dec                                                               # a missing QC decision is a refusal
        okr = okr and prov.get(r['id']) == (r['clip'], r['clip_sha256']) and (not r['clip'].startswith('runs/mix21/expand_') or exp_sha.get(r['clip']) == r['clip_sha256'])
        if not okr: adm.append(r['id'])
    C['admission'] = not adm; E['admission'] = dict(qc_select=os.environ['MIX21_QC_SELECT'], qc_select_accepted_sha256={d: sha(os.path.join(qs, 'accepted_%s.jsonl' % d)) for d in ('nv', 'wisa')},
                                                  qc_decisions_sha256=sha(os.path.join(qs, 'decisions.jsonl')), not_admitted=adm[:20], n_not_admitted=len(adm))
    C['exclusions'] = not bad_nv and not bad_w and not piq and not (wid & excl); E['exclusions'] = dict(nv=bad_nv[:20], wisa=bad_w[:20], piq=piq[:20], excluded_in_whitelist=sorted(wid & excl)[:20])
    need = sorted({f for r in W for f in row_files(r)}); cur = {}; miss, unmapped, changed = [], [], []
    for f in need:
        p = os.path.join(R, f)
        if not os.path.exists(p): miss.append(f); continue
        cur[f] = sha(p)
        if f not in files: unmapped.append(f)
        elif files[f] != cur[f]: changed.append(f)
    content = []; cache = {}
    def ids_of(f):
        if f not in cache:
            p = os.path.join(R, f)
            cache[f] = [str(x) for x in (json.load(open(p))['ids'] if f.endswith('.ids.json') else np.load(p, allow_pickle=False)['ids'])]
        return cache[f]
    for r in W:
        for ref in (r['text_ref'], r['latent_ref'], r['state_ref']):
            f, j = ref.split('#'); j = int(j)
            if f in miss: continue
            ids = ids_of(f)
            if j >= len(ids) or ids[j] != r['id']: content.append(r['id'])
        tf = r['text_ref'].split('#')[0]
        if tf not in miss:
            z = np.load(os.path.join(R, tf), allow_pickle=False); j = int(r['text_ref'].split('#')[1])
            if str(z['prompt_sha256'][j]) != r['prompt_sha256']: content.append(r['id'])
    clipbad = [r['id'] for r in W if not os.path.exists(os.path.join(DW, r['clip'])) or sha(os.path.join(DW, r['clip'])) != r['clip_sha256']]
    C['artefacts'] = not miss and not unmapped and not changed and not content and not clipbad
    E['artefacts'] = dict(n_files=len(need), missing=miss[:20], unmapped=unmapped[:20], sha_changed=changed[:20], content=sorted(set(content))[:20], clip_changed=clipbad[:20])
    C['text'] = all(r['n_text_tokens'] <= 256 and len(r['prompt_sha256']) == 64 and r.get('caption_delivery') for r in W)
    REQ = os.environ.get('MIX21_REQUIRED_CAPTION', 'annot_s2_c1')                                     # user rule: only c1 text (soundscape N/A, full check, per-row review)
    C['text_version'] = all(str(r.get('caption_delivery') or '').startswith(REQ) for r in W); E['text_version'] = dict(required=REQ + '*', not_c1=[r['id'] for r in W if not str(r.get('caption_delivery') or '').startswith(REQ)][:20])
    C['time_base'] = all(23.9 <= r['clip_fps'] <= 30.1 and r['stride'] in (1, 2) for r in W)
    if os.environ.get('MIX21_GATE_TEST'): free, used = 10 ** 13, 0
    else:
        o = subprocess.run(['lfs', 'quota', '-p', '10016', '/scratch'], capture_output=True, text=True).stdout.splitlines()[2].split()
        free = (int(o[2].rstrip('*')) - int(o[1].rstrip('*'))) * 1024; used = sum(os.lstat(os.path.join(dp, f)).st_blocks * 512 for dp, _, fs in os.walk(R) for f in fs)
    C['storage'] = used < 10 ** 12 and free >= 700 * 10 ** 9; E['storage'] = dict(mix21_bytes=used, project_free=free)
    os.makedirs(out); wl = os.path.join(out, 'WHITELIST.jsonl'); fm = os.path.join(out, 'FM1K.jsonl')
    pub = lambda r: {k: v for k, v in r.items() if not k.startswith('_')}                         # whitelist v6 rows: ledger fields + pair / window fields
    with open(wl, 'w') as f: f.writelines(json.dumps(pub(r)) + '\n' for r in sorted(W, key=lambda r: r['id']))
    with open(fm, 'w') as f: f.writelines(json.dumps(pub(r)) + '\n' for r in sorted(F1, key=lambda r: r['id']))
    pp = os.path.join(out, 'PAIR_PROOF.jsonl'); ps = os.path.join(out, 'PAIR_STATS.json')             # PAIR_CONTRACT_v1 section 2: per-pair non-overlap proof + counts
    with open(pp, 'w') as f: f.writelines(json.dumps(p) + '\n' for p in PPR)
    json.dump(dict(PST, whitelist=E['count_wisa'], nv=E['count_nv']), open(ps, 'w'), indent=1)
    strata = {d: dict(collections.Counter('%.3f/s%d' % (r['clip_fps'], r['stride']) for r in W if r['domain'] == d)) for d in ('nv', 'wisa')}
    bcov = {d: dict(B0=sum(1 for r in W if r['domain'] == d and r['B'] == 0), B1=sum(1 for r in W if r['domain'] == d and r['B'] == 1), B2=sum(1 for r in W if r['domain'] == d and r['B'] >= 2)) for d in ('nv', 'wisa')}
    ok = all(C.values())
    G = dict(version='mix21_gate_v2', whitelist_version='v6', status='OK' if ok else 'FAIL', checks=C, evidence=E, inputs_digest=dig, inputs=parts, qc_select=os.environ.get('MIX21_QC_SELECT'), whitelist_sha256=sha(wl), fm1k_sha256=sha(fm),
             pair_proof_sha256=sha(pp), pair_stats_sha256=sha(ps),
             ledger_sha256=led_sha, ledger_lines=len(led), excluded=len(excl), text_upgrades=len(up), artefact_sha256=cur, n=len(W), fps_strata=strata, B_coverage=bcov,
             code_sha256={c: v for c, v in parts.items() if c.startswith('srcfield/')}, job=os.environ.get('SLURM_JOB_ID'))
    gp = os.path.join(out, 'GATE.json'); json.dump(G, open(gp, 'w'), indent=1)
    print('GATE_%s whitelist %s fm1k %s gate %s %s' % (G['status'], G['whitelist_sha256'], G['fm1k_sha256'], sha(gp), json.dumps(C)), flush=True); return 0 if ok else 8


def verify(gate_path, gate_sha, W):
    if not gate_path or not os.path.exists(gate_path) or sha(gate_path) != gate_sha: raise RuntimeError('gate record missing or sha differs')
    G = json.load(open(gate_path))
    if G.get('status') != 'OK' or not all(G['checks'].values()): raise RuntimeError('gate status is not OK')
    if G['whitelist_sha256'] != W.sha and G.get('fm1k_sha256') != W.sha: raise RuntimeError('gate is for another whitelist')
    if os.path.exists(FROZEN):
        Z = json.load(open(FROZEN))
        if Z['gate_sha256'] != gate_sha: raise RuntimeError('this gate is not the frozen training snapshot')
    return True


def frozen_live_gone(wl_rows, el, rep, P):
    """ids of a frozen (v6) whitelist that are no longer admissible under the CURRENT rules (pure; tested). single: its id must be eligible.
    pair (first, second): BOTH windows must pass every per-clip check (eligible, or a pair candidate of the same component), legal_pair() must hold
    again on the current rows (WINDOWS rows, clip shas, session 5 time proof bound to both clip shas + raw sha, seg2 component), and the relation
    must still hold -- A: second.parent_key == first key; B: both windows' parent_key is the superseded key listed by PAIR_SUPERSEDE with exactly
    these two keys. Any failure makes BOTH windows gone (no one-sided survivor: a B half never becomes a singleton)."""
    live = {r['id']: r for r in el}; cand = {r['id']: r for r in rep.get('pair_candidates', [])}; gone = set()
    byid = {r['id']: r for r in wl_rows}
    for r in wl_rows:
        role = r.get('pair_role') or 'single'
        if role == 'single':
            if r['id'] not in live: gone.add(r['id'])
            continue
        if role != 'first': continue
        s = byid.get(r.get('pair_mate')); f_cur = live.get(r['id']) or cand.get(r['id']); s_cur = (live.get(s['id']) or cand.get(s['id'])) if s else None
        ok = s is not None and f_cur is not None and s_cur is not None and s.get('pair_mate') == r['id'] and f_cur.get('_comp') is not None and f_cur.get('_comp') == s_cur.get('_comp')
        if ok: ok = legal_pair(f_cur, s_cur, P) is None
        if ok:
            fk, sk = f_cur['_key'], s_cur['_key']; spk = (P['win'].get(sk) or {}).get('parent_key'); fpk = (P['win'].get(fk) or {}).get('parent_key')
            if spk == fk: pass                                                                          # A: the first window is the parent
            elif spk and spk == fpk and sorted((P['sup'].get(spk) or {}).get('new_keys') or []) == sorted([fk, sk]): pass   # B: both replace the superseded parent
            else: ok = False
        if not ok: gone |= {r['id']} | ({s['id']} if s else set())
    return sorted(gone)


def verify_frozen(arm):
    """training-time re-check (compute node): FROZEN exists; gate / whitelist / FM1K files unchanged; the common code and THIS arm's own dependencies
    equal the arm's pin (launch/<tag>/arm_<arm>_code.json, written at the arm's first submission) -- other arms' files are not looked at, so a late
    arm never breaks a trained arm. Returns the frozen record."""
    Z = json.load(open(FROZEN)); bad = []
    for k in ('gate', 'whitelist', 'fm1k'):
        if sha(os.path.join(DW, Z[k + '_path'])) != Z[k + '_sha256']: bad.append(k)
    # user 2026-12-21: exclusions / withdrawals / text blocks that appear AFTER the freeze take effect at once -- every whitelist id must still be
    # eligible under the CURRENT rules (REJECT_HARD, graph, PIQ, text receipts, text blocks, c1 quality rejects), else the arm does not train
    wl = None
    if os.environ.get('MIX21_LAUNCH_TEST') != '1' and not bad:   # launcher stub tests use stub whitelists; real (gate-written, sha-verified) whitelists are JSON rows
        try: wl = [json.loads(l) for l in open(os.path.join(DW, Z['whitelist_path'])) if l.strip()]; [x['id'] for x in wl]
        except (ValueError, KeyError, TypeError): wl = None                                            # a non-JSON stub file (tests only): code checks only
    if wl is not None:
        _l, _e, _x, _u = effective(); _rep = {}; _el = eligible(_e, _rep)
        gone = frozen_live_gone(wl, _el, _rep, pair_inputs())                                         # user 2026-12-21: pairs re-proven as pairs, never via all candidates
        if gone: bad.append('whitelist ids no longer eligible under current exclusions: %d (e.g. %s)' % (len(gone), gone[:5]))
        _ep = event_problems(wl, pair_inputs())
        if _ep: bad.append('whitelist events of the newest graph with more than one single / an illegal pair: %d (e.g. %s)' % (len(_ep), _ep[:3]))   # user 2026-12-21
    pin_p = os.path.join(R, 'launch', Z['tag'], 'arm_%s_code.json' % arm)
    if not os.path.exists(pin_p): raise RuntimeError('no code pin for arm %s (the launcher writes it at the first submission)' % arm)
    pin = json.load(open(pin_p))
    for c in COMMON_CODE + ARM_DEPS[arm]:
        if c in COMMON_CODE and Z['code_sha256'].get(c) is None: bad.append('missing in FROZEN: ' + c)            # session 8 (3): never skipped
        elif c in COMMON_CODE and pin.get(c) != Z['code_sha256'][c]: bad.append('pin != frozen: ' + c)
        p = os.path.join(DW, c); h = pin.get(c)
        if h is None or not os.path.exists(p) or sha(p) != h: bad.append(c)
    if bad: raise RuntimeError('frozen snapshot / arm code changed: %s' % bad[:10])
    ex = import_coverage(arm)
    if ex: raise RuntimeError('arm %s imports project files outside its code pin: %s' % (arm, ex[:10]))
    return Z


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']: sys.exit(build(sys.argv[2]))
    if sys.argv[1:2] == ['verify-frozen']:
        try: verify_frozen(sys.argv[2]); print('FROZEN_OK', flush=True); sys.exit(0)
        except Exception as e: print('FROZEN_FAIL %s' % e, flush=True); sys.exit(7)
    sys.exit(2)

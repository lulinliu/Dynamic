#!/usr/bin/env python3
"""dw016_wisa/dw016_first.py -- session 3 (2026-12-24), user task DW-016 quick batch ("dw016_first"). READ ONLY on all project data; writes only
<out> (under srcfield/handoff/dw016_wisa/) and a node-local temp dir that is removed at the end. CPU, no GPU, no training, no model output read.

Pool (single sampling protocol, metadata only):
  P0  the sealed close list runs/mix21/close/CLOSE_STRICT_IDS_v1.txt, WISA ids only (2,236; bound to EVENT_ID_H8d). Row per id = data_gate.effective()
      of CURRENT_RELEASE (ledger row if no longer effective): clip, clip_sha256, clip_fps, stride, label, group / source id, prompt_sha256.
  Event = EVENT_ID_H8d event_id (connected component; the 27,396 map keys are NOT events). m21 id recomputed = 'm21_wisa_' + sha256(key)[:12].
  Exclusions (an id may carry several reasons; all are recorded):
    core   component holds a protected / evaluation class (c, m15_valtest, ev_heldout, ev_labelling_validation, piq, other_unlisted) or flag
           (protected:*, historical_heldout:*, former_heldout, piq_hold_member); one of the 4 former-protected events kept under the 5d4ec precedent;
           any component member's source = one of the 157 early WISA clips (data/wisa/wisa_set.jsonl) or one of the 2,185 M15-used locked sources
           (event_split_v1/EVENT_LOCK_OLD_v1.jsonl); clip sha / source name among the 224 held-out text-check clips; clip sha not CLEAR in the newest
           PIQ_CLEAR or a member of the newest ISOLATED_GROUPS; not in H8d; no effective / ledger row; duplicate event or source inside P0.
    strict core + any other component flag (reject_hard_member, rs3_isolate_member, withdrawn_*, rejected_source_in_component, hold_review_member).
  Independent training events = distinct H8d events left after core (reported) and after strict (used for candidates).
Candidates (weak, NOT confirmed events): strict pool, effective training caption found (sha256(assemble_t2va) == effective prompt_sha256), caption
  action cue collision / release / instability (regex; primary = the cue named first in the caption), no person cue, no generated / CG / simulation
  cue. Fixed order: sha256('dw016_v1|' + event_id) ascending. In that order the clip bytes are read (sha must equal the row sha), all frames decoded
  (must be 107), frames 0,8,16,20,25,32,45,65,85,106 kept; person / face screen (Haar frontal x2 + profile + mirror, HOG people > 0.3, piq env,
  dw016_screen.py); any hit, sha mismatch or decode failure drops the clip. The first N_TARGET survivors get anonymous ids W16-001.. in order.
Outputs: contact sheets (frames only: anonymous id + frame indices; no caption, label, cue or time-of-event), candidate_paths.csv (id, event, rig,
  view, category, path, start, fps, frames) for session 1, candidate_sources.csv (mother video window), CANDIDATES.jsonl, POOL_REASONS.tsv,
  FUNNEL.json, README.md, code, dw016_first.zip + .sha256. Captions never leave the job (only the matched cue words are kept).
Usage: first <out>"""
import os
for k_ in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k_] = '1'
import sys, json, csv, re, glob, hashlib, collections, time, subprocess, shutil, zipfile
from multiprocessing import Pool
import numpy as np
assert os.environ.get('SLURM_JOB_ID'), 'compute node only'
DW = os.environ['DW_ROOT'].rstrip('/')
ENV_ROOT = os.environ['DW_ENV_ROOT'].rstrip('/')
if not all(os.path.isabs(p) and len(p.split('/')) > 2 for p in (DW, ENV_ROOT)):
    raise ValueError('Use dedicated absolute project and environment paths')
MX = DW + '/runs/mix21'; EV2 = MX + '/expand_wisa/event_split_v2'; EV1 = MX + '/expand_wisa/event_split_v1'
PX = DW + '/runs/mix21_eval/piqx'; HERE = DW + '/srcfield/handoff/dw016_wisa'
CLOSE = MX + '/close/CLOSE_STRICT_IDS_v1.txt'; H8D = EV2 + '/EVENT_ID_H8d.jsonl'; WIN = MX + '/windows/WINDOWS_v6.jsonl'
EARLY = DW + '/data/wisa/wisa_set.jsonl'; LOCK = EV1 + '/EVENT_LOCK_OLD_v1.jsonl'; HELDC = EV1 + '/heldout_textcheck'
PIQ_PY = ENV_ROOT + '/envs/piq_scorer_par20/bin/python'; SCREEN = HERE + '/dw016_screen.py'
FORMER = {'V2C_4771072d1150', 'V2C_5d4ec04755a8', 'V2C_5b206c1e7079', 'V2C_086fc27e72a4'}
OPTICS = {'reflection', 'refraction', 'scattering', 'interference and diffraction', 'unnatural light source'}   # optics labels: no mechanical action
PROT_CLS = {'c', 'm15_valtest', 'ev_heldout', 'ev_labelling_validation', 'piq', 'other_unlisted'}
CORE_FLAG = re.compile(r'^(protected:|historical_heldout:|former_heldout$|piq_hold_member$)')
SHEET_FR = (0, 8, 16, 20, 25, 32, 45, 65, 85, 106)
N_TARGET = int(os.environ.get('N_TARGET', '64')); N_DECODE = int(os.environ.get('N_DECODE', '160')); SALT = 'dw016_v1|'
CUES = [('collision', re.compile(r"\b(hit|hits|hitting|strikes?|struck|striking|collid\w*|collision\w*|crash\w*|bounc\w*|knock\w*|smash\w*|impact\w*|slam\w*|bump\w*|"
                                 r"rebound\w*|ricochet\w*|clink\w*|clash\w*)\b", re.I)),
        ('release', re.compile(r"\b(drop|drops|dropped|dropping|falls?|falling|fell|releas\w*|let go|lets go|toss\w*|thrown|throws?|threw|"
                               r"(?:rolls?|rolling|slides?|sliding|slid) (?:down|off|across)|launch\w*|flung|flings?|fling\w*)\b", re.I)),
        ('instability', re.compile(r"\b(toppl\w*|tips? over|tipping over|tipped over|tumbl\w*|collaps\w*|falls? over|fell over|overturn\w*|keels? over|"
                                   r"breaks?|breaking|broke|broken|shatter\w*|crack(?:s|ed|ing)?|burst\w*|snaps?|snapping|snapped|splits? apart|crumbl\w*|"
                                   r"buckl\w*|caves? in|gives? way|wobbl\w*)\b", re.I))]
PERSON = re.compile(r"\b(person|people|persons|man|men|woman|women|boy|boys|girl|girls|child|children|kid|kids|baby|babies|toddler|teen\w*|adult|human|"
                    r"humans|face|faces|head|heads|crowd|someone|somebody|player|players|chef|worker|workers|figure|he|she|his|her|him|lady|guy|guys|"
                    r"student|athlete|diver|swimmer|surfer|skier|rider|performer|dancer|audience|spectator\w*|portrait|selfie)\b", re.I)
GEN = re.compile(r"\b(animation|animated|cartoon\w*|cgi|computer[- ]generated|3d|render\w*|simulat\w*|video ?game|gameplay|game footage|screen recording|"
                 r"screencast|digital art|illustrat\w*|graphic\w*|virtual|synthetic|ai[- ]generated|stop[- ]motion|claymation)\b", re.I)


def sha_b(b): return hashlib.sha256(b).hexdigest()
def sha_f(p): return sha_b(open(p, 'rb').read())
def vnum(p): m = re.search(r'_v(\d+)\.jsonl$', p); return int(m.group(1)) if m else -1
def rel(p): return os.path.relpath(p, DW) if p and os.path.isabs(p) else p


def newest(pat):
    fs = sorted(glob.glob(pat), key=vnum); assert fs, pat; return fs[-1]


def src16(x):
    """16-hex source id of a WISA key / file name / stem (None if none)."""
    if not x: return None
    b = os.path.basename(str(x)); b = b[5:] if b.startswith('wisa_') else b
    m = re.match(r'([0-9a-f]{16})', b); return m.group(1) if m else None


def cue_of(body):
    hits = {}
    for name, rx in CUES:
        m = list(rx.finditer(body))
        if m: hits[name] = dict(pos=m[0].start(), words=sorted({x.group(0).lower() for x in m}))
    prim = min(hits, key=lambda k: hits[k]['pos']) if hits else None
    return prim, hits


def decode_one(a):
    """a = (idx, clip_abs, sha, tmpdir). Read bytes, check sha, decode all frames, keep the sheet frames (full resolution, JPEG q95) in tmpdir."""
    idx, p, sha, td = a
    try:
        import av, io, cv2
        b = open(p, 'rb').read(); s = sha_b(b)
        if s != sha: return dict(idx=idx, ok=False, reason='sha_mismatch', sha_disk=s)
        fr = {}; n = 0; w = h = None; rate = None
        with av.open(io.BytesIO(b)) as c:
            st = c.streams.video[0]; rate = float(st.average_rate) if st.average_rate else None
            for f in c.decode(video=0):
                if n in SHEET_FR: fr[n] = f.to_ndarray(format='rgb24')
                w, h = f.width, f.height; n += 1
        if n != 107: return dict(idx=idx, ok=False, reason='frames_%d' % n)
        for k in SHEET_FR: assert cv2.imwrite(os.path.join(td, '%04d_%03d.jpg' % (idx, k)), cv2.cvtColor(fr[k], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        dh = ''
        for k in (0, 106):
            x = cv2.resize(cv2.cvtColor(fr[k], cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
            dh += '%016x' % int(''.join('1' if v else '0' for v in (x[:, 1:] > x[:, :-1]).ravel()), 2)
        return dict(idx=idx, ok=True, width=w, height=h, stream_fps=rate, n_frames=n, dhash=dh)
    except Exception as e:
        return dict(idx=idx, ok=False, reason='decode_error:%s' % type(e).__name__)


def screen(td, idxs, nproc, tag):
    """person / face screen in the piq env (OpenCV 4.13 Haar + HOG), split into nproc subprocesses. Returns {idx: hits list}."""
    parts = [idxs[k::nproc] for k in range(nproc)]; procs = []; outs = []
    for k, pt in enumerate(parts):
        if not pt: continue
        lf = os.path.join(td, 'screen_in_%s_%d.txt' % (tag, k)); of = os.path.join(td, 'screen_out_%s_%d.json' % (tag, k)); open(lf, 'w').write(''.join('%04d\n' % i for i in pt))
        procs.append(subprocess.Popen([PIQ_PY, '-I', '-B', SCREEN, td, lf, of], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)); outs.append(of)
    for pr in procs:
        o, _ = pr.communicate(timeout=3600); print(o.decode(errors='replace')[-400:], flush=True); assert pr.returncode == 0, 'screen failed'
    out = {}
    for p in outs:
        for i, v in json.load(open(p)).items(): out[int(i)] = v
    assert set(out) == set(idxs), 'screen coverage'; return out


def sheets(out, rows, td):
    import cv2
    TW, TH, LW, GAP, HH = 144, 82, 92, 4, 26; per = 8; pages = []
    W = LW + len(SHEET_FR) * (TW + GAP) + 12
    for pg in range(0, len(rows), per):
        chunk = rows[pg:pg + per]; H = HH + len(chunk) * (TH + 8) + 8
        im = np.full((H, W, 3), 255, np.uint8)
        for j, f in enumerate(SHEET_FR):
            x = LW + j * (TW + GAP) + (8 if f >= 20 else 0); cv2.putText(im, 'f%d' % f, (x + 52, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for r_, r in enumerate(chunk):
            y = HH + r_ * (TH + 8)
            cv2.putText(im, r['anon_id'], (6, y + TH // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            for j, f in enumerate(SHEET_FR):
                x = LW + j * (TW + GAP) + (8 if f >= 20 else 0); fi = cv2.cvtColor(cv2.imread(os.path.join(td, '%04d_%03d.jpg' % (r['_idx'], f))), cv2.COLOR_BGR2RGB); im[y:y + TH, x:x + TW] = cv2.resize(fi, (TW, TH), interpolation=cv2.INTER_AREA)
        xs = LW + 3 * (TW + GAP) + 2; im[HH - 4:H - 4, xs:xs + 3] = (200, 0, 0)          # line between f16 (last prefix frame) and f20
        name = 'sheet_p%02d.jpg' % (pg // per + 1); cv2.imwrite(os.path.join(out, 'sheets', name), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        pages.append(dict(page=name, ids=[r['anon_id'] for r in chunk]))
    return pages


def first(out):
    os.makedirs(os.path.join(out, 'sheets'), exist_ok=False); t0 = time.strftime('%F %T %Z'); J = os.environ.get('SLURM_JOB_ID')
    relp = open(DW + '/srcfield/handoff/mix21/CURRENT_RELEASE').read().strip(); sys.path.insert(0, os.path.join(DW, relp)); import data_gate as DG, mix21_text as MT
    os.environ['MIX21_QC_SELECT'] = os.environ.get('MIX21_QC_SELECT') or DG.current_select()
    clear_p = newest(PX + '/PIQ_CLEAR_v*.jsonl'); iso_p = newest(PX + '/ISOLATED_GROUPS_v*.jsonl')
    V = dict(at=t0, job=J, release=relp, close=dict(path=rel(CLOSE), sha256=sha_f(CLOSE)), h8d=dict(path=rel(H8D), sha256=sha_f(H8D)),
             newer_event_maps=sorted(rel(p) for p in glob.glob(EV2 + '/EVENT_ID_H8[e-z]*.jsonl')), piq_clear=dict(path=rel(clear_p), sha256=sha_f(clear_p)),
             isolated=dict(path=rel(iso_p), sha256=sha_f(iso_p)), early157=dict(path=rel(EARLY), sha256=sha_f(EARLY)), lock=dict(path=rel(LOCK), sha256=sha_f(LOCK)),
             windows=dict(path=rel(WIN), sha256=sha_f(WIN)), salt=SALT, n_target=N_TARGET, n_decode=N_DECODE)
    ids = [l.strip() for l in open(CLOSE) if l.strip()]; P0 = [i for i in ids if i.startswith('m21_wisa_')]
    assert len(set(P0)) == len(P0); V['close_counts'] = dict(collections.Counter(i.split('_')[1] for i in ids))
    # ---- event map
    H = {}; comp = collections.defaultdict(list); bad_id = 0
    for l in open(H8D):
        r = json.loads(l); k = r['key']
        if k.split('|')[0].startswith('nv'): continue
        mid = 'm21_wisa_' + sha_b(k.encode())[:12]
        if r.get('m21_id') != mid: bad_id += 1
        H.setdefault(mid, []).append(r); comp[r['event_id']].append(r)
    V['h8d_wisa'] = dict(keys=sum(len(v) for v in comp.values()), events=len(comp), m21_id_mismatch=bad_id)
    # ---- protected sources
    E157 = [json.loads(l) for l in open(EARLY) if l.strip()]; e157 = {src16(x.get('video_name')) for x in E157} | {src16(x.get('stem')) for x in E157}; e157.discard(None)
    LK = [json.loads(l) for l in open(LOCK) if l.strip()]; lock = {}
    for x in LK:
        for s in (src16(x.get('video_name')), src16(x.get('stem'))):
            if s: lock[s] = x.get('reasons')
    HC = [json.loads(l) for p in sorted(glob.glob(HELDC + '/hev*.ids.jsonl')) for l in open(p) if l.strip()]
    hc_sha = {x.get('clip_sha256') for x in HC} - {None, ''}; hc_src = {src16(x.get('id')) for x in HC} | {src16(x.get('key', '').split('|')[-1]) for x in HC}; hc_src.discard(None)
    clear = {}
    for l in open(clear_p):
        x = json.loads(l)
        if x.get('sha256'): clear.setdefault(x['sha256'], set()).add(x.get('verdict'))
    iso_sha, iso_grp = set(), set()
    for l in open(iso_p):
        x = json.loads(l); iso_grp.add(x.get('group'))
        for m in x.get('members') or []:
            if m.get('sha256'): iso_sha.add(m['sha256'])
    V['protected_sources'] = dict(early157_rows=len(E157), early157_src=len(e157), lock_rows=len(LK), lock_src=len(lock), heldout_textcheck_clips=len(HC), piq_clear_rows=len(clear), isolated_groups=len(iso_grp))
    # ---- rows
    led, eff, excl, up = DG.effective(); Ed = {r['id']: r for r in eff}; Ld = {}
    for r in led: Ld[r['id']] = r
    Wd = {}
    for l in open(WIN):
        x = json.loads(l)
        if x.get('id'): Wd.setdefault((x['id'], x.get('clip_sha256')), x)
    rows = []; seen_ev = {}; seen_src = {}
    for i in sorted(P0):
        e = Ed.get(i); st = 'effective' if e else ('ledger_only' if i in Ld else 'missing'); e = e or Ld.get(i) or {}
        hr = H.get(i) or []; core, strict = [], []
        if not e: core.append('no_ledger_row')
        elif st != 'effective': core.append('not_effective_now')
        if not hr: core.append('not_in_H8d'); ev = None; members = []; cc = {}; fl = []
        else:
            ev = hr[0]['event_id']; members = comp[ev]; cc = hr[0].get('component_classes') or {}; fl = sorted({f for m in members for f in (m.get('component_flags') or [])})
            if len({x['event_id'] for x in hr}) != 1: core.append('several_events')
        pc = sorted(set(cc) & PROT_CLS) or sorted({m['cls'] for m in members} & PROT_CLS)
        if pc: core.append('protected_class:' + '+'.join(pc))
        cf = [f for f in fl if CORE_FLAG.match(f)]
        if cf: core.append('protected_flag:' + '+'.join(cf))
        if ev in FORMER: core.append('former_protected_event')
        msrc = {src16(m.get('source')) for m in members} | {src16(m['key'].split('|')[-1]) for m in members} | {src16(e.get('source_id')), src16(e.get('clip'))}; msrc.discard(None)
        if msrc & e157: core.append('early157_overlap')
        lk = sorted(msrc & set(lock))
        if lk: core.append('m15_lock_overlap:' + '+'.join(sorted({rr for s in lk for rr in (lock[s] or ['?'])})))
        sha = e.get('clip_sha256')
        if sha in hc_sha or (msrc & hc_src): core.append('heldout_textcheck')
        if sha not in clear or clear.get(sha) != {'CLEAR'}: core.append('piq_not_clear')
        if sha in iso_sha: core.append('piq_isolated')
        if ev and ev in seen_ev: core.append('duplicate_event_in_pool:' + seen_ev[ev])
        s0 = src16(e.get('source_id')) or src16(e.get('clip'))
        if s0 and s0 in seen_src: core.append('duplicate_source_in_pool:' + seen_src[s0])
        if ev: seen_ev.setdefault(ev, i)
        if s0: seen_src.setdefault(s0, i)
        of = [f for f in fl if not CORE_FLAG.match(f)]
        strict = core + (['flag:' + '+'.join(of)] if of else [])
        w = Wd.get((i, sha)) or {}
        rows.append(dict(id=i, state=st, event_id=ev, label=e.get('label'), clip=e.get('clip'), clip_sha256=sha, clip_fps=e.get('clip_fps'), stride=e.get('stride'),
                         source_id=e.get('source_id'), group_id=e.get('group_id'), batch=e.get('batch'), prompt_sha256=e.get('prompt_sha256'), comp_size=len(members),
                         core=core, strict=strict, raw_source=w.get('raw_source'), raw_source_sha256=w.get('raw_source_sha256'), raw_fps=w.get('raw_fps'),
                         raw_n_frames=w.get('raw_n_frames'), src_start_frame=w.get('start_frame'), src_end_frame=w.get('end_frame'), src_stride=w.get('stride'), win_key=w.get('key')))
    # ---- captions (effective training text; only cue words leave this function)
    want = {r['id']: r['prompt_sha256'] for r in rows if r['prompt_sha256']}; got = {}
    for p in sorted(set(glob.glob(MX + '/annot/work/**/*.jsonl', recursive=True))):
        with open(p, 'rb') as f:
            for l in f:
                if b'"body"' not in l: continue
                try: x = json.loads(l)
                except Exception: continue
                i = x.get('id')
                if i not in want or i in got or not isinstance(x.get('body'), str): continue
                if sha_b(MT.assemble_t2va(x.get('style'), x.get('body'), x.get('soundscape')).encode()) == want[i]: got[i] = (x.get('style') or '', x['body'])
    for r in rows:
        g = got.get(r['id']); r['caption_found'] = int(g is not None)
        if g:
            prim, hits = cue_of(g[1]); r['cue'] = prim; r['cue_all'] = {k: v['words'] for k, v in hits.items()}
            r['person_cue'] = sorted({m.group(0).lower() for m in PERSON.finditer(g[1])}); r['gen_cue'] = sorted({m.group(0).lower() for m in GEN.finditer(g[0] + ' ' + g[1])})
        else: r['cue'] = None; r['cue_all'] = {}; r['person_cue'] = []; r['gen_cue'] = []
        r['order_key'] = sha_b((SALT + r['event_id']).encode()) if r['event_id'] else None
    # ---- funnel (metadata)
    def evs(rs): return len({r['event_id'] for r in rs if r['event_id']})
    core_ok = [r for r in rows if not r['core']]; strict_ok = [r for r in rows if not r['strict']]
    rc = collections.Counter(x.split(':')[0] for r in rows for x in r['core']); rs_ = collections.Counter(x.split(':')[0] for r in rows for x in r['strict'] if x not in r['core'])
    fc = collections.Counter(f for r in rows for x in r['strict'] if x.startswith('flag:') for f in x[5:].split('+'))
    cap = [r for r in strict_ok if r['caption_found']]; nopt = [r for r in cap if r['label'] not in OPTICS]; cue = [r for r in nopt if r['cue']]
    noper = [r for r in cue if not r['person_cue']]; nogen = [r for r in noper if not r['gen_cue']]
    for r in rows:
        if r['strict']: r['cand_drop'] = 'excluded'
        elif not r['caption_found']: r['cand_drop'] = 'no_effective_caption'
        elif r['label'] in OPTICS: r['cand_drop'] = 'optics_label'
        elif not r['cue']: r['cand_drop'] = 'no_action_cue'
        elif r['person_cue']: r['cand_drop'] = 'person_cue'
        elif r['gen_cue']: r['cand_drop'] = 'generated_cue'
        else: r['cand_drop'] = ''
    F = dict(P0_wisa_ids=len(rows), P0_events=evs(rows), state=dict(collections.Counter(r['state'] for r in rows)), optics_label_dropped=len(cap) - len(nopt),
             core_excluded=len(rows) - len(core_ok), core_reasons_ids=dict(rc), core_kept_ids=len(core_ok), core_kept_events=evs(core_ok),
             strict_extra_excluded=len(core_ok) - len(strict_ok), strict_extra_flags_ids=dict(fc), strict_kept_ids=len(strict_ok), strict_kept_events=evs(strict_ok),
             strict_caption_found=len(cap), cue_any=len(cue), cue_primary=dict(collections.Counter(r['cue'] for r in cue)), cue_no_person=len(noper), cue_no_person_no_gen=len(nogen),
             person_cue_dropped=len(cue) - len(noper), gen_cue_dropped=len(noper) - len(nogen), label_of_eligible=dict(collections.Counter(r['label'] for r in nogen).most_common()))
    print('DW016_FUNNEL_META', json.dumps(F), flush=True)
    # ---- decode + screen in the fixed order, chunk by chunk until N_TARGET survivors (or N_DECODE examined / pool exhausted)
    elig = sorted(nogen, key=lambda r: r['order_key']); td = os.path.join(os.environ.get('TMPDIR') or '/tmp', 'dw016_first_%s' % J); os.makedirs(td, exist_ok=False)
    NP = int(os.environ.get('SLURM_CPUS_PER_TASK', '8')); CH = int(os.environ.get('N_CHUNK', '96'))
    try:
        dec = []; sel = []; dropped = collections.Counter(); okidx = []; pos = 0
        with Pool(NP) as pl:
            while len(sel) < N_TARGET and pos < len(elig) and len(dec) < N_DECODE:
                chunk = elig[pos:pos + min(CH, N_DECODE - len(dec))]; pos += len(chunk)
                for r in chunk: r['_idx'] = len(dec); dec.append(r)
                D = {d['idx']: d for d in pl.map_async(decode_one, [(r['_idx'], os.path.join(DW, r['clip']), r['clip_sha256'], td) for r in chunk], chunksize=1).get(timeout=3600)}
                ok = sorted(k for k, d in D.items() if d['ok']); okidx += ok
                S = screen(td, ok, NP, 'c%d' % pos) if ok else {}
                for r in chunk:
                    d = D[r['_idx']]; r['decode'] = {k: v for k, v in d.items() if k != 'idx'}
                    if not d['ok']: r['drop'] = d['reason']; dropped[d['reason'].split(':')[0]] += 1; continue
                    hits = S[r['_idx']]['hits']; r['screen_hits'] = len(hits)
                    if hits: r['drop'] = 'person_face_screen'; dropped['person_face_screen'] += 1
                    elif len(sel) < N_TARGET: sel.append(r); continue
                    else: r['drop'] = 'beyond_target'
                    for f_ in SHEET_FR:
                        try: os.remove(os.path.join(td, '%04d_%03d.jpg' % (r['_idx'], f_)))
                        except FileNotFoundError: pass
                print('DW016_CHUNK', json.dumps(dict(examined=len(dec), selected=len(sel), dropped=dict(dropped))), flush=True)
        for k, r in enumerate(sel, 1): r['anon_id'] = 'W16-%03d' % k
        dh = [(r['anon_id'], r['decode']['dhash']) for r in sel]; near = []
        for a in range(len(dh)):
            for b in range(a + 1, len(dh)):
                for q in (0, 16):
                    d_ = bin(int(dh[a][1][q:q + 16], 16) ^ int(dh[b][1][q:q + 16], 16)).count('1')
                    if d_ <= 6: near.append(dict(a=dh[a][0], b=dh[b][0], frame=(0, 106)[q // 16], hamming=d_))
        pages = sheets(out, sel, td)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    F.update(decoded_in_order=len(dec), decode_ok=len(okidx), dropped_in_order=dict(dropped), selected=len(sel), sheets=len(pages),
             order_rank_of_last_selected=(dec.index(sel[-1]) + 1) if sel else None, eligible_not_yet_examined=len(elig) - len(dec), near_dup_pairs_in_selection=near)
    # ---- outputs
    with open(os.path.join(out, 'candidate_paths.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['id', 'event', 'rig', 'view', 'category', 'path', 'start', 'fps', 'frames'])
        for r in sel: w.writerow([r['anon_id'], r['event_id'], 'wisa_src_' + (src16(r['source_id']) or 'na'), 'single', 'weak_' + r['cue'], r['clip'], 0, r['clip_fps'], 107])
    with open(os.path.join(out, 'candidate_sources.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); C = ['raw_source', 'raw_source_sha256', 'raw_fps', 'raw_n_frames', 'src_start_frame', 'src_end_frame', 'src_stride']
        w.writerow(['id', 'clip_sha256', 'clip_fps', 'stride'] + C + ['longer_mother'])
        for r in sel:
            lm = '' if r['raw_n_frames'] is None or r['src_stride'] is None else int(r['raw_n_frames'] - 107 * int(r['src_stride']) >= 107 * int(r['src_stride']))
            w.writerow([r['anon_id'], r['clip_sha256'], r['clip_fps'], r['stride']] + [r[c] for c in C] + [lm])
    keep = ['anon_id', 'id', 'event_id', 'label', 'cue', 'cue_all', 'clip', 'clip_sha256', 'clip_fps', 'stride', 'source_id', 'batch', 'comp_size', 'order_key', 'decode', 'screen_hits']
    with open(os.path.join(out, 'CANDIDATES.jsonl'), 'w') as f:
        for r in sel: f.write(json.dumps({k: r.get(k) for k in keep}, sort_keys=True) + '\n')
    with open(os.path.join(out, 'POOL_REASONS.tsv'), 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['id', 'event_id', 'label', 'state', 'core_excluded', 'core_reasons', 'strict_excluded', 'strict_extra', 'caption_found', 'cue', 'person_cue', 'gen_cue', 'cand_drop', 'order_rank', 'examined', 'drop', 'anon_id'])
        rank = {r['id']: k + 1 for k, r in enumerate(elig)}
        for r in rows:
            w.writerow([r['id'], r['event_id'], r['label'], r['state'], int(bool(r['core'])), ';'.join(r['core']), int(bool(r['strict'])), ';'.join(x for x in r['strict'] if x not in r['core']),
                        r['caption_found'], r['cue'] or '', int(bool(r['person_cue'])), int(bool(r['gen_cue'])), r['cand_drop'], rank.get(r['id'], ''), int('_idx' in r), r.get('drop', ''), r.get('anon_id', '')])
    json.dump(pages, open(os.path.join(out, 'SHEETS_INDEX.json'), 'w'), indent=1)
    json.dump(dict(versions=V, funnel=F), open(os.path.join(out, 'FUNNEL.json'), 'w'), indent=1)
    readme(out, F, V)
    print('DW016_FIRST_DONE', json.dumps(dict(funnel=F, versions=V))[:6000], flush=True)
    return pack(out)


def readme(out, F, V):
    cr = F['core_reasons_ids']; L = []
    L += ['# DW-016 首批（dw016_first）：WISA 实拍候选，匿名联系表 + 路径表', '',
          '会话 3，作业 %s，%s。只读项目数据；不用 GPU、不训练、不读模型结果。本包仅供本项目私下验收：不含原视频、权重、字幕原文或事件时刻。' % (V['job'], V['at']), '',
          '## 分母（只用元数据，不靠视频测量）', '',
          '- 池：封存名单 `%s`（sha256 `%s`）中的 WISA %d 条（按 EVENT_ID_H8d 的事件 = 连通分量计 %d 个；27,396 是映射键，不是事件）。' % (V['close']['path'], V['close']['sha256'], F['P0_wisa_ids'], F['P0_events']),
          '- 核心排除（保护 / 评测 / 早期 157 / M15 锁 / 留出文本 / PIQ / 重复）：%d 条，按原因（一条可多因）：%s。' % (F['core_excluded'], ', '.join('%s %d' % kv for kv in sorted(cr.items(), key=lambda x: -x[1]))),
          '- **核心排除后独立训练事件：%d**（%d 条）。' % (F['core_kept_events'], F['core_kept_ids']),
          '- 严格档：事件分量带任一其他旗标（reject_hard_member、rs3_isolate_member、withdrawn_*、hold_review_member、rejected_source_in_component）也排除，再去 %d 条 → **%d 个独立事件**（%d 条）。候选只从严格档取。' % (F['strict_extra_excluded'], F['strict_kept_events'], F['strict_kept_ids']),
          '- 严格档内：有生效训练字幕 %d；光学类标签去掉 %d；含碰撞 / 释放 / 失稳动作线索 %d（首个线索：%s）；含人物词去掉 %d；含生成 / CG / 仿真词去掉 %d → 可入选 %d。' % (
              F['strict_caption_found'], F['optics_label_dropped'], F['cue_any'], ', '.join('%s %d' % kv for kv in F['cue_primary'].items()), F['person_cue_dropped'], F['gen_cue_dropped'], F['cue_no_person_no_gen']),
          '- 按固定次序 sha256("%s" + event_id) 逐条检查：查看 %d 条，解码通过 %d，丢弃 %s；入选 **%d** 条（最后一条入选者排第 %s）；未查看的可入选者 %d 条留作后批。' % (
              V['salt'], F['decoded_in_order'], F['decode_ok'], json.dumps(F['dropped_in_order'], ensure_ascii=False), F['selected'], F['order_rank_of_last_selected'], F['eligible_not_yet_examined']),
          '- 入选者两两 dHash（第 0 / 106 帧，Hamming ≤ 6）近重复对：%d（见 FUNNEL.json）。' % len(F['near_dup_pairs_in_selection']), '',
          '## 这些是弱候选，不是已确认事件', '',
          '- 动作类别只来自训练字幕里的动词（正则，见代码），字幕写的是整段内容，不说明发生时刻。**是否“前 17 帧尚未发生、后 90 帧可见”完全没有核定**，请看联系表判读。',
          '- 实拍与否：没有字段；只按字幕 / 风格里的生成、CG、仿真词排除，其余为“推定实拍、未核”。',
          '- 装置（rig）：WISA 没有装置或视角字段。rig 列 = WISA 源视频 id（文件名前 16 位十六进制），一个源视频即一个分组；独立性按 H8d 事件分量（含 session 5 的同源 / 同场合合并）判定，每事件只留 1 个窗口。view 一律 single。',
          '- 人物：字幕人物词 + Haar 正脸 / 侧脸（含镜像）+ HOG 行人检测在 10 张联系表帧全分辨率上筛查，任一命中即丢弃；会话 3 也逐页目检过。', '',
          '## 联系表', '',
          '- `sheets/sheet_pNN.jpg`：每页 8 行，每行 = 一个匿名 ID 的原窗口第 0, 8, 16 | 20, 25, 32, 45, 65, 85, 106 帧（各 144 px 宽）；红线在第 16 帧（前缀最后一帧）与第 20 帧之间。表上只有帧和匿名 ID，没有字幕、标签、线索或时刻。',
          '- `SHEETS_INDEX.json`：页 → 匿名 ID。', '',
          '## 给会话 1 的路径表 `candidate_paths.csv`', '',
          '列：id（匿名 ID）, event（H8d event_id）, rig, view, category（weak_collision / weak_release / weak_instability：字幕弱线索，**只用于分层统计，不要作为预测器输入**）, path（项目根下相对路径，真实训练片段 mp4）, start（片段内起始帧 = 0）, fps（原生帧率）, frames（107）。',
          '读取（项目根 = Dynamic_World）：', '', '```python',
          'import csv, os, av, numpy as np',
          'for r in csv.DictReader(open("candidate_paths.csv")):',
          '    with av.open(os.path.join(ROOT, r["path"])) as c:',
          '        x = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])   # (107, 384, 672, 3) uint8 RGB',
          '    x = x[int(r["start"]): int(r["start"]) + int(r["frames"])]',
          '    prefix, future = x[:17], x[17:]   # 输入只给 prefix；不要读字幕、类别或未来帧', '```', '',
          '- 片段 sha256 在 `CANDIDATES.jsonl`（clip_sha256），读前请核对。帧率 = 源帧率（stride 1：23.9–30.1 fps；stride 2：源 47.9–60.1 fps 隔帧取）。',
          '- `candidate_sources.csv`：母片（raw_source，项目相对路径）、源帧率、源总帧数、窗口在母片中的起止帧与步长（WINDOWS_v6，按 id + 片段 sha 对上），longer_mother = 母片在本窗口外还够不够再放一个不重叠的 107 帧窗口（只报告，不另切）。', '',
          '## 文件', '',
          '- `CANDIDATES.jsonl`：匿名 ID ↔ m21 id、事件、WISA 标签、弱线索词、片段 sha、解码信息、筛查命中数。',
          '- `POOL_REASONS.tsv`：池内全部 %d 条的排除原因、严格档旗标、候选阶段去向（cand_drop）、次序名次、是否已查看、丢弃原因。' % F['P0_wisa_ids'],
          '- `FUNNEL.json`：分母与输入文件版本 / sha256（封存名单、H8d、PIQ_CLEAR、隔离组、早期 157、M15 锁、WINDOWS_v6）。',
          '- `code/`：dw016_first.py（全部筛查、次序、联系表、打包）、dw016_screen.py（人物 / 人脸筛查）、作业脚本、提交回执。路径已替换为 `<DW>` / `<USER_SCRATCH>`。', '',
          '## 版本', '', '```', json.dumps(V, indent=1, ensure_ascii=False), '```', '']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L))


def clean(b):
    return b.replace(DW.encode(), b'<DW>').replace(ENV_ROOT.encode(), b'<USER_SCRATCH>')


def pack(out):
    """dw016_first.zip from the files of <out> + code + receipt; absolute paths replaced; deterministic stored zip; external sha256."""
    data = {}
    for f in ('README.md', 'candidate_paths.csv', 'candidate_sources.csv', 'CANDIDATES.jsonl', 'POOL_REASONS.tsv', 'FUNNEL.json', 'SHEETS_INDEX.json'): data[f] = open(os.path.join(out, f), 'rb').read()
    for p in sorted(glob.glob(os.path.join(out, 'sheets', '*.jpg'))): data['sheets/' + os.path.basename(p)] = open(p, 'rb').read()
    for f in ('dw016_first.py', 'dw016_screen.py', 'dw016_first.sbatch', 'RECEIPT_dw016.tsv'):
        if os.path.exists(os.path.join(HERE, f)): data['code/' + f] = open(os.path.join(HERE, f), 'rb').read()
    data = {a: (b if a.endswith('.jpg') else clean(b)) for a, b in data.items()}
    bad = [DW.encode(), b'/scr' + b'atch/', os.environ['USER'].encode()]; em = re.compile(rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+[.][A-Za-z0-9.]+')
    for a, b in data.items():
        if not a.endswith('.jpg'): assert not any(x in b for x in bad) and not em.search(b), a
    data['MANIFEST.sha256'] = ''.join('%s  %s\n' % (sha_b(b), a) for a, b in sorted(data.items())).encode()
    zp = os.path.join(out, 'dw016_first.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:
        for a in sorted(data):
            zi = zipfile.ZipInfo('dw016_first/' + a, date_time=(1980, 1, 1, 0, 0, 0)); zi.external_attr = 0o644 << 16; zi.create_system = 3; z.writestr(zi, data[a])
    with zipfile.ZipFile(zp) as z: assert z.testzip() is None
    s = sha_f(zp); open(zp + '.sha256', 'w').write('%s  dw016_first.zip\n' % s)
    print('DW016_PACK_DONE', json.dumps(dict(zip=rel(zp), sha256=s, bytes=os.path.getsize(zp), files=len(data))), flush=True); return 0


if __name__ == '__main__':
    a = sys.argv
    sys.exit(first(a[2]) if a[1] == 'first' else (pack(a[2]) if a[1] == 'pack' else 2))

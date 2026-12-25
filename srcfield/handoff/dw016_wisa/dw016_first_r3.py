#!/usr/bin/env python3
"""dw016_wisa/dw016_first_r3.py -- session 3 (2026-12-24), user task DW-016, candidate version r3 (r2 = job 1837407, 5 candidates, kept as a record).
READ ONLY on all project data; writes only <out> under srcfield/handoff/dw016_wisa/ and a node-local temp dir removed at the end. CPU only; no GPU,
no training, no model output read. Original videos are never changed (face masks exist only in the returned sheet images).

Changes vs r2 (user adjustments 2026-12-24): action cues also from the frozen WISA-80K catalogue (data/wisa/wisa-80k.json: whole-source caption and
q0 dynamics) besides the training caption, and widened to observable responses (pour, fall / drop, break / shatter, bounce, slide / roll down, hit /
strike, tip / topple, support change); hands, distant people and person-detector false positives are allowed: faces found by Haar (frontal default +
alt2 + profile and mirror) are pixelated in the sheet frames only; captions naming children / babies are excluded; every sheet is eye-checked by session
3 (an unmasked recognisable face or an unsafe frame -> excluded in the pack step, recorded). A cheap per-clip motion proxy (frame-difference energy,
global shift) splits candidates into "prefix calm, change after f17" and "timing unknown"; it is a proxy only, never a confirmed trigger time.

Pool and exclusions = r2 (sealed CLOSE_STRICT_IDS_v1 WISA 2,236; EVENT_ID_H8d events; protected / evaluation classes and flags, 4 former-protected
events, early WISA 157, M15 lock, 224 held-out text-check clips, PIQ_CLEAR / ISOLATED, duplicate event or mother video; strict = any other flag).
Optics labels (reflection, refraction, scattering, interference and diffraction, unnatural light source) stay out (no mechanical action).
Order: sha256('dw016_v1|' + event_id) ascending (unchanged). In that order: clip bytes read (sha = row sha), all 107 frames decoded, sheet frames
0,8,16,20,25,32,45,65,85,106 kept, faces detected and masked, motion proxy computed; the first N_SHOW decodable candidates become review strips R###.
  cand <out>                          review strips + review pages (labels R### only) + CANDS_REVIEW.jsonl + POOL_r3.tsv + FUNNEL_r3_cand.json
  pack <out> <cand dir> <eye.tsv>     first N_TARGET ranks not excluded by the eye check -> anonymous W16r3-001.. ; final sheets (frames only),
                                      candidate_paths.csv, candidate_sources.csv, TIMING_r3.csv, CANDIDATES_r3.jsonl, POOL_REASONS_r3.tsv, FUNNEL_r3.json,
                                      README.md, r2 record + bias note, failure log, code, receipts -> dw016_wisa.zip + .sha256"""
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
CLOSE = MX + '/close/CLOSE_STRICT_IDS_v1.txt'; H8D = EV2 + '/EVENT_ID_H8d.jsonl'; WIN = MX + '/windows/WINDOWS_v6.jsonl'; CAT = DW + '/data/wisa/wisa-80k.json'
EARLY = DW + '/data/wisa/wisa_set.jsonl'; LOCK = EV1 + '/EVENT_LOCK_OLD_v1.jsonl'; HELDC = EV1 + '/heldout_textcheck'
PIQ_PY = ENV_ROOT + '/envs/piq_scorer_par20/bin/python'; SCREEN = HERE + '/dw016_screen_r3.py'
R2_DIR = HERE + '/first_1837407'; R2_FAIL_LOG = HERE + '/logs/slurm-s3-dw016-first-1837391.out'; R2_LOG = HERE + '/logs/slurm-s3-dw016-first-r2-1837407.out'
FORMER = {'V2C_4771072d1150', 'V2C_5d4ec04755a8', 'V2C_5b206c1e7079', 'V2C_086fc27e72a4'}
OPTICS = {'reflection', 'refraction', 'scattering', 'interference and diffraction', 'unnatural light source'}
PROT_CLS = {'c', 'm15_valtest', 'ev_heldout', 'ev_labelling_validation', 'piq', 'other_unlisted'}
CORE_FLAG = re.compile(r'^(protected:|historical_heldout:|former_heldout$|piq_hold_member$)')
SHEET_FR = (0, 8, 16, 20, 25, 32, 45, 65, 85, 106)
N_TARGET = int(os.environ.get('N_TARGET', '64')); N_SHOW = int(os.environ.get('N_SHOW', '88')); SALT = 'dw016_v1|'; ANON = 'W16r3-%03d'
CUES = [('collision', re.compile(r"\b(hit|hits|hitting|strikes?|struck|striking|collid\w*|collision\w*|crash\w*|bounc\w*|knock\w*|smash\w*|impact\w*|slam\w*|"
                                 r"bump\w*|rebound\w*|ricochet\w*|clink\w*|splash\w*|tap|taps|tapped|tapping|punch\w*|kick\w*|hammer\w*|pound\w*)\b", re.I)),
        ('release', re.compile(r"\b(drop|drops|dropped|dropping|falls?|falling|fell|releas\w*|let go|lets go|toss\w*|thrown|throws?|threw|pour\w*|spill\w*|"
                               r"drip\w*|(?:rolls?|rolling|rolled|slides?|sliding|slid|slips?|slipping|slipped) (?:down|off|across|away|along)|launch\w*|"
                               r"flung|flings?|fling\w*|plunge\w*|tumbles? down|dropping)\b", re.I)),
        ('instability', re.compile(r"\b(toppl\w*|tips? over|tipping|tipped|tumbl\w*|collaps\w*|falls? over|fell over|overturn\w*|keels? over|breaks?|breaking|"
                                   r"broke|broken|shatter\w*|crack(?:s|ed|ing)?|burst\w*|snaps?|snapping|snapped|splits?|splitting|crumbl\w*|buckl\w*|"
                                   r"caves? in|gives? way|giving way|wobbl\w*|sag\w*|pulled (?:out|away)|pulls? (?:out|away)|removed|knocked over|"
                                   r"chain reaction|domino\w*|fractur\w*|pops?|popping|popped|explod\w*|rupture\w*)\b", re.I))]
MINOR = re.compile(r"\b(child|children|kid|kids|baby|babies|toddler\w*|infant\w*|boy|boys|girl|girls|teen\w*|minor|minors|schoolchild\w*)\b", re.I)
GEN = re.compile(r"\b(animation|animated|cartoon\w*|cgi|computer[- ]generated|3d (?:render\w*|animation|model\w*|graphic\w*)|rendered|rendering|"
                 r"simulat\w*|video ?game|gameplay|game footage|screen recording|screencast|digital art|illustrat\w*|motion graphic\w*|virtual|"
                 r"synthetic|ai[- ]generated|stop[- ]motion|claymation)\b", re.I)
NEG = re.compile(r"\b(no|without|absence of|not any|devoid of|free of)\b[^.]{0,60}\b(people|person|persons|humans?|characters?|animals?|figures?|individuals?|"
                 r"children|kids?|babies|baby|animation|cgi|rendering|simulation)\b", re.I)


def sha_b(b): return hashlib.sha256(b).hexdigest()
def sha_f(p): return sha_b(open(p, 'rb').read())
def vnum(p): m = re.search(r'_v(\d+)\.jsonl$', p); return int(m.group(1)) if m else -1
def rel(p): return os.path.relpath(p, DW) if p and os.path.isabs(p) else p


def newest(pat):
    fs = sorted(glob.glob(pat), key=vnum); assert fs, pat; return fs[-1]


def src16(x):
    if not x: return None
    b = os.path.basename(str(x)); b = b[5:] if b.startswith('wisa_') else b
    m = re.match(r'([0-9a-f]{16})', b); return m.group(1) if m else None


def denial_free(t):
    """drop sentences that deny something ("there are no visible people ...") before person / generated cues are read."""
    return ' '.join(s for s in re.split(r'(?<=[.!?])\s+', t or '') if not NEG.search(s))


def cues(text):
    hits = {}
    for name, rx in CUES:
        m = list(rx.finditer(text or ''))
        if m: hits[name] = dict(pos=m[0].start(), words=sorted({x.group(0).lower() for x in m}))
    return (min(hits, key=lambda k: hits[k]['pos']) if hits else None), {k: v['words'] for k, v in hits.items()}


def decode_one(a):
    """a = (idx, clip_abs, sha, tmpdir): sha check, decode all frames, keep sheet frames (JPEG q95, full resolution) + motion proxy series."""
    idx, p, sha, td = a
    try:
        import av, io, cv2
        b = open(p, 'rb').read(); s = sha_b(b)
        if s != sha: return dict(idx=idx, ok=False, reason='sha_mismatch')
        fr = {}; n = 0; w = h = None; rate = None; G = []
        with av.open(io.BytesIO(b)) as c:
            st = c.streams.video[0]; rate = float(st.average_rate) if st.average_rate else None
            for f in c.decode(video=0):
                x = f.to_ndarray(format='rgb24')
                if n in SHEET_FR: fr[n] = x
                G.append(cv2.GaussianBlur(cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (112, 64), interpolation=cv2.INTER_AREA).astype(np.float32), (3, 3), 0.8))
                w, h = f.width, f.height; n += 1
        if n != 107: return dict(idx=idx, ok=False, reason='frames_%d' % n)
        for k in SHEET_FR: assert cv2.imwrite(os.path.join(td, '%04d_%03d.jpg' % (idx, k)), cv2.cvtColor(fr[k], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        d = [0.0] + [float(np.mean(np.abs(G[t] - G[t - 1]))) for t in range(1, n)]
        win = cv2.createHanningWindow((112, 64), cv2.CV_32F); sh = [0.0] + [float(np.hypot(*cv2.phaseCorrelate(G[t - 1], G[t], win)[0])) * (w / 112.0) for t in range(1, n)]
        pre = np.array(d[1:17]); base = max(float(np.percentile(pre, 90)), 0.3); onset = None
        for t in range(17, n - 2):
            if min(d[t], d[t + 1], d[t + 2]) >= 3 * base: onset = t; break
        calm = float(np.percentile(pre, 90)) <= 1.0 and float(np.median(sh[1:17])) <= 1.0
        tp = ('calm_prefix_change_after_f17' if calm and onset is not None and onset <= 90 else ('motion_in_prefix' if not calm else 'no_clear_change_after_f17'))
        return dict(idx=idx, ok=True, width=w, height=h, stream_fps=rate, n_frames=n, timing_proxy=tp, proxy_onset=onset, pre_p90=round(float(np.percentile(pre, 90)), 3),
                    post_max=round(float(max(d[17:])), 3), shift_med_px=round(float(np.median(sh[1:])), 3), shift_pre_med_px=round(float(np.median(sh[1:17])), 3))
    except Exception as e:
        return dict(idx=idx, ok=False, reason='decode_error:%s' % type(e).__name__)


def screen(td, idxs, nproc, tag):
    parts = [idxs[k::nproc] for k in range(nproc)]; procs = []; outs = []
    for k, pt in enumerate(parts):
        if not pt: continue
        lf = os.path.join(td, 'scr_in_%s_%d.txt' % (tag, k)); of = os.path.join(td, 'scr_out_%s_%d.json' % (tag, k)); open(lf, 'w').write(''.join('%04d\n' % i for i in pt))
        procs.append(subprocess.Popen([PIQ_PY, '-I', '-B', SCREEN, td, lf, of], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)); outs.append(of)
    for pr in procs:
        o, _ = pr.communicate(timeout=3600); print(o.decode(errors='replace')[-300:], flush=True); assert pr.returncode == 0, 'screen failed'
    out = {}
    for p in outs:
        for i, v in json.load(open(p)).items(): out[int(i)] = v
    assert set(out) == set(idxs), 'screen coverage'; return out


def strip(td, idx, boxes, path):
    """10 sheet frames side by side, 240 px wide each; face boxes (expanded 1.3x) pixelated on the full-resolution frame first; red bar after f16."""
    import cv2
    TW, TH, GAP = 240, 137, 4; tiles = []; nm = 0
    for k in SHEET_FR:
        im = cv2.imread(os.path.join(td, '%04d_%03d.jpg' % (idx, k)))
        for (x, y, w, h) in boxes.get(str(k), []):
            cx, cy = x + w / 2, y + h / 2; w2, h2 = w * 1.3 / 2, h * 1.3 / 2
            x0, y0, x1, y1 = max(0, int(cx - w2)), max(0, int(cy - h2)), min(im.shape[1], int(cx + w2)), min(im.shape[0], int(cy + h2))
            if x1 > x0 and y1 > y0:
                roi = im[y0:y1, x0:x1]; im[y0:y1, x0:x1] = cv2.resize(cv2.resize(roi, (5, 5), interpolation=cv2.INTER_AREA), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST); nm += 1
        tiles.append(cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA))
    W = len(SHEET_FR) * (TW + GAP) + 10; S = np.full((TH, W, 3), 255, np.uint8); x = 0
    for j, (k, t) in enumerate(zip(SHEET_FR, tiles)):
        if k == 20: S[:, x + 2:x + 6] = (0, 0, 200); x += 10
        S[:, x:x + TW] = t; x += TW + GAP
    assert cv2.imwrite(path, S, [cv2.IMWRITE_JPEG_QUALITY, 88]); return nm


def pages(strips, labels, outdir, prefix, scale):
    """pages of 8 rows: label column + strip (scaled); header with frame indices. Frames only."""
    import cv2
    per = 8; names = []
    for pg in range(0, len(strips), per):
        rows = [cv2.imread(p) for p in strips[pg:pg + per]]; rows = [cv2.resize(r, (int(r.shape[1] * scale), int(r.shape[0] * scale)), interpolation=cv2.INTER_AREA) for r in rows]
        LW, HH = 110, 26; W = LW + rows[0].shape[1] + 8; RH = rows[0].shape[0]; H = HH + len(rows) * (RH + 8) + 8
        im = np.full((H, W, 3), 255, np.uint8); TW = int(round(244 * scale))
        for j, k in enumerate(SHEET_FR):
            x = LW + j * TW + (int(10 * scale) if k >= 20 else 0); cv2.putText(im, 'f%d' % k, (x + TW // 2 - 14, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for i, (r, lab) in enumerate(zip(rows, labels[pg:pg + per])):
            y = HH + i * (RH + 8); im[y:y + RH, LW:LW + r.shape[1]] = r
            cv2.putText(im, lab, (6, y + RH // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        nm = '%s_p%02d.jpg' % (prefix, pg // per + 1); assert cv2.imwrite(os.path.join(outdir, nm), im, [cv2.IMWRITE_JPEG_QUALITY, 85]); names.append(dict(page=nm, rows=list(labels[pg:pg + per])))
    return names


def cand(out):
    os.makedirs(os.path.join(out, 'strips')); os.makedirs(os.path.join(out, 'review')); t0 = time.strftime('%F %T %Z'); J = os.environ.get('SLURM_JOB_ID')
    relp = open(DW + '/srcfield/handoff/mix21/CURRENT_RELEASE').read().strip(); sys.path.insert(0, os.path.join(DW, relp)); import data_gate as DG, mix21_text as MT
    os.environ['MIX21_QC_SELECT'] = os.environ.get('MIX21_QC_SELECT') or DG.current_select()
    clear_p = newest(PX + '/PIQ_CLEAR_v*.jsonl'); iso_p = newest(PX + '/ISOLATED_GROUPS_v*.jsonl')
    V = dict(at=t0, job=J, version='r3', release=relp, close=dict(path=rel(CLOSE), sha256=sha_f(CLOSE)), h8d=dict(path=rel(H8D), sha256=sha_f(H8D)),
             newer_event_maps=sorted(rel(p) for p in glob.glob(EV2 + '/EVENT_ID_H8[e-z]*.jsonl')), piq_clear=dict(path=rel(clear_p), sha256=sha_f(clear_p)),
             isolated=dict(path=rel(iso_p), sha256=sha_f(iso_p)), early157=dict(path=rel(EARLY), sha256=sha_f(EARLY)), lock=dict(path=rel(LOCK), sha256=sha_f(LOCK)),
             windows=dict(path=rel(WIN), sha256=sha_f(WIN)), catalogue=dict(path=rel(CAT), sha256=sha_f(CAT)), salt=SALT, n_target=N_TARGET, n_show=N_SHOW)
    ids = [l.strip() for l in open(CLOSE) if l.strip()]; P0 = [i for i in ids if i.startswith('m21_wisa_')]; assert len(set(P0)) == len(P0)
    V['close_counts'] = dict(collections.Counter(i.split('_')[1] for i in ids))
    H = {}; comp = collections.defaultdict(list); bad_id = 0
    for l in open(H8D):
        r = json.loads(l); k = r['key']
        if k.split('|')[0].startswith('nv'): continue
        mid = 'm21_wisa_' + sha_b(k.encode())[:12]; bad_id += r.get('m21_id') != mid
        H.setdefault(mid, []).append(r); comp[r['event_id']].append(r)
    V['h8d_wisa'] = dict(keys=sum(len(v) for v in comp.values()), events=len(comp), m21_id_mismatch=bad_id)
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
    iso_sha = {m['sha256'] for l in open(iso_p) for m in (json.loads(l).get('members') or []) if m.get('sha256')}
    catl = json.load(open(CAT)); cat16 = collections.defaultdict(list)
    for x in catl: cat16[src16(x.get('video_name'))].append(x)
    V['protected_sources'] = dict(early157_src=len(e157), lock_src=len(lock), heldout_textcheck_clips=len(HC), piq_clear_rows=len(clear), isolated_member_shas=len(iso_sha), catalogue_rows=len(catl))
    led, eff, excl, up = DG.effective(); Ed = {r['id']: r for r in eff}; Ld = {r['id']: r for r in led}
    Wd = {}
    for l in open(WIN):
        x = json.loads(l)
        if x.get('id'): Wd.setdefault((x['id'], x.get('clip_sha256')), x)
    rows = []; seen_ev = {}; seen_src = {}
    for i in sorted(P0):
        e = Ed.get(i); st = 'effective' if e else ('ledger_only' if i in Ld else 'missing'); e = e or Ld.get(i) or {}
        hr = H.get(i) or []; core = []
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
        s0 = src16(e.get('source_id')) or src16(e.get('clip')); w = Wd.get((i, sha)) or {}; rs = w.get('raw_source_sha256')
        if s0 and s0 in seen_src: core.append('duplicate_mother_in_pool:' + seen_src[s0])
        if rs and rs in seen_src: core.append('duplicate_mother_sha_in_pool:' + seen_src[rs])
        if ev: seen_ev.setdefault(ev, i)
        if s0: seen_src.setdefault(s0, i)
        if rs: seen_src.setdefault(rs, i)
        of = [f for f in fl if not CORE_FLAG.match(f)]; strict = core + (['flag:' + '+'.join(of)] if of else [])
        cx = cat16.get(s0) or []; cx = [c for c in cx if c.get('video_name') == os.path.basename(str(e.get('source_id')))] or cx
        rows.append(dict(id=i, state=st, event_id=ev, label=e.get('label'), clip=e.get('clip'), clip_sha256=sha, clip_fps=e.get('clip_fps'), stride=e.get('stride'),
                         source_id=e.get('source_id'), batch=e.get('batch'), prompt_sha256=e.get('prompt_sha256'), comp_size=len(members), core=core, strict=strict,
                         cat_n=len(cx), cat=(cx[0] if len(cx) == 1 else None), raw_source=w.get('raw_source'), raw_source_sha256=rs, raw_fps=w.get('raw_fps'),
                         raw_n_frames=w.get('raw_n_frames'), src_start_frame=w.get('start_frame'), src_end_frame=w.get('end_frame'), src_stride=w.get('stride')))
    del catl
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
        g = got.get(r['id']); c = r.pop('cat'); ctext = (c or {}).get('captions') or ''; q0 = ((c or {}).get('physical_annotation') or {}).get('q0') or ''
        r['caption_found'] = int(g is not None); r['catalogue_found'] = int(c is not None); r['cat_label'] = (c or {}).get('label'); r['q0'] = q0
        pc_, hc_ = cues(ctext); pt_, ht_ = cues(g[1] if g else '')
        r['cue'] = pc_ or pt_ or ('collision' if re.search(r'\bcollision\b', q0, re.I) else None)
        r['cue_src'] = 'catalogue_caption' if pc_ else ('training_caption' if pt_ else ('catalogue_q0' if r['cue'] else ''))
        r['cue_words'] = dict(catalogue=hc_, training=ht_)
        txt = denial_free(ctext) + ' ' + (g[1] if g else ''); gtxt = denial_free(ctext) + ' ' + ((g[0] + ' ' + g[1]) if g else '')
        r['minor_cue'] = sorted({m.group(0).lower() for m in MINOR.finditer(txt)}); r['gen_cue'] = sorted({m.group(0).lower() for m in GEN.finditer(gtxt)})
        r['order_key'] = sha_b((SALT + r['event_id']).encode()) if r['event_id'] else None
        if r['strict']: r['cand_drop'] = 'excluded'
        elif r['label'] in OPTICS: r['cand_drop'] = 'optics_label'
        elif not r['cue']: r['cand_drop'] = 'no_action_cue'
        elif r['minor_cue']: r['cand_drop'] = 'minor_cue'
        elif r['gen_cue']: r['cand_drop'] = 'generated_cue'
        else: r['cand_drop'] = ''
    def evs(rs): return len({r['event_id'] for r in rs if r['event_id']})
    core_ok = [r for r in rows if not r['core']]; strict_ok = [r for r in rows if not r['strict']]; elig = sorted([r for r in rows if not r['cand_drop']], key=lambda r: r['order_key'])
    F = dict(P0_wisa_ids=len(rows), P0_events=evs(rows), state=dict(collections.Counter(r['state'] for r in rows)),
             core_excluded=len(rows) - len(core_ok), core_reasons_ids=dict(collections.Counter(x.split(':')[0] for r in rows for x in r['core'])),
             m15_lock_reasons=dict(collections.Counter(rr for r in rows for x in r['core'] if x.startswith('m15_lock_overlap:') for rr in x.split(':', 1)[1].split('+'))),
             core_kept_ids=len(core_ok), core_kept_events=evs(core_ok), strict_extra_excluded=len(core_ok) - len(strict_ok), strict_kept_ids=len(strict_ok), strict_kept_events=evs(strict_ok),
             strict_training_caption_found=sum(r['caption_found'] for r in strict_ok), strict_catalogue_found=sum(r['catalogue_found'] for r in strict_ok),
             strict_catalogue_ambiguous=sum(1 for r in strict_ok if r['cat_n'] > 1), cand_drop=dict(collections.Counter(r['cand_drop'] for r in strict_ok)),
             eligible=len(elig), eligible_events=evs(elig), eligible_cue=dict(collections.Counter(r['cue'] for r in elig)), eligible_cue_src=dict(collections.Counter(r['cue_src'] for r in elig)),
             eligible_label=dict(collections.Counter(r['label'] for r in elig).most_common()))
    print('DW016_R3_META', json.dumps(F), flush=True)
    td = os.path.join(os.environ.get('TMPDIR') or '/tmp', 'dw016_r3_%s' % J); os.makedirs(td); NP = int(os.environ.get('SLURM_CPUS_PER_TASK', '8')); CH = 48
    shown = []; dec = []; dropped = collections.Counter(); pos = 0
    try:
        with Pool(NP) as pl:
            while len(shown) < N_SHOW and pos < len(elig):
                chunk = elig[pos:pos + CH]; pos += len(chunk)
                for r in chunk: r['_idx'] = len(dec); dec.append(r)
                D = {d['idx']: d for d in pl.map_async(decode_one, [(r['_idx'], os.path.join(DW, r['clip']), r['clip_sha256'], td) for r in chunk], chunksize=1).get(timeout=3600)}
                ok = sorted(k for k, d in D.items() if d['ok']); S = screen(td, ok, NP, 'c%d' % pos) if ok else {}
                for r in chunk:
                    d = D[r['_idx']]; r['decode'] = {k: v for k, v in d.items() if k != 'idx'}
                    if not d['ok']: r['drop'] = d['reason']; dropped[d['reason'].split(':')[0]] += 1; continue
                    if len(shown) >= N_SHOW: r['drop'] = 'beyond_review_set'; continue
                    sc = S[r['_idx']]; r['faces'] = sc['n_face_boxes']; r['hog_person'] = sc['hog_person']; r['rank'] = len(shown) + 1
                    r['masked'] = strip(td, r['_idx'], sc['boxes'], os.path.join(out, 'strips', 'R%03d.jpg' % r['rank'])); shown.append(r)
                print('DW016_R3_CHUNK', json.dumps(dict(examined=len(dec), shown=len(shown), dropped=dict(dropped))), flush=True)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    rp = pages([os.path.join(out, 'strips', 'R%03d.jpg' % r['rank']) for r in shown], ['R%03d' % r['rank'] for r in shown], os.path.join(out, 'review'), 'review', 0.75)
    F.update(examined_in_order=len(dec), decode_failed=dict(dropped), review_set=len(shown), last_review_order_rank=(elig.index(shown[-1]) + 1) if shown else None,
             eligible_not_examined=len(elig) - len(dec), review_timing_proxy=dict(collections.Counter(r['decode']['timing_proxy'] for r in shown)),
             review_with_face_mask=sum(1 for r in shown if r['masked']), review_hog_person=sum(1 for r in shown if r['hog_person']))
    keep = ['rank', 'id', 'event_id', 'label', 'cat_label', 'q0', 'cue', 'cue_src', 'cue_words', 'clip', 'clip_sha256', 'clip_fps', 'stride', 'source_id', 'batch', 'comp_size',
            'order_key', 'decode', 'faces', 'masked', 'hog_person', 'raw_source', 'raw_source_sha256', 'raw_fps', 'raw_n_frames', 'src_start_frame', 'src_end_frame', 'src_stride']
    with open(os.path.join(out, 'CANDS_REVIEW.jsonl'), 'w') as f:
        for r in shown: f.write(json.dumps({k: r.get(k) for k in keep}, sort_keys=True) + '\n')
    rank = {r['id']: k + 1 for k, r in enumerate(elig)}
    with open(os.path.join(out, 'POOL_r3.tsv'), 'w', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['id', 'event_id', 'label', 'state', 'core_excluded', 'core_reasons', 'strict_excluded', 'strict_extra', 'training_caption', 'catalogue', 'cue', 'cue_src', 'minor_cue',
                    'gen_cue', 'cand_drop', 'order_rank', 'examined', 'decode_drop', 'review_rank'])
        for r in rows:
            w.writerow([r['id'], r['event_id'], r['label'], r['state'], int(bool(r['core'])), ';'.join(r['core']), int(bool(r['strict'])), ';'.join(x for x in r['strict'] if x not in r['core']),
                        r['caption_found'], r['catalogue_found'], r['cue'] or '', r['cue_src'], int(bool(r['minor_cue'])), int(bool(r['gen_cue'])), r['cand_drop'], rank.get(r['id'], ''),
                        int('_idx' in r), r.get('drop', ''), r.get('rank', '')])
    json.dump(dict(versions=V, funnel=F, review_pages=rp), open(os.path.join(out, 'FUNNEL_r3_cand.json'), 'w'), indent=1)
    print('DW016_R3_CAND_DONE', json.dumps(dict(funnel=F))[:5000], flush=True); return 0


def clean(b): return b.replace(DW.encode(), b'<DW>').replace(ENV_ROOT.encode(), b'<USER_SCRATCH>')


def pack(out, cd, eye):
    import cv2
    os.makedirs(os.path.join(out, 'sheets')); J = os.environ.get('SLURM_JOB_ID')
    C = [json.loads(l) for l in open(os.path.join(cd, 'CANDS_REVIEW.jsonl'))]; FC = json.load(open(os.path.join(cd, 'FUNNEL_r3_cand.json')))
    E = {}
    for l in open(eye):
        if l.strip() and not l.startswith('#'): k, why = l.rstrip('\n').split('\t', 1); E[int(k)] = why
    assert set(E) <= {c['rank'] for c in C}, 'eye ranks'
    sel = [c for c in C if c['rank'] not in E][:N_TARGET]
    for k, c in enumerate(sel, 1): c['anon_id'] = ANON % k
    sh = pages([os.path.join(cd, 'strips', 'R%03d.jpg' % c['rank']) for c in sel], [c['anon_id'] for c in sel], os.path.join(out, 'sheets'), 'sheet', 0.6)
    with open(os.path.join(out, 'candidate_paths.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['id', 'event', 'rig', 'view', 'category', 'path', 'start', 'fps', 'frames'])
        for c in sel: w.writerow([c['anon_id'], c['event_id'], 'wisa_src_' + (src16(c['source_id']) or 'na'), 'single', 'weak_' + c['cue'], c['clip'], 0, c['clip_fps'], 107])
    with open(os.path.join(out, 'candidate_sources.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); K = ['raw_source', 'raw_source_sha256', 'raw_fps', 'raw_n_frames', 'src_start_frame', 'src_end_frame', 'src_stride']
        w.writerow(['id', 'clip_sha256', 'clip_fps', 'stride'] + K + ['longer_mother'])
        for c in sel:
            lm = '' if c['raw_n_frames'] is None or c['src_stride'] is None else int(c['raw_n_frames'] >= 2 * 107 * int(c['src_stride']))
            w.writerow([c['anon_id'], c['clip_sha256'], c['clip_fps'], c['stride']] + [c[k] for k in K] + [lm])
    with open(os.path.join(out, 'TIMING_r3.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(['id', 'timing_list', 'proxy', 'note'])
        for c in sel:
            tp = c['decode']['timing_proxy']; w.writerow([c['anon_id'], 'proxy_after_f17' if tp == 'calm_prefix_change_after_f17' else 'timing_unknown', tp, 'motion proxy only; trigger time NOT verified'])
    with open(os.path.join(out, 'CANDIDATES_r3.jsonl'), 'w') as f:
        for c in sel: f.write(json.dumps(c, sort_keys=True) + '\n')
    with open(os.path.join(out, 'EYE_CHECK_r3.tsv'), 'w') as f:
        f.write('review_rank\tid\tresult\n')
        for c in C: f.write('R%03d\t%s\t%s\n' % (c['rank'], c['id'], E.get(c['rank'], 'kept' if c in sel else 'reserve_not_used')))
    F = FC['funnel']; F.update(eye_excluded=len(E), eye_reasons=dict(collections.Counter(E.values())), selected=len(sel), sheets=len(sh),
                               selected_timing=dict(collections.Counter('proxy_after_f17' if c['decode']['timing_proxy'] == 'calm_prefix_change_after_f17' else 'timing_unknown' for c in sel)),
                               selected_cue=dict(collections.Counter(c['cue'] for c in sel)), selected_cue_src=dict(collections.Counter(c['cue_src'] for c in sel)),
                               selected_masked=sum(1 for c in sel if c['masked']), selected_label=dict(collections.Counter(c['label'] for c in sel).most_common()))
    V = FC['versions']; V['pack_job'] = J
    json.dump(dict(versions=V, funnel=F, sheets=sh), open(os.path.join(out, 'FUNNEL_r3.json'), 'w'), indent=1)
    shutil.copy(os.path.join(cd, 'POOL_r3.tsv'), os.path.join(out, 'POOL_REASONS_r3.tsv'))
    readme(out, F, V, sel)
    data = {}
    for f in ('README.md', 'candidate_paths.csv', 'candidate_sources.csv', 'TIMING_r3.csv', 'CANDIDATES_r3.jsonl', 'POOL_REASONS_r3.tsv', 'FUNNEL_r3.json', 'EYE_CHECK_r3.tsv'):
        data[f] = open(os.path.join(out, f), 'rb').read()
    for p in sorted(glob.glob(os.path.join(out, 'sheets', '*.jpg'))): data['sheets/' + os.path.basename(p)] = open(p, 'rb').read()
    for f in ('README.md', 'FUNNEL.json', 'POOL_REASONS.tsv', 'CANDIDATES.jsonl', 'candidate_paths.csv'): data['history/r2_job1837407/' + f] = open(os.path.join(R2_DIR, f), 'rb').read()
    data['history/r2_job1837407/BIAS_NOTE.md'] = R2_NOTE.encode()
    data['history/logs/slurm-s3-dw016-first-1837391.out'] = open(R2_FAIL_LOG, 'rb').read(); data['history/logs/slurm-s3-dw016-first-r2-1837407.out'] = open(R2_LOG, 'rb').read()
    for f in ('dw016_first.py', 'dw016_screen.py', 'dw016_first.sbatch', 'dw016_first_r3.py', 'dw016_screen_r3.py', 'dw016_r3.sbatch', 'RECEIPT_dw016.tsv',
              'SNAPSHOT_first.sha256', 'SNAPSHOT_first_r2.sha256', 'SNAPSHOT_r3_cand.sha256', 'SNAPSHOT_r3_pack.sha256'):
        if os.path.exists(os.path.join(HERE, f)): data['code/' + f] = open(os.path.join(HERE, f), 'rb').read()
    for p in sorted(glob.glob(os.path.join(HERE, 'logs', 'slurm-s3-dw016-r3*.out'))): data['history/logs/' + os.path.basename(p)] = open(p, 'rb').read()
    data = {a: (b if a.endswith('.jpg') else clean(b)) for a, b in data.items()}
    bad = [DW.encode(), b'/scr' + b'atch/', os.environ['USER'].encode()]; em = re.compile(rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+[.][A-Za-z0-9.]+')
    for a, b in data.items():
        if not a.endswith('.jpg'): assert not any(x in b for x in bad) and not em.search(b), a
    data['MANIFEST.sha256'] = ''.join('%s  %s\n' % (sha_b(b), a) for a, b in sorted(data.items())).encode()
    zp = os.path.join(out, 'dw016_wisa.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:
        for a in sorted(data):
            zi = zipfile.ZipInfo('dw016_wisa/' + a, date_time=(1980, 1, 1, 0, 0, 0)); zi.external_attr = 0o644 << 16; zi.create_system = 3; z.writestr(zi, data[a])
    with zipfile.ZipFile(zp) as z: assert z.testzip() is None
    s = sha_f(zp); open(zp + '.sha256', 'w').write('%s  dw016_wisa.zip\n' % s)
    print('DW016_R3_PACK_DONE', json.dumps(dict(zip=rel(zp), sha256=s, bytes=os.path.getsize(zp), files=len(data), funnel=F))[:5000], flush=True); return 0


R2_NOTE = """# r2（作业 1837407）保留说明：5 条，有筛选偏差，不作为首批

- r2 的动作线索只读训练字幕。训练字幕（c1）用词刻意保守，多写成 "shifts slightly" 一类，严格档 2,036 条中只有 31 条命中碰撞 / 释放 / 失稳动词。这是字幕风格造成的漏检，不说明 WISA 里没有交互。
- r2 的人物筛查把 HOG 行人检测和任一 Haar 命中都当作排除：27 条里丢掉 22 条，绝大多数是检测误报，也去掉了带手部动作的片段。
- 因此 r2 的 5 条偏向“字幕里恰好有动作动词、画面里没有任何类人纹理”的片段，不能代表池子。r3 改用 WISA-80K 目录字幕 + q0 + 训练字幕，扩大可观察响应词表，并改成只在联系表上对检出的人脸打码、加目检。
- r2 的匿名 ID（W16-001..005）与 r3（W16r3-001..）不是同一套，不要混用。
"""


def readme(out, F, V, sel):
    cr = F['core_reasons_ids']; L = []
    L += ['# DW-016 WISA 实拍候选 r3（dw016_wisa）', '',
          '会话 3，候选作业 %s，打包作业 %s，%s。只读项目数据；不用 GPU、不训练、不读模型结果。仅供本项目私下验收：不含原视频、权重、字幕原文或已核定的事件时刻。' % (V['job'], V.get('pack_job'), V['at']), '',
          '## 分母（元数据）', '',
          '- 池：封存名单 `%s`（sha256 `%s`）中 WISA %d 条 = %d 个 EVENT_ID_H8d 事件（每事件 1 条；27,396 是映射键，不是事件）。' % (V['close']['path'], V['close']['sha256'], F['P0_wisa_ids'], F['P0_events']),
          '- 核心排除 %d 条（一条可多因）：%s。M15 锁表原因：%s。' % (F['core_excluded'], ', '.join('%s %d' % kv for kv in sorted(cr.items(), key=lambda x: -x[1])), json.dumps(F['m15_lock_reasons'], ensure_ascii=False)),
          '- **去掉保护 / 评测 / 早期 157 / M15 / 留出 / PIQ 重叠后，独立训练事件 %d 个（%d 条）。** 严格档（任一其他旗标也排除）再去 %d → %d 个事件。' % (F['core_kept_events'], F['core_kept_ids'], F['strict_extra_excluded'], F['strict_kept_events']),
          '- 严格档内：训练字幕 %d / 目录（WISA-80K）匹配 %d（多义 %d）；候选阶段去向：%s。' % (F['strict_training_caption_found'], F['strict_catalogue_found'], F['strict_catalogue_ambiguous'], json.dumps(F['cand_drop'], ensure_ascii=False)),
          '- 可入选 %d 条（%d 个事件）；首个线索：%s；线索来源：%s。' % (F['eligible'], F['eligible_events'], json.dumps(F['eligible_cue'], ensure_ascii=False), json.dumps(F['eligible_cue_src'], ensure_ascii=False)),
          '- 固定次序 sha256("%s" + event_id) 逐条：查看 %d，解码失败 %s，目检集 %d 条（最后一条排可入选第 %s），未查看 %d 条留后批。' % (
              V['salt'], F['examined_in_order'], json.dumps(F['decode_failed']), F['review_set'], F['last_review_order_rank'], F['eligible_not_examined']),
          '- 目检（会话 3 逐页看联系表）：排除 %d（%s）；取前 %d 条 → **本批 %d 条**，匿名 ID %s 起。' % (F['eye_excluded'], json.dumps(F['eye_reasons'], ensure_ascii=False), N_TARGET, F['selected'], ANON % 1),
          '- 本批类别（弱）：%s；线索来源：%s；时刻代理：%s；联系表上打码人脸的行：%d。' % (json.dumps(F['selected_cue']), json.dumps(F['selected_cue_src']), json.dumps(F['selected_timing']), F['selected_masked']), '',
          '## 都是弱候选，不是已确认事件', '',
          '- 类别只来自字幕动词（目录字幕描述的是整段源视频，约 10 秒，不是本 107 帧窗口；训练字幕刻意保守），不是触发标注。',
          '- **时刻：没有任何一条核定过“前 17 帧尚未发生、后 90 帧可见”。** TIMING_r3.csv 给的是帧差代理：proxy_after_f17 = 前缀帧差平静、第 17 帧后出现持续变化；其余一律 timing_unknown（真实运动样本，可用于训练，时刻未知）。代理会被相机运动、水面、火焰骗。',
          '- 实拍：无字段；按字幕中的生成 / CG / 仿真词排除（否定句先剔除），其余为“推定实拍、未核”。',
          '- 装置：WISA 没有装置 / 视角字段。rig = WISA 源视频（母片）id 前 16 位十六进制；每事件、每母片只留 1 条（H8d 事件分量已含 session 5 的同源 / 同场合合并）。view 一律 single。',
          '- 人物：允许手部、远景人物、人体检测误报；Haar 正脸（default + alt2）/ 侧脸（含镜像）检出的框只在联系表帧上打马赛克，原视频不改；字幕提到儿童 / 婴儿的排除；会话 3 逐页目检，仍可辨认的脸或无法安全判读的行排除（EYE_CHECK_r3.tsv）。', '',
          '## 联系表 `sheets/sheet_pNN.jpg`', '',
          '每页 8 行；每行一个匿名 ID 的原窗口第 0, 8, 16 | 20, 25, 32, 45, 65, 85, 106 帧，各约 144 px 宽；红线 = 第 16 帧（前缀末帧）与第 20 帧之间。表上只有帧和匿名 ID。', '',
          '## 给会话 1：`candidate_paths.csv`', '',
          '列 id（匿名）, event（H8d event_id）, rig, view, category（weak_*，字幕弱线索，只作分层，**不要作为预测器输入**）, path（项目根下相对路径，真实训练片段 mp4，107 帧）, start（片段内起始帧 0）, fps（原生帧率）, frames（107）。不含字幕、时刻。', '',
          '```python', 'import csv, os, av, numpy as np',
          'for r in csv.DictReader(open("candidate_paths.csv")):',
          '    with av.open(os.path.join(ROOT, r["path"])) as c:      # ROOT = Dynamic_World 项目根',
          '        x = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])   # (107, 384, 672, 3) uint8 RGB',
          '    x = x[int(r["start"]): int(r["start"]) + int(r["frames"])]',
          '    prefix, future = x[:17], x[17:]   # 预测器输入只用 prefix', '```', '',
          '- 读前核对 `CANDIDATES_r3.jsonl` 的 clip_sha256。stride 1 = 源 23.9–30.1 fps 连续帧；stride 2 = 源 47.9–60.1 fps 隔帧。',
          '- `candidate_sources.csv`：母片 raw_source（项目相对路径）、sha256、源帧率 / 总帧数、窗口起止帧与步长（WINDOWS_v6）；longer_mother = 母片总帧数 ≥ 2 × 107 × 步长（另有不重叠窗口的空间，只报告，不另切）。', '',
          '## 文件', '',
          '- `POOL_REASONS_r3.tsv`：池内 %d 条逐条：排除原因、严格档旗标、是否有字幕 / 目录、线索、未成年 / 生成词、候选去向、次序名次、是否查看、解码失败、目检集名次。' % F['P0_wisa_ids'],
          '- `FUNNEL_r3.json`：全部分母和输入文件版本 / sha256。`EYE_CHECK_r3.tsv`：目检集每行结果。`CANDIDATES_r3.jsonl`：匿名 ID ↔ m21 id、事件、标签、线索词、解码与代理数值、打码框数。',
          '- `history/`：r2 的 5 条（作业 1837407）及其偏差说明、失败作业 1837391 的日志（excluded-node 上环境缺 numpy，未运行主体）、r3 作业日志。',
          '- `code/`：r2 / r3 全部脚本、作业脚本、提交校验表和回执（路径已替换为 `<DW>` / `<USER_SCRATCH>`）。重建：`dw016_first_r3.py cand <out>` → 目检表 → `dw016_first_r3.py pack <out> <cand> <eye.tsv>`。', '',
          '## 版本', '', '```', json.dumps(V, indent=1, ensure_ascii=False), '```', '']
    open(os.path.join(out, 'README.md'), 'w').write('\n'.join(L))


if __name__ == '__main__':
    a = sys.argv
    sys.exit(cand(a[2]) if a[1] == 'cand' else (pack(a[2], a[3], a[4]) if a[1] == 'pack' else 2))

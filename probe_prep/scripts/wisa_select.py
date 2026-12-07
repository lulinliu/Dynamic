#!/usr/bin/env python3
"""wisa_select.py -- candidate WISA-80K clips for the generation / motion-error analysis set (base H3 never trained on WISA; the original
mt3 fm arm did, so for fm this set would have to avoid RULES_nvwisa 1.2's held-out stems, which are not in the snapshot).
Rules (fixed before looking at any video): fps >= 23.9 and duration >= 107 / 24 s (one 107-frame 24 FPS window without repeated frames, as the
nvwisa W1 rule), text_bbox_num == 0, visual_quality_score >= its median over the eligible clips, motion_score_v2 between its 25th and 90th
percentile (moving, not chaotic). Per label (17 labels) the 24 eligible clips with the smallest md5(video_name) are candidates; the static-
camera check (wisa_clips.py) then keeps the first 10 per label. -> data/wisa/candidates.txt, data/wisa/candidates.jsonl
A second, disjoint set (2026-12-06, data/wisa/x2): the SAME rules and thresholds; env WISA_SKIP = how many of the md5-ordered eligible clips per
label are skipped (24 = the first set's candidates), WISA_NCAND = how many are taken after them, WISA_OUT = where the two files go (never the
first set's folder when WISA_SKIP > 0)."""
import os, json, csv, hashlib, collections
import numpy as np
D = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/data/wisa'; NCAND = int(os.environ.get('WISA_NCAND', '24')); SKIP = int(os.environ.get('WISA_SKIP', '0'))
OUT = os.environ.get('WISA_OUT', D); assert SKIP == 0 or os.path.abspath(OUT) != os.path.abspath(D), 'a second selection must not overwrite the first set'
assert os.environ.get('SLURM_JOB_ID') or SKIP == 0, 'run inside a Slurm job'
J = json.load(open(D + '/wisa-80k.json')); idx = {r['video_name'] for r in csv.DictReader(open(D + '/zip_index.tsv'), delimiter='\t')}
ok = [r for r in J if r['video_name'] in idx and (r.get('fps') or 0) >= 23.9 and (r.get('duration') or 0) >= 107 / 24 and (r.get('text_bbox_num') or 0) == 0
      and r.get('motion_score_v2') is not None and r.get('visual_quality_score') is not None]
vq = np.median([r['visual_quality_score'] for r in ok]); ms = np.percentile([r['motion_score_v2'] for r in ok], [25, 90])
ok = [r for r in ok if r['visual_quality_score'] >= vq and ms[0] <= r['motion_score_v2'] <= ms[1]]
by = collections.defaultdict(list)
for r in ok: by[r['label']].append(r)
cand = []
for lab, rs in sorted(by.items()):
    rs.sort(key=lambda r: hashlib.md5(r['video_name'].encode()).hexdigest()); cand += rs[SKIP:SKIP + NCAND]
os.makedirs(OUT, exist_ok=True)
open(OUT + '/candidates.txt', 'w').writelines(r['video_name'] + '\n' for r in cand)
with open(OUT + '/candidates.jsonl', 'w') as f:
    for r in cand: f.write(json.dumps(dict(video_name=r['video_name'], label=r['label'], fps=r['fps'], duration=r['duration'], width=r.get('width'), height=r.get('height'),
                                           motion_score_v2=r['motion_score_v2'], visual_quality_score=r['visual_quality_score'], captions=r.get('captions'))) + '\n')
print('eligible', len(ok), 'vq median %.2f motion_v2 p25-p90 %.2f-%.2f' % (vq, *ms), 'candidates', len(cand), 'skip', SKIP, {k: (len(v), max(0, min(NCAND, len(v) - SKIP))) for k, v in sorted(by.items())}, '(label: eligible, taken)')

#!/usr/bin/env python3
"""own16_read.py DUMP_DIR NAME GATE_SUMMARY.json HEAD OUT.json -- own16 diagnostic: per-clip reading of the known failure clips (post hoc cases; not
part of any criterion). Reads the dumps eval_gt.py wrote for NAME (tasks_<NAME>.npz, still_<NAME>.npz), frames <= 68, and prints the versions
side by side per clip -- the first version is the gate-drop arm, then the archived arm of the same head, the no-state arm, the true-state arm, the
frozen H3 and the real video:
  background  static bodies of class 0: share of rows where the body 'left' its frame-16 place (RMS inside the frame-16 mask > 30) on a place that
              nothing covers in the real video (< 5 %); the GATED bodies (the large bodies at rest whose carriers the gate removes) apart, with the
              mean RMS inside their masks (a drifting platform shows as a high RMS here)
  motion      bodies that move in the context (class 1): found share and hit1 (within 1 token), split by 'owns a token at frame 16' or not
  struck      class-2 bodies: moved rows, loose recall, strict recall (found), right-place recall; before the onset: false alarms on a free place
Which bodies are gated comes from the gate record (context and write record only). Ground-truth classes are used to group the rows of this
description, as in M31. CPU."""
import os, sys, json, glob
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dyn as TD, h3rig as H3
dump, name, gsum, head, outp = sys.argv[1:6]; DW = H3.DW; TAU, TTR = 30.0, TD.TTR; log = lambda *a: print(*a, flush=True); assert H3.SUB.rstrip('/').endswith('mt3sub30') and not os.path.exists(outp)
g, stems, scene, held = TD.load_gt(H3.SUB + '/lpd', torch.device('cpu')); zm = np.load(H3.SUB + '/lpd/maskseq_test.npz'); mci = [int(c) for c in zm['ci']]; fr = [int(f) for f in zm['frames']]; MASK = zm['mask']
T = np.load('%s/tasks_%s.npz' % (dump, name)); S = np.load('%s/still_%s.npz' % (dump, name)); vers = [str(v) for v in S['vers']]; assert vers == [str(v) for v in T['vers']]
TR = T['rows']; TR = TR[TR[:, 2] <= TTR]; SR = S['rows']; SR = SR[SR[:, 2] <= TTR]; GS = json.load(open(gsum))['heads'][head]['clips']; PK = {int(c['ci']): c for c in json.load(open(DW + '/runs/lpd-four/pick30b.json'))['clips']}
short = lambda v: 'gate-drop' if 'own16-' in v else v.split('/')[-1].replace('carry-lora-30-', '').replace('four-', ''); res = dict(name=name, head=head, versions=[short(v) for v in vers], clips={}); f3 = lambda x: '  -  ' if x is None else '%.3f' % x
tk = {(int(r[0]), int(r[1]), int(r[2])): i for i, r in enumerate(TR)}
for ci in sorted(set(int(c) for c in SR[:, 0]) | set(int(c) for c in TR[:, 0])):
    gated = [int(b) for b in GS[str(ci)]['gated_bodies']]; M = MASK[mci.index(ci)]; dh = np.linalg.norm(TD.held_d(g, ci).numpy(), axis=-1); cls = {int(k): v['cls'] for k, v in PK[ci]['bodies'].items()}; nt16 = {int(k): v.get('ntok16', 0) for k, v in PK[ci]['bodies'].items()}
    s = SR[SR[:, 0] == ci]; t = TR[TR[:, 0] == ci]; cov = {}
    for r in s:
        b, f = int(r[1]), int(r[2]); j = fr.index(TD.REF + f); m16 = np.asarray(M[0]) == b + 1; cov[(b, f)] = float(((np.asarray(M[j]) > 0) & (np.asarray(M[j]) != b + 1))[m16].mean()) if m16.any() else 0.0
    sb = s[:, 1].astype(int); sf = s[:, 2].astype(int); c0m = np.array([cls.get(b, int(c)) == 0 for b, c in zip(sb, s[:, 4])]); free = np.array([cov[(b, f)] < 0.05 for b, f in zip(sb, sf)]); isg = np.isin(sb, gated); mv = np.array([dh[b, f - 1] > 0.25 for b, f in zip(sb, sf)]); c2 = s[:, 4] == 2
    has = np.array([(ci, b, f) in tk for b, f in zip(sb, sf)]); tb = t[:, 1].astype(int); c1 = np.array([cls.get(b) == 1 for b in tb]); own = np.array([nt16.get(b, 0) > 0 for b in tb])
    log('OWN16R clip %d %s | head %s | gated bodies %s (%d tokens dropped, %d written tokens remain) | rows: class-0 free place %d (gated %d), moving bodies scored %d (own a token %d / none %d), class-2 moved %d' % (
        ci, scene[ci], head, gated, GS[str(ci)]['gate_tokens'], GS[str(ci)]['remaining_tokens'], int((c0m & free).sum()), int((c0m & free & isg).sum()), len(set(tb[c1])), len(set(tb[c1 & own])), len(set(tb[c1 & ~own])), int((c2 & mv).sum())))
    rec = {}
    for vi, v in enumerate(vers):
        fire = s[:, 5 + vi] > TAU; c0 = 5 + 6 * vi; fnd = t[:, c0 + 1] <= TAU; hit = fnd & (t[:, c0] <= 1.0); sfnd = np.zeros(len(s), bool); snear = np.zeros(len(s), bool)
        ii = np.array([tk.get((ci, b, f), -1) for b, f in zip(sb, sf)]); sfnd[has] = TR[ii[has], c0 + 1] <= TAU; snear[has] = sfnd[has] & (TR[ii[has], c0] <= 1.0)
        rt = lambda m, x: float(x[m].mean()) if m.any() else None
        d = dict(bg_false=rt(c0m & free & ~isg, fire), gated_left=rt(isg & free, fire), gated_rms=float(s[isg, 5 + vi].mean()) if isg.any() else None, found_all=rt(c1, fnd), hit1_all=rt(c1, hit), found_own=rt(c1 & own, fnd), hit1_own=rt(c1 & own, hit), found_noown=rt(c1 & ~own, fnd), hit1_noown=rt(c1 & ~own, hit),
                 c2_loose=rt(c2 & mv, fire), c2_strict=rt(c2 & mv, fire & sfnd), c2_right=rt(c2 & mv, fire & snear), c2_pre_false=rt(c2 & ~mv & free, fire), rows=dict(moving=int(c1.sum()), own=int((c1 & own).sum()), noown=int((c1 & ~own).sum())))
        rec[short(v)] = d
        log('OWN16R   %-18s background: other static bodies left %s, gated bodies left %s (mean RMS %s) | moving bodies found %s hit1 %s; owning a token %s / %s; without %s / %s | struck: loose %s strict %s right place %s, before onset false %s' % (
            short(v), f3(d['bg_false']), f3(d['gated_left']), '  -  ' if d['gated_rms'] is None else '%5.1f' % d['gated_rms'], f3(d['found_all']), f3(d['hit1_all']), f3(d['found_own']), f3(d['hit1_own']), f3(d['found_noown']), f3(d['hit1_noown']), f3(d['c2_loose']), f3(d['c2_strict']), f3(d['c2_right']), f3(d['c2_pre_false'])))
    res['clips'][str(ci)] = rec
json.dump(res, open(outp, 'w'), indent=1); log('OWN16_READ_DONE', outp)

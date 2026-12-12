#!/usr/bin/env python3
"""diag_dstate_pred.py PRED_TEST.npz [CACHE] -- what the state read inside H3 (dit_state.py --export) says per test clip, against the truth:
bodies it moves (largest displacement > THR tokens, the rule of sample.py --state-thr) that truly move / truly stay, the size of the motion.
Prints one JSON line per clip + a summary. CPU job."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD
THR = 2.0
z = np.load(sys.argv[1]); cache = sys.argv[2] if len(sys.argv) > 2 else H3.SUB + '/lpd'; g, stems, scene, held = TD.load_gt(cache, torch.device('cpu'))
clips = [int(c) for c in z['clips']]; fr = [int(f) for f in z['frames']]; D = z['D']; assert [str(s) for s in z['stems']] == [stems[c] for c in clips]; fi = [f - 1 for f in fr]; tot = dict(bodies=0, true_move=0, pred_move=0, hit=0, false_static=0, false_small=0)
for b, ci in enumerate(clips):
    qm = g['qm'][ci].numpy(); cls = g['cls'][ci].numpy(); T = g['d'][ci][:, fi].numpy(); V = g['val'][ci][:, fi].numpy(); P = D[b]; assert P.shape == T.shape, (P.shape, T.shape)
    tm = (np.linalg.norm(T, axis=-1) * V).max(1); pm = np.linalg.norm(P, axis=-1).max(1); tmv = qm & (tm > THR); pmv = qm & ((z['move'][b] > 0.5) if 'move' in z.files else (pm > THR))      # the move / stay output where the file has one
    r = dict(ci=ci, scene=scene[ci], bodies=int(qm.sum()), true_move=int(tmv.sum()), pred_move=int(pmv.sum()), hit=int((tmv & pmv).sum()), false_static=int((pmv & (cls == 0)).sum()), false_small=int((pmv & ~tmv & (cls > 0)).sum()),
             true_sum=round(float(tm[qm].sum()), 1), pred_sum=round(float(pm[qm].sum()), 1), pred_sum_moved=round(float(pm[pmv].sum()), 1), true_sum_moved=round(float(tm[tmv].sum()), 1), pred_max=round(float(pm[qm].max()) if qm.any() else 0.0, 1), true_max=round(float(tm[qm].max()) if qm.any() else 0.0, 1))
    print('CLIP', json.dumps(r), flush=True)
    for k in tot: tot[k] += r[k]
print('SUMMARY', json.dumps(tot), 'recall %.3f precision %.3f' % (tot['hit'] / max(1, tot['true_move']), tot['hit'] / max(1, tot['pred_move'])), flush=True)

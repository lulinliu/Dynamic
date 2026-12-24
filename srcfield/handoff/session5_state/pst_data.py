#!/usr/bin/env python3
"""pst_data.py -- session 5: data for the state pathway. The SAME clips as the ro30x4v read-out heads (probe_h3.run_sim with --extra):
train = mt3sub30 train split + every own-camera nvx30 clip with a valid body (3,221 at 30 fps), val = mt3sub30 val (md5 bucket 1),
test = the 73 held-out clips (all bodies). 24 fps and 30 fps sets are never mixed (time_mode asserted).

Inputs the state pathway may see (inference permission): the 5 context latents, and per body the context kinematics (q = COM at clip
frame 16, hist = COM at frames 12, 8, 4, 0 relative to q; probe_h3's 'aux'), plus the clip-fixed mirror noise. Everything else in this file
(future displacement, validity, depth, body class, masks) is a TARGET or a SCORE and is only used by the loss / the evaluation."""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC

MSEED = 77000003                     # mirror noise of clip ci: torch.Generator(device).manual_seed(MSEED + ci), drawn as h3rig.Rig.draw


def time_mode(d):
    z = np.load(d + '/gt.npz'); return str(z['time_mode']) if 'time_mode' in z.files else 'near24'


def load(main, extra, dev, limit=0):
    """-> dict(g, stems, scene, n_main, train, val, test, lat(ci) -> (NL P, 96) float32 on dev). limit > 0: the first `limit` clips of each
    split (smoke)."""
    import h3rig as H3, train_dyn as TD, train_obj as TO
    g, stems, scene, held = TD.load_gt(main, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    lat1 = H3.lat_loader(main, n, dev); lat = lat1; ex = []
    if extra:
        assert time_mode(main) == time_mode(extra), 'never mix a 24 fps set with a 30 fps one: %s %s' % (time_mode(main), time_mode(extra))
        g2, st2, sc2, _ = TD.load_gt(extra, dev); assert sorted(set(sc2)) == sorted(set(scene)), 'scene index (grp) of the two sets must agree'
        assert not set(st2) & set(stems), 'the extra set repeats clips of the main set'
        rk2 = g2['rank'].cpu().numpy() if 'rank' in g2 else np.zeros(len(st2), np.int64); h2 = g2['qm'].any(1).cpu().numpy()
        ex = [n + int(i) for i in np.nonzero(rk2 <= 0)[0] if h2[i]]; lat2 = H3.lat_loader(extra, len(st2), dev); g = TO.merge(g, g2)
        stems = stems + st2; scene = scene + sc2; lat = lambda ci: lat1(ci) if int(ci) < n else lat2(int(ci) - n)
    has = g['qm'].any(1).cpu().numpy()
    tm_ = [int(i) for i in sp['train'] if has[i]]; tr = tm_ + ex; va = [int(i) for i in sp['val'] if has[i]]; te = [int(i) for i in sp['test_id']]
    if limit:                                   # SMOKE ONLY (never a result): both sets in training; val / test clips that have a triggered body, so every metric runs
        trig = ((g['cls'] == 2) & g['qm']).any(1).cpu().numpy(); nh = max(2, limit // 2)
        tr = tm_[:limit - limit // 2] + ex[:limit // 2] if ex else tm_[:limit]; va = ([c for c in va if trig[c]] + va)[:nh]; te = ([c for c in te if trig[c]] + te)[:nh]
        va, te = list(dict.fromkeys(va))[:nh], list(dict.fromkeys(te))[:nh]
    return dict(g=g, stems=stems, scene=scene, n_main=n, train=tr, val=va, test=te, lat=lat, main=main, extra=extra)


def kin_raw(g, ci, bodies):
    """(B, NKIN): probe_h3 aux before standardisation = hist / 2 (frames 12, 8, 4, 0 relative to q) and q / (GW, GH). Context only."""
    b = bodies.to(g['q'].device); return torch.cat([g['hist'][ci][b].reshape(len(b), 8) / 2.0, g['q'][ci][b] / torch.tensor([PC.GW, PC.GH], device=g['q'].device, dtype=torch.float32)], 1)


def kin_stats(g, clips):
    """mean / sd of kin_raw over every valid body of the training clips (probe_h3.stdz over the training rows)"""
    X = torch.cat([kin_raw(g, ci, g['qm'][ci].nonzero()[:, 0]) for ci in clips], 0).float(); return X.mean(0), X.std(0)


def targets(g, ci, bodies):
    """targets of the selected bodies of clip ci (loss / scoring only): D (B, 90, 2) held after leaving (train_dyn.held_d), val (B, 90),
    dep (B, 91), still (B,) = v0 <= 0.015 (context speed), q (B, 2)"""
    import train_dyn as TD
    b = bodies.to(g['q'].device); return dict(D=TD.held_d(g, ci)[b].float(), val=g['val'][ci][b], dep=g['dep'][ci][b].float(), still=g['v0'][ci][b] <= 0.015, q=g['q'][ci][b].float())


def mirror_noise(rig, ci):
    gen = torch.Generator(device=rig.dev); gen.manual_seed(MSEED + int(ci)); return rig.draw(gen)


def occlusion_counts(main, test, Q, stems=None):
    """test clips only (scoring): pixel count of every body at clip frame 16 and at 16 + EVF -> {ci: (23, Q) int64}, from
    <main>/maskseq_test.npz (simulator instance masks; never an input)"""
    p = main + '/maskseq_test.npz'
    if not os.path.exists(p): return None
    z = np.load(p); cis = [int(c) for c in z['ci']]; fr = [int(f) for f in z['frames']]; assert fr == [16] + [16 + f for f in PC.EVF], fr
    if stems is not None: assert [str(x) for x in z['stems']] == [stems[c] for c in cis], 'maskseq_test.npz rows do not match gt.npz'
    out = {}; mk = z['mask']
    for r, ci in enumerate(cis):
        if ci not in test: continue
        m = np.asarray(mk[r]); out[ci] = np.stack([np.bincount(m[j].ravel(), minlength=Q + 1)[1:Q + 1] for j in range(m.shape[0])])
    return out

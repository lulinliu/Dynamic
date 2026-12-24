#!/usr/bin/env python3
"""own16_gate.py OUT_PREFIX -- which carrier tokens the own16 diagnostic drops (handoff/own16_diag/PREREG_own16_mask.md, 2026-12-12).
Under frame-16 ownership most carrier tokens of the read-out heads sit on large bodies that are at rest in the context (M31-6). The diagnostic
removes exactly those writes and nothing else. The GATE may use only what is known at frame 16:
  static in the context   the body's centre moved < CTX_THR (0.25 token) from its frame-16 place at every stored context frame (frames 12, 8, 4, 0;
                          gt 'hist' = the same history every head is given)
  large                   it owns >= BIG_TOK (16) of the 252 frame-16 tokens (ownership = the frame-16 instance mask: pick30b_own16.npz)
  written                 the head writes it: its tokens carry a predicted track (peak > 0.25 token after the arm's own threshold) -- from the
                          head's state file exactly as sample.py builds the field (obj_field + state_thr); compared with the archived 'carried' record
Ground-truth class, the future and 'was it struck' are NEVER inputs of the gate; they are printed next to it for description only.
Per clip and head it writes two drop lists for sample.py (LPD_DROP_FILE):
  gate   every written token owned by a gated body
  ctrl   the SAME NUMBER of written tokens, drawn at random (seed 20261212 + clip + 1000 * head index) from the written tokens NOT owned by a gated
         body; if there are fewer, all of them, and the clip is marked 'unmatched' (how many of how many)
and the write record before / after: written tokens and bodies, what remains, and whether the gate leaves NOTHING written (then the arm is the
existing no-state arm and is not sampled: 'indistinguishable from none').
Env: GATE_CLIPS (comma list), GATE_HEADS ('hist=four-hist-t05-o16;atthist=four-atthist-t05-o16'), GATE_OWN (ownership file), GATE_ARMDIR.
-> OUT_PREFIX_<head>_gate.json, OUT_PREFIX_<head>_ctrl.json, OUT_PREFIX_summary.json; lines prefixed GATE. CPU."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dyn as TD, h3rig as H3
DW = H3.DW; outp = sys.argv[1]; CTX_THR, BIG_TOK, SEL = 0.25, 16, 0.25; log = lambda *a: print(*a, flush=True)
assert H3.SUB.rstrip('/').endswith('mt3sub30') and not os.path.exists(outp + '_summary.json')
clips = [int(x) for x in os.environ['GATE_CLIPS'].split(',')]; HEADS = [x.split('=') for x in os.environ.get('GATE_HEADS', 'hist=four-hist-t05-o16;atthist=four-atthist-t05-o16').split(';')]
ARMDIR = os.environ.get('GATE_ARMDIR', DW + '/runs/lpd-four30/full'); zo = np.load(os.environ.get('GATE_OWN', DW + '/runs/lpd-four/pick30b_own16.npz')); oc = [int(c) for c in zo['clips']]; OWN = zo['own16']
g, stems, scene, held = TD.load_gt(H3.SUB + '/lpd', torch.device('cpu')); EVF = TD.EVF; P = OWN.shape[1]; ffr = list(EVF)
cls = TD.classes(g) if hasattr(TD, 'classes') else None                    # description only
summ = dict(ctx_thr=CTX_THR, big_tok=BIG_TOK, clips=clips, heads={})


def field(D, own, qm, thr):
    """the written field per token as sample.py builds it: linear in time between the stored frames (0 at frame 16), the last segment continued; a
    body below the arm's threshold writes nothing. Returns the per-token peak |D| over the 90 future frames."""
    kf = np.array([0] + ffr, np.float64); fa = np.arange(1, H3.TRO + 1, dtype=np.float64); j1 = np.clip(np.searchsorted(kf, fa), None, len(ffr)); j0 = j1 - 1; wt = ((fa - kf[j0]) / (kf[j1] - kf[j0]))[:, None, None]
    full = np.concatenate([np.zeros_like(D[:1]), D], 0); Df = full[j0] + wt * (full[j1] - full[j0]); keep = (own >= 0) & qm[np.clip(own, 0, None)]
    Dt = Df[:, np.clip(own, 0, None)] * keep[None, :, None]; pk = np.linalg.norm(Dt, axis=-1).max(0); return np.where(pk > thr, pk, 0.0)


for hi, (hn, arm) in enumerate(HEADS):
    rj = json.load(open('%s/%s/result.json' % (ARMDIR, arm))); A = rj['args']; thr = float(A['state_thr']); zf = np.load(A['state_file']); fcl = [int(c) for c in zf['clips']]; assert [int(f) for f in zf['frames']] == EVF      # the arms archived before 07:30 on 2026-12-12 do not record the ownership mode in result.json (only the job log does): it is checked below by reproducing their 'carried' record under frame-16 ownership
    car = {int(pc['ci']): pc.get('carried', {}) for pc in rj['per_clip']}; gate, ctrl, rec = {}, {}, {}
    for ci in clips:
        own = OWN[oc.index(ci)].astype(np.int64); qm = g['qm'][ci].numpy(); hist = g['hist'][ci].numpy(); D = np.transpose(zf['D'][fcl.index(ci)], (1, 0, 2)).astype(np.float64)
        pk = field(D, own, qm, thr); written = pk > SEL; ntok = np.bincount(own[own >= 0], minlength=len(qm)); ctxd = np.linalg.norm(hist, axis=-1).max(-1)
        wb = sorted(set(int(b) for b in own[written])); G = [b for b in wb if ctxd[b] < CTX_THR and ntok[b] >= BIG_TOK]
        gt_ = np.nonzero(written & np.isin(own, G))[0]; rest = np.nonzero(written & ~np.isin(own, G))[0]; rs = np.random.RandomState(20261212 + ci + 1000 * hi)
        ct = np.sort(rs.permutation(rest)[:len(gt_)]) if len(rest) else np.zeros(0, np.int64); arch = car.get(ci, {}); same = int(arch.get('tokens', -1)) == int(written.sum()) and sorted(arch.get('bodies', {})) == sorted(str(b) for b in wb)
        dmax = np.linalg.norm(TD.held_d(g, ci).numpy(), axis=-1).max(-1)
        r = dict(written_tokens=int(written.sum()), written_bodies=len(wb), matches_archived_record=bool(same), archived_tokens=arch.get('tokens'), gated_bodies=G, gate_tokens=int(len(gt_)), remaining_tokens=int(len(rest)), remaining_bodies=len(set(int(b) for b in own[rest])),
                 equals_none=bool(len(gt_) > 0 and len(rest) == 0), no_gate=bool(len(gt_) == 0), ctrl_tokens=int(len(ct)), ctrl_matched=bool(len(ct) == len(gt_) and len(gt_) > 0), scene=scene[ci],
                 gated=[dict(body=b, tokens=int(ntok[b]), ctx_disp=float(ctxd[b]), written_peak=float(pk[own == b].max()), true_peak_DESCRIPTION_ONLY=float(dmax[b])) for b in G],
                 written_not_gated=[dict(body=b, tokens=int((written & (own == b)).sum()), ctx_disp=float(ctxd[b]), owned=int(ntok[b])) for b in wb if b not in G][:12])
        rec[str(ci)] = r; gate[str(ci)] = [int(x) for x in gt_]; ctrl[str(ci)] = [int(x) for x in ct]
        log('GATE %-8s clip %4d %-22s written %3d tokens / %2d bodies (archived record %s: %s) | gate: bodies %s -> drops %3d tokens, %3d remain on %d bodies%s | control: %3d tokens%s | gated bodies: %s' % (
            hn, ci, scene[ci][:22], r['written_tokens'], r['written_bodies'], arch.get('tokens'), 'same' if same else 'DIFFERENT', G, r['gate_tokens'], r['remaining_tokens'], r['remaining_bodies'],
            ' = NOTHING written: the no-state arm' if r['equals_none'] else (' (gate does nothing)' if r['no_gate'] else ''), r['ctrl_tokens'], '' if r['ctrl_matched'] else ' UNMATCHED (%d of %d)' % (r['ctrl_tokens'], r['gate_tokens']),
            ['b%d: %d tok, context moved %.2f, written peak %.2f, true peak %.2f' % (x['body'], x['tokens'], x['ctx_disp'], x['written_peak'], x['true_peak_DESCRIPTION_ONLY']) for x in r['gated']]))
    tag = 'own16 diagnostic: context-static (< %.2f token) bodies owning >= %d tokens, head %s' % (CTX_THR, BIG_TOK, hn)
    json.dump(dict(tag=tag + ' [gate]', drop=gate), open('%s_%s_gate.json' % (outp, hn), 'w')); json.dump(dict(tag=tag + ' [control: equal number of other written tokens at random]', drop=ctrl), open('%s_%s_ctrl.json' % (outp, hn), 'w')); summ['heads'][hn] = dict(arm=arm, clips=rec)
    assert all(r['matches_archived_record'] for r in rec.values()), 'the write record rebuilt under frame-16 ownership does not match the archived one for head %s: %s' % (hn, [c for c, r in rec.items() if not r['matches_archived_record']])
    summ['heads'].setdefault(hn, {})['own_in_result_json'] = A.get('own'); summ['heads'][hn]['archived_record_reproduced'] = int(sum(r['matches_archived_record'] for r in rec.values()))
    n = len(clips); log('GATE %-8s summary over %d clips: gate changes the write in %d, leaves nothing (= no state) in %d, does nothing in %d; control matched in %d; archived record reproduced in %d' % (
        hn, n, sum(1 for r in rec.values() if r['gate_tokens'] > 0), sum(r['equals_none'] for r in rec.values()), sum(r['no_gate'] for r in rec.values()), sum(r['ctrl_matched'] for r in rec.values()), sum(r['matches_archived_record'] for r in rec.values())))
json.dump(summ, open(outp + '_summary.json', 'w'), indent=1); log('OWN16_GATE_DONE', outp + '_summary.json')

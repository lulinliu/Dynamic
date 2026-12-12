#!/usr/bin/env python3
"""piq_fields.py -- the ORACLE (tracked) state field of the Physics-IQ clips in the form carrier tokens take (dashboard M23-2, 2026-12-07).

  export ROOT OUT.npz   ROOT/lpd/tracks.npz (lpd/wisa_tracks.py: chained DIS flow, D (n, 252, 90, 2) = the displacement since frame 16 of the
                        material that sits in each token at frame 16, tokens (x, y), token index = y * 21 + x; `valid` until the track is
                        first lost, D = 0 where invalid) -> one npz for piq_eval.py --fields:
                          '<stem>'        (90, 252, 2) float32   the field as dit_carry.Carry.rows / gen_dyn.gt_field have it (future frame, token, xy)
                          '<stem>__valid'(90, 252)    bool      the track is alive at that frame
                          '__fps__'       the clips' frame rate (24: ROOT = data/physiq, 30: ROOT = data/physiq/nat). piq_eval.py refuses a field
                                          whose rate is not the clips' and the carrier checkpoint's (never mix the time bases).
                        Only the take-1 views (the ones that are scored). Nothing is clipped or filled in: the numbers are the tracker's.
                        Also OUT.json (per clip: carried tokens, rows, lost rows, largest displacement, global motion) and a CONVENTION CHECK on
                        the pictures themselves: for carried tokens, the 32 px patch of frame 16 is compared with the frame 16 + f patch at
                        +D, at -D, at D with x and y swapped, and at the start; +D has to beat -D and the swap 3 : 1 and be the most frequent winner
                        (it fails loudly otherwise; first version asked for >= 60 %: nat 66 %, p24 59 % with -D / swap at 4 % -> the rule now tests
                        the convention, and the share won by 'start' is reported as the tracker's quality).
  rows(cr, D, V, mode)  the carrier rows of one clip (used by piq_eval.py): Carry.rows with the track's validity -- a token is carried when it
                        moves more than motw.MOVE while it is tracked, and it has a carrier in a future latent row only while its track is
                        alive in every frame of that row (a lost track gives NO carrier: the state does not know, like a body that left the
                        frame). mode 'x0': the same tokens told to stay (every row, at the start).
Differences from the fields the carrier LoRA was trained on (gen_dyn.gt_field, NVIDIA): there every token a moving BODY owns carries the
body's (rigid) displacement, exact; here every token has its own measured displacement (the median of 16 tracked points), so rotation and
deformation are in, tokens on an object's edge can follow the background, and material that enters the picture after frame 16 has no token."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GH, GW, P, TRO, TOK, MOVE = 12, 21, 252, 90, 32, 0.25


def carried(D, V):
    """tokens that move more than MOVE while tracked -> indices"""
    assert D.shape == (TRO, P, 2) and V.shape == (TRO, P) and V.dtype == np.bool_, (D.shape, V.shape, V.dtype)
    return np.nonzero((np.linalg.norm(D, axis=-1) * V).max(0) > MOVE)[0]


def rows(cr, D, V, mode='true'):
    """-> (src (M,) long, pos (M, 3) float64, carried tokens, token-rows without a carrier because the track was lost or left the picture)"""
    import torch, motw as MW
    from h3rig import NC
    assert MW.MOVE == MOVE and (MW.GH, MW.GW) == (GH, GW) and mode in ('true', 'x0'), mode
    D = np.asarray(D, np.float32); V = np.asarray(V); mv = carried(D, V); src, pos, lost = [], [], 0
    for j, (f0, f1) in enumerate(MW.rows_frames()):
        if mode == 'x0': d = np.zeros((len(mv), 2), np.float32); v = np.ones(len(mv), bool)
        else: d = D[f0 - 1:f1][:, mv].mean(0); v = V[f0 - 1:f1][:, mv].all(0)
        x = (mv % GW) + d[:, 0]; y = (mv // GW) + d[:, 1]; ok = v & (x > -0.5) & (x < GW - 0.5) & (y > -0.5) & (y < GH - 0.5); lost += int((~ok).sum())
        src.append((NC - 1) * P + mv[ok]); pos.append(np.stack([np.full(int(ok.sum()), cr.tt[NC + j]), cr.h0 + y[ok] * cr.uh, cr.w0 + x[ok] * cr.uw], 1))
    return torch.from_numpy(np.concatenate(src)).long(), torch.from_numpy(np.concatenate(pos)).double(), len(mv), lost


def read_grey(path, frames):
    import av
    c = av.open(path); out = {}
    for i, f in enumerate(c.decode(video=0)):
        if i in frames: out[i] = f.to_ndarray(format='gray').astype(np.float32)
    c.close(); assert set(out) == set(frames), (path, sorted(out)); return out


def convention_check(root, stems, labels, F, VV, fut=(20, 45)):
    """on the pictures: does the frame-16 patch of a carried token reappear at +D (and not at -D, at swapped D, or at the start)?"""
    H, W = GH * TOK, GW * TOK; win = dict(plus=0, minus=0, swap=0, start=0); n = 0; err = dict(plus=[], minus=[], swap=[], start=[]); used = 0; byl = {}
    cand = [i for i in range(len(stems)) if len(carried(F[i], VV[i]))]                        # every clip with a carried token
    for i in cand:
        fr = read_grey('%s/clips/%s.mp4' % (root, stems[i]), {16} | {16 + f for f in fut}); assert fr[16].shape == (H, W), fr[16].shape; used += 1
        for tkn in carried(F[i], VV[i]):
            x0, y0 = (tkn % GW) * TOK, (tkn // GW) * TOK; ref = fr[16][y0:y0 + TOK, x0:x0 + TOK]
            for f in fut:
                d = F[i][f - 1, tkn]
                if not VV[i][f - 1, tkn] or np.linalg.norm(d) < 1.0: continue                 # at least one token of displacement: the four places are different patches
                px = np.round(d * TOK).astype(int); alt = dict(plus=(px[0], px[1]), minus=(-px[0], -px[1]), swap=(px[1], px[0]), start=(0, 0)); e = {}
                for k, (dx, dy) in alt.items():
                    xa, ya = x0 + dx, y0 + dy
                    if xa < 0 or ya < 0 or xa + TOK > W or ya + TOK > H: e = None; break
                    e[k] = float(np.abs(fr[16 + f][ya:ya + TOK, xa:xa + TOK] - ref).mean())
                if e is None: continue
                n += 1; b = min(e, key=e.get); win[b] += 1; q = byl.setdefault(labels[i], dict(n=0, plus=0, start=0)); q['n'] += 1; q['plus'] += b == 'plus'; q['start'] += b == 'start'
                for k in e: err[k].append(e[k])
    assert n >= 30, 'the convention check found only %d usable token-frames' % n
    o = dict(clips=used, token_frames=n, share_best={k: round(v / n, 3) for k, v in win.items()}, mean_abs_diff={k: round(float(np.mean(v)), 2) for k, v in err.items()},
             by_label={k: dict(n=q['n'], plus=round(q['plus'] / q['n'], 3), start=round(q['start'] / q['n'], 3)) for k, q in sorted(byl.items())})
    print('convention check:', json.dumps(o), flush=True)
    sb = o['share_best']                                                                    # the CONVENTION (sign, x / y order, token order): +D against -D and swapped D. The share of 'start' is the tracker's QUALITY (edge tokens, shadows, liquids), reported, not a convention
    assert sb['plus'] >= 3 * max(sb['minus'], sb['swap']) and sb['plus'] > sb['start'] and all(o['mean_abs_diff']['plus'] < o['mean_abs_diff'][k] for k in ('minus', 'swap', 'start')), 'the field does not point where the picture moves: check (x, y) order / sign / token order'
    return o


def export(root, out):
    t = np.load(root + '/lpd/tracks.npz'); stems = [str(s) for s in t['stems']]; D = t['D']; V = t['valid']; n = len(stems)
    assert D.shape == (n, P, TRO, 2) and D.dtype == np.float32 and V.shape == (n, P, TRO) and V.dtype == np.bool_, (D.shape, D.dtype, V.shape, V.dtype)
    assert bool(np.isfinite(D).all()) and bool((D[~V] == 0).all()), 'tracks.npz: non-finite values or a displacement where the track is invalid'
    fps = np.unique(t['fps']); assert len(fps) == 1 and float(fps[0]) in (24.0, 30.0), fps; fps = float(fps[0]); assert bool((t['nframes'] == 107).all())
    gl = np.linalg.norm(t['glob'], axis=-1).max(1); keep = [i for i, s in enumerate(stems) if s.endswith('_t1')]; assert len(keep) == 198, len(keep)
    Z = {'__fps__': np.float32(fps)}; per = []; F = []; VV = []
    for i in keep:
        f = np.ascontiguousarray(D[i].transpose(1, 0, 2)); v = np.ascontiguousarray(V[i].T); assert f.shape == (TRO, P, 2) and v.shape == (TRO, P)
        mv = carried(f, v); nr = 27 * len(mv); alive = int(v[-1, mv].sum()); mx = float((np.linalg.norm(f, axis=-1) * v).max()) if len(mv) else 0.0
        Z[stems[i]] = f; Z[stems[i] + '__valid'] = v; F.append(f); VV.append(v)
        per.append(dict(stem=stems[i], carried=int(len(mv)), token_rows=nr, alive_at_90=alive, max_disp=round(mx, 2), glob_max=round(float(gl[i]), 3), valid_share=round(float(v.mean()), 3)))
    ks = [stems[i] for i in keep]; cc = convention_check(root, ks, [str(t['label'][i]) for i in keep], F, VV); c = np.array([p['carried'] for p in per])
    ov = dict(root=root, fps=fps, clips=len(per), carried_tokens=dict(mean=round(float(c.mean()), 2), median=float(np.median(c)), max=int(c.max()), clips_with_none=int((c == 0).sum())),
              alive_at_90_share=round(float(sum(p['alive_at_90'] for p in per) / max(1, c.sum())), 3), glob_max=round(float(gl[keep].max()), 3),
              clips_glob_over_quarter_token=int((gl[keep] > MOVE).sum()), convention=cc)
    tmp = out + '.tmp.npz'; np.savez_compressed(tmp, **Z); os.replace(tmp, out); json.dump(dict(overall=ov, per_clip=per), open(out[:-4] + '.json', 'w'), indent=1)
    print('FIELDS_DONE', out, json.dumps(ov), '%.1f MB' % (os.path.getsize(out) / 2 ** 20), flush=True)


if __name__ == '__main__':
    assert len(sys.argv) == 4 and sys.argv[1] == 'export' and sys.argv[3].endswith('.npz'), __doc__
    export(sys.argv[2], sys.argv[3])

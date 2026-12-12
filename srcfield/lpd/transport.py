#!/usr/bin/env python3
"""transport.py -- Render by TRANSPORT (2026-12-04): the state moves the picture itself, H3 only completes it. No training.

Why: with the additive interfaces (render.py / render_if.py) the state is a hint to a frozen H3 that already guesses most of the motion from
its 17 context frames; even the true state closed only 30-60 % of the gap, and the picture ignored a 1.5 x state. Here the motion is fixed by
construction:
  1 preview   the content of frame 16 is carried to every future frame by the state's displacement field D (90, 252, 2) (tokens, Lagrangian:
              where the material of each frame-16 token is). Block transport: the 32 x 32 px block of a token moves rigidly by its D (rounded to
              px), larger displacements on top; the places the moving material left and nothing reached are HOLES (filled by a normalised blur,
              only so that the VAE sees something). The clip (17 real frames + 90 preview frames) is encoded -> preview rows xa.
  2 anchor    H3 samples as usual (Rig.sample), but while sigma > s_lo the rows of the tokens with carried content are reset before every
              forward to (1 - sigma) xa + sigma eps (eps = the sample's own noise); hole tokens are free from the start; below s_lo
              everything is free: H3 repairs the appearance. s_lo = 1: nothing anchored = the base H3.
              holes = 'bg': the hole tokens are held on the fill too (the vacated place is told to be background; with 'free' H3 tends to
              draw the departed object back into its hole).
              Seen 2026-12-04: held until 0.7 the blurred fill STAYS in the final picture (H3 does not re-texture below 0.7), so the
              holes get their own threshold s_hole (held while sigma > s_hole; default s_lo).
Fields:
  dense   integrated from labels_simgt (the simulator's token field, the reference of the evaluation): every token of every moving body, with
          the body's extent. The ceiling of a token-resolution state.
  com     gen_dyn.gt_field: what R1 / M6 called 'the true state' -- each body's COM translation on the few tokens its COM readout uses.
Warp (2026-12-06, after the eye check: the 32 px blocks tear static structure and drag background along with small bodies):
  block   the above.
  pix     per-pixel, along the body contours: every body with a contour in mask16.npz (mask16.py: the simulator's instance map at frame 16)
          is a layer; the layer (its pixels + a 1 px rim) moves rigidly by the body's displacement (per BODY, not per token), larger
          displacements on top; the vacated silhouette is inpainted (Telea). Needs a per-body field: the true body displacements, or
          body_src (set by sample.py with --state-from an object model).
  pixs    pix + the layer is scaled about the body's COM by depth(16) / depth(t) (true depth, gt_depth.npz): the ceiling of a state that
          knows depth. True state only.
The class has the interface sample.py expects of a state arm (kind, arm, disarm, xs, args), so adherence, the counterfactual states and
--state-from work unchanged. GPU (VAE encode); the warp runs on the job's CPUs."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_lat as CL, h3rig as H3
import cv2

NC, NL, P, NF, NFU, TRO = H3.NC, H3.NL, H3.P, H3.NF, H3.NFU, H3.TRO; GH, GW, TOK, K0, R = 12, 21, 32, 4, H3.NL - 1
TFS = [H3.tf(k) for k in range(NL)]; assert TFS[K0] == 16 and TFS[R] == NF - 1 and GH * TOK == H3.H and GW * TOK == H3.W
CEN = np.stack([np.tile(np.arange(GW) + 0.5, GH), np.repeat(np.arange(GH) + 0.5, GW)], 1).astype(np.float32)     # token centres (x, y), p = y * GW + x
HOLE_MAX = 0.10          # a token is anchored in a frame when less than this share of its block is a hole


def dense_field(stem):
    """labels_simgt -> (90, 252, 2) float32: the displacement (tokens) of the material of every frame-16 token at future frames 1..90.
    The label v[k] is the displacement over the latent transition TFS[k] -> TFS[k + 1] at the token where the material is (0 = not moving);
    the path is followed through the transitions (nearest token; material that left the frame keeps its last displacement) and is linear
    in time between the latent frames."""
    z = np.load('%s/labels_simgt/nvpool/labels/%s.npz' % (H3.SUB, stem)); v = z['v'].astype(np.float32); assert v.shape == (R, P, 2), v.shape
    pos = CEN.copy(); kn = [np.zeros((P, 2), np.float32)]; live = np.ones(P, bool)
    for k in range(K0, R):
        ix, iy = np.floor(pos[:, 0]).astype(int), np.floor(pos[:, 1]).astype(int); live &= (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        tok = np.clip(iy, 0, GH - 1) * GW + np.clip(ix, 0, GW - 1); pos = pos + v[k][tok] * live[:, None]; kn.append(pos - CEN)
    kf = np.array([t - 16 for t in TFS[K0:]], np.float32); kn = np.stack(kn); assert len(kf) == len(kn) == NFU + 1 and kf[0] == 0 and kf[-1] == TRO
    f = np.arange(1, TRO + 1, dtype=np.float32); j = np.clip(np.searchsorted(kf, f, side='left'), 1, len(kf) - 1); w = ((f - kf[j - 1]) / (kf[j] - kf[j - 1]))[:, None, None]
    D = (1 - w) * kn[j - 1] + w * kn[j]; assert D.shape == (TRO, P, 2) and np.isfinite(D).all(); return D.astype(np.float32)


def warp(I, Dt):
    """I (H, W, 3) uint8 = frame 16, Dt (252, 2) tokens -> the preview frame (H, W, 3) uint8, its hole map (H, W) bool and the number of hole
    pixels farther than a 65 px window from carried content"""
    Hh, Ww = I.shape[:2]; sh = np.rint(Dt * TOK).astype(int); mag = np.abs(sh).sum(1); mv = np.nonzero(mag > 0)[0]
    if len(mv) == 0: return I, np.zeros((Hh, Ww), bool), 0
    out = I.copy(); cov = np.ones((Hh, Ww), bool)
    for p in mv: y0, x0 = (p // GW) * TOK, (p % GW) * TOK; cov[y0:y0 + TOK, x0:x0 + TOK] = False
    for p in mv[np.argsort(np.linalg.norm(sh[mv], axis=1), kind='stable')]:                    # the largest displacement is pasted last (on top)
        y0, x0 = (p // GW) * TOK, (p % GW) * TOK; y1, x1 = y0 + sh[p, 1], x0 + sh[p, 0]
        a0, b0 = max(y1, 0), max(x1, 0); a1, b1 = min(y1 + TOK, Hh), min(x1 + TOK, Ww)
        if a1 <= a0 or b1 <= b0: continue                                                      # carried out of the frame
        out[a0:a1, b0:b1] = I[a0 - y1 + y0:a1 - y1 + y0, b0 - x1 + x0:b1 - x1 + x0]; cov[a0:a1, b0:b1] = True
    hole = ~cov; far = 0
    if hole.any():                                                                             # v2 (2026-12-04): v1 used one 65 px window; holes wider than it came out BLACK (0 / 1e-3)
        w = cov.astype(np.float32); src = out.astype(np.float32) * w[..., None]; fill = np.zeros_like(src); todo = hole.copy()
        for ks in (65, 129, 257):
            den = cv2.blur(w, (ks, ks)); ok = todo & (den > 0.02)
            if ok.any(): fill[ok] = cv2.blur(src, (ks, ks))[ok] / den[ok][:, None]; todo &= ~ok
            if ks == 65: far = int(todo.sum())                                                 # hole pixels the 65 px window could not fill
            if not todo.any(): break
        if todo.any(): fill[todo] = (out[cov].mean(0) if cov.any() else I.reshape(-1, 3).mean(0))
        out[hole] = np.clip(np.rint(fill[hole]), 0, 255).astype(np.uint8)
    return out, hole, far


RIM, SCMIN = 1, 0.02        # px a layer is grown into unowned pixels (anti-aliased edge); scale changes below this are not drawn


class Layers:
    """the movable layers of one clip: for every body with a contour its pixels at frame 16 (+ RIM px into pixels no body owns)"""
    def __init__(self, bm):
        assert bm.shape == (H3.H, H3.W), bm.shape; self.px = {}; free = bm < 0; k = np.ones((3, 3), np.uint8)
        for b in np.unique(bm[bm >= 0]):
            m = bm == b
            if RIM: m = m | (cv2.dilate(m.astype(np.uint8), k, iterations=RIM).astype(bool) & free)
            self.px[int(b)] = np.nonzero(m)


def warp_pix(I, L, dpx, sc=None, cen=None, base=None):
    """I (H, W, 3) uint8 = frame 16, L Layers, dpx (Q, 2) px: the displacement of every body at this frame, sc (Q,) scale of every body
    (None: 1), cen (Q, 2) px: the bodies' COM at frame 16 (the centre of the scaling) -> preview frame, hole map (H, W) bool, 0.
    base: the image the layers are pasted on (default I; warp 'mix': frame 16 with the bodies WITHOUT a contour already moved as blocks)"""
    Hh, Ww = I.shape[:2]; sh = np.rint(dpx).astype(int); big = (lambda b: sc is not None and abs(float(sc[b]) - 1.0) > SCMIN)
    mv = [b for b in L.px if bool((sh[b] != 0).any()) or big(b)]
    if not mv: return (I if base is None else base), np.zeros((Hh, Ww), bool), 0
    out = (I if base is None else base).copy(); cov = np.ones((Hh, Ww), bool)
    for b in mv: cov[L.px[b]] = False
    for b in sorted(mv, key=lambda b: float(np.linalg.norm(dpx[b]))):                           # the largest displacement is pasted last (on top), as in warp()
        ys, xs = L.px[b]
        if not big(b):
            yt, xt = ys + sh[b, 1], xs + sh[b, 0]; k = (yt >= 0) & (yt < Hh) & (xt >= 0) & (xt < Ww); out[yt[k], xt[k]] = I[ys[k], xs[k]]; cov[yt[k], xt[k]] = True
        else:                                                                                  # target = cen + d + s (source - cen): inverse mapping over the target box
            s = float(sc[b]); cx, cy = float(cen[b, 0]), float(cen[b, 1]); mb = np.zeros((Hh, Ww), bool); mb[ys, xs] = True
            tx = cx + dpx[b, 0] + s * (np.array([xs.min() - 0.5, xs.max() + 0.5]) - cx); ty = cy + dpx[b, 1] + s * (np.array([ys.min() - 0.5, ys.max() + 0.5]) - cy)
            x0, x1 = max(int(np.floor(tx.min())), 0), min(int(np.ceil(tx.max())), Ww - 1); y0, y1 = max(int(np.floor(ty.min())), 0), min(int(np.ceil(ty.max())), Hh - 1)
            if x1 < x0 or y1 < y0: continue                                                    # carried out of the frame
            gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]; sx = np.rint(cx + (gx - cx - dpx[b, 0]) / s).astype(int); sy = np.rint(cy + (gy - cy - dpx[b, 1]) / s).astype(int)
            k = (sx >= 0) & (sx < Ww) & (sy >= 0) & (sy < Hh); k[k] = mb[sy[k], sx[k]]; out[gy[k], gx[k]] = I[sy[k], sx[k]]; cov[gy[k], gx[k]] = True
    hole = ~cov
    if hole.any(): out = cv2.inpaint(out, hole.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out, hole, 0


class Transport:
    """arm(ci, D=None) builds the preview of clip ci from the field (its own, or the given D) and sets rig.anchor; disarm() clears it.
    After arm(): self.xa (27 * 252, 96) preview rows, self.m (27 * 252,) bool anchored tokens, self.frames (107, H, W, 3) uint8 preview clip."""
    kind = 'gtd'

    def __init__(self, rig, cache, g, stems, train_idx, fld, s_lo, holes='free', s_hole=None, warp='block'):
        import render as RD
        assert fld in ('dense', 'com') and 0.0 <= s_lo <= 1.0 and holes in ('free', 'bg'), (fld, s_lo, holes)
        self.rig, self.g, self.stems, self.fld, self.s_lo, self.holes = rig, g, stems, fld, float(s_lo), holes
        self.s_hole = 1.0 if holes == 'free' else (float(s_lo) if s_hole is None else float(s_hole)); assert 0.0 <= self.s_hole <= 1.0   # holes are held while sigma > s_hole (1 = never)
        self.args = dict(layers='19,29,39'); self.xa = self.m = self.frames = None
        self.xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), train_idx, rig.dev) for l in self.args['layers'].split(',')]
        self.st = dict(clips=0, anchored=0.0, mov_dense=0, mov_com=0, mov_both=0, hole_px=0, far_px=0, bodies_moved=0, bodies_drawn=0, bodies_scaled=0); self.seen = set()
        assert warp in ('block', 'pix', 'pixs', 'mix') and (warp == 'block' or fld == 'com'), (warp, fld); self.warp, self.body_src, self.mask, self.dep = warp, None, None, None; self.cur_px = set()
        self.st.update(no_dense_label=0, block_tokens=0)          # mix: tokens of moving bodies without a contour, moved as blocks
        if warp != 'block':                                                                    # the per-pixel body maps at frame 16 (mask16.py)
            z = np.load(cache + '/mask16.npz'); assert [str(s) for s in z['stems']] == list(stems), 'mask16.npz is not in the clip order of gt.npz'
            self.mask, self.have = z['mask'], z['have']; assert self.mask.shape == (len(stems), H3.H, H3.W), self.mask.shape
        if warp == 'pixs':
            zd = np.load(cache + '/gt_depth.npz'); self.dep, self.doff = zd['depth'], zd['off']; assert len(self.doff) == len(stems) + 1 and self.dep.shape[1] == NF, self.dep.shape
        H3.log('transport Render: field %s, warp %s, anchored while sigma > %.2f, holes %s' % (fld, warp, self.s_lo, 'free from the start' if holes == 'free' else 'held on the background fill while sigma > %.2f' % self.s_hole))

    def field(self, ci):
        """the arm's own field (90, 252, 2) on the GPU; counts once per clip how much of the truly moving material the COM field covers"""
        import gen_dyn as GD
        Dc = GD.gt_field(self.g, int(ci))[0].float().cpu().numpy(); lab = '%s/labels_simgt/nvpool/labels/%s.npz' % (H3.SUB, self.stems[int(ci)])
        if self.fld == 'com' and not os.path.exists(lab):          # a set without simulator token labels (nvx30): the dense field is only a statistic here
            if int(ci) not in self.seen: self.seen.add(int(ci)); self.st['no_dense_label'] += 1
            return torch.from_numpy(Dc).to(self.rig.dev)
        Dn = dense_field(self.stems[int(ci)])
        if int(ci) not in self.seen:
            self.seen.add(int(ci)); a, b = np.linalg.norm(Dn, axis=-1).max(0) > 0.25, np.linalg.norm(Dc, axis=-1).max(0) > 0.25
            self.st['mov_dense'] += int(a.sum()); self.st['mov_com'] += int(b.sum()); self.st['mov_both'] += int((a & b).sum())
        return torch.from_numpy(Dn if self.fld == 'dense' else Dc).to(self.rig.dev)

    @torch.no_grad()
    def arm(self, ci, D=None):
        rig = self.rig; given = D is not None; D = self.field(ci) if D is None else D.to(rig.dev).float(); assert D.shape == (TRO, P, 2), D.shape; Dn = D.cpu().numpy()
        real = CL.read_frames(self.stems[int(ci)]); I = real[16]; fr = [real[t] for t in range(17)]; okf = np.ones((TRO, P), bool)
        pw = None if (self.warp == 'block' or (self.warp == 'mix' and not bool(self.have[int(ci)]))) else self.pix(int(ci), D, given, I); Dnb = None
        if self.warp == 'mix' and pw is not None:                                              # the tokens of moving bodies WITHOUT a contour are moved as blocks under the pixel layers
            import gen_dyn as GD
            GD.gt_field(self.g, int(ci)); own = GD._OWN[id(self.g)][0][int(ci)].cpu().numpy(); noc = (own >= 0) & ~np.isin(own, sorted(self.cur_px)); Dnb = Dn * noc[None, :, None]
            self.st['block_tokens'] += int((noc & (np.linalg.norm(Dn, axis=-1).max(0) > 0.25)).sum())
        for t in range(TRO):
            if pw is None: img, hole, far = warp(I, Dn[t])
            elif Dnb is None: img, hole, far = pw(t)
            else: ib, hb, far = warp(I, Dnb[t]); img, hp, _ = pw(t, ib); hole = hb | hp
            fr.append(img); self.st['hole_px'] += int(hole.sum()); self.st['far_px'] += far
            if hole.any(): okf[t] = hole.reshape(GH, TOK, GW, TOK).mean((1, 3)).reshape(P) < HOLE_MAX
        self.frames = np.stack(fr); assert self.frames.shape == (NF, H3.H, H3.W, 3), self.frames.shape
        if rig.smp is None: rig.smp = CL.load_sampler(rig.model, rig.dev)
        lat = rig.smp.encode_clip(self.frames); rows = rig.smp.patchify(lat); rows = rows.reshape(-1, rows.shape[-1]).float(); assert rows.shape == (NL * P, 96), rows.shape
        m = np.ones((NFU, P), bool)
        for k in range(NC, NL):                                                                # the frames a latent row stands for (17-frame chunks: the first row of a chunk is one frame)
            f1 = TFS[k] - 16; f0 = f1 if k % 5 == 0 else f1 - 3; assert 1 <= f0 <= f1 <= TRO; m[k - NC] = okf[f0 - 1:f1].all(0)
        self.st['clips'] += 1; self.st['anchored'] += float(m.mean())                             # the share with carried content (before the holes policy)
        thr = np.where(m, self.s_lo, self.s_hole).astype(np.float32).reshape(-1)                 # content tokens are held while sigma > s_lo, hole tokens while sigma > s_hole
        self.xa = rows[NC * P:].contiguous(); self.m = torch.from_numpy(m.reshape(-1)).to(rig.dev)
        rig.anchor = (self.xa, torch.ones_like(self.m), torch.from_numpy(thr).to(rig.dev)); return D

    def pix(self, ci, D, given, I):
        """the per-pixel warp of clip ci: -> f(t) = (preview frame, hole map, 0) for t = 0..89. The per-body displacements (90, Q, 2) tokens:
        the true ones (TD.held_d: the last valid value is held after a body left the frame); with a given token field D either body_src
        (a predicted object state, set by sample.py) or, without it, the true ones times the constant c with D = c x own field (the
        counterfactual states of sample.py); anything else fails."""
        import train_dyn as TD
        assert bool(self.have[ci]), 'no body map for clip %s in mask16.npz' % self.stems[ci]
        g = self.g; qm = g['qm'][ci]; own = (TD.held_d(g, ci) * qm[:, None, None].to(g['d'].dtype)).transpose(0, 1).float(); assert own.shape[0] == TRO and own.shape[2] == 2, own.shape
        if not given: Db = own
        elif self.body_src is not None: Db = self.body_src(ci).to(own.device).float(); assert Db.shape == own.shape, (Db.shape, own.shape)
        else:
            D0 = self.field(ci); den = float((D0 * D0).sum()); c = float((D * D0).sum()) / den if den > 0 else 1.0
            assert float((D - c * D0).abs().max()) <= 1e-3 * max(1.0, float(D0.abs().max())), 'pix warp: a given token field must be a multiple of the own field, or come with body_src'
            Db = c * own
        L = Layers(self.mask[ci].astype(np.int32) - 1); self.cur_px = set(L.px); Dpx = Db.cpu().numpy() * TOK; Q = Dpx.shape[1]; assert max(L.px, default=-1) < Q, (max(L.px), Q)
        mvd = np.nonzero(np.linalg.norm(Dpx, axis=-1).max(0) > 0.25 * TOK)[0]; self.st['bodies_moved'] += len(mvd); self.st['bodies_drawn'] += sum(int(b) in L.px for b in mvd)
        sc = cen = None
        if self.warp == 'pixs':
            assert not given or self.body_src is None, 'pixs (true depth) is for the true state'
            dep = self.dep[self.doff[ci]:self.doff[ci + 1]]; nb = len(dep); ok = (dep[:, 16:17] > 0.05) & (dep[:, 17:] > 0.05) & g['val'][ci][:nb].cpu().numpy()     # (nb, 90)
            s_ = np.where(ok, dep[:, 16:17] / np.maximum(dep[:, 17:], 0.05), 1.0).clip(0.25, 4.0); sc = np.ones((TRO, Q), np.float32); sc[:, :nb] = s_.T
            cen = g['q'][ci].cpu().numpy() * TOK; self.st['bodies_scaled'] += int((np.abs(sc - 1).max(0) > SCMIN)[[b for b in L.px]].sum()) if L.px else 0
        return lambda t, base=None: warp_pix(I, L, Dpx[t], None if sc is None else sc[t], cen, base)

    def disarm(self): self.rig.anchor = None

    def stats(self):
        s = self.st; return dict(field=self.fld, warp=self.warp, bodies_moved=s['bodies_moved'], bodies_drawn=s['bodies_drawn'], bodies_scaled=s['bodies_scaled'], s_lo=self.s_lo, holes=self.holes, s_hole=self.s_hole, fill='v2' if self.warp == 'block' else 'telea', hole_px_share=s['hole_px'] / max(1, s['clips'] * TRO * H3.H * H3.W),
                                 hole_px_beyond_65=s['far_px'] / max(1, s['hole_px']), previews=s['clips'], anchored_share=s['anchored'] / max(1, s['clips']), clips=len(self.seen),
                                 moving_tokens_dense=s['mov_dense'], moving_tokens_com=s['mov_com'], moving_tokens_both=s['mov_both'],
                                 com_covers=s['mov_both'] / max(1, s['mov_dense']), note='moving = more than 0.25 token at some future frame')


class WithAdapter:
    """transport + a trained Render arm (render_if.IfState / h3rig.R1State): the anchor moves the content, the adapters (trained on these
    scenes) are active at every forward. A gtd adapter reads the same field the preview is built from (the com field); a ctrl adapter reads none."""
    kind = 'gtd'

    def __init__(self, tr, st):
        assert st.kind in ('gtd', 'ctrl') and (st.kind == 'ctrl' or tr.fld == 'com'), (st.kind, tr.fld)
        self.tr, self.st, self.args, self.xs = tr, st, st.args, st.xs

    def field(self, ci): return self.tr.field(ci)

    def arm(self, ci, D=None):
        Dr = self.tr.arm(ci, D); self.st.arm(ci, D=D if self.st.kind == 'gtd' else None); return Dr       # D None: a gtd adapter injects its own (the same com) field

    def disarm(self): self.st.disarm(); self.tr.disarm()

    def stats(self): return dict(self.tr.stats(), adapter=self.st.kind)

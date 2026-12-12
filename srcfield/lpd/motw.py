#!/usr/bin/env python3
"""motw.py -- the MOTION TOKENS of a clip: the future video tokens that the true state says change.
Why (2026-12-07): the flow-matching error is a mean over all 27 x 252 future tokens. Moving bodies are small (median radius 0.29 token), so
the tokens that depend on the state are a few percent of that mean: a model that ignores the state loses almost nothing. Seen three times:
arm 'read' of lora_render.py ends at the validation loss of plain fine-tuning (0.0231 / 0.0231 at sigma*), the state rows of dit_state.py
do not lower the video error when they hold the truth (0.0374 noise / 0.0377 truth), and the M6 adapters before them.
  motion_tokens(g, ci) -> (NFU * P,) bool on the CPU. A token of latent row k is a motion token when, in one of the frames the row stands
  for, material that moves by more than MOVE tokens starts there (it leaves: the background appears) or is there (it arrives), grown by one
  token in the 8-neighbourhood (footprint, shadow). The field is gen_dyn.gt_field (tokens owned by a body carry its true displacement, with
  the last valid value held after it left the frame); token p = y * GW + x, displacement (dx, dy) in tokens.
Used by lora_render.py / dit_state.py: --w-mot (loss weight 1 + w_mot on these tokens) and the 'mot' / 'still' columns of their validation."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3
NC, NL, P, NFU, TRO = H3.NC, H3.NL, H3.P, H3.NFU, H3.TRO; GH, GW, MOVE = 12, 21, 0.25; assert GH * GW == P
TFS = [H3.tf(k) for k in range(NL)]
CEN = np.stack([np.tile(np.arange(GW) + 0.5, GH), np.repeat(np.arange(GH) + 0.5, GW)], 1).astype(np.float32)     # token centres (x, y)


def rows_frames():
    """[(f0, f1)] per future latent row: the future frames 1..90 it stands for (17-frame chunks: the first row of a chunk is one frame)"""
    o = []
    for k in range(NC, NL):
        f1 = TFS[k] - 16; f0 = f1 if k % 5 == 0 else f1 - 3; assert 1 <= f0 <= f1 <= TRO, (k, f0, f1); o.append((f0, f1))
    return o


def from_field(D):
    """D (90, P, 2) numpy, tokens -> (NFU, GH, GW) bool"""
    assert D.shape == (TRO, P, 2), D.shape; m = np.zeros((NFU, P), bool); mag = np.linalg.norm(D, axis=-1)
    for j, (f0, f1) in enumerate(rows_frames()):
        for f in range(f0, f1 + 1):
            mv = np.nonzero(mag[f - 1] > MOVE)[0]
            if len(mv) == 0: continue
            m[j, mv] = True; dst = np.floor(CEN[mv] + D[f - 1, mv]).astype(np.int64); ok = (dst[:, 0] >= 0) & (dst[:, 0] < GW) & (dst[:, 1] >= 0) & (dst[:, 1] < GH)
            m[j, dst[ok, 1] * GW + dst[ok, 0]] = True
    m = m.reshape(NFU, GH, GW); a = m.copy(); a[:, 1:] |= m[:, :-1]; a[:, :-1] |= m[:, 1:]; b = a.copy(); b[:, :, 1:] |= a[:, :, :-1]; b[:, :, :-1] |= a[:, :, 1:]
    return b


def motion_tokens(g, ci):
    import gen_dyn as GD
    D = GD.gt_field(g, int(ci))[0].float().cpu().numpy(); return torch.from_numpy(from_field(D).reshape(-1))


def selftest():
    """no GPU, no data: one token that moves 3 tokens to the right over the clip"""
    D = np.zeros((TRO, P, 2), np.float32); p = 5 * GW + 4; D[:, p, 0] = np.linspace(3.0 / TRO, 3.0, TRO); m = from_field(D); fr = rows_frames()
    assert m.shape == (NFU, GH, GW) and len(fr) == NFU and fr[0][0] == 1 and fr[-1][1] == TRO, (m.shape, fr[:2], fr[-1])
    j0 = next(j for j, (f0, f1) in enumerate(fr) if D[f1 - 1, p, 0] > MOVE); assert not m[:j0].any() and m[j0, 5, 4], j0             # nothing before the token moves by MOVE
    assert m[-1, 5, 4] and m[-1, 5, 7] and m[-1, 4, 8] and m[-1, 6, 3] and not m[-1, 5, 10] and not m[-1, 8, 4], 'start, end and the grown rim'
    assert not from_field(np.zeros((TRO, P, 2), np.float32)).any()
    D2 = np.zeros((TRO, P, 2), np.float32); D2[:, 0, 0] = -5.0; m2 = from_field(D2); assert m2[0, 0, 0] and m2[0, 1, 1] and m2.sum() == NFU * 4, m2.sum()      # carried out of the frame: only the start counts
    print('SELFTEST_OK motw: %d future rows, share of motion tokens in the toy clip %.4f' % (NFU, m.mean()))


if __name__ == '__main__': selftest()

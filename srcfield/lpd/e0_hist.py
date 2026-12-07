#!/usr/bin/env python3
"""e0_hist.py -- E0 probe of one prior: the OBSERVED context motion as an explicit input next to the H3 hidden states (--source h3ctx+hist).
train_dyn.py unchanged (queued jobs run it): this wrapper only adds the source and runs train_dyn.main().
  stream 'hist' = train_dyn's 'oracle' stream (every body's displacement over the context, frames 0/4/8/12 -> 16, splatted on the token grid;
  here from the simulator; in V2V it is measurable from the real context frames), repeated over the 5 context latents; it gets no input
  LayerNorm (a LayerNorm over its 9 channels would remove the speed), only train_dyn.Feat's per-channel standardisation.
Question: does H3 + hist beat both H3 alone and hist alone (E0 round 1: hist alone 2.12-2.16, H3 alone 2.20-2.24, ade68, in distribution)?
Same arguments, outputs and metrics as train_dyn.py."""
import os, sys, copy
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, train_dyn as TD

_orig = TD.load_feats


def load_feats(a, g, dev):
    if a.source != 'h3ctx+hist': return _orig(a, g, dev)
    b = copy.copy(a); b.source = 'h3ctx'; xs, dims, tc, ln, rgb = _orig(b, g, dev); b.source = 'oracle'; xo, do, to, _, _ = _orig(b, g, dev)
    assert ln and not rgb and do == [9] and to == 1 and xo[0].shape[1] == 1, (ln, rgb, do, to)
    return xs + [xo[0].expand(-1, tc, -1, -1)], dims + do, tc, ln, rgb


class Extractor(M.Extractor):
    def __init__(self, dims, *a, **k):
        super().__init__(dims, *a, **k)
        if len(dims) > 1 and dims[-1] == 9: self.proj[-1][0] = nn.Identity()


if __name__ == '__main__':
    TD.load_feats = load_feats; M.Extractor = Extractor; TD.main()

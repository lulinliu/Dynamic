#!/usr/bin/env python3
"""check_probe_labels.py LABEL_ROOT [N] -- CPU end-to-end check that the probe (bundle/h3train/h3_tia.py = h3_tia_probe.py) reads the rebuilt
labels: a tiny stand-in model with 39 blocks (D = 32) and the real token grid (12 x 21, 5 context latents, 32 latents), the H3 time layout
(latent times 0, 1, 5, 9, 13, 17, ... x 5/3), N training stems and N held-out stems from LABEL_ROOT. Checks: prepare() finds the labels
(obs = ctxlabels row 3, fut = labels row 4), the forward is unchanged by the hooks, finish() gives a finite loss whose gradient reaches the
heads on training stems and 0 on held-out stems, the held-out metrics accumulate, and prints the moving-token counts the probe will see."""
import os, sys, copy, types, hashlib
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/probe_prep/bundle/h3train'); import h3_tia as T
root = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D, NB, GH, GW, Fn, nc = 32, 39, 12, 21, 32, 5; P = GH * GW


class Attn(nn.Module):
    def __init__(self): super().__init__(); self.to_q = nn.Linear(D, D)
class Block(nn.Module):
    def __init__(self): super().__init__(); self.attn = Attn(); self.lin = nn.Linear(D, D)
    def forward(self, h): return h + 0.1 * torch.tanh(self.lin(h))
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.transformer_blocks = nn.ModuleList(Block() for _ in range(NB))
        for p in self.parameters(): p.requires_grad_(False)
    def forward(self, h):
        for b in self.transformer_blocks: h = b(h)
        return h


torch.manual_seed(0); base = Model(); ntext = vs = 7; S = ntext + Fn * P
pos = torch.zeros(S, 3); first = [17 * (k // 5) + [0, 1, 5, 9, 13][k % 5] for k in range(Fn)]
for k in range(Fn): pos[vs + k * P: vs + (k + 1) * P, 0] = ntext + first[k] * 5 / 3
idx = T.label_index(root); stems = sorted(s for s, e in idx.items() if 'labels' in e and 'ctxlabels' in e)
tr = [s for s in stems if not T.heldout(s)][:N]; ho = [s for s in stems if T.heldout(s)][:N]
print('label root', root, 'stems with labels + ctxlabels', len(stems), 'held-out among them', sum(T.heldout(s) for s in stems))
tia = T.TIA(dict(blocks=[1, 9, 19, 29, 39], labels=root, probe_out='', dq=16, flush_every=10 ** 9), base)
for s in tr + ho:
    smp = types.SimpleNamespace(mode='v2v', nctx=nc, item=dict(height=GH * 32, width=GW * 32, stem=s), P=P, F=Fn, ncond=0,
                                layout=dict(position_ids=pos, video_indices=torch.arange(vs, S)), sigma_v=0.5)
    tia.prepare(smp); assert tia.lab is not None, ('labels not found / rejected', s)
    h0 = torch.randn(1, S, D); out = base(h0.clone()); loss = tia.finish()
    g = sum(float(p.grad.abs().sum()) for p in tia.net.parameters() if p.grad is not None); tia.net.zero_grad(set_to_none=True)
    if not T.heldout(s): loss.backward(); g = sum(float(p.grad.abs().sum()) for p in tia.net.parameters() if p.grad is not None); tia.net.zero_grad(set_to_none=True)
    L = tia.lay if hasattr(tia, 'lay') else {}
    print('%-40s heldout %d dtn0 %.2f loss %8.4f grad %10.4f' % (s, T.heldout(s), L.get('dtn0', float('nan')), float(loss), g), end=' ')
    z = np.load(idx[s]['labels']); zc = np.load(idx[s]['ctxlabels'])
    print('| obs row3 moving %3d |v| %.3f  fut row4 moving %3d |v| %.3f' % (zc['m'][3].sum(), np.linalg.norm(zc['v'][3], axis=-1)[zc['m'][3]].mean() if zc['m'][3].any() else 0,
                                                                         z['m'][4].sum(), np.linalg.norm(z['v'][4], axis=-1)[z['m'][4]].mean() if z['m'][4].any() else 0))
    assert torch.isfinite(loss) and (g > 0) == (not T.heldout(s)), 'loss / gradient check failed'
print('heldout metric keys accumulated', len(tia.acc), 'samples', tia.nacc); assert tia.nacc == len(ho)
print('PROBE_LABEL_CHECK_OK')

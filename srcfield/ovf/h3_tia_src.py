"""h3_tia_src.py (srcfield component test R, READ-OUT, 2026-12-03) -- can the motion field of the FORMING future be read from MiniMax-H3's own
hidden states, at every noise level, for every future latent? Same TIA interface as h3-motion-adaptive/train/h3_tia_probe.py (TIA(cfg, model);
prepare(s) before the student forward; finish() -> loss after it; state() / load(sd)); deployed as h3train/h3_tia.py in the srcfield/ovf
bundle 'src' only. Nothing is injected. The job runs with no_lora (H3 = the frozen base model) and no guidance loss; only these heads train.

Features: forward pre-hooks copy, detached (bf16), the input of every block in `blocks` (1-based, default 19 and 29) for the latents nc - 1
(the last, clean context latent) .. F - 1 (every future latent, noisy at the sample's sigma). First call per forward only.
Target, per row r = nc - 1 .. F - 2 (latent r -> r + 1, on the grid of latent r; rows beyond the label file are skipped): the labels' forward
displacement v (tokens over the transition, stored (dx, dy), used (y, x) as h3_tia_dyn), moving mask m, valid = c1 > 0 (simulator labels:
unknown tokens excluded; labels without c1: all valid).
Readouts, per block, parameters shared over rows (each row also sees its embedding: dt of the row in frames / 4 and r / 30):
  r0   per-token regression: MLP([q(latent r)(p), k(latent r + 1)(p), row]) -> mask logit, vector
  c9   9 x 9 local correlation q(latent r)(p) . k(latent r + 1)(p + d) / sqrt(dq) + bias_d, vector = soft-argmax; MLP([q, match statistics,
       row]) -> mask logit
Loss per readout: balanced mask BCE (moving / static means) + smooth-L1 (beta 0.25) of the vector on moving tokens + static_w x the same on
static valid tokens (a source field must also say 'nothing moves here').
Metrics on EVERY sample (the overfit question is whether the heads can fit, per noise level; there is no held-out split here), in 8 bins of
the sample's sigma x 3 row windows (rows 4-8, 9-18, 19-30): moving tokens: EPE per 4 frames, cos (|v| > 0.1), sum |pred| / sum |v|; static
valid tokens: mean |pred| per 4 frames; mean mask probability on moving / static tokens. Reference rows: 'cv' (the context row nc - 2 label
carried to every row, scaled by the row's dt: constant velocity on a fixed grid) and 'zero'. Every flush_every samples the sums go to
<out>/src_metrics_r<rank>.jsonl (srcfield/ovf/src_report.py reads them)."""
import json, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

_IDX = {}
NSIG = 8
WINS = ((4, 9), (9, 19), (19, 31))
STATS = ('n_mov', 'epe', 'cos', 'ncos', 'pmag', 'gmag', 'n_sta', 'smag', 'pm_mov', 'pm_sta')
OFF = (0, 4, 8, 12, 16)
tf = lambda k: 17 * (k // 5) + OFF[k % 5]


def label_index(root):
    if root in _IDX: return _IDX[root]
    idx = {}
    if root and os.path.isdir(root):
        for dp, _, fn in os.walk(root):
            kind = os.path.basename(dp)
            if kind not in ('labels', 'ctxlabels'): continue
            for f in fn:
                if f.endswith('.npz'): idx.setdefault(f[:-4], {})[kind] = os.path.join(dp, f)
    _IDX[root] = idx
    return idx


def _mlp(i, o, h=256): return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Readout(nn.Module):
    def __init__(self, D, kind, dq=64, w=9):
        super().__init__(); self.kind, self.dq, self.w = kind, dq, w
        self.na, self.nb = nn.LayerNorm(D, elementwise_affine=False), nn.LayerNorm(D, elementwise_affine=False)
        self.qa, self.kb = nn.Linear(D, dq), nn.Linear(D, dq)
        if kind == 'r0': self.head = _mlp(2 * dq + 2, 3)
        else: self.bias = nn.Parameter(torch.zeros(w * w)); self.head = _mlp(dq + 6 + 2, 1)

    def forward(self, A, B, rowf, GH, GW):
        """A, B (R, P, D) features of latents r and r + 1; rowf (R, 2) -> vec (R, P, 2) (y, x), mlog (R, P)"""
        R, P, _ = A.shape; q = self.qa(self.na(A.float())); k = self.kb(self.nb(B.float())); rw = rowf[:, None, :].expand(R, P, 2)
        if self.kind == 'r0':
            o = self.head(torch.cat([q, k, rw], -1)); return o[..., 1:], o[..., 0]
        dev = A.device; r = self.w // 2
        offs = torch.tensor([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)], device=dev, dtype=torch.float32)
        gy, gx = torch.meshgrid(torch.arange(GH, device=dev), torch.arange(GW, device=dev), indexing='ij')
        g = torch.stack([gy.flatten(), gx.flatten()], 1).float(); nb = g[:, None, :] + offs[None]
        ok = (nb[..., 0] >= 0) & (nb[..., 0] <= GH - 1) & (nb[..., 1] >= 0) & (nb[..., 1] <= GW - 1)
        idx = (nb[..., 0].clamp(0, GH - 1) * GW + nb[..., 1].clamp(0, GW - 1)).long()
        kk = k[:, idx]                                                                           # (R, P, W, dq)
        lg = (q[:, :, None, :] * kk).sum(-1) / math.sqrt(self.dq) + self.bias
        a = torch.softmax(lg.masked_fill(~ok[None], float('-inf')), -1)
        sa = (a[..., None] * offs).sum(-2)
        st = torch.cat([sa, (a * offs.norm(dim=-1)).sum(-1, keepdim=True), a.max(-1, keepdim=True).values,
                        -(a * a.clamp(min=1e-9).log()).sum(-1, keepdim=True) / math.log(a.shape[-1]), sa.norm(dim=-1, keepdim=True)], -1)
        return sa, self.head(torch.cat([q, st, rw], -1))[..., 0]


class SrcNet(nn.Module):
    def __init__(self, D, blocks, kinds, dq):
        super().__init__(); self.keys = ['b%d_%s' % (b, k) for b in blocks for k in kinds]
        self.r = nn.ModuleDict({key: Readout(D, key.split('_')[1], dq) for key in self.keys})
        self.gate = torch.zeros(())   # the eval worker logs float(tia.net.gate)


class TIA:
    def __init__(self, c, model):
        self.c = dict(c); self.blocks = [int(b) for b in c.get('blocks', [19, 29])]; self.kinds = list(c.get('kinds', ['r0', 'c9']))
        self.head_lr = float(c.get('head_lr', 3e-4)); self.labels_root = c['labels']; self.out = c.get('out', '')
        self.flush_every = int(c.get('flush_every', 20)); self.dq = int(c.get('dq', 64)); self.static_w = float(c.get('static_w', 0.3))
        self.b0, self.b1, self.nm = min(self.blocks), max(self.blocks), 0
        D = model.transformer_blocks[0].attn.to_q.in_features if hasattr(model.transformer_blocks[0].attn, 'to_q') else 5376
        dev = next(model.parameters()).device
        self.net = SrcNet(D, self.blocks, self.kinds, self.dq).to(dev, torch.float32)
        for p in self.net.parameters(): p.requires_grad_(True)
        model.add_module('rtc_tia', self.net); self.model = model; self.rank = int(os.environ.get('RANK', '0') or 0)
        def mk(b):
            def pre(mod, args):
                if not self.armed or b in self.feats: return None
                L = self.lay; h = args[0]; P, vs, nc, Fn = L['P'], L['vs'], L['nc'], L['Fn']
                self.feats[b] = h[0, vs + (nc - 1) * P: vs + Fn * P].detach().to(torch.bfloat16).view(Fn - nc + 1, P, -1).clone()
                return None
            return pre
        for b in self.blocks: model.transformer_blocks[b - 1].register_forward_pre_hook(mk(b))
        self.armed = False; self.feats = {}; self.lab = None; self.lay = None; self.ncalls = 0; self.stats = {}; self.acc = {}; self.nacc = 0
        self.stem = ''; self.sigma = 0.0; self.train_mode = True; self.rot = None; self.infer_stem = None

    def prepare(self, s, arm=True):
        self.train_mode = True; self.feats = {}; self.lab = None; nc = int(getattr(s, 'nctx', 0) or 0); Fn = int(s.F)
        self.armed = bool(arm and s.mode == 'v2v' and nc >= 2 and Fn > nc)
        if not self.armed: return
        it = s.item; GH, GW = int(it['height']) // 32, int(it['width']) // 32; P = int(s.P); assert GH * GW == P, (GH, GW, P)
        self.lay = dict(P=P, vs=int(s.layout['video_indices'][s.ncond]), nc=nc, Fn=Fn, GH=GH, GW=GW)
        self.stem = str(it.get('stem', '')); self.sigma = float(s.sigma_v)
        ent = label_index(self.labels_root).get(self.stem)
        if not ent or 'labels' not in ent: self.armed = False; return
        z = np.load(ent['labels']); T = z['v'].shape[0]; rows = [r for r in range(nc - 1, Fn - 1) if r < T]
        if not rows or z['v'].shape[1] != P: self.armed = False; return
        dev = next(self.net.parameters()).device; yx = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1]).astype(np.float32)).to(dev)
        c1 = z['c1'][rows] if 'c1' in z.files else np.ones((len(rows), P), np.float32)
        dts = torch.tensor([float(tf(r + 1) - tf(r)) for r in rows], device=dev)
        self.lab = dict(rows=rows, v=yx(z['v'][rows]), m=torch.from_numpy(z['m'][rows].astype(bool)).to(dev), valid=torch.from_numpy(c1 > 0).to(dev),
                        dt=dts, rowf=torch.stack([dts / 4.0, torch.tensor(rows, device=dev, dtype=torch.float32) / 30.0], 1),
                        cv=yx(z['v'][nc - 2])[None] * (dts / 4.0)[:, None, None], cvm=torch.from_numpy(z['m'][nc - 2].astype(bool)).to(dev))

    def _loss(self, vec, mlog, L):
        v, val = L['v'], L['valid']; mv = L['m'] & val; st = (~L['m']) & val; mean = lambda x, w: (x * w).sum() / w.sum().clamp(min=1.0)
        bce = F.binary_cross_entropy_with_logits(mlog, mv.float(), reduction='none'); l_m = 0.5 * (mean(bce, mv.float()) + mean(bce, st.float()))
        e = F.smooth_l1_loss(vec, v, reduction='none', beta=0.25).sum(-1)
        return l_m + mean(e, mv.float()) + self.static_w * mean(e, st.float()), float(l_m)

    def _metrics(self, key, vec, pm, L):
        sb = min(NSIG - 1, int(self.sigma * NSIG)); a = self.acc.setdefault(key, np.zeros((NSIG, len(WINS), len(STATS))))
        v, val = L['v'], L['valid']; mv = L['m'] & val; st = (~L['m']) & val; s4 = (4.0 / L['dt'])[:, None]
        e = (vec - v).norm(dim=-1) * s4; nv, ng = vec.norm(dim=-1) * s4, v.norm(dim=-1) * s4
        cs = (vec * v).sum(-1) / (vec.norm(dim=-1) * v.norm(dim=-1)).clamp(min=1e-6); cm = mv & (v.norm(dim=-1) > 0.1)
        rows = torch.tensor(L['rows'], device=v.device)
        for wi, (lo, hi) in enumerate(WINS):
            w = ((rows >= lo) & (rows < hi))[:, None]
            m_, s_, c_ = mv & w, st & w, cm & w
            a[sb, wi] += [int(m_.sum()), float(e[m_].sum()), float(cs[c_].sum()), int(c_.sum()), float(nv[m_].sum()), float(ng[m_].sum()),
                          int(s_.sum()), float(nv[s_].sum()), float(pm[m_].sum()), float(pm[s_].sum())]

    def finish(self):
        self.ncalls += 1; zero = sum(p.sum() for p in self.net.parameters()) * 0.0
        if not self.armed or self.lab is None or len(self.feats) < len(self.blocks): self.armed = False; return zero
        L = self.lab; GH, GW = self.lay['GH'], self.lay['GW']; R = len(L['rows']); loss = zero; parts = {}
        with torch.autocast(device_type=next(self.net.parameters()).device.type, enabled=False):
            for b in self.blocks:
                X = self.feats[b]; A, B = X[:R], X[1:R + 1]
                for k in self.kinds:
                    key = 'b%d_%s' % (b, k); vec, mlog = self.net.r[key](A, B, L['rowf'], GH, GW)
                    l, lm = self._loss(vec, mlog, L); loss = loss + l; parts[key] = round(float(l), 4)
                    with torch.no_grad(): self._metrics(key, vec.detach().float(), torch.sigmoid(mlog.detach().float()), L)
            with torch.no_grad():
                cvv = L['cv'] * L['cvm'][None, :, None].float(); self._metrics('cv', cvv, L['cvm'][None].float().expand(R, -1), L)
                self._metrics('zero', torch.zeros_like(L['v']), torch.zeros_like(L['v'][..., 0]), L)
        self.nacc += 1
        if self.nacc % self.flush_every == 0: self._flush()
        self.stats = dict(sigma=round(self.sigma, 3), stem=self.stem, **parts); self.armed = False; self.feats = {}
        return loss

    def _flush(self):
        if not self.out or not self.acc: return
        os.makedirs(self.out, exist_ok=True)
        with open(os.path.join(self.out, 'src_metrics_r%d.jsonl' % self.rank), 'a') as f:
            f.write(json.dumps(dict(call=self.ncalls, n=self.nacc, stats=STATS, wins=WINS, nsig=NSIG, acc={k: v.tolist() for k, v in self.acc.items()})) + '\n')
        self.acc = {}

    def prepare_infer(self, lay, ctx_rows, GH, GW): self.armed = False; self.train_mode = False   # sampling: not used in this test
    def load(self, sd): self.net.load_state_dict({k: v for k, v in sd.items() if not k.startswith('_')}); return self
    def state(self):
        self._flush(); return {k: v.detach().cpu() for k, v in self.net.state_dict().items()} | dict(_cfg=self.c)

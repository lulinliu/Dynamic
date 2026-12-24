"""h3_tia_probe.py (h3-motion-adaptive, MOTION-DISC DISC-1 / 2 / 3, 2026-11-24) -- frozen-feature motion probes on MiniMax-H3 V2V.

Question: do H3's hidden states carry WHERE things move and HOW FAST, and which readout gets it out? Same TIA interface as h3_tia_dyn.py
(TIA(cfg, model); prepare(s) before the student forward; finish() -> loss after it; state() / load(sd)); deployed as h3train/h3_tia.py in the
probe job bundle only. Nothing is injected. The job runs with no_lora (H3 = the frozen base model) and no guidance loss; only the probe heads
train (head_lr). Forward pre-hooks copy, detached, the input of every block in `blocks` (1-based; block 1's input = the patch-embedded VAE
latent + time embedding, the 'VAE' level) for three latents: prev = nc - 2 and ref = nc - 1 (the last two CONTEXT latents, clean) and fut0 = nc
(the first future latent, noisy at the sample's sigma).

Tasks (targets in token units per context step; the y, x order of h3_tia_dyn):
  obs   prev -> ref, motion that has ALREADY happened (ctxlabels row nc - 2: context frames only), on the prev grid
  fut   ref -> fut0, the first future step, from the two context latents only (labels row nc - 1, / dtn[0]), on the ref grid
  futf  ref -> fut0 from ref and the NOISY fut0 features (the noise-level probe: metrics per sigma bin), on the ref grid
Readouts (each its own projections and head; heads see detached features only):
  r0     per-token regression: MLP([q_a(p), k_b(p)]) -> vector                                  (DISC-2 R0: what the dynamics module does)
  c5/c9/c13  local correlation: softmax_d(q_a(p) . k_b(p + d) / sqrt(dq) + bias_d) over a w x w window, vector = soft-argmax   (R1 / R2)
  ms     multi-scale: the 9 x 9 fine window + a 9 x 9 window at stride 2 on 2 x 2-pooled keys, one joint softmax (reach +-8 tokens)      (R3)
  x9     (fut only) the 9 x 9 backward match ref -> prev as evidence, MLP -> the future vector (extrapolation readout)
Heads on every readout: vector (2; correlation readouts: the soft-argmax itself), mask logit, speed (softplus, a scalar not derived from the
vector: DISC-3), speed class (7 bins: static, 0-0.125, 0.125-0.25, 0.25-0.5, 0.5-1, 1-2, > 2 tokens per context step), unit direction (2).
Losses per head: balanced mask BCE (moving / static means); vector smooth-L1 (beta 0.25) on moving tokens; speed |log(s + .05) - log(|v| + .05)|
on moving tokens; class CE, half static mean + half moving mean; direction 1 - cos on moving tokens with |v| > 0.1 (weight 0.5).
Eval (Physics-IQ, the h3eval worker: prepare_infer + armed sampling steps): every forward scored on the eval labels
(RTC_TIA_DIAG_LABELS: row nc - 2 = obs, row nc - 1 = fut), 4 bins of the step index, one record per sample in <RTC_TIA_DUMP_D>/probe_metrics_<pid>.jsonl.
Held-out clips (int(md5(stem)[:8], 16) % 10 == 0 = lists/nv_heldout.txt) never train the heads. Their metrics accumulate per head and sigma bin
(4 bins of the sample's sigma) and every `flush_every` held-out samples go to <probe_out>/metrics_r<rank>.jsonl: per moving speed bin the sums
of |vector|, speed head and |v| and the count; cos sums (vector and direction head); the 7 x 7 class confusion; mask-probability histograms (20
bins) of moving and static tokens; top-|M| precision. Pseudo-head 'cv' (fut, no parameters): the GT context motion carried forward
(constant velocity), the baseline for 'observed vs future'."""
import hashlib, json, math, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

_IDX = {}
SPEED_EDGES = (0.125, 0.25, 0.5, 1.0, 2.0)   # tokens per context step; class 0 = static, 1..6 = moving speed bins
NCLS = len(SPEED_EDGES) + 2
NSIG, NHIST = 4, 20


def label_index(root):
    """{stem: {'labels': path, 'ctxlabels': path}} over root/<pool>/{labels,ctxlabels}/<stem>.npz (cached per process)"""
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


def heldout(stem): return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) % 10 == 0


def speed_class(sp, moving):
    """(P,) speed, (P,) bool moving -> (P,) long class: 0 static, 1 + bin of the speed among SPEED_EDGES"""
    b = torch.bucketize(sp, torch.tensor(SPEED_EDGES, device=sp.device), right=True) + 1
    return torch.where(moving, b, torch.zeros_like(b))


def _mlp(i, o, h=256): return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Readout(nn.Module):
    """one probe: projections of the two feature maps, the readout, and the heads (mask 1, speed 1, class NCLS, direction 2 [+ vector 2])"""
    def __init__(self, D, kind, dq=64):
        super().__init__(); self.kind = kind; self.dq = dq
        self.na, self.nb = nn.LayerNorm(D, elementwise_affine=False), nn.LayerNorm(D, elementwise_affine=False)
        self.qa, self.kb = nn.Linear(D, dq), nn.Linear(D, dq)
        corr = kind != 'r0'
        self.w = {'c5': 5, 'c9': 9, 'c13': 13, 'ms': 9, 'x9': 9}.get(kind, 0)
        nwin = self.w * self.w * (2 if kind == 'ms' else 1)
        if corr: self.bias = nn.Parameter(torch.zeros(nwin))
        nst = 6 if corr else 0                                   # soft-argmax (2), E|d|, max prob, entropy, |soft-argmax|
        nin = dq * (1 if corr else 2) + nst
        nout = 1 + 1 + NCLS + 2 + (2 if kind in ('r0', 'x9') else 0)
        self.head = _mlp(nin, nout)

    def offsets(self, dev):
        r = self.w // 2; o = torch.tensor([(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)], device=dev, dtype=torch.float32)
        return torch.cat([o, 2 * o]) if self.kind == 'ms' else o

    def forward(self, xa, xb, GH, GW):
        """xa, xb (P, D) -> dict(vec (P, 2), mlog (P,), speed (P,), cls (P, NCLS), dir (P, 2))"""
        P = xa.shape[0]; dev = xa.device
        qa = self.qa(self.na(xa.float())); kb = self.kb(self.nb(xb.float()))
        if self.kind == 'r0':
            o = self.head(torch.cat([qa, kb], 1)); vec = o[:, -2:]
        else:
            gy, gx = torch.meshgrid(torch.arange(GH, device=dev), torch.arange(GW, device=dev), indexing='ij')
            g = torch.stack([gy.flatten(), gx.flatten()], 1).float(); offs = self.offsets(dev)
            nb = g[:, None, :] + offs[None]                                                     # (P, W, 2)
            ok = (nb[..., 0] >= 0) & (nb[..., 0] <= GH - 1) & (nb[..., 1] >= 0) & (nb[..., 1] <= GW - 1)
            idx = (nb[..., 0].clamp(0, GH - 1) * GW + nb[..., 1].clamp(0, GW - 1)).long()
            if self.kind == 'ms':   # the coarse half reads 2 x 2-pooled keys (each key = the mean over its 2 x 2 neighbourhood)
                km = kb.view(GH, GW, -1).permute(2, 0, 1)[None]
                kp = F.avg_pool2d(F.pad(km, (0, 1, 0, 1), mode='replicate'), 2, stride=1)[0].permute(1, 2, 0).reshape(P, -1)
                nw = self.w * self.w; kk = torch.cat([kb[idx[:, :nw]], kp[idx[:, nw:]]], 1)
            else: kk = kb[idx]
            lg = (qa[:, None, :] * kk).sum(-1) / math.sqrt(self.dq) + self.bias[None]
            a = torch.softmax(lg.masked_fill(~ok, float('-inf')), -1)
            sa = (a[..., None] * offs[None]).sum(1)                                             # soft-argmax displacement (P, 2)
            st = torch.cat([sa, (a * offs.norm(dim=-1)[None]).sum(1, keepdim=True), a.max(-1, keepdim=True).values,
                            -(a * a.clamp(min=1e-9).log()).sum(-1, keepdim=True) / math.log(a.shape[1]), sa.norm(dim=-1, keepdim=True)], 1)
            o = self.head(torch.cat([qa, st], 1)); vec = o[:, -2:] if self.kind == 'x9' else sa
        return dict(vec=vec, mlog=o[:, 0], speed=F.softplus(o[:, 1]), cls=o[:, 2:2 + NCLS], dir=o[:, 2 + NCLS:4 + NCLS])


class ProbeNet(nn.Module):
    def __init__(self, D, blocks, tasks, dq):
        super().__init__(); self.keys = []
        self.r = nn.ModuleDict()
        for b in blocks:
            for t, kinds in tasks.items():
                for k in kinds:
                    key = 'b%d_%s_%s' % (b, t, k); self.keys.append(key); self.r[key] = Readout(D, k, dq)
        self.gate = torch.zeros(())   # plain attribute (not in the state): the eval worker logs float(tia.net.gate)


class TIA:
    def __init__(self, c, model):
        self.c = dict(c); self.blocks = [int(b) for b in c.get('blocks', [1, 9, 19, 29, 39])]
        self.tasks = c.get('tasks', {'obs': ['r0', 'c5', 'c9', 'c13', 'ms'], 'fut': ['r0', 'x9'], 'futf': ['r0', 'c9']})
        self.head_lr = float(c.get('head_lr', 3e-4)); self.labels_root = c.get('labels', '/mnt/localssd/mt3_labels_v2')
        self.probe_out = c.get('probe_out', ''); self.flush_every = int(c.get('flush_every', 40)); self.dq = int(c.get('dq', 64))
        self.b0, self.b1, self.nm = min(self.blocks), max(self.blocks), 0                 # printed by the trainer
        D = model.transformer_blocks[0].attn.to_q.in_features if hasattr(model.transformer_blocks[0].attn, 'to_q') else 5376
        dev = next(model.parameters()).device
        self.net = ProbeNet(D, self.blocks, self.tasks, self.dq).to(dev, torch.float32)
        for p in self.net.parameters(): p.requires_grad_(True)
        model.add_module('rtc_tia', self.net); self.model = model
        self.rank = int(os.environ.get('RANK', '0') or 0)
        def mk(b):
            def pre(mod, args):
                if not self.armed or b in self.feats: return None                          # first call only (no recompute copies)
                L = self.lay; h = args[0]; P, vs, nc = L['P'], L['vs'], L['nc']
                self.feats[b] = {n: h[0, vs + i * P: vs + (i + 1) * P].detach().to(torch.bfloat16).clone()
                                 for n, i in (('prev', nc - 2), ('ref', nc - 1), ('fut0', nc))}
                if not self.train_mode and len(self.feats) == len(self.blocks): self._eval_forward()   # eval: score this forward now
                return None
            return pre
        for b in self.blocks: model.transformer_blocks[b - 1].register_forward_pre_hook(mk(b))
        self.armed = False; self.feats = {}; self.lab = None; self.lay = None; self.ncalls = 0; self.stats = {}; self.acc = {}; self.nacc = 0
        self.stem = ''; self.sigma = 0.0; self.train_mode = True; self.rot = None
        # eval (h3eval worker, Physics-IQ): the worker sets infer_stem, calls prepare_infer per sample and arms every sampling step; each
        # forward is scored against the eval labels (RTC_TIA_DIAG_LABELS) in 4 bins of the step index (0 = the noisiest quarter), one record
        # per sample into <RTC_TIA_DUMP_D>/probe_metrics_<pid>.jsonl
        self.infer_stem = None; self.diag_labels = os.environ.get('RTC_TIA_DIAG_LABELS', ''); self.eval_out = os.environ.get('RTC_TIA_DUMP_D', '')
        self.nsteps = int(os.environ.get('RTC_PROBE_STEPS', '30') or 30); self.fwd_i = -1

    def prepare(self, s, arm=True):
        self.train_mode = True; self.feats = {}; self.lab = None; nc = int(getattr(s, 'nctx', 0) or 0)
        self.armed = bool(arm and s.mode == 'v2v' and nc >= 2 and int(s.F) > nc)
        if not self.armed: return
        it = s.item; GH, GW = int(it['height']) // 32, int(it['width']) // 32; P = int(s.P); Fn = int(s.F); assert GH * GW == P, (GH, GW, P)
        pos = s.layout['position_ids'].float(); vs = int(s.layout['video_indices'][s.ncond])
        t = pos[vs + torch.arange(Fn, device=pos.device) * P, 0].float(); dt = (t[1:] - t[:-1]).clamp(min=1e-3)
        self.lay = dict(P=P, vs=vs, nc=nc, GH=GH, GW=GW, dtn0=float(dt[nc - 1] / dt[nc - 2]))
        self.stem = str(it.get('stem', '')); self.sigma = float(s.sigma_v)
        ent = label_index(self.labels_root).get(self.stem)
        if not ent or 'labels' not in ent or 'ctxlabels' not in ent: return
        z, zc = np.load(ent['labels']), np.load(ent['ctxlabels'])
        if zc['v'].shape[0] < nc - 1 or z['v'].shape[0] < nc or z['v'].shape[1] != P: return
        yx = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1]).astype(np.float32))
        vo = yx(zc['v'][nc - 2]); mo = torch.from_numpy(zc['m'][nc - 2].astype(bool))
        vf = yx(z['v'][nc - 1]) / self.lay['dtn0']; mf = torch.from_numpy(z['m'][nc - 1].astype(bool))
        cf = torch.from_numpy(z['c1'][nc - 1].astype(np.float32)) if 'c1' in z.files else torch.ones(P)
        dev = next(self.net.parameters()).device
        self.lab = dict(obs=dict(v=vo.to(dev), m=mo.to(dev), valid=torch.ones(P, dtype=torch.bool, device=dev)),
                        fut=dict(v=vf.to(dev), m=mf.to(dev), valid=(cf > 0).to(dev)))
        self.lab['futf'] = self.lab['fut']

    def _loss(self, o, L):
        v, mv, val = L['v'], L['m'] & L['valid'], L['valid']; st = (~L['m']) & val; sp = v.norm(dim=-1)
        mean = lambda x, w: (x * w).sum() / w.sum().clamp(min=1.0)
        mvf, stf = mv.float(), st.float()
        bce = F.binary_cross_entropy_with_logits(o['mlog'], mv.float(), reduction='none'); l_m = 0.5 * (mean(bce, mvf) + mean(bce, stf))
        l_v = mean(F.smooth_l1_loss(o['vec'], v, reduction='none', beta=0.25).sum(-1), mvf)
        l_s = mean((torch.log(o['speed'] + 0.05) - torch.log(sp + 0.05)).abs(), mvf)
        ce = F.cross_entropy(o['cls'], speed_class(sp, mv), reduction='none'); l_c = 0.5 * (mean(ce, stf) + mean(ce, mvf))
        dm = (mv & (sp > 0.1)).float(); u = F.normalize(o['dir'], dim=-1); l_d = mean(1.0 - (u * v).sum(-1) / sp.clamp(min=1e-6), dm)
        return l_m + l_v + l_s + l_c + 0.5 * l_d, dict(m=float(l_m), v=float(l_v), s=float(l_s), c=float(l_c), d=float(l_d))

    def _metrics(self, key, o, L, sb):
        v, mv, val = L['v'], L['m'] & L['valid'], L['valid']; st = (~L['m']) & val; sp = v.norm(dim=-1)
        a = self.acc.setdefault(key, {}).setdefault(sb, dict(n=0, vec=[0.0] * NCLS, spd=[0.0] * NCLS, gt=[0.0] * NCLS, cnt=[0] * NCLS,
                                                              cosv=0.0, cosd=0.0, ncos=0, conf=[[0] * NCLS for _ in range(NCLS)],
                                                              hm=[0] * NHIST, hs=[0] * NHIST, prec=0.0, nprec=0))
        a['n'] += 1; tc = speed_class(sp, mv)
        nv = o['vec'].norm(dim=-1)
        for c in range(1, NCLS):
            w = (tc == c) & mv
            if w.any(): a['vec'][c] += float(nv[w].sum()); a['spd'][c] += float(o['speed'][w].sum()); a['gt'][c] += float(sp[w].sum()); a['cnt'][c] += int(w.sum())
        cm = mv & (sp > 0.1)
        if cm.any():
            a['cosv'] += float(((o['vec'][cm] * v[cm]).sum(-1) / (nv[cm] * sp[cm]).clamp(min=1e-6)).sum())
            a['cosd'] += float((F.normalize(o['dir'][cm], dim=-1) * v[cm]).sum(-1).div(sp[cm]).sum()); a['ncos'] += int(cm.sum())
        pc = o['cls'].argmax(-1)
        for t_, p_ in zip(tc[val].tolist(), pc[val].tolist()): a['conf'][t_][p_] += 1
        pm = torch.sigmoid(o['mlog']); hb = (pm * NHIST).long().clamp(max=NHIST - 1)
        for c_, w in (('hm', mv), ('hs', st)):
            for i_, n_ in zip(*torch.unique(hb[w], return_counts=True)): a[c_][int(i_)] += int(n_)
        n = int(mv.sum())
        if n > 0: a['prec'] += float(mv[torch.argsort(-pm)[:n]].float().mean()); a['nprec'] += 1

    def finish(self):
        self.ncalls += 1
        zero = sum(p.sum() for p in self.net.parameters()) * 0.0
        if not self.armed or self.lab is None or len(self.feats) < len(self.blocks): self.armed = False; return zero
        L = self.lay; GH, GW = L['GH'], L['GW']; ho = heldout(self.stem); sb = min(NSIG - 1, int(self.sigma * NSIG))
        loss = zero; parts = {}
        ctx = torch.no_grad() if ho else torch.enable_grad()
        with torch.autocast(device_type=next(self.net.parameters()).device.type, enabled=False), ctx:
            for b in self.blocks:
                fb = self.feats[b]
                for t, kinds in self.tasks.items():
                    xa, xb = {'obs': (fb['prev'], fb['ref']), 'fut': (fb['ref'], fb['prev']), 'futf': (fb['ref'], fb['fut0'])}[t]
                    for k in kinds:
                        key = 'b%d_%s_%s' % (b, t, k)
                        if t == 'fut' and k == 'r0': o = self.net.r[key](fb['prev'], fb['ref'], GH, GW)   # r0: [prev(p), ref(p)] on the ref grid
                        else: o = self.net.r[key](xa, xb, GH, GW)
                        if ho: self._metrics(key, {n: x.detach().float() for n, x in o.items()}, self.lab[t], sb)
                        else:
                            l, pt = self._loss(o, self.lab[t]); loss = loss + l
                            if k in ('r0', 'c9', 'x9'): parts['%s' % key] = round(pt['v'] + pt['s'] + pt['m'], 4)
        if ho:   # the constant-velocity baseline for fut: the GT context motion (prev grid) carried forward to the ref grid
            Lo = self.lab['obs']; cv = Lo['v'] * Lo['m'][:, None].float()
            o = dict(vec=cv, speed=cv.norm(dim=-1), mlog=(Lo['m'].float() * 2 - 1) * 8.0, cls=F.one_hot(speed_class(cv.norm(dim=-1), Lo['m']), NCLS).float(),
                     dir=cv + 1e-6)
            self._metrics('cv_fut', o, self.lab['fut'], sb); self.nacc += 1
            if self.nacc % self.flush_every == 0: self._flush()
        self.stats = dict(ho=int(ho), sigma=round(self.sigma, 3), **({} if ho else parts))
        self.armed = False; self.feats = {}
        return loss

    def _flush(self):
        if not self.probe_out or not self.acc: return
        os.makedirs(self.probe_out, exist_ok=True)
        with open(os.path.join(self.probe_out, 'metrics_r%d.jsonl' % self.rank), 'a') as f:
            f.write(json.dumps(dict(call=self.ncalls, nheld=self.nacc, acc=self.acc)) + '\n')
        self.acc = {}

    def load(self, sd): self.net.load_state_dict({k: v for k, v in sd.items() if not k.startswith('_')}); return self

    # ---- eval on Physics-IQ (2026-11-24): the trained heads scored on the eval labels, every sampling step
    def prepare_infer(self, lay, ctx_rows, GH, GW):
        self._flush_eval(); self.train_mode = False; self.feats = {}; self.lab = None; self.fwd_i = -1
        P = int(lay['P']); Fn = int(lay['F']); nc = ctx_rows.shape[0] // P; self.armed = nc >= 2 and Fn > nc
        if not self.armed: return
        pos = lay['position_ids'].float(); vs = int(lay['vs'])
        t = pos[vs + torch.arange(Fn, device=pos.device) * P, 0].float(); dt = (t[1:] - t[:-1]).clamp(min=1e-3)
        self.lay = dict(P=P, vs=vs, nc=nc, GH=GH, GW=GW, dtn0=float(dt[nc - 1] / dt[nc - 2])); self.stem = str(self.infer_stem or '')
        ent = label_index(self.diag_labels).get(self.stem) if self.diag_labels else None
        if not ent or 'labels' not in ent: return
        z = np.load(ent['labels'])
        if z['v'].shape[0] < nc or z['v'].shape[1] != P: return
        yx = lambda a: torch.from_numpy(np.ascontiguousarray(a[..., ::-1]).astype(np.float32))
        M = (z['m'] > 0) & (z['nvalid'] > 0); dev = next(self.net.parameters()).device; allv = torch.ones(P, dtype=torch.bool, device=dev)
        self.lab = dict(obs=dict(v=yx(z['v'][nc - 2]).to(dev), m=torch.from_numpy(M[nc - 2]).to(dev), valid=allv),
                        fut=dict(v=(yx(z['v'][nc - 1]) / self.lay['dtn0']).to(dev), m=torch.from_numpy(M[nc - 1]).to(dev), valid=allv))
        self.lab['futf'] = self.lab['fut']

    def _eval_forward(self):
        fb_all = self.feats; self.feats = {}; self.fwd_i += 1
        if self.lab is None: return
        L = self.lay; GH, GW = L['GH'], L['GW']; sb = min(NSIG - 1, self.fwd_i * NSIG // max(self.nsteps, 1))
        with torch.no_grad(), torch.autocast(device_type=next(self.net.parameters()).device.type, enabled=False):
            for b in self.blocks:
                fb = fb_all[b]
                for t, kinds in self.tasks.items():
                    xa, xb = {'obs': (fb['prev'], fb['ref']), 'fut': (fb['ref'], fb['prev']), 'futf': (fb['ref'], fb['fut0'])}[t]
                    for k in kinds:
                        key = 'b%d_%s_%s' % (b, t, k)
                        o = self.net.r[key](fb['prev'], fb['ref'], GH, GW) if (t == 'fut' and k == 'r0') else self.net.r[key](xa, xb, GH, GW)
                        self._metrics(key, {n: x.float() for n, x in o.items()}, self.lab[t], sb)
            if self.fwd_i == 0:   # the constant-velocity baseline (labels only: once per sample)
                Lo = self.lab['obs']; cv = Lo['v'] * Lo['m'][:, None].float()
                o = dict(vec=cv, speed=cv.norm(dim=-1), mlog=(Lo['m'].float() * 2 - 1) * 8.0, cls=F.one_hot(speed_class(cv.norm(dim=-1), Lo['m']), NCLS).float(),
                         dir=cv + 1e-6)
                self._metrics('cv_fut', o, self.lab['fut'], 0)
        if self.fwd_i + 1 >= self.nsteps: self._flush_eval()

    def _flush_eval(self):
        if self.train_mode or not self.acc or not self.eval_out: self.acc = {} if not self.train_mode else self.acc; return
        os.makedirs(self.eval_out, exist_ok=True)
        with open(os.path.join(self.eval_out, 'probe_metrics_%d.jsonl' % os.getpid()), 'a') as f:
            f.write(json.dumps(dict(stem=self.stem, dtn0=self.lay['dtn0'], nfwd=self.fwd_i + 1, acc=self.acc)) + '\n')
        self.acc = {}

    def state(self):
        self._flush()
        return {k: v.detach().cpu() for k, v in self.net.state_dict().items()} | dict(_cfg=self.c)

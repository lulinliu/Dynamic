#!/usr/bin/env python3
"""dit_dyn.py -- DYNAMICS TOKENS: the state lives inside H3 with its POSITION in the rotary position encoding (user 2026-12-07: "状态也应该
来自于内部 ... 可以往 rope 的方向想一想，包括选层，teacher student distillation").

dit_state.py put one row per body at its start position and wrote / read the trajectory as NUMBERS; after 3000 steps it still underfits
(train 2.0 token) and at video sigma 0.5 it reads no more than at sigma 1: a row that sits at the start cannot find its body in later frames.
dit_carry.py showed that H3 reads a clean video token placed at a position (the frozen model already reacts to where carriers are).
Here both are one object, the proposal's persistent dynamics token (p, u, z):

  token     one row per body and per future latent row k (27 per body):
              z  content  = H3's own embedding of the context token under the body's centre at frame 16 (the input of block 0) + a type
                            vector + linear(observed context motion)                      (appearance, persistent over time)
              p  position = rotary position (time of latent k, start + CURRENT ESTIMATE of the displacement there), sub-token
              timestep    = 1 - s, the state's own noise level
            estimate of the displacement at state level s:  (1 - s) x truth (+ a small jitter for 0 < s < 1).  s = 1: every token sits at
            the start (nothing known), s = 0: the tokens are at the true places (= the carriers of dit_carry.py).
  read-out  the rows after --read-blocks (layer selection; default 20,30,40,50) -> LayerNorm, concatenated -> MLP -> the CLEAN displacement
            at that row's frame and a 'still in the picture' logit. A token next to its body attends to it LOCALLY (rotary attention),
            so with the future partly visible (video sigma < 1) this is tracking, and at sigma = 1 it is prediction.
  resid     --resid 1 (v2, 2026-12-07 09:40): the read-out is the CORRECTION to the current estimate (D = estimate + output), and for 0 < s < 1
            the estimate is (1 - s) x truth + s x jit x noise. v1 asked a token that sits at start + estimate for the TOTAL displacement:
            rotary attention gives a token offsets relative to ITSELF (= truth - estimate), the total needs its own offset as a number, which it does not have.
  refine    inference: pass 1 with all tokens at the start; then the tokens are MOVED to the predicted places (s = 0.5, 0.25) and read again.
  selfc     --selfc p (2026-12-07 11:40): on a share p of the steps the tokens are placed where the model's OWN first pass (no gradient, tokens at
            the start, same video noise) predicts them, x (1 - s) with s = 0.5 or 0.25 = exactly what 'refine' does at inference. Without it the
            later passes only ever saw tokens around the TRUTH in training, and 3 passes scored worse than 1 (dyn-lora step 2500: 1.61 vs 1.36).
  distill   teacher - student across video noise (--distill w): the same clip and tokens are run twice, the TEACHER (no gradient) with the
            future almost visible (sigma in [0.1, 0.4]), the STUDENT at sigma >= 0.9. The student's rows are pulled to the teacher's
            (1 - cosine, at every read block): 5376 numbers per row and block instead of 2 per row.
  training  one clip per step. Loss = Huber on the displacement (moving + 0.3 static) + 0.2 BCE visibility + w_fm x flow matching (+ distill).
            arm lora: LoRA on every attention layer + the new layers; arm frozen: the new layers only.
Scores (73 held-out clips, tokens; the rows' frames are interpolated to train_dyn.EVF): ade68_c at video sigma 1 after 1 and 3 passes
(comparable with train_obj.py 1.97 and dit_state.py 2.24), at sigma 0.5 / 0.3 (does it read the visible future = is there a teacher),
the same on a training subset, and 'listens': the video error at sigma 0.9 on the motion tokens with the rows at the truth / at the start / absent.
Output runs/lpd-dyn/<name>/{ckpt.pt, log.jsonl, result.json}."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, lora_render as LR, motw as MW
from h3rig import NC, NL, P, NFU, VSHIFT, CTX_T, log
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); GH, GW = MW.GH, MW.GW; TS = 4.0
RF = [f1 for _, f1 in MW.rows_frames()]; assert len(RF) == NFU and RF[-1] == H3.TRO and all(b > a for a, b in zip(RF, RF[1:])), RF      # the frame of each future row


def interp_matrix(dev):
    """(NFV, NFU + 1): the displacement at the frames EVF from the displacements at frame 0 (zero) and the rows' frames RF, linear"""
    xs = [0] + RF; Wm = torch.zeros(NFV, len(xs))
    for i, f in enumerate(EVF):
        k = max(j for j in range(len(xs)) if xs[j] <= f)
        if xs[k] == f or k == len(xs) - 1: Wm[i, k] = 1.0
        else: w = (f - xs[k]) / (xs[k + 1] - xs[k]); Wm[i, k] = 1.0 - w; Wm[i, k + 1] = w
    return Wm.to(dev)


class DynRows(nn.Module):
    def __init__(self, rig, read, resid=False):
        super().__init__(); self.rig = [rig]; self.resid = bool(resid); hd = rig.HD; nb_ = len(rig.T.transformer_blocks); self.read = sorted(int(b) for b in read); assert 1 <= self.read[0] and self.read[-1] <= nb_, self.read
        self.typ = nn.Parameter(torch.zeros(hd)); self.hin = nn.Linear(8, hd); nn.init.zeros_(self.hin.weight); nn.init.zeros_(self.hin.bias); do = 384
        self.on = nn.ModuleList([nn.LayerNorm(hd) for _ in self.read]); self.dn = nn.Linear(hd * len(self.read), do)
        self.mid = nn.Sequential(nn.LayerNorm(do), nn.Linear(do, do), nn.GELU(), nn.Linear(do, do), nn.GELU()); self.out = nn.Linear(do, 2); self.vis = nn.Linear(do, 1); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        vp = rig.lay['position_ids'][rig.vs:rig.vs + NL * P].double().view(NL, GH, GW, 3)
        assert bool((vp[..., 0] == vp[:, :1, :1, 0]).all()) and bool((vp[..., 1] == vp[:1, :, :1, 1]).all()) and bool((vp[..., 2] == vp[:1, :1, :, 2]).all()), 'video position ids are not (t per latent, h per row, w per column)'
        hh, ww, tt = vp[0, :, 0, 1], vp[0, 0, :, 2], vp[:, 0, 0, 0]; self.uh = float((hh[-1] - hh[0]) / (GH - 1)); self.uw = float((ww[-1] - ww[0]) / (GW - 1))
        self.h0, self.w0 = float(hh[0]), float(ww[0]); self.tfut = tt[NC:].clone(); self.vtag = int(rig.lay['token_tags'][rig.vs]); self.cur = None; self.live = False; self.caps = {}; self.calls = 0
        rig.T.transformer_blocks[0].register_forward_pre_hook(self.pre0)
        for b in self.read: rig.T.transformer_blocks[b - 1].register_forward_hook(self.mk(b))

    def pre0(self, mod, args):
        if not self.live: return None
        h = args[0]; rig = self.rig[0]; S = rig.S; src, add = self.cur; assert h.shape[0] == 1 and h.shape[1] == S + len(src), (tuple(h.shape), S, len(src))
        c = h[0, rig.vs + src] + add.to(h.dtype); self.calls += 1
        return (torch.cat([h[:, :S], c[None]], 1),) + tuple(args[1:])

    def mk(self, b):
        def hook(mod, args, out):
            if self.live: h = out[0] if isinstance(out, (tuple, list)) else out; self.caps[b] = h[0, self.rig[0].S:]
            return None
        return hook

    def forward(self, video, audio, sig_v, sig_a, q, hist, dcur, s, grad):
        """q (M, 2) body centres at frame 16 (tokens), hist (M, 4, 2), dcur (M, NFU, 2) the current estimate of the displacement (tokens),
        s the state noise level -> video output (NL P, 96), clean displacement (M, NFU, 2) tokens, visibility logits (M, NFU), [rows after each read block (M NFU, HD)]"""
        rig = self.rig[0]; dev = rig.dev; M = q.shape[0]; assert M > 0 and dcur.shape == (M, NFU, 2), dcur.shape; R_ = M * NFU
        px = q[:, 0].floor().clamp(0, GW - 1).long(); py = q[:, 1].floor().clamp(0, GH - 1).long(); src = ((NC - 1) * P + py * GW + px)[:, None].expand(M, NFU).reshape(-1)
        pos = torch.stack([self.tfut.to(dev)[None].expand(M, NFU), self.h0 + (q[:, 1:2].double() - 0.5 + dcur[..., 1].double()) * self.uh, self.w0 + (q[:, 0:1].double() - 0.5 + dcur[..., 0].double()) * self.uw], -1).reshape(R_, 3)
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((rig.S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        rt = torch.cat([rt, torch.full((R_,), 1.0 - float(s))]); ts, tix = torch.unique(rt, sorted=True, return_inverse=True)
        lay = dict(rig.lay); lay['position_ids'] = torch.cat([rig.lay['position_ids'], pos.to(rig.lay['position_ids'].dtype)], 0)
        lay['token_tags'] = torch.cat([rig.lay['token_tags'], torch.full((R_,), self.vtag, dtype=torch.long, device=dev)], 0)
        with torch.set_grad_enabled(grad):
            add = (self.typ + self.hin(hist.flatten(1).float() / 2.0))[:, None].expand(M, NFU, -1).reshape(R_, -1); self.cur = (src, add); self.live = True; self.caps = {}
            try: o = rig.T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=rig.prm, timestep=ts.to(dev), timestep_indices=tix.to(dev), return_dict=False, **lay)
            finally: self.live = False
            feats = [self.caps[b] for b in self.read]; self.caps = {}; h = self.mid(self.dn(torch.cat([ln(x.float()) for ln, x in zip(self.on, feats)], -1)))
            D = self.out(h).view(M, NFU, 2) * TS; vl = self.vis(h).view(M, NFU)
            if self.resid: D = D + dcur.float()                                                 # the row reads the CORRECTION from where it sits (what rotary attention gives it)
        return o[0][0].float(), D, vl, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['lora', 'frozen']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-new', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--pattern', default=r'^attn\.to_(q|k|v|out\.0)$'); ap.add_argument('--read-blocks', default='20,30,40,50'); ap.add_argument('--w-fm', type=float, default=10.0)
    ap.add_argument('--p-one', type=float, default=0.4, help='share of steps with video sigma = 1'); ap.add_argument('--p-s1', type=float, default=0.5, help='share of steps with the tokens at the start (s = 1)')
    ap.add_argument('--p-s0', type=float, default=0.15, help='share of steps with the tokens at the truth (s = 0)'); ap.add_argument('--jit', type=float, default=0.5, help='position jitter (tokens) for 0 < s < 1')
    ap.add_argument('--resid', type=int, default=0, help='1: the read-out is the correction to the current estimate (D = estimate + output) and the jitter is --jit x s (noise around the estimate that shrinks with s)')
    ap.add_argument('--distill', type=float, default=0.0, help='weight of the teacher - student term (teacher: the same model with the future almost visible)')
    ap.add_argument('--selfc', type=float, default=0.0, help='share of steps with the tokens at the model\'s own first-pass prediction x (1 - s), s = 0.5 or 0.25 (as the refine passes at inference)')
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-dyn'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--ntrain', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=32); ap.add_argument('--log-every', type=int, default=50)
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    import gen_dyn as GD
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g); has = g['qm'].any(1).cpu().numpy()
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train']) if has[i]]; tr = tr[:a.ntrain] if a.ntrain else tr; va = [int(i) for i in sp['val'][:a.nval] if has[i]]
    te = [int(i) for i in (sp['test_id'][:max(4, a.limit)] if a.limit else sp['test_id'])]
    lora = a.arm == 'lora'; rig = H3.Rig(a.model, dev, act_ckpt=True); lat = H3.lat_loader(a.cache, n, dev); rows = DynRows(rig, [int(b) for b in a.read_blocks.split(',')], resid=a.resid).to(dev)
    groups = [dict(params=list(rows.parameters()), lr=a.lr_new)]; mods = {}
    if lora:
        mods = LR.inject(rig.T, a.pattern, a.rank, a.alpha); lp = [p for m in mods.values() for p in (m.A, m.B)]
        for p in lp: p.requires_grad_(True)
        groups.append(dict(params=lp, lr=a.lr))
    params = [p for gr in groups for p in gr['params']]; npar = sum(p.numel() for p in params); fr_i = torch.tensor([f - 1 for f in RF], device=dev); WI = interp_matrix(dev); mc = {}
    def mot(ci):
        if ci not in mc: mc[ci] = torch.from_numpy(MW.from_field(GD.gt_field(g, ci)[0].float().cpu().numpy()).reshape(-1)).to(dev).float()
        return mc[ci]
    nbod = [int(g['qm'][c].sum()) for c in tr]
    log('arm %s: train %d, val %d, test %d clips; new layers %.2f M, LoRA %.2f M (%d layers); read blocks %s; bodies per training clip median %d max %d (x %d rows each); distill %.2f; resid %d' % (
        a.arm, len(tr), len(va), len(te), sum(p.numel() for p in rows.parameters()) / 1e6, (npar - sum(p.numel() for p in rows.parameters())) / 1e6, len(mods), rows.read, int(np.median(nbod)), max(nbod), NFU, a.distill, a.resid))
    opt = torch.optim.AdamW(groups, weight_decay=0.01); warm = min(100, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def truth(ci):
        qm = g['qm'][ci]; ix = qm.nonzero()[:, 0]; return ix, TD.held_d(g, ci)[ix][:, fr_i].float(), g['val'][ci][ix][:, fr_i], g['cls'][ci][ix]      # (M,), (M, NFU, 2) held after leaving, (M, NFU), (M,)

    def run(ci, sig, s, dcur, eps, na_, grad):
        """one forward of clip ci: video at sigma (noise eps), the tokens of all valid bodies at start + dcur, state level s"""
        x0 = lat(ci); sa = rig.audio_sigma(sig); ix = g['qm'][ci].nonzero()[:, 0]
        pv, D, vl, feats = rows(rig.noised(x0, eps, sig), sa * na_, sig, sa, g['q'][ci][ix], g['hist'][ci][ix], dcur, s, grad)
        return D, vl, (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1), feats

    def loss_of(ci, sig, s, gen, sc=False):
        ix, dT, val, cls = truth(ci); eps, na_ = rig.draw(gen); dcur = (1.0 - s) * dT
        if sc:                                                                               # self-conditioning: the tokens at the model's own first-pass prediction, as in predict()
            with torch.no_grad(): d0 = run(ci, sig, 1.0, torch.zeros_like(dT), eps, na_, False)[0]
            assert d0.shape == dT.shape, (d0.shape, dT.shape); dcur = (1.0 - s) * d0.detach().to(dT.dtype)
        elif 0.0 < s < 1.0: dcur = dcur + a.jit * (s if a.resid else 1.0) * torch.randn(dT.shape, device=dev, generator=gen)
        D, vl, fe, feats = run(ci, sig, s, dcur, eps, na_, True); e = TD.huber(D - dT); mv = (val & (cls > 0)[:, None]).float(); st = (val & (cls == 0)[:, None]).float()
        L = dict(mov=(e * mv).sum() / mv.sum().clamp(min=1), sta=(e * st).sum() / st.sum().clamp(min=1), fm=fe.mean(), vis=F.binary_cross_entropy_with_logits(vl, val.float()))
        tot = L['mov'] + 0.3 * L['sta'] + 0.2 * L['vis'] + a.w_fm * L['fm']
        if a.distill > 0 and sig >= 0.9:                                                     # teacher: the same tokens, the future almost visible, no gradient
            sg_t = 0.1 + 0.3 * float(torch.rand((), device=dev, generator=gen)); eps2, na2 = rig.draw(gen)
            with torch.no_grad(): ft = run(ci, sg_t, s, dcur, eps2, na2, False)[3]
            L['dis'] = torch.stack([(1.0 - F.cosine_similarity(fs.float(), f_.float().detach(), dim=-1)).mean() for fs, f_ in zip(feats, ft)]).mean(); tot = tot + a.distill * L['dis']
        return tot, {k: float(v) for k, v in L.items()}

    @torch.no_grad()
    def predict(ci, sig, gen, passes):
        """-> (Q, NFV, 2) at the frames EVF for all bodies (0 for invalid ones), the video error per token of the first pass"""
        ix, dT, _, _ = truth(ci); Q = g['qm'].shape[1]; eps, na_ = rig.draw(gen); D = torch.zeros_like(dT); fe0 = None
        if len(ix) == 0: return torch.zeros(Q, NFV, 2, device=dev), None                      # a clip without a valid body: nothing to predict (it counts in no score)
        for k, s in enumerate([1.0, 0.5, 0.25][:passes]):
            D, _, fe, _ = run(ci, sig, s, (1.0 - s) * D, eps, na_, False); fe0 = fe if k == 0 else fe0
        Dz = torch.cat([torch.zeros_like(D[:, :1]), D], 1); De = torch.einsum('fk,mkc->mfc', WI, Dz)
        return torch.zeros(Q, NFV, 2, device=dev).index_copy(0, ix, De), fe0

    @torch.no_grad()
    def evaluate(idx, cfgs, listens=False):
        """cfgs: [(sigma, passes)] -> {'s<sigma>p<passes>': TD.score}, 'zero'; listens: the video error at sigma 0.9 on the motion tokens, rows at the truth / at the start / absent"""
        rows.eval(); o = {}; it = torch.tensor(idx, device=dev)
        for j, (sg, ps) in enumerate(cfgs):
            preds = []
            for ci in idx:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); preds.append(predict(ci, sg, gen, ps)[0])
            pred = torch.stack(preds); o['s%.1fp%d' % (sg, ps)] = TD.score(pred, g, it)
            if j == 0: o['zero'] = TD.score(torch.zeros_like(pred), g, it)
        if listens:
            f = {k: [] for k in ('true', 'start', 'none')}; fa = {k: [] for k in f}
            for ci in idx:
                mt = mot(ci)
                ix, dT, _, _ = truth(ci); x0 = lat(ci)
                if not bool(mt.any()) or len(ix) == 0: continue
                for k in f:
                    gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, 7)); eps, na_ = rig.draw(gen)
                    if k == 'none': sa = rig.audio_sigma(0.9); pv, _ = rig.forward(rig.noised(x0, eps, 0.9), sa * na_, 0.9, sa, False); fe = (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1)
                    else: fe = run(ci, 0.9, 0.0 if k == 'true' else 1.0, dT if k == 'true' else torch.zeros_like(dT), eps, na_, False)[2]
                    f[k].append(float((fe * mt).sum() / mt.sum())); fa[k].append(float(fe.mean()))
            o['listens'] = dict(sigma=0.9, clips=len(f['true']), **{'mot_' + k: float(np.mean(v)) for k, v in f.items()}, **{'all_' + k: float(np.mean(v)) for k, v in fa.items()})
        rows.train(); return o
    A = lambda o, k: round(o[k]['dyn']['ade68_c'], 3)

    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = {}; cnt = {}; hist = []; best = (1e9, 0)
    rnd = lambda: float(torch.rand((), device=dev, generator=gen)); trs_i = tr[:: max(1, len(tr) // 32)][:32]
    for st_ in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); sig = 1.0 if rnd() < a.p_one else H3.sig_of_u(min(max(rnd(), 0.02), 0.98), VSHIFT); r_ = rnd(); s = 1.0 if r_ < a.p_s1 else (0.0 if r_ < a.p_s1 + a.p_s0 else min(max(rnd(), 0.02), 0.98))
        sc = a.selfc > 0 and rnd() < a.selfc
        if sc: s = 0.5 if rnd() < 0.5 else 0.25
        loss, parts = loss_of(ci, sig, s, gen, sc); parts['sc'] = float(sc)
        if not torch.isfinite(loss): log('non-finite loss at step', st_, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v; cnt[k] = cnt.get(k, 0) + 1
        if (st_ + 1) % a.log_every == 0: log('step %d %s %.2f s/step peak %.1f GB' % (st_ + 1, json.dumps({k: round(v / cnt[k], 4) for k, v in acc.items()}), (time.time() - t0) / (st_ + 1), torch.cuda.max_memory_allocated() / 2 ** 30))
        if (st_ + 1) % a.val_every == 0 or st_ + 1 == a.steps:
            v = evaluate(va, [(1.0, 1), (1.0, 3), (0.5, 1), (0.3, 1)], listens=True); tv = evaluate(trs_i, [(1.0, 1)])
            rec = dict(step=st_ + 1, train={k: round(x / cnt[k], 4) for k, x in acc.items()}, train_ade=[A(tv, 's1.0p1'), A(tv, 'zero')], val={k: A(v, k) for k in v if k not in ('listens',)}, listens={k: (round(x, 5) if isinstance(x, float) else x) for k, x in v['listens'].items()}, sec=round(time.time() - t0)); acc = {}; cnt = {}
            hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec)); va1 = v['s1.0p1']['dyn']['ade68_c']
            if va1 < best[0]:
                best = (va1, st_ + 1); torch.save(dict(rows={k: x.detach().cpu() for k, x in rows.state_dict().items()}, lora=LR.state_of(mods) if lora else None, args=vars(a), step=st_ + 1), out + '/ckpt.tmp.pt'); os.replace(out + '/ckpt.tmp.pt', out + '/ckpt.pt')
    assert rows.calls > 0, 'the dynamics rows were never written'
    if best[1] > 0:
        ck = torch.load(out + '/ckpt.pt', map_location='cpu', weights_only=True); rows.load_state_dict(ck['rows'])
        if lora:
            with torch.no_grad():
                for k, m in mods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
    t = evaluate(te, [(1.0, 1), (1.0, 3), (0.5, 1), (0.3, 1)], listens=True); sub = tr[:: max(1, len(tr) // 73)][:73]; trs = evaluate(sub, [(1.0, 1), (0.3, 1)])
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val=best[0], hist=hist, test=t, train_sub=trs, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1); ls = t['listens']
    log('RESULT %s test dyn ade68_c: video sigma 1, 1 pass %.3f | 3 passes %.3f | sigma 0.5 %.3f | sigma 0.3 %.3f | zero %.3f || train_sub sigma 1 %.3f, sigma 0.3 %.3f (zero %.3f) || video error on the motion tokens at 0.9, rows true / start / none: %.5f / %.5f / %.5f | best step %d' % (
        a.name, A(t, 's1.0p1'), A(t, 's1.0p3'), A(t, 's0.5p1'), A(t, 's0.3p1'), A(t, 'zero'), A(trs, 's1.0p1'), A(trs, 's0.3p1'), A(trs, 'zero'), ls['mot_true'], ls['mot_start'], ls['mot_none'], best[1]))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

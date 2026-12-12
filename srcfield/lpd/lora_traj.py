#!/usr/bin/env python3
"""lora_traj.py -- let H3 ITSELF decide where things go, and supervise it with the true trajectories (user 2026-12-07, plan points 1 and 2:
"让 H3 自己来搬，并且训练它" / "状态和画面一起去噪").

So far the motion was decided by a small model (train_obj.py, ~10 M parameters) that reads frozen H3 features of the 17 context frames once
and rolls 90 frames open loop: ade68_c 1.76 (3,221 clips) / 1.97 (521 clips), and no change of its structure or inputs moved that. Here the
state is READ FROM H3 WHILE IT DENOISES THE FUTURE:

  forward   one H3 forward on [5 clean context latents | 27 future latents at noise sigma] (h3rig.Rig, exactly the Render's forward)
  taps      the inputs of blocks 19 / 29 / 39 on all 32 x 252 video tokens (with gradient)
  head      TrajHead: one query per rigid body (its COM at frame 16 + its observed context motion), a small transformer decoder that
            cross-attends to the tapped tokens (space-time Fourier position) and lets the bodies attend to each other -> the body's
            displacement at future frames 4, 8, ..., 88 (tokens) and a 'still in the picture' logit per frame
  loss      the body terms of train_obj.py (Huber on moving bodies + 0.3 x static bodies) + 0.2 x BCE of the visibility, [+ H3's own
            flow-matching loss on the video when H3 carries a LoRA]
  arms      probe : H3 frozen, only the head is trained -> how much of the future motion is already in H3's hidden states
            lora  : LoRA (rank r, attention q / k / v / out of all blocks) + head, trajectory loss + flow matching -> H3 is TAUGHT to move
                    things accurately; its video stays a video because of the flow-matching term
  sigma     drawn like the Render's training (shifted uniform); with probability --p-one sigma = 1 exactly: the future rows are pure noise,
            so the head must predict from the context alone -- THE number comparable with train_obj.py (prediction from 17 frames).
            Lower sigma = the state read in the middle of denoising (teacher-forced with the real future here; from H3's own sample in the loop).
Scores: train_dyn.score (ade68_c of the dynamic bodies etc.) on the 73 held-out clips at sigma = 1, 0.9, 0.7, 0.5, next to zero and cv.
Oracle input, as in train_obj.py: which bodies exist and where their COM is at frame 16 (not which tokens they cover).
One clip per step. Output runs/lpd-ltraj/<name>/{ckpt.pt, log.jsonl, result.json}."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, lora_render as LR
from h3rig import NC, NL, P, NFU, VSHIFT, log
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); GH, GW = TD.GH, TD.GW


def fourier(x, nf=16):
    """x (..., k) in about [0, 1] -> (..., k * 2 * nf)"""
    f = (2.0 ** torch.arange(nf, device=x.device, dtype=torch.float32)) * math.pi; a = x[..., None].float() * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class DecLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__(); self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True); self.ca = nn.MultiheadAttention(d, heads, batch_first=True); self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, mem, pad):
        h = self.n1(x); x = x + self.sa(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        x = x + self.ca(self.n2(x), mem, mem, need_weights=False)[0]; return x + self.mlp(self.n3(x))


class TrajHead(nn.Module):
    def __init__(self, hd, ntap, d=384, layers=4, heads=8):
        super().__init__(); self.proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(hd), nn.Linear(hd, d)) for _ in range(ntap)]); self.pe = nn.Linear(3 * 32, d); self.mn = nn.LayerNorm(d)
        self.qe = nn.Linear(2 * 32, d); self.he = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d)); self.layers = nn.ModuleList([DecLayer(d, heads) for _ in range(layers)]); self.on = nn.LayerNorm(d)
        self.out = nn.Linear(d, NFV * 2); self.vis = nn.Linear(d, NFV); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        ty, tx = torch.meshgrid(torch.arange(GH) + 0.5, torch.arange(GW) + 0.5, indexing='ij'); k = torch.arange(NL).float()
        pos = torch.stack([tx.reshape(1, -1).expand(NL, -1) / GW, ty.reshape(1, -1).expand(NL, -1) / GH, k[:, None].expand(-1, P) / NL], -1).reshape(NL * P, 3)   # the token order of the rig: latent frame, then y, then x
        self.register_buffer('pos', fourier(pos), persistent=False)

    def forward(self, feats, q, qm, hist):
        """feats: list of (NL P, HD); q (Q, 2) tokens, qm (Q,) bool, hist (Q, 4, 2) -> D (Q, NFV, 2) tokens, visibility logits (Q, NFV)"""
        mem = self.mn(sum(p_(f.float()) for p_, f in zip(self.proj, feats)) + self.pe(self.pos))[None]
        x = (self.qe(fourier(q / torch.tensor([GW, GH], device=q.device))) + self.he(hist.flatten(1).float() / 2.0))[None]; pad = ~qm[None]
        if bool(pad.all()): pad = torch.zeros_like(pad)
        for l in self.layers: x = l(x, mem, pad)
        x = self.on(x)[0]; m = qm[:, None].float()
        return self.out(x).view(-1, NFV, 2) * m[..., None], self.vis(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['probe', 'lora']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-head', type=float, default=3e-4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--pattern', default=r'^attn\.to_(q|k|v|out\.0)$'); ap.add_argument('--taps', default='19,29,39'); ap.add_argument('--dim', type=int, default=384); ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--w-fm', type=float, default=10.0, help='lora arm: weight of the flow-matching loss (about 0.05) next to the trajectory loss (about 1)'); ap.add_argument('--p-one', type=float, default=0.4)
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-ltraj'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=32); ap.add_argument('--log-every', type=int, default=50)
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train'])]; va = [int(i) for i in sp['val'][:a.nval]]; te = [int(i) for i in (sp['test_id'][:max(4, a.limit)] if a.limit else sp['test_id'])]
    lora = a.arm == 'lora'; rig = H3.Rig(a.model, dev, act_ckpt=lora); lat = H3.lat_loader(a.cache, n, dev); taps = [int(b) for b in a.taps.split(',')]; cap = {}
    def mk(b):
        def pre(mod, args): cap[b] = args[0][0, rig.vs:rig.vs + NL * P]; return None
        return pre
    for b in taps: rig.T.transformer_blocks[b - 1].register_forward_pre_hook(mk(b))
    head = TrajHead(rig.HD, len(taps), a.dim, a.layers).to(dev); groups = [dict(params=list(head.parameters()), lr=a.lr_head)]; mods = {}
    if lora:
        mods = LR.inject(rig.T, a.pattern, a.rank, a.alpha); lp = [p for m in mods.values() for p in (m.A, m.B)]
        for p in lp: p.requires_grad_(True)
        groups.append(dict(params=lp, lr=a.lr))
    params = [p for gr in groups for p in gr['params']]; npar = sum(p.numel() for p in params)
    log('arm %s: train %d, val %d, test %d clips; head %.2f M parameters, LoRA %.2f M (%d layers); taps at blocks %s' % (a.arm, len(tr), len(va), len(te), sum(p.numel() for p in head.parameters()) / 1e6, (npar - sum(p.numel() for p in head.parameters())) / 1e6, len(mods), taps))
    opt = torch.optim.AdamW(groups, weight_decay=0.01); warm = min(100, a.steps // 10); fi = torch.tensor([f - 1 for f in EVF], device=dev)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def fwd(ci, sig, gen, grad):
        """-> predicted displacements (Q, NFV, 2), visibility logits, flow-matching error (scalar)"""
        x0 = lat(ci); eps, na_ = rig.draw(gen); sa = rig.audio_sigma(sig); pv, _ = rig.forward(rig.noised(x0, eps, sig), sa * na_, sig, sa, grad and lora)
        feats = [cap[b] if (grad and lora) else cap[b].detach() for b in taps]; D, vl = head(feats, g['q'][ci], g['qm'][ci], g['hist'][ci])
        return D, vl, (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean()

    def loss_of(ci, sig, gen):
        D, vl, fm = fwd(ci, sig, gen, True); tgt, val, cls, qm = g['d'][ci][:, fi], g['val'][ci][:, fi], g['cls'][ci], g['qm'][ci]
        e = TD.huber(D - tgt); mv = (val & (cls > 0)[:, None]).float(); st = (val & (cls == 0)[:, None]).float()
        L = dict(mov=(e * mv).sum() / mv.sum().clamp(min=1), sta=(e * st).sum() / st.sum().clamp(min=1), fm=fm)
        L['vis'] = nn.functional.binary_cross_entropy_with_logits(vl[qm], val[qm].float()) if bool(qm.any()) else fm * 0.0
        return L['mov'] + 0.3 * L['sta'] + 0.2 * L['vis'] + (a.w_fm * fm if lora else 0.0), {k: float(v) for k, v in L.items()}

    @torch.no_grad()
    def evaluate(idx, sigs, tag):
        head.eval(); o = {}
        for j, sg in enumerate(sigs):
            preds, fms, va_ = [], [], []
            for ci in idx:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); D, vl, fm = fwd(ci, sg, gen, False); preds.append(D); fms.append(float(fm))
                qm = g['qm'][ci]; va_.append(float(((vl[qm] > 0) == g['val'][ci][:, fi][qm]).float().mean()) if bool(qm.any()) else float('nan'))
            it = torch.tensor(idx, device=dev); pred = torch.stack(preds); sc = TD.score(pred, g, it)
            o['%.3f' % sg] = dict(model=sc, fm=float(np.mean(fms)), vis_acc=float(np.nanmean(va_)))
            if j == 0:
                fa = torch.tensor(EVF, device=dev).float()[None, None, :, None]; v0 = -g['hist'][it][:, :, 0] / 4.0; o['zero'] = TD.score(torch.zeros_like(pred), g, it); o['cv'] = TD.score(v0[:, :, None] * fa, g, it)
        head.train(); return o
    brief = lambda o: {k: (round(v['model']['dyn']['ade68_c'], 3), round(v['fm'], 4)) for k, v in o.items() if k not in ('zero', 'cv')}

    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = {}; hist = []; best = (1e9, 0)
    for s in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); u = float(torch.rand((), device=dev, generator=gen)); one = float(torch.rand((), device=dev, generator=gen)) < a.p_one
        sig = 1.0 if one else H3.sig_of_u(min(max(u, 0.02), 0.98), VSHIFT)
        loss, parts = loss_of(ci, sig, gen)
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if (s + 1) % a.log_every == 0: log('step %d %s %.2f s/step peak %.1f GB' % (s + 1, json.dumps({k: round(v / ((s % a.val_every) + 1), 4) for k, v in acc.items()}), (time.time() - t0) / (s + 1), torch.cuda.max_memory_allocated() / 2 ** 30))
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            v = evaluate(va, [1.0, 0.7], 'val'); ne = (s % a.val_every) + 1; rec = dict(step=s + 1, train={k: round(x / ne, 4) for k, x in acc.items()}, val=brief(v), val_zero=round(v['zero']['dyn']['ade68_c'], 3), sec=round(time.time() - t0)); acc = {}
            hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec)); va1 = v['1.000']['model']['dyn']['ade68_c']
            if va1 < best[0]:                                                # model selection on the validation clips at sigma = 1 (prediction from the context alone)
                best = (va1, s + 1); torch.save(dict(head=head.state_dict(), lora=LR.state_of(mods) if lora else None, args=vars(a), step=s + 1), out + '/ckpt.tmp.pt'); os.replace(out + '/ckpt.tmp.pt', out + '/ckpt.pt')
    if best[1] > 0:                                                          # score the selected checkpoint
        ck = torch.load(out + '/ckpt.pt', map_location='cpu', weights_only=True); head.load_state_dict(ck['head'])
        if lora:
            with torch.no_grad():
                for k, m in mods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
    t = evaluate(te, [1.0, 0.9, 0.7, 0.5], 'test'); sub = tr[:: max(1, len(tr) // 73)][:73]; trs = evaluate(sub, [1.0], 'train')
    sc = np.array(scene)[te]; per = {}
    for s_ in sorted(set(sc)): r_ = evaluate([c for c, x in zip(te, sc) if x == s_], [1.0], 'scene'); per[s_] = round(r_['1.000']['model']['dyn']['ade68_c'], 3)
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val=best[0], hist=hist, test=t, train_sub=trs, test_scene_sigma1=per, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1); d1 = t['1.000']['model']['dyn']
    log('RESULT %s test dyn ade68_c at sigma 1 (context only) %.3f | at 0.9 / 0.7 / 0.5: %.3f / %.3f / %.3f | zero %.3f cv %.3f | cos68 %.3f spd68 %.3f | train_sub %.3f | fm at 0.7: %.4f | best step %d' % (
        a.name, d1['ade68_c'], t['0.900']['model']['dyn']['ade68_c'], t['0.700']['model']['dyn']['ade68_c'], t['0.500']['model']['dyn']['ade68_c'], t['zero']['dyn']['ade68_c'], t['cv']['dyn']['ade68_c'],
        d1.get('cos68', float('nan')), d1.get('spd68', float('nan')), trs['1.000']['model']['dyn']['ade68_c'], t['0.700']['fm'], best[1]))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

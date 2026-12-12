#!/usr/bin/env python3
"""dit_align.py -- align the hidden states of H3's VIDEO tokens to INTERACTION EVENTS (user 2026-12-08: "专门去对齐 未来该怎么碰撞 或者怎么
interact 的变量或者信息"; evidence page https://claude.ai/artifact/3CxQidSbLPGGdy2sQYjLoT, section 8, experiment 3).

Why on the video tokens: the in-DiT state rows (dit_state.py) read the state correctly, but the video did not use them (flow-matching error with the
true state = with 'nothing moves'). Here nothing is appended to the sequence: the loss sits on the hidden states the video is generated from
(REPA-style), so the LoRA has to put the event into the stream that produces the pixels.

  model     H3 frozen + LoRA (lora_render.inject: rank r on the attention Linear layers of every block), H3's own flow-matching objective on the
            real clip at a random noise level (exactly lora_render.py's arm 'ctrl': same sigma draw, same seeds), PLUS
  alignment the OUTPUT of blocks --layers (default 36,42; probe_h3.py: the forecast is written into the future tokens at blocks 33-42) on the
            video rows, pooled per body over the tokens the body owns at frame 16 (probe_h3.body_weights; a body without a token: bilinear at its
            centre) (a) on the last context latent and (b) on the mean of the 27 future latents -> LayerNorm each -> linear to 512 -> 2 hidden
            layers -> the targets of --align:
     event  bodies that are STILL in the context (cls 0 static, cls 2 triggered): a hit logit (BCE: will it be set in motion = triggered with an
            onset, i.e. a scored frame <= 68 with > 0.5 token), the onset as a class over the 17 scored frames <= 68 + 'never' (cross-entropy),
            and for struck bodies the displacement 8 frames after the onset (2 numbers, Huber, tokens / 4). Struck bodies weigh --trig-w (5).
     traj   the dense baseline at equal budget: the displacement of every body at the 22 scored frames (Huber; dynamic bodies, + --sta-w x the
            static ones as in dit_state.py). What a trajectory alignment does.
     none   no head, no alignment loss: LoRA + flow matching only (is it the LoRA?).
  loss      FM + --aw x alignment. Steps, lr, seed, clip order and noise are the same for the three arms.
Validation every --val-every steps on the validation clips of --cache: FM error at sigma 0.98 / 0.9 / 0.7 / 0.25 (all tokens, motion tokens, still
tokens) and, at 0.98 and 0.9, the event numbers of probe_h3.waves(): AUC of 'which still body is hit', onset error (frames), share of struck bodies
said to move, share of static bodies said to move (event: from the logits; traj: from the predicted trajectory, peak displacement / first frame
> 0.5 token) + for traj TD.score's ade68_c (dyn / moving / triggered). At the end the same table on the 73 test clips (last weights).
Checkpoints: ckpt.pt = the last validation (as lora_render.py), ckpt_best.pt = the lowest mean validation FM (the same criterion in every arm).
Both are lora_render checkpoints (keys lora / args / step / sigma_star; args['arm'] = 'ctrl'), so sample.py --lora / LPD_LORA samples them unchanged
and eval_gt.py scores the videos; the head is stored under the extra key 'head', which lora_render.load does not read.
Output runs/lpd-align/<name>/{ckpt.pt, ckpt_best.pt, log.jsonl, result.json}. NEVER mix a 24 fps set with a 30 fps one (LPD_SUB / --extra)."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, lora_render as LR
from h3rig import NC, NL, P, NFU, VSHIFT, log
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); GH, GW = TD.GH, TD.GW; TS = 4.0; NLE = sum(1 for f in EVF if f <= TD.TTR)      # 17 scored frames <= 68
F = nn.functional


def body_weights(g, ci, bodies, dev):
    """(B, P): the mean over the tokens a body owns at frame 16; a body without a token: bilinear weights at its centre (copied from probe_h3.py)"""
    tok = g['tok'][ci]; A = torch.zeros(len(bodies), P, device=dev)
    for r, b in enumerate(bodies):
        m = tok == int(b)
        if bool(m.any()): A[r] = m.float() / m.sum()
        else:
            x = float(g['q'][ci, b, 0]) - 0.5; y = float(g['q'][ci, b, 1]) - 0.5; x = min(max(x, 0.0), GW - 1.0); y = min(max(y, 0.0), GH - 1.0)
            x0, y0 = min(int(x), GW - 2), min(int(y), GH - 2); fx, fy = x - x0, y - y0
            for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)): A[r, (y0 + dy) * GW + x0 + dx] += w
    assert bool(((A.sum(1) - 1).abs() < 1e-4).all()); return A


def auc(score, pos):
    """rank AUC (copied from probe_h3.py); None when one class is missing. Ties get arbitrary ranks: only meaningful for continuous scores."""
    pos = pos.bool(); n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0: return None
    r = torch.empty_like(score, dtype=torch.float64); r[score.argsort()] = torch.arange(1, len(score) + 1, dtype=torch.float64, device=score.device)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Feats:
    """the OUTPUT of blocks `layers` (1-based) on the video rows of the current forward, WITH its graph: f[b] (NL P, HD) (as dit_state.StateRows.mk;
    with activation checkpointing the hook sees the checkpointed output, and the recomputation in backward does not call hooks)"""
    def __init__(self, rig, layers):
        self.rig, self.f, self.live = rig, {}, False
        for b in layers: assert 1 <= b <= len(rig.T.transformer_blocks), b; rig.T.transformer_blocks[b - 1].register_forward_hook(self.mk(b))
    def mk(self, b):
        def hook(mod, args, out):
            if self.live:
                h = out[0] if isinstance(out, (tuple, list)) else out; assert h.dim() == 3 and h.shape[1] == self.rig.S, (b, tuple(h.shape)); self.f[b] = h[0, self.rig.vs:self.rig.vs + NL * P]
            return None
        return hook


class Head(nn.Module):
    """per body: 2 x len(layers) pooled hidden states (context, future per layer) -> LayerNorm each -> linear to `do` -> 2 hidden layers -> nout.
    The 5376-wide inputs are normalised and projected down first (dit_state.py: a linear layer straight from 5376 dimensions moved the output by
    about a token per optimiser step); the output layer starts at zero."""
    def __init__(self, hd, nin, nout, do=512):
        super().__init__(); self.ln = nn.ModuleList([nn.LayerNorm(hd) for _ in range(nin)]); self.dn = nn.Linear(nin * hd, do)
        self.mid = nn.Sequential(nn.LayerNorm(do), nn.Linear(do, do), nn.GELU(), nn.Linear(do, do), nn.GELU()); self.out = nn.Linear(do, nout); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, xs): assert len(xs) == len(self.ln); return self.out(self.mid(self.dn(torch.cat([ln(x) for ln, x in zip(self.ln, xs)], -1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--align', required=True, choices=['event', 'traj', 'none']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--layers', default='36,42', help='blocks (1-based) whose OUTPUT on the video rows is aligned'); ap.add_argument('--aw', type=float, default=0.5, help='weight of the alignment loss'); ap.add_argument('--trig-w', type=float, default=5.0, help='event: weight of a struck body (1 for a body that stays)')
    ap.add_argument('--sta-w', type=float, default=0.3, help='traj: weight of the static bodies (dit_state.py uses 0.3)')
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-head', type=float, default=1e-4); ap.add_argument('--wd', type=float, default=0.0); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--pattern', default=r'^attn\.to_(q|k|v|out\.0)$', help='regex on the dotted names of the Linear layers inside a transformer block (lora_render.inject)')
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-align'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--extra', default='', help='another cache dir of simulator clips (gt.npz + lat_full.npy): ALL its own-camera clips are added to the TRAINING set; validation and test stay those of --cache (as dit_state.py --extra)')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=32); ap.add_argument('--log-every', type=int, default=50)
    a = ap.parse_args(); a.arm, a.sample_steps, a.s_lo = 'ctrl', 30, 0.7      # what lora_render.load / sample.py read from a LoRA checkpoint: this is a 'ctrl' LoRA (no preview, nothing anchored)
    dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time(); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); layers = [int(b) for b in a.layers.split(',')]
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train'])]; va = [int(i) for i in sp['val'][:a.nval]]; te = [int(i) for i in (sp['test_id'][:max(4, a.limit)] if a.limit else sp['test_id'])]; assert tr and va and te
    tr0 = list(tr); lat = H3.lat_loader(a.cache, n, dev)
    if a.extra:                                                              # as dit_state.py --extra
        from train_obj import merge
        g2, st2, sc2, _ = TD.load_gt(a.extra, dev); assert sorted(set(sc2)) == sorted(set(scene)), 'the scene index (grp) of the two sets must agree'
        tm = lambda d_: (lambda z_: str(z_['time_mode']) if 'time_mode' in z_.files else 'near24')(np.load(d_ + '/gt.npz'))
        assert tm(a.cache) == tm(a.extra), 'the two sets use different frame mappings (%s: %s, %s: %s): never mix a 24 fps set with a native 30 fps one' % (a.cache, tm(a.cache), a.extra, tm(a.extra))
        assert not set(st2) & set(stems), 'the extra set repeats clips of --cache'; rk2 = g2['rank'].cpu().numpy() if 'rank' in g2 else np.zeros(len(st2), np.int64)
        ex = [n + int(i) for i in np.nonzero(rk2 <= 0)[0]]; ex = ex[:a.limit] if a.limit else ex; lat1, lat2 = lat, H3.lat_loader(a.extra, len(st2), dev); lat = lambda ci: lat1(ci) if int(ci) < n else lat2(int(ci) - n)
        g = merge(g, g2); tr = tr + ex; assert g['qm'].shape[0] == n + len(st2); log('extra set %s (%s): %d clips, %d added to training; training clips now %d (of --cache: %d)' % (a.extra, tm(a.extra), len(st2), len(ex), len(tr), len(tr0)))
    rig = H3.Rig(a.model, dev, act_ckpt=True); ss = LR.sigma_star(a.s_lo, a.sample_steps); ft = Feats(rig, layers) if a.align != 'none' else None
    mods = LR.inject(rig.T, a.pattern, a.rank, a.alpha); lp = [p for m in mods.values() for p in (m.A, m.B)]
    for p in lp: p.requires_grad_(True)
    nout = dict(event=NLE + 4, traj=2 * NFV, none=0)[a.align]; head = Head(rig.HD, 2 * len(layers), nout).to(dev) if a.align != 'none' else None
    groups = [dict(params=lp, lr=a.lr, weight_decay=a.wd)] + ([dict(params=list(head.parameters()), lr=a.lr_head, weight_decay=0.01)] if head is not None else [])
    params = [p for gr in groups for p in gr['params']]; npar = sum(p.numel() for p in params); fi = torch.tensor([f - 1 for f in EVF], device=dev); le68 = torch.tensor([f <= TD.TTR for f in EVF], device=dev)
    opt = torch.optim.AdamW(groups); warm = min(100, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))
    import motw as MW
    motc, labc, wtc = {}, {}, {}
    def mot(ci):
        if ci not in motc: motc[ci] = MW.motion_tokens(g, ci).to(dev).float()
        return motc[ci]

    def lab(ci):
        """the bodies of clip ci (those in the frame at frame 16): ix (M,), cls (0 static / 1 moving / 2 triggered), d (M, NFV, 2) displacement at the
        scored frames (last valid value held), val (M, NFV); hit (struck: triggered with an onset), on (onset index among the scored frames <= 68,
        NLE = none), onc (onset class: on for struck bodies, NLE = 'never' otherwise), vec (M, 2) displacement 8 frames after the onset, vok"""
        if ci not in labc:
            ix = g['qm'][ci].nonzero()[:, 0]; cls = g['cls'][ci][ix]; d = TD.held_d(g, ci)[ix][:, fi]; val = g['val'][ci][ix][:, fi]; mv = (d.norm(dim=-1) > 0.5) & val & le68[None]; has = mv.any(1)
            on = torch.where(has, mv.float().argmax(1), torch.full_like(cls, NLE)); hit = (cls == 2) & has; onc = torch.where(hit, on, torch.full_like(on, NLE)); k = (on + 2).clamp(max=NFV - 1); ar = torch.arange(len(ix), device=dev)
            labc[ci] = dict(ix=ix, cls=cls, d=d, val=val, hit=hit, on=on, onc=onc, vec=d[ar, k], vok=hit & val[ar, k])
        return labc[ci]

    def wts(ci):
        if ci not in wtc: wtc[ci] = body_weights(g, ci, lab(ci)['ix'].tolist(), dev)
        return wtc[ci]

    def fwd(ci, sig, gen, grad):
        """one forward of clip ci at future noise sig -> the flow-matching error per future token (NFU P,), the head's output per body (M, nout) or None"""
        x0 = lat(ci); eps, na_ = rig.draw(gen); sa = rig.audio_sigma(sig); o = None
        if ft is not None: ft.f = {}; ft.live = True
        try: pv, _ = rig.forward(rig.noised(x0, eps, sig), sa * na_, sig, sa, grad)
        finally:
            if ft is not None: ft.live = False
        fe = (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1)
        if head is not None and len(lab(ci)['ix']) > 0:
            A = wts(ci); xs = []
            with torch.set_grad_enabled(grad):
                for b in layers: hv = ft.f[b].float().view(NL, P, -1); xs += [A @ hv[NC - 1], A @ hv[NC:].mean(0)]
                o = head(xs)
        if ft is not None: ft.f = {}
        return fe, o

    def align_loss(o, lb):
        if a.align == 'event':
            st = lb['cls'] != 1
            if not bool(st.any()): return o.sum() * 0.0, {}
            w = (1.0 + (a.trig_w - 1.0) * lb['hit'].float())[st]; w = w / w.sum()
            L = dict(hit=(F.binary_cross_entropy_with_logits(o[st, 0], lb['hit'][st].float(), reduction='none') * w).sum(), onset=(F.cross_entropy(o[st, 1:NLE + 2], lb['onc'][st], reduction='none') * w).sum()); tot = L['hit'] + L['onset']
            if bool(lb['vok'].any()): L['vec'] = TD.huber(o[lb['vok'], NLE + 2:] * TS - lb['vec'][lb['vok']]).mean(); tot = tot + L['vec']
            return tot, L
        D = o.view(-1, NFV, 2) * TS; e = TD.huber(D - lb['d']); mv = (lb['val'] & (lb['cls'] > 0)[:, None]).float(); st = (lb['val'] & (lb['cls'] == 0)[:, None]).float()
        L = dict(mov=(e * mv).sum() / mv.sum().clamp(min=1), sta=(e * st).sum() / st.sum().clamp(min=1)); return L['mov'] + a.sta_w * L['sta'], L

    def metrics(rec, idx):
        """rec: [(clip, head output)] of one noise level, pooled over the bodies of the clips (the definitions of probe_h3.waves())"""
        cat = lambda k: torch.cat([lab(ci)[k] for ci, _ in rec]); cls, hit, on, val = cat('cls'), cat('hit'), cat('on'), cat('val'); st = cls != 1; o = torch.cat([x for _, x in rec]).float(); m = {}
        if a.align == 'event': score = o[:, 0]; pon = o[:, 1:NLE + 2].argmax(1); said = score > 0
        else:
            D = o.view(-1, NFV, 2) * TS; pn = D.norm(dim=-1); v68 = val & le68[None]; score = (pn * v68.float()).amax(1); pv = (pn > 0.5) & v68; said = pv.any(1); pon = torch.where(said, pv.float().argmax(1), torch.full_like(on, NLE))
            Pd = torch.zeros(len(idx), g['qm'].shape[1], NFV, 2, device=dev)
            for ci, x in rec: Pd[idx.index(ci), lab(ci)['ix']] = x.float().view(-1, NFV, 2) * TS
            s = TD.score(Pd, g, torch.tensor(idx, device=dev)); z = TD.score(torch.zeros_like(Pd), g, torch.tensor(idx, device=dev))
            for k in ('dyn', 'moving', 'triggered'): m['ade68_c_' + k] = s[k]['ade68_c']; m['zero_' + k] = z[k]['ade68_c']
        m['hit_auc'] = auc(score[st].double(), hit[st]); m['n_still'] = int(st.sum()); m['n_hit'] = int(hit.sum())
        if bool(hit.any()): m['onset_err_fr'] = float((pon[hit] - on[hit]).abs().float().mean() * 4.0); m['onset_pred_share'] = float(said[hit].float().mean())
        if bool((cls == 0).any()): m['false_move_share'] = float(said[cls == 0].float().mean())
        return m

    VS = [0.98, 0.9, 0.7, 0.25]
    @torch.no_grad()
    def validate(idx, with_metrics=True):
        if head is not None: head.eval()
        o = {}; mean = lambda v: round(float(np.mean(v)), 5) if v else None
        for j, sg in enumerate(VS):
            ls, lm, lq, rec = [], [], [], []
            for ci in idx:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); fe, x = fwd(ci, sg, gen, False); mt = mot(ci); ls.append(float(fe.mean()))
                if bool(mt.any()): lm.append(float((fe * mt).sum() / mt.sum()))
                if bool((mt < 1).any()): lq.append(float((fe * (1 - mt)).sum() / (1 - mt).sum()))
                if x is not None: rec.append((ci, x))
            r = dict(fm=mean(ls), mot=mean(lm), still=mean(lq))
            if rec and j < 2 and with_metrics: r.update(metrics(rec, idx))
            o['%.3f' % sg] = r
        if head is not None: head.train()
        return o

    def save(path, step):
        ck = dict(lora=LR.state_of(mods), args=vars(a), step=step, sigma_star=ss)
        if head is not None: ck['head'] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        torch.save(ck, path + '.tmp'); os.replace(path + '.tmp', path)

    log('align %s: train %d, val %d, test %d clips; LoRA %d layers rank %d (%.2f M), head %.2f M (outputs %d) on the output of blocks %s; aw %.2f trig_w %.1f' % (a.align, len(tr), len(va), len(te), len(mods), a.rank, sum(p.numel() for p in lp) / 1e6,
        (npar - sum(p.numel() for p in lp)) / 1e6, nout, layers, a.aw, a.trig_w))
    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = {}; nacc = 0; best = (1e9, 0)
    v0 = validate(va, False); log('val before training (= the frozen H3):', json.dumps(v0)); hist = [dict(step=0, val=v0)]
    for s in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); u = float(torch.rand((), device=dev, generator=gen)); sig = H3.sig_of_u(min(max(u, 0.02), 0.98), VSHIFT)       # lora_render.py, arm ctrl
        fe, o = fwd(ci, sig, gen, True); fm = fe.mean(); parts = dict(fm=float(fm)); loss = fm
        if o is not None:
            la, L = align_loss(o, lab(ci)); loss = loss + a.aw * la; parts['align'] = float(la); parts.update({k: float(v) for k, v in L.items()})
        if not torch.isfinite(loss): log('non-finite loss at step', s, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); nacc += 1
        for k, v in parts.items(): acc.setdefault(k, []).append(v)
        if (s + 1) % a.log_every == 0: log('step %d %s %.2f s/step peak %.1f GB' % (s + 1, json.dumps({k: round(float(np.mean(v[-a.log_every:])), 5) for k, v in acc.items()}), (time.time() - t0) / (s + 1), torch.cuda.max_memory_allocated() / 2 ** 30))
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            v = validate(va); vfm = float(np.mean([v[k]['fm'] for k in v])); rec = dict(step=s + 1, train={k: round(float(np.mean(x)), 5) for k, x in acc.items()}, val=v, val_fm=round(vfm, 5), sec=round(time.time() - t0)); acc = {}
            hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec)); save(out + '/ckpt.pt', s + 1)
            if vfm < best[0]: best = (vfm, s + 1); save(out + '/ckpt_best.pt', s + 1)
    t = validate(te)                                                         # the last weights on the held-out clips
    res = dict(name=a.name, args=vars(a), params=npar, layers=len(mods), sigma_star=ss, best_step=best[1], best_val_fm=best[0], hist=hist, test=t, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    for k in ('0.980', '0.900'): log('RESULT %s test sigma %s: %s' % (a.name, k, json.dumps(t[k])))
    log('RESULT %s val fm (mean of %s) %.5f -> %.5f; best step %d' % (a.name, VS, float(np.mean([v0[k]['fm'] for k in v0])), hist[-1].get('val_fm', float('nan')), best[1]))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

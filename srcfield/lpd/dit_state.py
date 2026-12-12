#!/usr/bin/env python3
"""dit_state.py -- the state INSIDE the DiT (user 2026-12-07: "我不觉得你是在外面加一个小模块就能实现什么事情，你得去改 dit 的结构才行").

Until now the state lived outside H3: a small model on cached features (train_obj.py), a preview pushed into H3 (transport.py), a head
reading hidden states (lora_traj.py). Here it is a fourth kind of token in H3's own sequence, next to text, audio and video:

  rows      one STATE TOKEN per rigid body, appended to the sequence. Position = the body's COM at the last context frame on the video
            token grid (same rotary coordinates as the video tokens: the last context latent's time, sub-token h / w), so attention ties it
            to the pixels it is about. Timestep = its own noise level s (independent of the video's sigma).
  content   in  : linear([noised future trajectory (22 frames x 2, tokens / 4), observed context motion, COM]) + a learned type vector
            out : the last block's output on the state rows -> LayerNorm -> linear -> the CLEAN trajectory (x0 prediction) and a
                  'still in the picture' logit per frame
  blocks    the 50 H3 blocks process video and state rows together: state tokens attend to the video (and to each other: interactions),
            video tokens attend to the state. LoRA (rank r) on the attention of every block lets H3 learn to use the new rows.
  training  one clip per step; video sigma and state s drawn independently (corners included: s = 1 the state is pure noise = it must be
            inferred; s = 0 the true state is given = the video must follow it; sigma = 1 the future video is pure noise = prediction from
            the context). Loss = trajectory terms (Huber, moving + 0.3 static, + 0.2 BCE visibility) + w_fm x H3's flow-matching loss.
  arms      lora   : LoRA + the new in / out layers
            frozen : H3 frozen, only the new layers (what failed before with extra rows in a frozen H3: the control for 'does LoRA matter')
Scores on the 73 held-out clips:
  ade68_c at (sigma, s = 1): the trajectory predicted in ONE forward from a pure-noise state. sigma = 1 is prediction from the 17 context
           frames alone, comparable with train_obj.py (1.97 with these 521 training clips) and lora_traj.py.
  listens  the video flow-matching error at sigma = 0.9 with the TRUE state in the rows (s = 0) against a pure-noise state (s = 1) and
           against the true state x 0 (bodies told to stay): does the video denoiser use the state tokens?
Reuses the row mechanics of render_if.SeqRows (positions, tags, per-row timesteps, a pre-hook on block 0 that writes the rows).
Output runs/lpd-dstate/<name>/{ckpt.pt, log.jsonl, result.json}.
--export (2026-12-07 14:20): no training; the checkpoint's prediction on the test clips (video sigma 1, pure-noise state, one forward, the
seeds of the test score) -> runs/lpd-dstate/<name>/pred_test.npz {clips, stems, frames, D (clips, bodies, frames, 2) in tokens}: the state
read INSIDE H3, for sample.py --state-file (Extract inside the DiT -> Render).
--move-head w / --size-in (2026-12-07 15:40, after the first all-inside videos: the 3000-step state moved 41 STATIC bodies of the test set, e.g. a
whole ramp with the objects on it, and the bridge Render dragged them): --move-head adds one logit per body, 'this body moves more than 2 tokens
at some future frame' (BCE, weight w), exported as `move` and used by sample.py --state-gate move in place of the displacement threshold;
--size-in gives each row the size of its body (sqrt of the share of the tokens it owns at frame 16; the external model pools the features of
exactly these tokens, the row only sat at the COM)."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, lora_render as LR
from h3rig import NC, NL, P, NFU, VSHIFT, CTX_T, log
DW = H3.DW; EVF = TD.EVF; NFV = len(EVF); GH, GW = TD.GH, TD.GW; TS = 4.0


class StateRows(nn.Module):
    """the state tokens of one clip inside H3's sequence"""
    def __init__(self, rig, read=None, move=False, size=False):
        super().__init__(); self.rig = [rig]; self.size = size; hd = rig.HD; nb_ = len(rig.T.transformer_blocks); self.read = [nb_] if not read else sorted(int(b) for b in read); self.nb = nb_; assert self.read[-1] <= nb_ and self.read[0] >= 1, self.read      # the last block need not be read (probe_h3.py 2026-12-07: the physics is clearest after blocks 33-42, the last ones lose it)
        self.inp = nn.Linear(2 * NFV + 8 + 2 + int(size), hd); self.typ = nn.Parameter(torch.zeros(hd)); nn.init.normal_(self.inp.weight, std=0.02); nn.init.zeros_(self.inp.bias)
        # read-out: the 5376-wide row is first projected down and normalised; a linear layer straight from 5376 dimensions moved the output by ~1 token per
        # optimiser step (seen 2026-12-07: the error on static bodies ROSE to 1.2 token in the first 150 steps)
        do = 384; self.on = nn.ModuleList([nn.LayerNorm(hd) for _ in self.read]); self.dn = nn.Linear(hd * len(self.read), do); self.mids = {}        # --read-blocks: the rows after each of these blocks (1-based), concatenated
        self.mid = nn.Sequential(nn.LayerNorm(do), nn.Linear(do, do), nn.GELU(), nn.Linear(do, do), nn.GELU())
        self.out = nn.Linear(do, 2 * NFV); self.vis = nn.Linear(do, NFV); self.mov = nn.Linear(do, 1) if move else None; self.mlog = None; nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        vp = rig.lay['position_ids'][rig.vs:rig.vs + NL * P].double().view(NL, GH, GW, 3)
        assert bool((vp[..., 0] == vp[:, :1, :1, 0]).all()) and bool((vp[..., 1] == vp[:1, :, :1, 1]).all()) and bool((vp[..., 2] == vp[:1, :1, :, 2]).all()), 'video position ids are not (t per latent, h per row, w per column)'
        hh, ww, tt = vp[0, :, 0, 1], vp[0, 0, :, 2], vp[:, 0, 0, 0]; self.uh = float((hh[-1] - hh[0]) / (GH - 1)); self.uw = float((ww[-1] - ww[0]) / (GW - 1))
        self.h0, self.w0, self.t0 = float(hh[0]), float(ww[0]), float(tt[NC - 1]); self.vtag = int(rig.lay['token_tags'][rig.vs]); self.cur = None; self.last = None; self.live = False
        rig.T.transformer_blocks[0].register_forward_pre_hook(self.pre0); rig.T.transformer_blocks[-1].register_forward_hook(self.post)
        for b in self.read:
            if b != nb_: rig.T.transformer_blocks[b - 1].register_forward_hook(self.mk(b))

    def pre0(self, mod, args):
        if not self.live: return None
        h = args[0]; S = self.rig[0].S; c = self.cur; assert h.shape[1] == S + c.shape[0], (h.shape, S, c.shape)
        return (torch.cat([h[:, :S], c[None].to(h.dtype)], 1),) + tuple(args[1:])

    def mk(self, b):
        def hook(mod, args, out):
            if self.live: h = out[0] if isinstance(out, (tuple, list)) else out; self.mids[b] = h[0, self.rig[0].S:]
            return None
        return hook

    def post(self, mod, args, out):
        if self.live: h = out[0] if isinstance(out, (tuple, list)) else out; self.last = h[0, self.rig[0].S:]
        return None

    def forward(self, video, audio, sig_v, sig_a, xs, s, q, hist, grad, sz=None):
        """Rig.forward with M state rows. xs (M, NFV, 2) the noised trajectory (tokens / TS) at state noise s; q (M, 2), hist (M, 4, 2).
        -> video output (NL P, 96), predicted clean trajectory (M, NFV, 2) tokens, visibility logits (M, NFV)"""
        rig = self.rig[0]; dev = rig.dev; M = xs.shape[0]; assert M > 0
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((rig.S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        rt = torch.cat([rt, torch.full((M,), 1.0 - float(s))]); ts, tix = torch.unique(rt, sorted=True, return_inverse=True)
        pos = torch.stack([torch.full((M,), self.t0, dtype=torch.float64, device=dev), self.h0 + (q[:, 1].double() - 0.5) * self.uh, self.w0 + (q[:, 0].double() - 0.5) * self.uw], -1)
        lay = dict(rig.lay); lay['position_ids'] = torch.cat([rig.lay['position_ids'], pos.to(rig.lay['position_ids'].dtype)], 0)
        lay['token_tags'] = torch.cat([rig.lay['token_tags'], torch.full((M,), self.vtag, dtype=torch.long, device=dev)], 0)
        with torch.set_grad_enabled(grad):
            assert (sz is not None) == self.size, 'body sizes are given exactly when the rows were built with size=True'
            self.cur = self.inp(torch.cat([xs.flatten(1).float(), hist.flatten(1).float() / 2.0, q.float() / torch.tensor([GW, GH], device=dev)] + ([sz.float()[:, None]] if self.size else []), -1)) + self.typ; self.live = True
            try:
                o = rig.T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=rig.prm, timestep=ts.to(dev), timestep_indices=tix.to(dev), return_dict=False, **lay)
            finally: self.live = False
            hs = [self.last if b == self.nb else self.mids[b] for b in self.read]; h = self.mid(self.dn(torch.cat([ln(x.float()) for ln, x in zip(self.on, hs)], -1))); self.mids = {}; self.feats = hs; D = self.out(h).view(M, NFV, 2) * TS; vl = self.vis(h); self.mlog = self.mov(h)[:, 0] if self.mov is not None else None
        return o[0][0].float(), D, vl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['lora', 'frozen']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-new', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--pattern', default=r'^attn\.to_(q|k|v|out\.0)$'); ap.add_argument('--w-fm', type=float, default=10.0); ap.add_argument('--read-blocks', default='', help='blocks (1-based, the last one included) after which the state rows are read, e.g. 20,30,40,50; default: the last block only'); ap.add_argument('--w-mot', type=float, default=0.0, help='flow-matching weight 1 + w_mot on the motion tokens (motw.py)'); ap.add_argument('--p-one', type=float, default=0.4, help='share of steps with video sigma = 1')
    ap.add_argument('--distill', type=float, default=0.0, help='teacher - student across video noise: on steps with video sigma >= 0.9 the same clip, the same state rows are run again without gradient with the future almost visible (sigma 0.1-0.4) and the rows after every read block are pulled to the teacher (1 - cosine), weight w')
    ap.add_argument('--p-s1', type=float, default=0.5, help='share of steps with a pure-noise state (s = 1)'); ap.add_argument('--p-s0', type=float, default=0.15, help='share of steps with the true state given (s = 0)')
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-dstate'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--ntrain', type=int, default=0, help='train on the first N training clips only (overfit check); validation and test unchanged'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=32); ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--move-head', type=float, default=0.0, help='weight of the move / stay logit per body (target: the true displacement exceeds 2 tokens at some valid future frame); 0 = no such output'); ap.add_argument('--size-in', action='store_true', help='each state row is also given the size of its body: sqrt(tokens owned at frame 16 / 252)')
    ap.add_argument('--extra', default='', help='another cache dir of simulator clips (gt.npz + lat_full.npy), ALL its own-camera clips added to the TRAINING set; validation, test and the train_sub score stay those of --cache (as train_obj.py --extra)')
    ap.add_argument('--export', action='store_true', help='no training: write the prediction of runs/lpd-dstate/<name>/ckpt.pt on the test clips to pred_test.npz (structure options are taken from the checkpoint)')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    if a.export:                                                             # the structure of the checkpoint, not of the command line
        ck0 = torch.load('%s/%s/ckpt.pt' % (a.out, a.name), map_location='cpu', weights_only=True); ca = ck0['args']; assert ca['arm'] == a.arm and ca['cache'] == a.cache and not a.limit, (ca['arm'], ca['cache'], a.cache)
        a.read_blocks, a.rank, a.alpha, a.pattern, a.move_head, a.size_in = ca.get('read_blocks', ''), ca['rank'], ca['alpha'], ca['pattern'], ca.get('move_head', 0.0), ca.get('size_in', False)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json') and not a.export: log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g); has = g['qm'].any(1).cpu().numpy()
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train']) if has[i]]; tr = tr[:a.ntrain] if a.ntrain else tr; va = [int(i) for i in sp['val'][:a.nval] if has[i]]; te = [int(i) for i in (sp['test_id'][:max(4, a.limit)] if a.limit else sp['test_id'])]
    tr0 = list(tr); lat = H3.lat_loader(a.cache, n, dev)                      # tr0: the training clips of --cache (the train scores are taken on them, with or without --extra)
    if a.extra and not a.export:
        from train_obj import merge
        assert not a.ntrain, '--extra with --ntrain makes no sense'; g2, st2, sc2, _ = TD.load_gt(a.extra, dev); assert sorted(set(sc2)) == sorted(set(scene)), 'the scene index (grp) of the two sets must agree'
        tm = lambda d_: (lambda z_: str(z_['time_mode']) if 'time_mode' in z_.files else 'near24')(np.load(d_ + '/gt.npz'))
        assert tm(a.cache) == tm(a.extra), 'the two sets use different frame mappings (%s: %s, %s: %s): never mix a 24 fps set with a native 30 fps one' % (a.cache, tm(a.cache), a.extra, tm(a.extra))
        assert not set(st2) & set(stems), 'the extra set repeats clips of --cache'; rk2 = g2['rank'].cpu().numpy() if 'rank' in g2 else np.zeros(len(st2), np.int64); h2 = g2['qm'].any(1).cpu().numpy()
        ex = [n + int(i) for i in np.nonzero(rk2 <= 0)[0] if h2[i]]; ex = ex[:a.limit] if a.limit else ex; lat1, lat2 = lat, H3.lat_loader(a.extra, len(st2), dev); lat = lambda ci: lat1(ci) if int(ci) < n else lat2(int(ci) - n)
        g = merge(g, g2); tr = tr + ex; assert g['qm'].shape[0] == n + len(st2); log('extra set %s (%s): %d clips, %d added to training; training clips now %d (of --cache: %d); bodies per clip up to %d' % (a.extra, tm(a.extra), len(st2), len(ex), len(tr), len(tr0), g['qm'].shape[1]))
    lora = a.arm == 'lora'; rig = H3.Rig(a.model, dev, act_ckpt=True); rows = StateRows(rig, [int(b) for b in a.read_blocks.split(',')] if a.read_blocks else None, a.move_head > 0, a.size_in).to(dev)
    bsz = torch.zeros(g['qm'].shape[0], g['qm'].shape[1], device=dev).scatter_add_(1, g['tok'].clamp(min=0), (g['tok'] >= 0).float()).div(P).sqrt() if a.size_in else None      # (n, Q): sqrt of the share of the 252 tokens a body owns at frame 16
    mvt = ((g['d'].norm(dim=-1) * g['val']).amax(-1) > 2.0) & g['qm']                                                                    # (n, Q): the body truly moves more than 2 tokens (the threshold of sample.py --state-thr)
    groups = [dict(params=list(rows.parameters()), lr=a.lr_new)]; mods = {}
    if lora:
        mods = LR.inject(rig.T, a.pattern, a.rank, a.alpha); lp = [p for m in mods.values() for p in (m.A, m.B)]
        for p in lp: p.requires_grad_(True)
        groups.append(dict(params=lp, lr=a.lr))
    params = [p for gr in groups for p in gr['params']]; npar = sum(p.numel() for p in params); fi = torch.tensor([f - 1 for f in EVF], device=dev)
    log('arm %s: train %d, val %d, test %d clips (test clips without a body: %d); new layers %.2f M, LoRA %.2f M (%d layers)' % (a.arm, len(tr), len(va), len(te), sum(1 for c in te if not has[c]),
        sum(p.numel() for p in rows.parameters()) / 1e6, (npar - sum(p.numel() for p in rows.parameters())) / 1e6, len(mods)))
    opt = torch.optim.AdamW(groups, weight_decay=0.01); warm = min(100, a.steps // 10)
    import motw as MW
    motc = {}
    def mot(ci):
        if ci not in motc: motc[ci] = MW.motion_tokens(g, ci).to(dev).float()
        return motc[ci]
    log('motion tokens: %.4f of the future tokens on the validation clips; w_mot %.1f' % (float(np.mean([float(mot(c).mean()) for c in va])), a.w_mot))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    stash = {}

    def fwd(ci, sig, s, gen, grad, scale=1.0, xs_in=None):
        """one forward of clip ci: video at sigma, state rows at s (their clean value = the true trajectory x scale)
        -> predicted trajectory (Q, NFV, 2) on all bodies (0 for invalid ones), visibility logits (Q, NFV) or None, flow-matching error per future token (NFU P,)"""
        x0 = lat(ci); eps, na_ = rig.draw(gen); sa = rig.audio_sigma(sig); qm = g['qm'][ci]; ix = qm.nonzero()[:, 0]; Q = qm.shape[0]
        fm_t = (x0 - eps)[NC * P:]; D = torch.zeros(Q, NFV, 2, device=dev); vl = None; stash['ml'] = None
        if len(ix) == 0:
            pv, _ = rig.forward(rig.noised(x0, eps, sig), sa * na_, sig, sa, grad and lora)
        else:
            c0 = g['d'][ci][ix][:, fi] / TS * scale; es = torch.randn(c0.shape, device=dev, generator=gen); xs = (1.0 - s) * c0 + s * es
            if xs_in is not None: assert xs_in.shape == xs.shape; xs = xs_in                 # the teacher pass: the same noised state as the student
            stash['xs'] = xs
            pv, Dm, vm = rows(rig.noised(x0, eps, sig), sa * na_, sig, sa, xs, s, g['q'][ci][ix], g['hist'][ci][ix], grad, bsz[ci][ix] if a.size_in else None)
            if rows.mlog is not None: stash['ml'] = torch.full((Q,), -20.0, device=dev).index_copy(0, ix, rows.mlog.float())      # bodies that are not there: 'stays'
            D = D.index_copy(0, ix, Dm); vl = torch.zeros(Q, NFV, device=dev).index_copy(0, ix, vm)
        return D, vl, (pv[NC * P:] - fm_t).square().mean(-1)

    def loss_of(ci, sig, s, gen):
        D, vl, fe = fwd(ci, sig, s, gen, True); tgt, val, cls, qm = g['d'][ci][:, fi], g['val'][ci][:, fi], g['cls'][ci], g['qm'][ci]; fm = fe.mean()
        if a.w_mot > 0: w = 1.0 + a.w_mot * mot(ci); fmw = (fe * w).sum() / w.sum()
        else: fmw = fm
        e = TD.huber(D - tgt); mv = (val & (cls > 0)[:, None]).float(); st = (val & (cls == 0)[:, None]).float()
        L = dict(mov=(e * mv).sum() / mv.sum().clamp(min=1), sta=(e * st).sum() / st.sum().clamp(min=1), fm=fm, vis=nn.functional.binary_cross_entropy_with_logits(vl[qm], val[qm].float()))
        tot = L['mov'] + 0.3 * L['sta'] + 0.2 * L['vis'] + a.w_fm * fmw
        if a.move_head > 0 and stash['ml'] is not None: L['mvh'] = nn.functional.binary_cross_entropy_with_logits(stash['ml'][qm], mvt[ci][qm].float()); tot = tot + a.move_head * L['mvh']
        if a.distill > 0 and sig >= 0.9 and bool(qm.any()):                                  # teacher: the same rows with the future almost visible, no gradient
            fs = rows.feats; sg_t = 0.1 + 0.3 * float(torch.rand((), device=dev, generator=gen))
            with torch.no_grad(): fwd(ci, sg_t, s, gen, False, xs_in=stash['xs']); ft = rows.feats
            L['dis'] = torch.stack([(1.0 - nn.functional.cosine_similarity(x.float(), y.float().detach(), dim=-1)).mean() for x, y in zip(fs, ft)]).mean(); tot = tot + a.distill * L['dis']
        return tot, {k: float(v) for k, v in L.items()}

    @torch.no_grad()
    def evaluate(idx, sigs, listens=False):
        rows.eval(); o = {}
        for j, sg in enumerate(sigs):
            preds, fms = [], []
            for ci in idx:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); D, _, fe = fwd(ci, sg, 1.0, gen, False); preds.append(D); fms.append(float(fe.mean()))
            it = torch.tensor(idx, device=dev); pred = torch.stack(preds); o['%.3f' % sg] = dict(model=TD.score(pred, g, it), fm=float(np.mean(fms)))
            if j == 0:
                fa = torch.tensor(EVF, device=dev).float()[None, None, :, None]; v0 = -g['hist'][it][:, :, 0] / 4.0; o['zero'] = TD.score(torch.zeros_like(pred), g, it); o['cv'] = TD.score(v0[:, :, None] * fa, g, it)
        if listens:                                                          # the same video noise, three states in the rows: pure noise / the truth / 'nothing moves'
            dyn = [ci for ci in idx if bool(((g['cls'][ci] > 0) & g['qm'][ci]).any())]; f = {k: [] for k in ('noise', 'true', 'still')}; fq = {k: [] for k in f}      # fq: on the motion tokens only
            for ci in dyn:
                for k, (s_, sc_) in dict(noise=(1.0, 1.0), true=(0.0, 1.0), still=(0.0, 0.0)).items():
                    gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, 7)); fe = fwd(ci, 0.9, s_, gen, False, sc_)[2]; f[k].append(float(fe.mean())); mt = mot(ci)
                    if bool(mt.any()): fq[k].append(float((fe * mt).sum() / mt.sum()))
            mq = lambda v: float(np.mean(v)) if v else None
            o['listens'] = dict(sigma=0.9, clips=len(dyn), fm_state_noise=float(np.mean(f['noise'])), fm_state_true=float(np.mean(f['true'])), fm_state_still=float(np.mean(f['still'])),
                                mot_clips=len(fq['true']), mot_state_noise=mq(fq['noise']), mot_state_true=mq(fq['true']), mot_state_still=mq(fq['still']))
        rows.train(); return o
    if a.export:                                                             # the state read inside H3 on the test clips, as a file for sample.py --state-file
        rows.load_state_dict(ck0['rows'])
        if lora:
            assert set(ck0['lora']) == set(mods), 'the LoRA layers of the checkpoint differ'
            with torch.no_grad():
                for k, m in mods.items(): m.A.copy_(ck0['lora'][k]['A']); m.B.copy_(ck0['lora'][k]['B'])
        rows.eval(); preds = []; mls = []
        with torch.no_grad():
            for ci in te:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, 0)); D = fwd(ci, 1.0, 1.0, gen, False)[0]; assert D.shape == (g['qm'].shape[1], NFV, 2) and bool(torch.isfinite(D).all()), D.shape; preds.append(D)
                if a.move_head > 0: mls.append(torch.sigmoid(stash['ml']) if stash['ml'] is not None else torch.zeros(g['qm'].shape[1], device=dev))
        it = torch.tensor(te, device=dev); pred = torch.stack(preds); extra = {}
        if a.move_head > 0:
            mp = torch.stack(mls); gt_ = mvt[it]; pm_ = (mp > 0.5) & g['qm'][it]; st_ = g['qm'][it] & (g['cls'][it] == 0); extra['move'] = mp.float().cpu().numpy()
            log('move head on the test clips: says move %d, truly move %d, both %d; STATIC bodies it moves %d of %d (displacement rule > 2 tokens: %d)' % (int(pm_.sum()), int(gt_.sum()), int((pm_ & gt_).sum()), int((pm_ & st_).sum()), int(st_.sum()), int(((pred.norm(dim=-1).amax(-1) > 2.0) & st_).sum())))
        sc = float(TD.score(pred, g, it)['dyn']['ade68_c']); z0 = float(TD.score(torch.zeros_like(pred), g, it)['dyn']['ade68_c']); ref = None
        if os.path.exists(out + '/result.json'):
            ref = json.load(open(out + '/result.json'))['test']['1.000']['model']['dyn']['ade68_c']; assert abs(sc - ref) < 0.05, ('the exported prediction does not reproduce the test score of the run', sc, ref)
        np.savez(out + '/pred_test.tmp.npz', clips=np.array(te, np.int64), stems=np.array([stems[c] for c in te]), frames=np.array(EVF, np.int64), D=pred.float().cpu().numpy(), step=int(ck0['step']), ade68_c=sc, **extra); os.replace(out + '/pred_test.tmp.npz', out + '/pred_test.npz')
        log('EXPORT %s step %d: %d test clips, ade68_c %.3f (zero %.3f; result.json %s) -> %s/pred_test.npz' % (a.name, ck0['step'], len(te), sc, z0, ref, out)); return
    brief = lambda o: {k: (round(v['model']['dyn']['ade68_c'], 3), round(v['fm'], 4)) for k, v in o.items() if k not in ('zero', 'cv', 'listens')}

    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = {}; hist = []; best = (1e9, 0)
    v0_ = evaluate(va[:8], [0.9]); log('val before training (8 clips, sigma 0.9; flow matching with the untrained state rows in the sequence):', json.dumps(brief(v0_)))
    rnd = lambda: float(torch.rand((), device=dev, generator=gen))
    for st_ in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); sig = 1.0 if rnd() < a.p_one else H3.sig_of_u(min(max(rnd(), 0.02), 0.98), VSHIFT); r_ = rnd(); s = 1.0 if r_ < a.p_s1 else (0.0 if r_ < a.p_s1 + a.p_s0 else min(max(rnd(), 0.02), 0.98))
        loss, parts = loss_of(ci, sig, s, gen)
        if not torch.isfinite(loss): log('non-finite loss at step', st_, parts); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        for k, v in parts.items(): acc[k] = acc.get(k, 0.0) + v
        if (st_ + 1) % a.log_every == 0: log('step %d %s %.2f s/step peak %.1f GB' % (st_ + 1, json.dumps({k: round(v / ((st_ % a.val_every) + 1), 4) for k, v in acc.items()}), (time.time() - t0) / (st_ + 1), torch.cuda.max_memory_allocated() / 2 ** 30))
        if (st_ + 1) % a.val_every == 0 or st_ + 1 == a.steps:
            v = evaluate(va, [1.0, 0.7], listens=True); tv = evaluate(tr0[:: max(1, len(tr0) // 32)][:32], [1.0]); ne = (st_ % a.val_every) + 1; rec = dict(step=st_ + 1, train={k: round(x / ne, 4) for k, x in acc.items()}, train_ade=[round(tv['1.000']['model']['dyn']['ade68_c'], 3), round(tv['zero']['dyn']['ade68_c'], 3)], val=brief(v), listens=v['listens'], val_zero=round(v['zero']['dyn']['ade68_c'], 3), sec=round(time.time() - t0)); acc = {}
            hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec)); va1 = v['1.000']['model']['dyn']['ade68_c']
            if va1 < best[0]:
                best = (va1, st_ + 1); torch.save(dict(rows={k: x.detach().cpu() for k, x in rows.state_dict().items()}, lora=LR.state_of(mods) if lora else None, args=vars(a), step=st_ + 1), out + '/ckpt.tmp.pt'); os.replace(out + '/ckpt.tmp.pt', out + '/ckpt.pt')
    if best[1] > 0:
        ck = torch.load(out + '/ckpt.pt', map_location='cpu', weights_only=True); rows.load_state_dict(ck['rows'])
        if lora:
            with torch.no_grad():
                for k, m in mods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
    t = evaluate(te, [1.0, 0.9, 0.7, 0.5], listens=True); sub = tr0[:: max(1, len(tr0) // 73)][:73]; trs = evaluate(sub, [1.0])
    res = dict(name=a.name, args=vars(a), params=npar, best_step=best[1], best_val=best[0], hist=hist, test=t, train_sub=trs, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1); d1 = t['1.000']['model']['dyn']; ls = t['listens']
    log('RESULT %s motion tokens, video fm at 0.9 with state noise / true / still: %s / %s / %s (%d clips)' % (a.name, ls['mot_state_noise'], ls['mot_state_true'], ls['mot_state_still'], ls['mot_clips']))
    log('RESULT %s test dyn ade68_c at sigma 1 (context only) %.3f | at 0.9 / 0.7 / 0.5: %.3f / %.3f / %.3f | zero %.3f cv %.3f | cos68 %.3f spd68 %.3f | train_sub %.3f | video fm at 0.9 with state noise / true / still: %.4f / %.4f / %.4f | best step %d' % (
        a.name, d1['ade68_c'], t['0.900']['model']['dyn']['ade68_c'], t['0.700']['model']['dyn']['ade68_c'], t['0.500']['model']['dyn']['ade68_c'], t['zero']['dyn']['ade68_c'], t['cv']['dyn']['ade68_c'],
        d1.get('cos68', float('nan')), d1.get('spd68', float('nan')), trs['1.000']['model']['dyn']['ade68_c'], ls['fm_state_noise'], ls['fm_state_true'], ls['fm_state_still'], best[1]))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

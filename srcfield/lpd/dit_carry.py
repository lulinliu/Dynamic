#!/usr/bin/env python3
"""dit_carry.py -- CARRIER TOKENS: the state moves tokens inside H3's own sequence (2026-12-07).

What the earlier interfaces showed (HANDOFF 2026-12-07 05:15 and the correction after it): with LoRA on H3, a correct preview ADDED to the
input embedding (lora_render.py arm 'read') does not lower the loss, and state rows that carry the trajectory as NUMBERS (dit_state.py) are
not used by the video denoiser. The motion tokens are 23 % of the future tokens and carry half of the flow-matching loss, so the loss is
not what is missing: the model has to learn a new input modality from 521 clips x 6 passes. Here the state is given in the one form H3
already reads: clean video tokens at a position.

  carrier   for every token of the last context latent (frame 16) that belongs to a moving body, and for every future latent row k, one
            extra row in the sequence:
              content   the embedding H3 itself computed for that context token (the input of block 0 at that row) + a learned type vector
                        (zero-initialised): the body's appearance z, persistent over time
              position  rotary position (time of latent k, the token's place + the state's displacement there): sub-token, the state's p(t)
              timestep  clean, like the context rows
            A body that the state carries out of the frame has no carrier in those rows (the state decides that it is gone).
            Nothing is anchored or overwritten: the 27 x 252 noisy future tokens are denoised as always and can attend to the carriers.
  field     gen_dyn.gt_field (tokens owned by a body carry its true displacement) for training; at test time a predicted field.
  training  H3's own flow-matching objective on the real clip, one clip per step, LoRA (lora_render.inject) + the type vector.
            --w-mot: loss weight 1 + w_mot on the motion tokens (motw.py).  arm 'frozen': only the type vector (does the frozen H3 react?).
  listens   validation at sigma* / 0.9 / 0.98 with the carriers at the true positions, without carriers, and with the same carriers told to
            stay (displacement x 0): flow-matching error on all / motion / still tokens. The model listens when 'true' is clearly below
            both others on the motion tokens.
Carry.attach replaces rig.forward, so rig.sample (sample.py) runs with carriers once Carry.set was called.
Output runs/lpd-carry/<name>/{ckpt.pt, log.jsonl, result.json}."""
import os, sys, json, time, math, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, lora_render as LR, motw as MW
from h3rig import NC, NL, P, NFU, VSHIFT, CTX_T, log
DW = H3.DW; GH, GW = MW.GH, MW.GW; MAXROWS = NFU * P        # every token of the frame carried in every future row: the most there can be (seen: a training clip in which all 252 tokens move)


class Carry(nn.Module):
    def __init__(self, rig):
        super().__init__(); self.rig = [rig]; self.typ = nn.Parameter(torch.zeros(rig.HD)); self.cur = None; self.live = False; self.calls = 0; self.maxrows = 0
        vp = rig.lay['position_ids'][rig.vs:rig.vs + NL * P].double().view(NL, GH, GW, 3)
        assert bool((vp[..., 0] == vp[:, :1, :1, 0]).all()) and bool((vp[..., 1] == vp[:1, :, :1, 1]).all()) and bool((vp[..., 2] == vp[:1, :1, :, 2]).all()), 'video position ids are not (t per latent, h per row, w per column)'
        hh, ww, tt = vp[0, :, 0, 1], vp[0, 0, :, 2], vp[:, 0, 0, 0]; self.uh = float((hh[-1] - hh[0]) / (GH - 1)); self.uw = float((ww[-1] - ww[0]) / (GW - 1))
        self.h0, self.w0, self.tt = float(hh[0]), float(ww[0]), [float(x) for x in tt]; self.vtag = int(rig.lay['token_tags'][rig.vs]); assert self.uh > 0 and self.uw > 0, (self.uh, self.uw)

    def attach(self):
        rig = self.rig[0]; self.base = rig.forward; rig.T.transformer_blocks[0].register_forward_pre_hook(self.pre0); rig.forward = self.fwd; return self

    def rows(self, D, scale=1.0, who=None):
        """D (90, P, 2) tokens: the displacement of the material that starts at each token. -> (src (M,) long: the video row whose embedding is
        carried, pos (M, 3) float64 rotary positions, number of carried tokens). The carried tokens are those that move in `who` (default D);
        their displacement is scale x D (scale 0: told to stay)."""
        D = D.detach().float().cpu().numpy(); assert D.shape == (H3.TRO, P, 2), D.shape; W = D if who is None else who.detach().float().cpu().numpy()
        mv = np.nonzero(np.linalg.norm(W, axis=-1).max(0) > MW.MOVE)[0]; src, pos = [], []
        for j, (f0, f1) in enumerate(MW.rows_frames()):
            d = D[f0 - 1:f1][:, mv].mean(0) * scale; x = (mv % GW) + d[:, 0]; y = (mv // GW) + d[:, 1]; ok = (x > -0.5) & (x < GW - 0.5) & (y > -0.5) & (y < GH - 0.5)      # inside the picture
            src.append((NC - 1) * P + mv[ok]); pos.append(np.stack([np.full(int(ok.sum()), self.tt[NC + j]), self.h0 + y[ok] * self.uh, self.w0 + x[ok] * self.uw], 1))
        return torch.from_numpy(np.concatenate(src)).long(), torch.from_numpy(np.concatenate(pos)).double(), len(mv)

    def set(self, src, pos):
        assert src.dim() == 1 and pos.shape == (len(src), 3) and len(src) <= MAXROWS, (src.shape, pos.shape, 'more carrier rows than MAXROWS: raise it, do not drop rows')
        dev = self.rig[0].dev; self.cur = (src.to(dev), pos.to(dev)) if len(src) else None; self.maxrows = max(self.maxrows, len(src))
    def clear(self): self.cur = None

    def pre0(self, mod, args):
        if not self.live: return None
        h = args[0]; rig = self.rig[0]; S = rig.S; src, _ = self.cur; assert h.shape[0] == 1 and h.shape[1] == S + len(src), (tuple(h.shape), S, len(src))
        c = h[0, rig.vs + src] + self.typ.to(h.dtype); self.calls += 1
        return (torch.cat([h[:, :S], c[None]], 1),) + tuple(args[1:])

    def fwd(self, video, audio, sig_v, sig_a, grad=False):
        """Rig.forward; with carriers set, the same forward with their rows appended (clean timestep, video tag, their own positions)"""
        if self.cur is None: return self.base(video, audio, sig_v, sig_a, grad)
        rig = self.rig[0]; dev = rig.dev; src, pos = self.cur; M = len(src)
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - CTX_T
        rt = torch.full((rig.S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        rt = torch.cat([rt, torch.full((M,), float(rt[rig.vi[0]]), dtype=torch.float32)]); ts, tix = torch.unique(rt, sorted=True, return_inverse=True)      # the carriers at the context rows' timestep
        lay = dict(rig.lay); lay['position_ids'] = torch.cat([rig.lay['position_ids'], pos.to(rig.lay['position_ids'].dtype)], 0)
        lay['token_tags'] = torch.cat([rig.lay['token_tags'], torch.full((M,), self.vtag, dtype=torch.long, device=dev)], 0)
        with torch.set_grad_enabled(grad):
            self.live = True
            try: o = rig.T(hidden_states=video[None], audio_hidden_states=audio[None], encoder_hidden_states=rig.prm, timestep=ts.to(dev), timestep_indices=tix.to(dev), return_dict=False, **lay)
            finally: self.live = False
        return o[0][0].float(), o[1][0].float()


def load(rig, path):
    """inject the LoRA + the carrier type vector of a dit_carry.py checkpoint (for sampling) -> (Carry, checkpoint)"""
    ck = torch.load(path, map_location='cpu', weights_only=True); a = ck['args']; cr = Carry(rig).to(rig.dev)
    if ck['lora'] is not None:
        mods = LR.inject(rig.T, a['pattern'], a['rank'], a['alpha']); assert set(mods) == set(ck['lora']), (len(mods), len(ck['lora']))
        with torch.no_grad():
            for k, m in mods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
    with torch.no_grad(): cr.typ.copy_(ck['typ'])
    rig.T.requires_grad_(False); cr.requires_grad_(False); cr.attach(); log('carrier tokens %s: arm %s, step %d' % (path, a['arm'], ck['step'])); return cr, ck


class CarryArm:
    """the state arm of sample.py for a dit_carry.py checkpoint (the interface of transport.Transport: kind, args, xs, field, arm, disarm).
    arm(ci): carriers at the clip's own (true) field. arm(ci, D): at the given token field (90, 252, 2); with pred = False (sample.py's
    counterfactuals, D = c x own field) the carried tokens stay those of the own field (c = 0: the bodies are told to stay), with pred = True
    (a predicted state) the carried tokens are those that move in D. load(path) injects LoRA + type vector: call it AFTER the parity check."""
    kind = 'gtd'

    def __init__(self, rig, cache, g, stems, train_idx):
        import render as RD
        self.rig, self.g, self.stems, self.pred, self.cr, self.ck = rig, g, stems, False, None, None; self.args = dict(layers='19,29,39'); self.st = dict(clips=0, rows=0, carried=0, max_rows=0)
        self.xs = [RD.FeatCPU('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), train_idx, rig.dev) for l in self.args['layers'].split(',')]

    def load(self, path): self.cr, self.ck = load(self.rig, path); return self.ck

    def field(self, ci):
        import gen_dyn as GD
        return GD.gt_field(self.g, int(ci))[0].float()

    def arm(self, ci, D=None, who=None):
        """who (90, P, 2): the field that SELECTS the carried tokens (those that move in it); default: D itself for a predicted state, the true field when a
        true-state arm is handed another D. An edit of the true state must pass who explicitly, or the edited tokens silently lose their carriers."""
        assert self.cr is not None, 'CarryArm.load was not called'; own = self.field(ci); given = D is not None; D = own if D is None else D.float()
        src, pos, nm = self.cr.rows(D, 1.0, who.float() if who is not None else (None if (self.pred or not given) else own)); self.cr.set(src, pos)
        self.st['clips'] += 1; self.st['rows'] += len(src); self.st['carried'] += nm; self.st['max_rows'] = max(self.st['max_rows'], len(src)); return D

    def disarm(self):
        if self.cr is not None: self.cr.clear()

    def stats(self): return dict(self.st, rows_per_arming=round(self.st['rows'] / max(1, self.st['clips']), 1), forwards_with_carriers=self.cr.calls if self.cr is not None else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['lora', 'frozen']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0); ap.add_argument('--pattern', default=r'^attn\.to_(q|k|v|out\.0)$')
    ap.add_argument('--gran', default='com', choices=['com', 'xg'], help='which tokens are carried: com = the tokens a body owns, with its displacement; xg = cross-granularity: every step one of centre (one token per body) / com / dense (the simulator token field: every moving token with its own displacement, so rotation and deformation are in)'); ap.add_argument('--w-mot', type=float, default=0.0); ap.add_argument('--p-none', type=float, default=0.1, help='share of the steps without carriers (the model keeps its own prediction)')
    ap.add_argument('--s-lo', type=float, default=0.7); ap.add_argument('--sample-steps', type=int, default=30)
    ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-carry'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=16); ap.add_argument('--log-every', type=int, default=50)
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True)
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    import gen_dyn as GD
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train'])]; va = [int(i) for i in sp['val'][:a.nval]]; assert tr and va
    lora = a.arm == 'lora'; rig = H3.Rig(a.model, dev, act_ckpt=True); lat = H3.lat_loader(a.cache, n, dev); ss = LR.sigma_star(a.s_lo, a.sample_steps)
    cr = Carry(rig).to(dev).attach(); params = [cr.typ]; mods = {}
    if lora: mods = LR.inject(rig.T, a.pattern, a.rank, a.alpha); params += [p for m in mods.values() for p in (m.A, m.B)]
    for p in params: p.requires_grad_(True)
    npar = sum(p.numel() for p in params); fc, mc = {}, {}
    def field(ci, lv='com'):
        if (ci, lv) not in fc:
            if lv == 'com': fc[(ci, lv)] = GD.gt_field(g, ci)[0].float().cpu()
            elif lv == 'dense':
                import transport as TR
                fc[(ci, lv)] = torch.from_numpy(TR.dense_field(stems[ci]))
            else:                                                            # centre: only the token under each valid body's centre, with the body's displacement
                assert lv == 'centre', lv; ix = g['qm'][ci].nonzero()[:, 0]; q = g['q'][ci][ix]; hd_ = TD.held_d(g, ci)[ix].float().cpu(); D = torch.zeros(H3.TRO, P, 2)
                tok = (q[:, 1].floor().clamp(0, GH - 1) * GW + q[:, 0].floor().clamp(0, GW - 1)).long().cpu()
                for b in range(len(ix)): D[:, tok[b]] = hd_[b]
                fc[(ci, lv)] = D
        return fc[(ci, lv)]
    def mot(ci):
        if ci not in mc: mc[ci] = torch.from_numpy(MW.from_field(field(ci).numpy()).reshape(-1)).to(dev).float()
        return mc[ci]
    def arm(ci, mode, lv='com'):
        """mode 'true' / 'none' / 'still' (the same carriers, displacement x 0) / a number (displacement x that); 'centre' / 'dense': the true carriers of that granularity -> rows set, carried tokens"""
        if mode == 'none': cr.clear(); return 0, 0
        if mode in ('centre', 'dense'): lv, mode = mode, 'true'
        src, pos, nm = cr.rows(field(ci, lv), 1.0 if mode == 'true' else (0.0 if mode == 'still' else float(mode))); cr.set(src, pos); return len(src), nm
    st_ = [arm(c, 'true') for c in va]; cr.clear()
    log('arm %s: train %d, val %d clips; trainable %.2f M (%d LoRA layers); carriers on the val clips: %.0f rows, %.1f carried tokens per clip (max rows %d); motion tokens %.4f; sigma* %.4f; w_mot %.1f' % (
        a.arm, len(tr), len(va), npar / 1e6, len(mods), np.mean([s[0] for s in st_]), np.mean([s[1] for s in st_]), max(s[0] for s in st_), float(np.mean([float(mot(c).mean()) for c in va])), ss, a.w_mot))
    nc_ = np.array([int((field(c).norm(dim=-1).amax(0) > MW.MOVE).sum()) for c in tr]); fc.clear()
    log('carried tokens per training clip (of %d): median %d, 90 %% %d, max %d; clips with none %d, with more than a third of the frame %d, with all %d' % (P, np.median(nc_), np.percentile(nc_, 90), nc_.max(), int((nc_ == 0).sum()), int((nc_ > P // 3).sum()), int((nc_ == P).sum())))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); warm = min(100, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def err(ci, sig, gen, grad, mode, lv='com'):
        """the flow-matching error per future token (NFU P,) of clip ci at sigma with the carriers of `mode`"""
        x0 = lat(ci); eps, na_ = rig.draw(gen); sa = rig.audio_sigma(sig); arm(ci, mode, lv)
        try: pv, _ = rig.forward(rig.noised(x0, eps, sig), sa * na_, sig, sa, grad)
        finally: cr.clear()
        return (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1)

    VS = [ss, 0.9, 0.98]; MODES = ['true', 'none', 'still'] + (['centre', 'dense'] if a.gran == 'xg' else [])
    @torch.no_grad()
    def validate(modes=MODES):
        o = {}
        for j, sg in enumerate(VS):
            o['%.3f' % sg] = {}
            for md in modes:
                ea, em, eq = [], [], []
                for ci in va:
                    gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); e = err(ci, sg, gen, False, md); mt = mot(ci); ea.append(float(e.mean()))
                    if bool(mt.any()): em.append(float((e * mt).sum() / mt.sum())); eq.append(float((e * (1 - mt)).sum() / (1 - mt).sum()))
                o['%.3f' % sg][str(md)] = dict(all=round(float(np.mean(ea)), 5), mot=round(float(np.mean(em)), 5), still=round(float(np.mean(eq)), 5))
        return o

    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = []
    v0 = validate(); log('val before training (the frozen H3; with carriers it has never seen):', json.dumps(v0)); hist = [dict(step=0, val=v0)]
    rnd = lambda: float(torch.rand((), device=dev, generator=gen))
    for s in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); sig = H3.sig_of_u(min(max(rnd(), 0.02), 0.98), VSHIFT); md = 'none' if rnd() < a.p_none else 'true'
        if md == 'none' and not lora: md = 'true'                                             # arm frozen: without carriers nothing has a gradient
        lv = ('centre', 'com', 'dense')[int(torch.randint(3, (), generator=cgen))] if a.gran == 'xg' else 'com'
        e = err(ci, sig, gen, True, md, lv); w = 1.0 + a.w_mot * mot(ci) if a.w_mot > 0 else torch.ones_like(e); loss = (e * w).sum() / w.sum()
        if not torch.isfinite(loss): log('non-finite loss at step', s); break
        if loss.requires_grad:                                                                 # a clip without a moving body in arm frozen has no carrier and no gradient
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        sched.step(); acc.append(float(e.mean()))
        if (s + 1) % a.log_every == 0: log('step %d loss %.5f (mean of %d) %.2f s/step, max carrier rows %d, peak %.1f GB' % (s + 1, float(np.mean(acc[-a.log_every:])), a.log_every, (time.time() - t0) / (s + 1), cr.maxrows, torch.cuda.max_memory_allocated() / 2 ** 30))
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            v = validate(MODES + ([1.5] if s + 1 == a.steps else [])); rec = dict(step=s + 1, train=round(float(np.mean(acc[-a.val_every:])), 5), val=v, typ_norm=round(float(cr.typ.norm()), 4), sec=round(time.time() - t0)); hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec))
            torch.save(dict(lora=LR.state_of(mods) if lora else None, typ=cr.typ.detach().cpu(), args=vars(a), step=s + 1, sigma_star=ss), out + '/ckpt.tmp.pt'); os.replace(out + '/ckpt.tmp.pt', out + '/ckpt.pt')
    assert cr.calls > 0, 'the carrier rows were never written'
    res = dict(name=a.name, args=vars(a), params=npar, layers=len(mods), sigma_star=ss, hist=hist, max_rows=cr.maxrows, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1); k9 = '0.900'; f9 = hist[-1]['val'][k9]
    log('RESULT %s motion tokens at sigma 0.9, carriers true / none / still%s: %.5f / %.5f / %.5f%s (before training %.5f / %.5f / %.5f) | all tokens true / none: %.5f / %.5f | sigma* true / none on motion tokens: %.5f / %.5f' % (
        a.name, ' / x1.5' if '1.5' in f9 else '', f9['true']['mot'], f9['none']['mot'], f9['still']['mot'], (' / %.5f' % f9['1.5']['mot']) if '1.5' in f9 else '', v0[k9]['true']['mot'], v0[k9]['none']['mot'], v0[k9]['still']['mot'],
        f9['true']['all'], f9['none']['all'], hist[-1]['val']['%.3f' % ss]['true']['mot'], hist[-1]['val']['%.3f' % ss]['none']['mot']))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

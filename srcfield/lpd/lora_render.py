#!/usr/bin/env python3
"""lora_render.py -- LoRA on the otherwise frozen H3, for the Render (user 2026-12-07: "我真的很怀疑我们不 finetune MiniMax H3 能行吗？我们可以使用 lora").

Why here: with the transport Render (transport.py) the state fixes where things are by holding the carried content on a preview while
sigma > s_lo; below that the FROZEN H3 runs free. On the official 30-step grid only the last 5 forwards are below s_lo = 0.7, and H3 was
never trained to start from a preview: the eye check (HANDOFF M14) shows it does not repair what the preview gets wrong (shadows left behind,
rigid translation instead of rotation, objects stuck at the frame edge).

  arm 'bridge'  the low-noise part of the sampler is trained as a flow from the preview to the real video. With sigma* = the last grid sigma
                above s_lo (0.7059 for 30 steps), on the anchored tokens the sampler's state at sigma* is (1 - sigma*) xa + sigma* eps
                (xa = preview latents). Train on the straight path from that state to the real clip x0:
                    x_sigma = (1 - r) x0 + r ((1 - sigma*) xa + sigma* eps),  r = sigma / sigma*,  sigma <= sigma*
                    target  v = (x0 - eps) + (1 - sigma*) / sigma* (x0 - xa)        (H3's output is x0 - eps; the sampler steps x += (s - s') v)
                With xa = x0 this is exactly H3's own objective, so the LoRA only has to learn the correction 'preview -> real'.
                Tokens that are not anchored (holes, free from the start) keep the standard path and target at every sigma; for
                sigma > sigma* the anchored tokens are fed as the sampler feeds them ((1 - sigma) xa + sigma eps) and do not count in the loss.
                Previews: transport.Transport (field 'com', the TRUE body displacements, warp 'pix'): the Render is taught what a correct
                state looks like on screen; at test time the preview comes from the predicted state.
  arm 'read'    ADAPTIVE transport (user 2026-12-07, after 'Being Before Seeing', arXiv 2612.07009: a renderer that READS a rendered memory through
                a learned layer with an occupancy mask, added residually, instead of having content imposed on it): nothing is anchored. The
                preview latents xa and the mask of tokens with carried content go through a zero-initialised linear layer and are ADDED to
                H3's input embedding of the future tokens at every forward (ReadIn); LoRA + this layer are trained with H3's own objective on the
                real clip, at every noise level. The model decides per token and per step how much of the transported content to keep:
                it can copy where the preview is right and repaint where it is not (holes, shadows, rotation).
  arm 'ctrl'    the same LoRA trained with H3's own objective on the same clips, no preview: what plain fine-tuning on these scenes gives.
LoRA: rank r on the Linear layers of the transformer blocks whose name matches --pattern; base weights frozen (bf16), LoRA weights float32.
One clip per step (like render_if.py), activation checkpointing in the rig. Output runs/lpd-lora/<name>/{ckpt.pt, log.jsonl, result.json}.
sample.py --lora <ckpt> injects it after the parity check of the base model."""
import os, sys, json, time, math, re, argparse
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD
from h3rig import NC, NL, P, NFU, VSHIFT, log
DW = H3.DW


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__(); assert isinstance(base, nn.Linear); self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32)); self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
    def forward(self, x): return self.base(x) + (((x.float() @ self.A.t()) @ self.B.t()) * self.scale).to(x.dtype)


class ReadIn(nn.Module):
    """arm 'read': the preview is read, not imposed. set(xa (NFU P, 96), m (NFU P,) bool) before a forward, clear() after; while set, a forward
    hook on H3's proj_in adds lin([xa, m]) to the embedding of the future video tokens (the hook checks that proj_in was called on the video rows)."""
    def __init__(self, hd):
        super().__init__(); self.lin = nn.Linear(97, hd); nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias); self.cur = None; self.calls = 0
    def attach(self, T):
        def hook(mod, inp, out):
            if self.cur is None: return None
            assert out.dim() == 3 and out.shape[0] == 1 and out.shape[1] == NL * P, ('proj_in was not called on the %d video rows' % (NL * P), tuple(out.shape))
            xa, m = self.cur; r = self.lin(torch.cat([xa.float(), m.float()[:, None]], -1)); self.calls += 1
            return torch.cat([out[:, :NC * P], out[:, NC * P:] + r[None].to(out.dtype)], 1)
        T.proj_in.register_forward_hook(hook); return self
    def set(self, xa, m): assert xa.shape == (NFU * P, 96) and m.shape == (NFU * P,), (xa.shape, m.shape); self.cur = (xa, m)
    def clear(self): self.cur = None


def inject(T, pattern, r, alpha):
    """replace every nn.Linear inside T.transformer_blocks whose dotted name matches `pattern` by a LoRALinear -> {'<block>.<name>': module}"""
    rx = re.compile(pattern); out = {}
    for bi, blk in enumerate(T.transformer_blocks):
        for name, mod in list(blk.named_modules()):
            if isinstance(mod, nn.Linear) and rx.search(name):
                par = blk; parts = name.split('.')
                for p_ in parts[:-1]: par = getattr(par, p_)
                lo = LoRALinear(mod, r, alpha).to(mod.weight.device); setattr(par, parts[-1], lo); out['%d.%s' % (bi, name)] = lo
    assert out, 'no Linear layer matches %r' % pattern; return out


def state_of(mods): return {k: dict(A=m.A.detach().cpu(), B=m.B.detach().cpu()) for k, m in mods.items()}


def load(T, path):
    """inject the LoRA of a lora_render.py checkpoint into T (for sampling) -> the checkpoint (args, sigma_star ...)"""
    ck = torch.load(path, map_location='cpu', weights_only=True); a = ck['args']; mods = inject(T, a['pattern'], a['rank'], a['alpha'])
    assert set(mods) == set(ck['lora']), (len(mods), len(ck['lora']))
    with torch.no_grad():
        for k, m in mods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
    if a['arm'] == 'read':
        rd = ReadIn(T.proj_in.out_features).to(T.proj_in.weight.device); rd.load_state_dict(ck['read']); rd.attach(T); ck['reader'] = rd
    T.requires_grad_(False); log('LoRA %s: %d layers, rank %d, arm %s, step %d' % (path, len(mods), a['rank'], a['arm'], ck['step'])); return ck


def sigma_star(s_lo, steps=30): return min(s for s in H3.sigma_grid(steps) if s > s_lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=['bridge', 'read', 'ctrl']); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--wd', type=float, default=0.0); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0)
    ap.add_argument('--pattern', required=True, help='regex on the dotted names of the Linear layers inside a transformer block')
    ap.add_argument('--s-lo', type=float, default=0.7); ap.add_argument('--sample-steps', type=int, default=30); ap.add_argument('--p-high', type=float, default=0.25, help='bridge: share of the steps drawn above sigma* (only the free tokens count there)')
    ap.add_argument('--warp', default='pix', choices=['pix', 'block', 'mix', 'xg'], help='the granularity of the preview; xg = cross-granularity: every step one of block / pix / mix (transport.py), validated on pix and mix'); ap.add_argument('--cache', default=H3.SUB + '/lpd'); ap.add_argument('--out', default=DW + '/runs/lpd-lora')
    ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--nval', type=int, default=16); ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--w-mot', type=float, default=0.0, help='loss weight 1 + w_mot on the motion tokens (motw.py): the tokens the true state says change')
    ap.add_argument('--eval', default='', help='a lora_render.py checkpoint of the same arm: only its validation table, with the columns mot / still (arm read: also with the preview withheld) -> <its directory>/eval_mot.json')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name)
    if not a.eval:
        os.makedirs(out, exist_ok=True)
        if os.path.exists(out + '/result.json'): log('done already:', out); return
    g, stems, scene, held = TD.load_gt(a.cache, dev); n = len(stems); sp = TD.splits('id', stems, scene, held, g)
    tr = [int(i) for i in (sp['train'][:a.limit] if a.limit else sp['train'])]; va = [int(i) for i in sp['val'][:a.nval]]; assert tr and va
    rig = H3.Rig(a.model, dev, act_ckpt=True); lat = H3.lat_loader(a.cache, n, dev); ss = sigma_star(a.s_lo, a.sample_steps); bs = H3.u_of_sig(ss, VSHIFT)
    log('arm %s: train clips %d, val clips %d; sigma* = %.4f (u %.4f) for s_lo %.2f on the %d-step grid' % (a.arm, len(tr), len(va), ss, bs, a.s_lo, a.sample_steps))
    prev = {}; reader = None
    if a.arm in ('bridge', 'read'):
        import transport as TR
        tp = TR.Transport(rig, a.cache, g, stems, sp['train'], 'com', a.s_lo, 'free', None, warp='mix' if a.warp == 'xg' else a.warp); LV0 = 'pix' if a.warp == 'xg' else a.warp
        def preview(ci, lv=None):
            lv = lv or LV0
            if lv == 'pix' and a.warp == 'xg' and not bool(tp.have[ci]): lv = 'mix'          # a clip without any body map: mix falls back to blocks for it (transport.py)
            if (ci, lv) not in prev: tp.warp = lv; tp.arm(ci); prev[(ci, lv)] = (tp.xa.float().clone(), tp.m.clone()); tp.disarm()
            return prev[(ci, lv)]
    import motw as MW
    motc = {}
    def mot(ci):
        if ci not in motc: motc[ci] = MW.motion_tokens(g, ci).to(dev)
        return motc[ci]
    log('motion tokens: %.4f of the future tokens on the validation clips (%d of %d clips have one)' % (float(np.mean([float(mot(c).float().mean()) for c in va])), sum(bool(mot(c).any()) for c in va), len(va)))
    if a.eval:
        ck = load(rig.T, a.eval); assert ck['args']['arm'] == a.arm and abs(ck['sigma_star'] - ss) < 1e-6, (ck['args']['arm'], a.arm, ck['sigma_star'], ss); reader = ck.get('reader'); mods = {}; params = []
    else:
        mods = inject(rig.T, a.pattern, a.rank, a.alpha); params = [p for m in mods.values() for p in (m.A, m.B)]
        if a.arm == 'read': reader = ReadIn(rig.HD).to(dev).attach(rig.T); params += list(reader.parameters())
    npar = sum(p.numel() for p in params)
    for p in params: p.requires_grad_(True)
    if not a.eval:
        log('LoRA: %d layers (%s ...), rank %d, %.2f M trainable parameters; w_mot %.1f' % (len(mods), ', '.join(sorted({k.split('.', 1)[1] for k in mods})[:8]), a.rank, npar / 1e6, a.w_mot))
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd); warm = min(100, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))

    def build(ci, sig, gen, lv=None):
        """-> the rows fed to H3 (NL P, 96), the audio noise, the target on the future rows (NFU P, 96), the training loss weight per future token
        (with --w-mot: x (1 + w_mot) on the motion tokens), the anchored mask, the weight without --w-mot (which tokens count at all)"""
        x0 = lat(ci); eps, na_ = rig.draw(gen); x = rig.noised(x0, eps, sig); tgt = (x0 - eps)[NC * P:]; w = torch.ones(NFU * P, device=dev); m = torch.zeros(NFU * P, dtype=torch.bool, device=dev)
        if a.arm == 'bridge':
            xa, m = preview(ci, lv); ef, xf = eps[NC * P:], x0[NC * P:]; fut = x[NC * P:].clone()
            if sig > ss: fut[m] = ((1.0 - sig) * xa + sig * ef)[m]; w = (~m).float()
            else:
                r = sig / ss; fut[m] = ((1.0 - r) * xf + r * ((1.0 - ss) * xa + ss * ef))[m]; tgt = tgt.clone(); tgt[m] = tgt[m] + ((1.0 - ss) / ss) * (xf - xa)[m]
            x = torch.cat([x[:NC * P], fut])
        elif a.arm == 'read': m = preview(ci, lv)[1]                           # standard rows and target; the preview enters through ReadIn (loss_of)
        return x, na_, tgt, (w * (1.0 + a.w_mot * mot(ci).float()) if a.w_mot > 0 else w), m, w

    def loss_of(ci, sig, gen, grad, read=True, lv=None):
        """grad: the training loss (weights w). Otherwise the unweighted mean over the tokens that count (wb) and its parts: anchored / free, motion / still tokens.
        read = False (arm read): the preview is withheld (what the model does without the state)"""
        x, na_, tgt, w, m, wb = build(ci, sig, gen, lv); sa = rig.audio_sigma(sig)
        if reader is not None and read: reader.set(*preview(ci, lv))
        pv, _ = rig.forward(x, sa * na_, sig, sa, grad); e = (pv[NC * P:] - tgt).square().mean(-1)
        if reader is not None: reader.clear()
        if grad: return (e * w).sum() / w.sum().clamp(min=1e-6), None
        mt = mot(ci).float(); part = lambda k: float((e * k).sum() / k.sum()) if bool((k > 0).any()) else None
        return (e * wb).sum() / wb.sum().clamp(min=1), (part(m.float() * wb), part((1.0 - m.float()) * wb), part(mt * wb), part((1.0 - mt) * wb))

    VS = [ss, 0.5, 0.25, 0.1] + ([0.9] if a.arm == 'bridge' else [0.9, 0.98])
    @torch.no_grad()
    def validate(read=True, lv=None):
        o = {}
        for j, sg in enumerate(VS):
            ls, la, lf, lm, lq = [], [], [], [], []
            for ci in va:
                gen = torch.Generator(device=dev); gen.manual_seed(H3.eval_seed(ci, j)); l, (ea, ef_, em, eq) = loss_of(ci, sg, gen, False, read, lv); ls.append(float(l)); la.append(ea); lf.append(ef_); lm.append(em); lq.append(eq)
            mean = lambda v: round(float(np.mean([x for x in v if x is not None])), 5) if any(x is not None for x in v) else None
            o['%.3f' % sg] = dict(all=mean(ls), anchored=mean(la), free=mean(lf), mot=mean(lm), still=mean(lq))
        return o

    if a.eval:
        res = dict(ckpt=a.eval, arm=a.arm, nval=len(va), val=validate())
        if reader is not None: res['val_noread'] = validate(False)
        f = os.path.dirname(os.path.abspath(a.eval)) + '/eval_mot.json'; json.dump(res, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f)
        for k in res['val']: log('RESULT eval %s sigma %s: %s%s' % (ck['args']['name'], k, json.dumps(res['val'][k]), ' | preview withheld: ' + json.dumps(res['val_noread'][k]) if reader is not None else ''))
        log('EVAL_DONE', f); return

    gen = torch.Generator(device=dev).manual_seed(a.seed); cgen = torch.Generator().manual_seed(a.seed); lf_ = open(out + '/log.jsonl', 'a'); perm = []; acc = []
    v0 = validate(); log('val before training (= the frozen H3 on these inputs):', json.dumps(v0)); hist = [dict(step=0, val=v0)]
    for s in range(a.steps):
        if not perm: perm = [tr[i] for i in torch.randperm(len(tr), generator=cgen)]
        ci = perm.pop(); u = float(torch.rand((), device=dev, generator=gen)); lv = ('block', 'pix', 'mix')[int(torch.randint(3, (), generator=cgen))] if a.warp == 'xg' else None
        if a.arm == 'bridge':
            hi = float(torch.rand((), device=dev, generator=gen)) < a.p_high; b = bs + (0.98 - bs) * u if hi else 0.004 + (bs - 0.004) * u
        else: b = min(max(u, 0.02), 0.98)
        sig = H3.sig_of_u(b, VSHIFT)
        if a.arm == 'bridge' and sig > ss and bool(preview(ci, lv)[1].all()): sig = H3.sig_of_u(0.004 + (bs - 0.004) * u, VSHIFT)      # no free token in this clip: nothing to learn above sigma*
        loss, _ = loss_of(ci, sig, gen, True, True, lv)
        if not torch.isfinite(loss): log('non-finite loss at step', s); break
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); acc.append(float(loss))
        if (s + 1) % a.log_every == 0: log('step %d loss %.5f (mean of %d) %.2f s/step, previews cached %d, peak %.1f GB' % (s + 1, float(np.mean(acc[-a.log_every:])), a.log_every, (time.time() - t0) / (s + 1), len(prev), torch.cuda.max_memory_allocated() / 2 ** 30))
        if (s + 1) % a.val_every == 0 or s + 1 == a.steps:
            v = validate(); rec = dict(step=s + 1, train=round(float(np.mean(acc[-a.val_every:])), 5), val=v, sec=round(time.time() - t0))
            if reader is not None and s + 1 == a.steps: rec['val_noread'] = validate(False)
            if a.warp == 'xg': rec['val_mix'] = validate(True, 'mix')
            if a.warp == 'xg' and s + 1 == a.steps: rec['val_block'] = validate(True, 'block')
            hist.append(rec); lf_.write(json.dumps(rec) + '\n'); lf_.flush(); log(json.dumps(rec))
            torch.save(dict(lora=state_of(mods), args=vars(a), step=s + 1, sigma_star=ss, **(dict(read={k: v.detach().cpu() for k, v in reader.state_dict().items()}) if reader is not None else {})), out + '/ckpt.tmp.pt'); os.replace(out + '/ckpt.tmp.pt', out + '/ckpt.pt')
    if reader is not None: assert reader.calls > 0, 'ReadIn was never applied'
    res = dict(name=a.name, args=vars(a), params=npar, layers=len(mods), sigma_star=ss, hist=hist, sec=round(time.time() - t0), s_per_step=round((time.time() - t0) / max(1, a.steps), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    k0 = '%.3f' % VS[0]; log('RESULT %s val loss at sigma* %s -> %s | at 0.25 %s -> %s' % (a.name, json.dumps(v0[k0]), json.dumps(hist[-1]['val'][k0]), json.dumps(v0['0.250']), json.dumps(hist[-1]['val']['0.250'])))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

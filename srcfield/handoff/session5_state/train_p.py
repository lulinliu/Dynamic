#!/usr/bin/env python3
"""train_p.py -- session 5, the P series of state_design.md §4.1: the same renderer (H3 + the carrier LoRA of runs/lpd-carry/carry-lora-30,
6,000 steps), the same R rows for EVERY body (static ones included), the same state pathway (initialised from G1), the same steps / clips /
seed; the arms differ only in what the video is given:
  p0     no R rows, no state (= session 1's lpd-four-none, retrained under this schedule)
  p1     R rows at the state's positions, no injection                              (explicit trajectory)
  p2     R rows + U_R(r), r = the 12 explicit read-outs per row                       (explicit physics: velocity, 'left', depth)
  p3     R rows + U_R(h), h = the 256-d carried state                                (learned high-dimensional state on the carriers)
  p3x    R rows (positions only, as p1) + every render query attends to the STATE ROWS' keys / values at blocks 1..nblk (P3': the video
         reads the internal state directly; state rows never read the video)
  p3xn   p3x without R rows (the purest form: nothing but the state rows tells the video where the bodies go)
  p3n    'P3 without the added high-dimensional auxiliary loss' (the P3-noloss control, STATUS.md 2026-12-12 07:53): the SAME state rows, the SAME
         256-d head and U_R, the same initialisation, the same render-step modes / clips / sigma / noise; only the two physics supervisions that
         P3 adds ON h are off: no matching loss lam |h - sg(h*)|^2, and the posterior render steps inject the arm's own prior h (stop-gradient)
         instead of the teacher h* = EPhys(simulator truth) (the R-row positions are still the truth there, as in every arm). The pathway is
         initialised from a supervised G1 and keeps its read-out loss (the positions must match P3), so this is NOT 'no physics supervision'.
Training step (one clip), state_design.md §3.6:
  (1) prior: the state pathway as in G1 (n ~ U{0..nref-1} rounds without gradient, one with) on <= --cap bodies; L_read (+ lam * |h - sg(h*)|^2
      for p3 / p3x / p3xn, h* from the posterior encoder); backward.
  (2) render: with probability p_none no state (keeps the model's own prediction, as carry-lora-30); else posterior (p_post) or prior mode.
      posterior: positions = simulator truth, injection = true r (p2) / h* = EPhys(true physics) (p3, p3x: the state rows are rebuilt from h*
      and the true positions, with gradient). prior: the model's own state after nref rounds, all bodies, no gradient (= what inference uses).
      Flow-matching loss on the real clip (+ w_rec * reconstruction of the true physics from h*); backward; one optimiser step.
Validation ('does the video listen', dit_carry.validate's measure): flow-matching error on motion / still tokens at sigma* and 0.9 with the
state of the arm in prior mode (inference), posterior mode (oracle), 'still' (every body told to stay), and none. Model selection: the
prior-mode motion error at 0.9 (inference condition) on val. Generated videos: sample_p.py (73 test clips, sample.py format -> eval_gt.py).
Output runs/lpd-s5/<name>/{result.json, log.jsonl, ckpt_last.pt, ckpt_best.pt}."""
import os, sys, json, time, math, argparse, copy
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC, pst_data as PD, pst_render as PR
from pst_core import NC, P, NK, EVF, EVI

ARMS = ('p0', 'p1', 'p2', 'p3', 'p3x', 'p3xn', 'p3n')
EP_TRAIN = ('p3', 'p3x', 'p3xn')                 # arms whose posterior encoder is trained and used (p3n builds it frozen: the same init RNG, never called)
W = dict(left=0.5, vel=0.25, dep=0.25)


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


class PS:
    def __init__(self, a):
        import h3rig as H3, lora_render as LR, motw as MW
        self.a, self.H3, self.MW = a, H3, MW; dev = self.dev = torch.device('cuda'); arm = a.arm
        D = PD.load(a.cache, a.extra, dev, a.limit); self.D = D; self.g = D['g']
        log('data: train %d / val %d / test %d clips' % (len(D['train']), len(D['val']), len(D['test'])))
        self.rig = rig = H3.Rig(a.model, dev, act_ckpt=True); self.T = T = rig.T
        self.lay = dict(rig.lay, vs=rig.vs, vi_cpu=rig.vi, ai_cpu=rig.ai); self.geo = PC.geometry(rig.lay, rig.vs)
        # renderer: the carrier LoRA + type vector of carry-lora-30 (all arms, also p0 and p3xn)
        ck = torch.load(a.init_render, map_location='cpu', weights_only=True); ca = ck['args']; self.lmods = LR.inject(T, ca['pattern'], ca['rank'], ca['alpha']); assert set(self.lmods) == set(ck['lora'])
        with torch.no_grad():
            for k, m in self.lmods.items(): m.A.copy_(ck['lora'][k]['A']); m.B.copy_(ck['lora'][k]['B'])
        T.requires_grad_(False); self.R = PR.RenderH3(rig)
        with torch.no_grad(): self.R.typ.copy_(ck['typ'].to(dev))
        # state pathway (identical in every arm, so the positions are matched)
        self.sp = PR.SPathKV(T, [int(x) for x in a.read.split(',')], a.rank_s, a.alpha_s, a.dh, a.win, a.causal, a.s_app, seed=a.seed)
        self.ep = PR.EPhys(a.dh).to(dev) if arm in EP_TRAIN + ('p3n',) else None; self.ep_on = arm in EP_TRAIN
        if self.ep is not None and not self.ep_on: self.ep.requires_grad_(False)
        cin = {'p2': PR.NR, 'p3': a.dh, 'p3n': a.dh}.get(arm, 0); self.U_R = torch.nn.Linear(cin, rig.HD).to(dev) if cin else None
        if self.U_R is not None: torch.nn.init.zeros_(self.U_R.weight); torch.nn.init.zeros_(self.U_R.bias)          # step 0: p2 / p3 render exactly as p1
        self.nskv = self.sp.nblk if arm in ('p3x', 'p3xn') else 0
        rl = [p for m in self.lmods.values() for p in (m.A, m.B)] + [self.R.typ]; gl, go = self.sp.groups(); ex = []
        if self.ep_on: ex += list(self.ep.parameters())
        if self.U_R is not None: ex += list(self.U_R.parameters())
        for p_ in rl + gl + go + ex: p_.requires_grad_(True)
        self.p_extra = list(self.ep.parameters()) if self.ep_on else []; ide = set(id(x) for x in self.p_extra)
        self.p_shared = [x for x in rl + gl + go + ex if id(x) not in ide]                # clipped separately from EPhys: its gradients never rescale the shared update
        self.opt = torch.optim.AdamW([dict(params=rl, lr=a.lr, weight_decay=0.0)] + ([dict(params=gl, lr=a.lr_s, weight_decay=0.0)] if gl else []) + [dict(params=go + ex, lr=a.lr_h, weight_decay=0.01)])
        warm = min(100, max(1, a.steps // 10)); self.sch = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps)))))
        self.cgen = torch.Generator().manual_seed(a.seed); self.gen = torch.Generator(device=dev).manual_seed(a.seed); self.perm = []; self.step = 0; self.best = dict(val=1e9, step=-1); self.hist = []
        self.own = self._own16(); self.ss = LR.sigma_star(a.s_lo, 30); self.tm = dict(state=0.0, render=0.0, n=0)
        log('arm %s: render LoRA %d layers (from %s), state pathway blocks 1..%d read %s rank %d, EPhys %s, U_R in %d, state K/V into %d render blocks; p_post %.2f p_none %.2f lam %.2f; sigma* %.4f' % (
            arm, len(self.lmods), a.init_render, self.sp.nblk, self.sp.read, a.rank_s, 'trained' if self.ep_on else ('built, frozen, unused' if self.ep is not None else 'none'), cin, self.nskv, a.p_post, a.p_none, a.lam if self.ep_on else 0.0, self.ss))
        self.report = self.params_report(); log('PARAMS', json.dumps(self.report))

    def params_report(self):
        """what is trained, where its gradient comes from, and which signal supervises it (printed at start, stored in result.json)"""
        a, arm = self.a, self.a.arm; n = lambda ps: int(sum(x.numel() for x in ps)); gl, go = self.sp.groups(); rows = arm != 'p0'
        fm_s = 'flow matching on the real clip (all render steps)'; rd = 'L_read: simulator displacement / left / velocity / log depth ratio of the read-out (state pathway)'
        sgr = [rd] + (['matching lam |h - sg(h*)|^2, h* = EPhys(simulator truth)'] if self.ep_on and a.lam > 0 else []) + (['flow matching through the state keys / values in posterior steps'] if arm in ('p3x', 'p3xn') else [])
        uin = {'p2': 'posterior: true 12 numbers / prior: the state read-out (stop-gradient)', 'p3': 'posterior: h* (EPhys, with gradient) / prior: own h (stop-gradient)', 'p3n': 'posterior AND prior: own prior h (stop-gradient)'}.get(arm)
        o = dict(arm=arm, groups=[
            dict(name='render LoRA (init carry-lora-30)', n=n([x for m in self.lmods.values() for x in (m.A, m.B)]), trainable=True, grad_from=[fm_s]),
            dict(name='typ_R (R-row type vector, init carry-lora-30)', n=n([self.R.typ]), trainable=True, grad_from=[fm_s] if rows and arm != 'p3xn' else ['none (no R rows)']),
            dict(name='LoRA_S (state pathway adapters)', n=n(gl), trainable=bool(gl), grad_from=sgr),
            dict(name='state pathway inputs + read-out incl. the 256-d h head', n=n(go), trainable=True, grad_from=sgr)],
            init_state=a.init_state or 'fresh calibration', inference_inputs='5 context latents, context kinematics (q, hist), clip-fixed mirror noise; nothing else',
            teacher_signals_training_only=(['true R-row positions in posterior steps'] if rows and arm != 'p3xn' else []) + (['true 12 explicit numbers on the R rows (posterior steps)'] if arm == 'p2' else []) + (['h* = EPhys(simulator truth) on the R rows / state rows (posterior steps)'] if self.ep_on else []),
            naming=('P3 without the added high-dimensional auxiliary loss (h still inherits the supervised G1 and keeps L_read): not "no physics supervision"' if arm == 'p3n' else None))
        if self.U_R is not None: o['groups'].append(dict(name='U_R (injection into the R rows, zero init)', n=n(self.U_R.parameters()), trainable=True, grad_from=[fm_s], inputs=uin))
        if self.ep is not None: o['groups'].append(dict(name='EPhys (pixel-free posterior encoder)', n=n(self.ep.parameters()), trainable=self.ep_on, grad_from=(['L_rec: reconstruct the simulator physics from h*', 'flow matching through h* in posterior steps'] if self.ep_on else ['none: frozen, never called'])))
        o['n_trainable'] = n([x for gg in self.opt.param_groups for x in gg['params']]); return o

    def _own16(self):
        """frame-16 token ownership of every clip of the merged set (mask16.npz of both sets; clips without a mask -> centre tokens)"""
        import numpy as np
        out = {}; n = self.D['n_main']; Q = self.g['q'].shape[1]; need = set(self.D['train'] + self.D['val'] + self.D['test'])
        for root, lo in ((self.a.cache, 0), (self.a.extra, n)):
            if not root: continue
            z = np.load(root + '/mask16.npz'); have = z['have'] if 'have' in z.files else np.ones(len(z['stems']), bool); mk = z['mask']; st = [str(s) for s in z['stems']]
            for i in range(len(st)):
                ci = lo + i
                if ci in need and bool(have[i]): assert st[i] == self.D['stems'][ci], ('mask16 order differs from gt.npz', root, i); out[ci] = PR.own16_of(mk[i], Q)
        log('frame-16 ownership: %d of %d clips have a mask (the rest: centre tokens)' % (len(out), len(need))); return out

    # ---------------- state
    def mem(self, ci):
        eps, na = PD.mirror_noise(self.rig, ci); x0 = self.D['lat'](ci)[:NC * P]; old = PC.render_lora_scale(self.T, 0.0)
        try: return PC.mirror(self.T, self.lay, x0, eps, na, self.rig.prm, self.a.mirror, self.sp.nblk)
        finally: PC.restore_scale(old)

    def inputs(self, ci, bodies, m):
        tg = PD.targets(self.g, ci, bodies); q = tg['q']; kin = PD.kin_raw(self.g, ci, bodies).float()
        tok = (q[:, 1].clamp(0, PC.GH - 1e-3).floor() * PC.GW + q[:, 0].clamp(0, PC.GW - 1e-3).floor()).long(); return tg, q, kin, m['h0'][(NC - 1) * P + tok]

    def rollout(self, m, base, kin, q, perm, rounds, grad_last=False, ret_kv=False):
        B = len(q); h = None; ph = q[:, None].expand(B, NK, 2).contiguous(); out = None
        for j in range(rounds):
            gr = grad_last and j == rounds - 1; last = j == rounds - 1
            r = self.sp.s_pass(m, base, kin, perm, h, ph, self.geo, grad=gr, qchunk=0 if gr else 4096, ret_kv=ret_kv and last)
            hn, o = r[0], r[1]; out = (hn, o, ph) + ((r[2],) if ret_kv and last else ())
            if not last: ph = PC.decode(o.detach(), ph, q)[4]; h = hn.detach()
        return out

    def state_all(self, ci, m, rounds, kv=False):
        """the prior state of EVERY valid body after `rounds` rounds (no gradient) -> bodies, tg, q, kin, base, h, decoded, ph_out[, skv]"""
        bodies = self.g['qm'][ci].nonzero()[:, 0].cpu(); tg, q, kin, base = self.inputs(ci, bodies, m); B = len(bodies)
        if rounds == 0: return dict(bodies=bodies, tg=tg, q=q, kin=kin, base=base, h=None, dec=None, ph=None, skv=None)      # posterior mode needs no prior
        with torch.no_grad():
            r = self.rollout(m, base, kin, q, torch.arange(B, device=self.dev), rounds, ret_kv=kv); dec = PC.decode(r[1], r[2], q)
        return dict(bodies=bodies, tg=tg, q=q, kin=kin, base=base, h=r[0], dec=dec, ph=dec[4], skv=r[3] if kv else None)

    # ---------------- render inputs
    def render_inputs(self, ci, st, mode, m=None, grad=True):
        """st: state_all(...) output (prior) -> (R dict or None, skv or None, extra loss terms). mode: 'prior' | 'post' | 'still'"""
        a, arm, dev = self.a, self.a.arm, self.dev; bodies, tg, q = st['bodies'], st['tg'], st['q']; B = len(bodies); extra = {}
        if arm == 'p0': return None, None, extra
        if mode == 'post':
            Dt = tg['D']; f1 = torch.tensor(PC.F1[1:], device=dev); ph = torch.cat([q[:, None], q[:, None] + Dt[:, f1 - 1]], 1)
        elif mode == 'still': ph = q[:, None].expand(B, NK, 2).contiguous()
        else: ph = st['ph']
        inj = None; skv = None
        if arm == 'p2': inj = PR.explicit_true(tg)[0] if mode == 'post' else (PR.explicit_prior(*st['dec'][:4]) if mode == 'prior' else torch.zeros(B, NK, PR.NR, device=dev))
        if arm == 'p3n': inj = st['h'].detach() if mode in ('prior', 'post') else torch.zeros(B, NK, a.dh, device=dev)        # its own prior h in every step: never the teacher h*
        if arm in ('p3', 'p3x', 'p3xn'):
            if mode == 'post':
                r_, vv = PR.explicit_true(tg); hs, rec = self.ep(r_, vv, (st['kin'] - self.sp.kin_mu) / self.sp.kin_sd)
                extra['rec'] = (torch.nn.functional.huber_loss(rec, r_, reduction='none').mean(-1) * vv.float()).sum() / vv.float().sum().clamp(min=1)
            else: hs = st['h'] if mode == 'prior' else torch.zeros(B, NK, a.dh, device=dev)
            if arm == 'p3': inj = hs
            else:
                if mode == 'post':
                    sel = self.render_bodies(ci, bodies); r = self.sp.s_pass(m, st['base'][sel], st['kin'][sel], torch.arange(len(sel), device=dev), hs[sel], ph[sel], self.geo, grad=grad, qchunk=0 if grad else 4096, ret_kv=True); skv = r[2]
                elif mode == 'prior': skv = st['skv']
                else:
                    r = self.sp.s_pass(m, st['base'], st['kin'], torch.arange(B, device=dev), None, ph, self.geo, grad=False, qchunk=4096, ret_kv=True); skv = r[2]
            extra['hstar'] = hs if mode == 'post' else None
        if arm == 'p3xn': return None, skv, extra
        Rr = PR.rrows(PR.body_tokens(self.own.get(int(ci), np.full(PC.P, -1)), q.cpu(), bodies), ph, q, self.geo, inj)
        if inj is not None and Rr['inj_rows'] is not None: Rr['add'] = self.U_R(Rr['inj_rows'].float())
        return Rr, skv, extra

    def render_bodies(self, ci, bodies):
        """state rows that carry the posterior state into the render with gradient: every body up to --cap-render (context priority beyond)"""
        B = len(bodies)
        if B <= self.a.cap_render: return torch.arange(B, device=self.dev)
        g = self.g; v0 = g['v0'][ci][bodies.to(self.dev)]; o = torch.argsort(v0, descending=True)[:self.a.cap_render]; return torch.sort(o).values

    def fm(self, ci, sig, gen, R, skv, grad):
        x0 = self.D['lat'](ci); eps, na_ = self.rig.draw(gen); sa = self.rig.audio_sigma(sig)
        pv = self.R(self.rig.noised(x0, eps, sig), sa * na_, sig, sa, R, skv, grad)
        return (pv[NC * P:] - (x0 - eps)[NC * P:]).square().mean(-1)

    # ---------------- training
    def next_clip(self):
        if not self.perm: self.perm = [self.D['train'][i] for i in torch.randperm(len(self.D['train']), generator=self.cgen).tolist()]
        return self.perm.pop()

    def train_step(self):
        a, g, dev, arm = self.a, self.g, self.dev, self.a.arm; ci = self.next_clip(); m = self.mem(ci); self.opt.zero_grad(set_to_none=True); t0 = time.time()
        # (1) prior
        bodies = PC.select_bodies(g['qm'][ci], g['v0'][ci], a.cap, self.cgen); tg, q, kin, base = self.inputs(ci, bodies, m); B = len(bodies)
        perm = torch.randperm(self.sp.eid.shape[0], generator=self.cgen)[:B].to(dev); n = int(torch.randint(a.nref, (1,), generator=self.cgen))
        hn, o, ph = self.rollout(m, base, kin, q, perm, n + 1, grad_last=True); dp, vel, left, ddep, _ = PC.decode(o, ph, q); Lpr, parts = PC.clip_loss(dp, vel, left, ddep, tg, W)
        if self.ep_on and a.lam > 0:
            with torch.no_grad(): r_, vv = PR.explicit_true(tg); hs, _ = self.ep(r_, vv, (kin - self.sp.kin_mu) / self.sp.kin_sd)
            Lm = (hn - hs).square().mean(); Lpr = Lpr + a.lam * Lm; parts['match'] = float(Lm)
        Lpr.backward(); self.tm['state'] += time.time() - t0; t1 = time.time()
        # (2) render
        u = float(torch.rand((), generator=self.cgen)); mode = 'none' if u < a.p_none else ('post' if float(torch.rand((), generator=self.cgen)) < a.p_post else 'prior')
        sig = self.H3.sig_of_u(min(max(float(torch.rand((), generator=self.cgen)), 0.02), 0.98), self.H3.VSHIFT)
        if mode == 'none' or arm == 'p0': R, skv, ex = None, None, {}
        else:
            st = self.state_all(ci, m, a.nref if (mode == 'prior' or arm == 'p3n') else 0, kv=(arm in ('p3x', 'p3xn') and mode == 'prior')); R, skv, ex = self.render_inputs(ci, st, mode, m)
        e = self.fm(ci, sig, self.gen, R, skv, True); Lr = e.mean(); parts['fm'] = float(Lr)
        if 'rec' in ex: Lr = Lr + a.w_rec * ex['rec']; parts['rec'] = float(ex['rec'])
        assert torch.isfinite(Lr) and torch.isfinite(Lpr), ('non-finite', ci, parts)
        Lr.backward(); gn = float(torch.nn.utils.clip_grad_norm_(self.p_shared, 1.0))
        if self.p_extra: torch.nn.utils.clip_grad_norm_(self.p_extra, 1.0)
        self.opt.step(); self.sch.step()
        torch.cuda.synchronize(); self.tm['render'] += time.time() - t1; self.tm['n'] += 1; self.step += 1
        return dict(loss=float(Lpr) + float(Lr), gn=gn, mode=mode, nR=0 if R is None else len(R['src']), **parts)

    # ---------------- validation: does the video listen to the state
    @torch.no_grad()
    def validate(self):
        a = self.a; o = {}; modes = ['prior', 'post', 'still', 'none'] if a.arm != 'p0' else ['none']
        for j, sg in enumerate([self.ss, 0.9]):
            acc = {md: dict(all=[], mot=[], still=[]) for md in modes}
            for ci in self.D['val']:
                m = self.mem(ci); st = self.state_all(ci, m, a.nref, kv=a.arm in ('p3x', 'p3xn')); mt = torch.from_numpy(self.MW.from_field(self._true_field(ci, st)).reshape(-1)).to(self.dev).float()
                for md in modes:
                    R, skv, _ = (None, None, None) if md == 'none' else self.render_inputs(ci, st, md, m, grad=False)
                    gen = torch.Generator(device=self.dev); gen.manual_seed(self.H3.eval_seed(ci, j)); e = self.fm(ci, sg, gen, R, skv, False)
                    acc[md]['all'].append(float(e.mean()))
                    if bool(mt.any()) and bool((1 - mt).any()): acc[md]['mot'].append(float((e * mt).sum() / mt.sum())); acc[md]['still'].append(float((e * (1 - mt)).sum() / (1 - mt).sum()))
            o['%.3f' % sg] = {md: {k: round(float(np.mean(v)), 5) if v else None for k, v in d.items()} for md, d in acc.items()}
        return o

    def _true_field(self, ci, st):
        """motion tokens from the TRUE displacement of the frame-16 owned tokens (scoring only)"""
        D = np.zeros((PC.TRO, PC.P, 2), np.float32); Dt = st['tg']['D'].cpu().numpy(); own = self.own.get(int(ci))
        for j, b in enumerate(st['bodies'].tolist()):
            toks = PR.body_tokens(own if own is not None else np.full(PC.P, -1), st['q'][j:j + 1].cpu(), torch.tensor([b]))[0].numpy(); D[:, toks] = Dt[j][:, None]
        return D

    # ---------------- checkpoint
    def trainables(self):
        d = dict(lora={k: dict(A=m.A.detach().cpu(), B=m.B.detach().cpu()) for k, m in self.lmods.items()}, typ=self.R.typ.detach().cpu(), sp=self.sp.state_dict())
        if self.ep_on: d['ep'] = self.ep.state_dict()
        if self.U_R is not None: d['U_R'] = self.U_R.state_dict()
        return d

    def load_trainables(self, d):
        with torch.no_grad():
            for k, m in self.lmods.items(): m.A.copy_(d['lora'][k]['A']); m.B.copy_(d['lora'][k]['B'])
            self.R.typ.copy_(d['typ'])
        self.sp.load_state_dict(d['sp'])
        if self.ep_on: self.ep.load_state_dict(d['ep'])
        if self.U_R is not None: self.U_R.load_state_dict(d['U_R'])

    def save(self, path):
        torch.save(dict(step=self.step, args=vars(self.a), tr=self.trainables(), opt=self.opt.state_dict(), sch=self.sch.state_dict(), best=self.best, hist=self.hist, perm=list(self.perm), tm=self.tm,
                        rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), cgen=self.cgen.get_state(), gen=self.gen.get_state())), path + '.tmp'); os.replace(path + '.tmp', path)

    def load(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False); self.load_trainables(ck['tr']); self.opt.load_state_dict(ck['opt']); self.sch.load_state_dict(ck['sch'])
        self.step, self.best, self.hist, self.perm, self.tm = ck['step'], ck['best'], ck['hist'], list(ck['perm']), ck['tm']
        torch.set_rng_state(ck['rng']['torch']); torch.cuda.set_rng_state(ck['rng']['cuda']); self.cgen.set_state(ck['rng']['cgen']); self.gen.set_state(ck['rng']['gen']); return ck

    def init_state(self):
        """the state pathway from a G1 checkpoint (every arm the same), or a fresh calibration"""
        if self.a.init_state:
            bk = torch.load(self.a.init_state, map_location='cpu', weights_only=False); self.sp.load_state_dict(bk['sp']); log('state pathway from %s (G1 step %s, val %s)' % (self.a.init_state, bk.get('step'), bk.get('val')))
            ga = bk.get('args', {})
            for k in ('read', 'rank', 'win', 'causal', 'mirror', 's_app', 'dh'):
                if k in ga: assert str(ga[k]) == str(getattr(self.a, {'rank': 'rank_s'}.get(k, k))), ('G1 checkpoint has another %s' % k, ga[k])
            return
        g = self.g; tr = self.D['train']; km, ks = PD.kin_stats(g, tr); cal = [tr[i] for i in torch.randperm(len(tr), generator=torch.Generator().manual_seed(7))[:8].tolist()]
        ms = [self.mem(c) for c in cal]; self.sp.set_static(float(np.mean([float(m['h0'].float().pow(2).mean().sqrt()) for m in ms])), km.to(self.dev), ks.to(self.dev)); taps = []
        for c, m in zip(cal, ms):
            bodies = PC.select_bodies(g['qm'][c], g['v0'][c], self.a.cap, torch.Generator().manual_seed(c)); tg, q, kin, base = self.inputs(c, bodies, m); B = len(bodies)
            with torch.no_grad(): taps.append(self.sp.s_pass(m, base, kin, torch.arange(B, device=self.dev), None, q[:, None].expand(B, NK, 2).contiguous(), self.geo, ret_taps=True))
        self.sp.calibrate(taps); log('state pathway calibrated fresh (no --init-state)')


@torch.no_grad()
def teacher_check(S, x0, eps, na, sig, sa):
    """the context-only PREDICTION path must not see the future truth (the teacher of the posterior / upper-bound path): with the context and
    both noises fixed, shuffle the clip's future truth (displacement, validity, future depth) over bodies and time; the prior state, its
    positions, the R rows, the state keys / values and the rendered velocity must stay bit-identical, while the targets do change. EPhys must
    not be called on the prior path (and must be, in a posterior step, where it is trained)."""
    a, g, dev, rig = S.a, S.g, S.dev, S.rig; ci = S.D['train'][0]; m = S.mem(ci); kvn = a.arm in ('p3x', 'p3xn'); calls = [0]
    hk = S.ep.register_forward_hook(lambda *x_: calls.__setitem__(0, calls[0] + 1)) if S.ep is not None else None
    def prior():
        st = S.state_all(ci, m, a.nref, kv=kvn); R, skv, _ = S.render_inputs(ci, st, 'prior', m, grad=False) if a.arm != 'p0' else (None, None, None)
        return st, R, skv, S.R(rig.noised(x0, eps, sig), sa * na, sig, sa, R, skv, False)
    st1, R1, skv1, y1 = prior(); c_prior = calls[0]; save = {k: g[k][ci].clone() for k in ('d', 'val', 'dep')}; Q = g['d'].shape[1]
    pb = torch.roll(torch.arange(Q, device=dev), 1); pt = torch.randperm(g['d'].shape[2], generator=torch.Generator().manual_seed(3)).to(dev)
    try:
        g['d'][ci] = save['d'][pb][:, pt]; g['val'][ci] = save['val'][pb][:, pt]; g['dep'][ci] = torch.cat([save['dep'][:, :1], save['dep'][pb][:, 1:][:, pt]], 1)      # frame-16 depth kept
        st2, R2, skv2, y2 = prior(); c_prior = calls[0]                                          # EPhys calls over BOTH prior passes
    finally:
        for k, v in save.items(): g[k][ci] = v
    mx = lambda u, v: float((u.float() - v.float()).abs().max()) if (u is not None and v is not None and u.numel()) else 0.0
    o = dict(h=mx(st1['h'], st2['h']), positions=mx(st1['ph'], st2['ph']), render_out=mx(y1, y2), targets_changed=mx(st1['tg']['D'], st2['tg']['D']), ephys_calls_prior_path=c_prior)
    if R1 is not None: o.update(rows_same=bool(torch.equal(R1['src'], R2['src'])), row_pos=mx(R1['pos'], R2['pos']), row_add=mx(R1.get('add'), R2.get('add')))
    if skv1 is not None: o['state_kv'] = max(max(mx(k1, k2), mx(v1, v2)) for (k1, v1), (k2, v2) in zip(skv1, skv2))
    if S.ep_on:
        st = S.state_all(ci, m, 0); n0 = calls[0]; S.render_inputs(ci, st, 'post', m, grad=False); o['ephys_calls_post_path'] = calls[0] - n0
    if hk is not None: hk.remove()
    log('CHECK teacher (prediction path vs shuffled future truth; every number must be 0, targets_changed > 0):', o)
    assert o['targets_changed'] > 0 and o['h'] == 0 and o['positions'] == 0 and o['render_out'] == 0 and o['ephys_calls_prior_path'] == 0, o
    assert o.get('rows_same', True) and o.get('row_pos', 0) == 0 and o.get('row_add', 0) == 0 and o.get('state_kv', 0) == 0, o
    if S.ep_on: assert o['ephys_calls_post_path'] > 0, 'the call counter is not sensitive'
    return o


def smoke_checks(S, out):
    """render forward parity and gradient routing (GPU)"""
    rig, dev, a = S.rig, S.dev, S.a; res = {}; ci = S.D['train'][0]; x0 = S.D['lat'](ci); gen = torch.Generator(device=dev).manual_seed(5); eps, na = rig.draw(gen); sig = 0.9; sa = rig.audio_sigma(sig)
    with torch.no_grad():
        old = PC.render_lora_scale(S.T, 0.0); y0 = rig.forward(rig.noised(x0, eps, sig), sa * na, sig, sa)[0]; y1 = S.R(rig.noised(x0, eps, sig), sa * na, sig, sa, None, None, False); PC.restore_scale(old)
    res['render_vs_rig_forward'] = float((y0 - y1).abs().max() / y0.abs().max()); log('CHECK RenderH3 (no rows) vs Rig.forward, frozen H3:', res['render_vs_rig_forward']); assert res['render_vs_rig_forward'] < 1e-3
    m = S.mem(ci); st = S.state_all(ci, m, a.nref, kv=True)
    with torch.no_grad():
        R, skv, _ = S.render_inputs(ci, st, 'prior', m) if a.arm not in ('p0',) else (None, None, None)
        if skv is None and st['skv'] is not None: skv = st['skv']
        z = [(k[:, :0], v[:, :0]) for k, v in skv]; ya = S.R(rig.noised(x0, eps, sig), sa * na, sig, sa, R, None, False); yb = S.R(rig.noised(x0, eps, sig), sa * na, sig, sa, R, z, False)
        yc = S.R(rig.noised(x0, eps, sig), sa * na, sig, sa, R, skv, False)
    res['kvproc_empty_extra'] = float((ya - yb).abs().max() / ya.abs().max()); res['kvproc_state_effect'] = float((ya - yc).abs().max() / ya.abs().max())
    log('CHECK KVProc: zero extra keys == no extra (%.2e); state keys change the output (%.2e); R rows %d' % (res['kvproc_empty_extra'], res['kvproc_state_effect'], 0 if R is None else len(R['src'])))
    assert res['kvproc_empty_extra'] < 1e-2 and res['kvproc_state_effect'] > 0
    res['teacher'] = teacher_check(S, x0, eps, na, sig, sa)
    w0 = [float(p.float().sum()) for p in list(S.T.parameters())[::300] if not p.requires_grad]
    r = S.train_step(); w1 = [float(p.float().sum()) for p in list(S.T.parameters())[::300] if not p.requires_grad]
    res['grad'] = dict(frozen_changed=sum(x != y for x, y in zip(w0, w1)), render_lora_B_grad=sum(int(m.B.grad is not None and float(m.B.grad.abs().sum()) > 0) for m in S.lmods.values()), n_render_lora=len(S.lmods), mode=r['mode'], nR=r['nR'])
    log('CHECK gradients after one step:', res['grad']); assert res['grad']['frozen_changed'] == 0
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    for _ in range(3): S.train_step()
    res['step_sec'] = round((time.time() - t0) / 3, 2); res['peak_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1); log('CHECK 3 steps: %.2f s/step, peak %.1f GB' % (res['step_sec'], res['peak_gb']))
    p = out + '/ck_resume.pt'; S.save(p); S.train_step(); a1 = {k: v.clone() for k, v in S.sp.state_dict().items()}; S.load(p); S.train_step(); a2 = S.sp.state_dict()
    res['resume_max_diff'] = max(float((a1[k].float() - a2[k].float()).abs().max()) for k in a1); os.remove(p); log('CHECK resume: %.2e' % res['resume_max_diff']); assert res['resume_max_diff'] < 1e-3
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--arm', required=True, choices=ARMS); ap.add_argument('--out', default=DW + '/runs/lpd-s5'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub30/lpd'); ap.add_argument('--extra', default=DW + '/data/nvsynth/nvx30/lpd')
    ap.add_argument('--init-render', default=DW + '/runs/lpd-carry/carry-lora-30/ckpt.pt'); ap.add_argument('--init-state', default='')
    ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--lr-s', type=float, default=5e-5); ap.add_argument('--lr-h', type=float, default=1e-4)
    ap.add_argument('--rank-s', type=int, default=16); ap.add_argument('--alpha-s', type=float, default=16.0); ap.add_argument('--read', default='36,42'); ap.add_argument('--dh', type=int, default=256)
    ap.add_argument('--win', type=int, default=3); ap.add_argument('--causal', default='markov'); ap.add_argument('--mirror', default='s1'); ap.add_argument('--s-app', default='centre')
    ap.add_argument('--nref', type=int, default=4); ap.add_argument('--cap', type=int, default=24); ap.add_argument('--cap-render', type=int, default=96)
    ap.add_argument('--p-post', type=float, default=0.7); ap.add_argument('--p-none', type=float, default=0.1); ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--w-rec', type=float, default=1.0)
    ap.add_argument('--s-lo', type=float, default=0.7); ap.add_argument('--val-every', type=int, default=1000); ap.add_argument('--nval', type=int, default=16); ap.add_argument('--save-every', type=int, default=250); ap.add_argument('--log-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--budget-min', type=float, default=0); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); t_start = time.time()
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    S = PS(a); S.D['val'] = S.D['val'][:a.nval]; ckl = out + '/ckpt_last.pt'; checks = None
    if os.path.exists(ckl) and not a.smoke:
        ck = S.load(ckl); log('RESUMED from %s at step %d' % (ckl, S.step))
        assert {k: v for k, v in ck['args'].items() if k != 'budget_min'} == {k: v for k, v in vars(a).items() if k != 'budget_min'}, 'the checkpoint was written with other arguments'
    else: S.init_state()
    if a.smoke: checks = smoke_checks(S, out); S.step = 0
    v0 = S.validate() if not os.path.exists(ckl) or a.smoke else None
    if v0 is not None: log('VAL step 0:', json.dumps(v0)); S.hist.append(dict(step=0, val=v0))
    lf = open(out + '/log.jsonl', 'a'); acc = []; t_loop = time.time(); s0 = S.step; torch.cuda.reset_peak_memory_stats()
    while S.step < a.steps:
        r = S.train_step(); acc.append(r)
        if S.step % a.log_every == 0:
            mk = lambda k: float(np.mean([x[k] for x in acc[-a.log_every:] if k in x])) if any(k in x for x in acc[-a.log_every:]) else float('nan')
            log('step %d fm %.5f traj %.4f match %.4f rec %.4f gn %.2f rows %.0f | %.2f s/step (state %.2f render %.2f) peak %.1f GB' % (S.step, mk('fm'), mk('traj'), mk('match'), mk('rec'), mk('gn'), mk('nR'),
                (time.time() - t_loop) / max(1, S.step - s0), S.tm['state'] / max(1, S.tm['n']), S.tm['render'] / max(1, S.tm['n']), torch.cuda.max_memory_allocated() / 2 ** 30))
        if S.step % a.val_every == 0 or S.step == a.steps:
            v = S.validate(); sel = v['0.900']['prior' if a.arm != 'p0' else 'none']['mot']
            rec = dict(step=S.step, sec=round(time.time() - t_start), val=v, s_per_step=round((time.time() - t_loop) / max(1, S.step - s0), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)); S.hist.append(rec); lf.write(json.dumps(rec) + '\n'); lf.flush()
            log('VAL step %d (motion tokens, sigma 0.9): %s' % (S.step, {md: v['0.900'][md]['mot'] for md in v['0.900']}))
            if sel < S.best['val']: S.best = dict(val=sel, step=S.step); torch.save(dict(tr=S.trainables(), step=S.step, val=sel, args=vars(a)), out + '/ckpt_best.pt')
            if not a.smoke: S.save(ckl)
        elif S.step % a.save_every == 0 and not a.smoke: S.save(ckl)
        if a.budget_min and (time.time() - t_start) > a.budget_min * 60 and S.step < a.steps: S.save(ckl); log('TIME_BUDGET_SAVED step %d' % S.step); sys.exit(3)
    res = dict(name=a.name, args=vars(a), best=S.best, hist=S.hist, checks=checks, params_report=S.report, s_per_step=round((time.time() - t_loop) / max(1, S.step - s0), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
               state_s=round(S.tm['state'] / max(1, S.tm['n']), 3), render_s=round(S.tm['render'] / max(1, S.tm['n']), 3), max_rows=S.R.maxrows, sec=round(time.time() - t_start))
    json.dump(res, open(out + '/result.json', 'w'), indent=1); f9 = S.hist[-1]['val']['0.900']
    log('RESULT %s motion tokens at sigma 0.9: %s (best step %d)' % (a.name, {md: f9[md]['mot'] for md in f9}, S.best['step'])); log('RUN_DONE', a.name)


if __name__ == '__main__': main()

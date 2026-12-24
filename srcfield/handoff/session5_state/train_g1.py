#!/usr/bin/env python3
"""train_g1.py -- session 5, gate G1 of state_design.md: the Physical State Tokens' STATE PATHWAY alone, inside frozen MiniMax-H3 (no video
is generated, no render adapter). Question: are H3's own blocks (+ an S-only LoRA) a good evolution operator for a persistent per-body
state, compared with the read-out heads on kinematics + interaction (set_hist_only 1.603 / triggered 1.167, setst 1.605, hit AUC 0.93)?

One training step = one clip (pst_core docstring for the pathway):
  mirror   frozen H3 at sigma 1 on the clip with clip-fixed noise eps_M (no grad), K / V of the context rows at blocks 1..max(read)
  bodies   every valid body if <= --cap, else the cap / 2 fastest at the last context frame + a random draw (context only)
  unroll   n ~ U{0 .. nref - 1} refinement rounds WITHOUT gradient on the model's own state (never the truth), then one round WITH gradient
  loss     pst_core.clip_loss: displacement at every frame 1..90 (Huber, held after leaving = probe_h3's targets), 'left its place' BCE on the
           bodies still in the context (v0 <= 0.015), velocity, log depth ratio. No contact label, no future mask is used anywhere.
  controls K1 / K16 = pst_core.KinNet on the same kinematics, same rows, same loss: K1 on the same clip stream (matched budget), K16 on
           16 clips per step (a converged kinematic head). Neither sees H3.
Inference / scoring: nref rounds from C = (h = 0, p_hat = q); the state after the last round is THE prediction (rounds are also scored
one by one: 'is the refinement used'). Model selection on val (dyn ade68_c, last round); test scored once at the end with the best
checkpoint; metrics exactly as probe_h3 (train_dyn.score ade68_c all / triggered, hit1, hit AUC, onset error, false-move share) plus, on
test, the error on frames where the simulator mask says the body is hidden (occluded) vs visible.
Checkpoint: <out>/<name>/ckpt_last.pt every --save-every steps and at every validation (model, optimisers, schedule, RNG states, data
order); a rerun of the same command resumes from it. --budget-min: save and exit 3 before the Slurm limit. ckpt_best.pt = best val.
--smoke: limited data + the GPU checks (parity with H3's own forward and block, leak, mask causality, gradients, resume, memory, speed).
Output runs/lpd-s5/<name>/{result.json, log.jsonl, ckpt_last.pt, ckpt_best.pt, pred_test.npz}."""
import os, sys, json, time, math, argparse, copy
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
sys.path.insert(0, DW + '/srcfield/lpd'); sys.path.insert(0, HERE)
import pst_core as PC, pst_data as PD
from pst_core import NC, P, NK, EVF, EVI

REF = dict(all=1.603, triggered=1.167, setst_all=1.605, ev_auc=0.92, margin=0.05,        # state_design.md F0 (pre-registered); the AUC line is setst's '_ev_hit_auc' (0.92-0.94):
           disp_auc_ref=dict(set_hist_only=0.827, setst=0.865, setst_max=0.872))         # the 'left' logit AUC (LOCK_G1_session1.md §9); peak-displacement AUC references for the record
W = dict(left=0.5, vel=0.25, dep=0.25)


def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)


class G1:
    def __init__(self, a):
        import h3rig as H3, train_dyn as TD
        self.a = a; self.H3, self.TD = H3, TD; dev = self.dev = torch.device('cuda')
        D = PD.load(a.cache, a.extra, dev, a.limit); self.D = D; self.g = D['g']
        log('data: train %d / val %d / test %d clips (main %s, extra %s; ro30x4v used 3221 training clips)' % (len(D['train']), len(D['val']), len(D['test']), a.cache, a.extra))
        self.rig = rig = H3.Rig(a.model, dev, act_ckpt=False); self.T = rig.T
        self.lay = dict(rig.lay, vs=rig.vs, vi_cpu=rig.vi, ai_cpu=rig.ai); self.geo = PC.geometry(rig.lay, rig.vs)
        self.sp = PC.SPath(self.T, [int(x) for x in a.read.split(',')], a.rank, a.alpha, a.dh, a.win, a.causal, a.s_app, seed=a.seed)
        self.k1, self.k16 = PC.KinNet().to(dev), PC.KinNet().to(dev)
        gl, go = self.sp.groups()
        self.opt = torch.optim.AdamW(([dict(params=gl, lr=a.lr_lora, weight_decay=0.0)] if gl else []) + [dict(params=go, lr=a.lr, weight_decay=0.01)])      # --rank 0: no adapter group
        self.ok1 = torch.optim.AdamW(self.k1.parameters(), lr=3e-4, weight_decay=0.05); self.ok16 = torch.optim.AdamW(self.k16.parameters(), lr=3e-4, weight_decay=0.05)
        warm = min(100, max(1, a.steps // 10)); f = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, a.steps))))
        self.sch = [torch.optim.lr_scheduler.LambdaLR(o, f) for o in (self.opt, self.ok1, self.ok16)]
        self.cgen = torch.Generator().manual_seed(a.seed); self.kgen = torch.Generator().manual_seed(a.seed + 1); self.perm = []; self.step = 0
        self.best = dict(val=1e9, step=-1); self.bk1 = dict(val=1e9, step=-1, state=None); self.bk16 = dict(val=1e9, step=-1, state=None); self.hist = []
        self.tm = dict(mirror=0.0, spass=0.0, n=0)
        npar = sum(p.numel() for p in gl + go); log('state pathway: blocks 1..%d, read %s, LoRA_S rank %d (%.1f M adapter params, %.2f M other), window %d (%s), appearance %s, dh %d, mirror %s, nref %d' % (
            self.sp.nblk, self.sp.read, a.rank, sum(p.numel() for p in gl) / 1e6, sum(p.numel() for p in go) / 1e6, a.win, a.causal, a.s_app, a.dh, a.mirror, a.nref))

    # ---------------- per clip
    def mem(self, ci, lat=None):
        t0 = time.time(); eps, na = PD.mirror_noise(self.rig, ci); x0 = (lat or self.D['lat'])(ci)[:NC * P]
        old = PC.render_lora_scale(self.T, 0.0); m = PC.mirror(self.T, self.lay, x0, eps, na, self.rig.prm, self.a.mirror, self.sp.nblk); PC.restore_scale(old)
        torch.cuda.synchronize(); self.tm['mirror'] += time.time() - t0; self.tm['nm'] = self.tm.get('nm', 0) + 1; return m

    def inputs(self, ci, bodies, m):
        g = self.g; tg = PD.targets(g, ci, bodies); q = tg['q']; kin = PD.kin_raw(g, ci, bodies).float()
        tok = (q[:, 1].clamp(0, PC.GH - 1e-3).floor() * PC.GW + q[:, 0].clamp(0, PC.GW - 1e-3).floor()).long(); base = m['h0'][(NC - 1) * P + tok]
        return tg, q, kin, base

    def rollout(self, m, base, kin, q, perm, rounds, grad_last=False, qchunk=0):
        """rounds refinement rounds from C = (0, q); the last one with gradient if grad_last -> list of (h, o, ph_in) per round"""
        B = len(q); h = None; ph = q[:, None].expand(B, NK, 2).contiguous(); out = []
        for j in range(rounds):
            gr = grad_last and j == rounds - 1; hn, o = self.sp.s_pass(m, base, kin, perm, h, ph, self.geo, grad=gr, qchunk=qchunk); out.append((hn, o, ph))
            if j < rounds - 1:
                _, _, _, _, ph = PC.decode(o.detach(), ph, q); h = hn.detach()
        return out

    def kn(self, kin): return (kin - self.sp.kin_mu) / self.sp.kin_sd

    # ---------------- training
    def next_clip(self):
        if not self.perm: self.perm = [self.D['train'][i] for i in torch.randperm(len(self.D['train']), generator=self.cgen).tolist()]
        return self.perm.pop()

    def train_step(self):
        a, g, dev = self.a, self.g, self.dev; ci = self.next_clip(); m = self.mem(ci)
        bodies = PC.select_bodies(g['qm'][ci], g['v0'][ci], a.cap, self.cgen); tg, q, kin, base = self.inputs(ci, bodies, m); B = len(bodies)
        perm = torch.randperm(self.sp.eid.shape[0], generator=self.cgen)[:B].to(dev); n = int(torch.randint(a.nref, (1,), generator=self.cgen))
        t0 = time.time(); rr = self.rollout(m, base, kin, q, perm, n + 1, grad_last=True); hn, o, ph = rr[-1]
        dp, vel, left, ddep, _ = PC.decode(o, ph, q); loss, parts = PC.clip_loss(dp, vel, left, ddep, tg, W)
        assert torch.isfinite(loss), ('non-finite loss', ci, parts)
        self.opt.zero_grad(set_to_none=True); loss.backward(); gn = float(torch.nn.utils.clip_grad_norm_([p for gg in self.opt.param_groups for p in gg['params']], 1.0)); self.opt.step()
        torch.cuda.synchronize(); self.tm['spass'] += time.time() - t0; self.tm['n'] += 1
        # kinematic controls (no H3)
        def kstep(net, opt, clips_bodies):
            L = 0.0
            for (c_, b_) in clips_bodies:
                t_ = PD.targets(g, c_, b_); k_ = self.kn(PD.kin_raw(g, c_, b_).float()); o_ = net(k_); q_ = t_['q']
                d_, v_, l_, e_, _ = PC.decode(o_, q_[:, None].expand(len(q_), NK, 2), q_); L = L + PC.clip_loss(d_, v_, l_, e_, t_, W)[0]
            L = L / len(clips_bodies); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); return float(L)
        lk1 = kstep(self.k1, self.ok1, [(ci, bodies)])
        extra = [self.D['train'][int(i)] for i in torch.randint(len(self.D['train']), (a.kin_bs - 1,), generator=self.kgen)]
        lk16 = kstep(self.k16, self.ok16, [(ci, bodies)] + [(c_, PC.select_bodies(g['qm'][c_], g['v0'][c_], a.cap, self.kgen)) for c_ in extra])
        for s in self.sch: s.step()
        self.step += 1; return dict(loss=float(loss), gn=gn, n=n, B=B, k1=lk1, k16=lk16, **parts)

    # ---------------- evaluation
    @torch.no_grad()
    def predict(self, clips, rounds, kin_nets=()):
        """-> dict(rounds = [pred (n, Q, 22, 2) per round], left = ['left its place' logit at the 22 scored frames (n, Q, 22) per round: the logit
        of the latent row that contains the frame], dh = mean |h_r - h_{r-1}| / |h_r| per round, kin = {name: pred}, kin_left = {name: logits});
        every valid body of every clip (a clip without a valid body is skipped: it has nothing to score)"""
        g, dev = self.g, self.dev; Q = g['q'].shape[1]; n = len(clips); R = [torch.zeros(n, Q, len(EVF), 2, device=dev) for _ in range(rounds)]
        LG = [torch.full((n, Q, len(EVF)), -1e4, device=dev) for _ in range(rounds)]; KP = {nm: torch.zeros(n, Q, len(EVF), 2, device=dev) for nm, _ in kin_nets}
        KL = {nm: torch.full((n, Q, len(EVF)), -1e4, device=dev) for nm, _ in kin_nets}; dh = np.zeros(rounds); nb = 0; rows = PC.FR_ROW[EVI].to(dev)
        for i, ci in enumerate(clips):
            bodies = g['qm'][ci].nonzero()[:, 0].cpu(); B = len(bodies)
            if B == 0: continue
            m = self.mem(ci); tg, q, kin, base = self.inputs(ci, bodies, m); perm = torch.arange(B, device=dev); bd = bodies.to(dev)
            rr = self.rollout(m, base, kin, q, perm, rounds, qchunk=4096); hp = None
            for j, (hn, o, ph) in enumerate(rr):
                dp, _, left, _, _ = PC.decode(o, ph, q); R[j][i, bd] = PC.frames_of(dp)[:, EVI]; LG[j][i, bd] = left[:, rows]
                if hp is not None: dh[j] += float((hn - hp).norm(dim=-1).mean() / hn.norm(dim=-1).mean().clamp(min=1e-8)) * B
                hp = hn
            nb += B
            for nm, net in kin_nets:
                o_ = net(self.kn(kin)); d_, _, l_, _, _ = PC.decode(o_, q[:, None].expand(B, NK, 2), q); KP[nm][i, bd] = PC.frames_of(d_)[:, EVI]; KL[nm][i, bd] = l_[:, rows]
        return dict(rounds=R, left=LG, dh=[round(float(x) / max(1, nb), 5) for x in dh], kin=KP, kin_left=KL)

    def metrics(self, pred, clips, left=None, occ=None):
        """probe_h3's numbers for pred (n, Q, 22, 2) on `clips` (all valid bodies)"""
        TD, g, dev = self.TD, self.g, self.dev; it = torch.tensor(clips, device=dev); s = TD.score(pred, g, it)
        o = dict(all=s['dyn']['ade68_c'], triggered=s['triggered']['ade68_c'], moving=s['moving']['ade68_c'], static_mag68=s['static']['mag68'], fde68=s['dyn']['fde68'], n_trig=s['triggered']['n'])
        Y = torch.stack([TD.held_d(g, int(c))[:, EVI] for c in clips]); ev = torch.tensor(EVF, device=dev); vfi = g['val'][it][:, :, EVI] & (ev <= TD.TTR)
        cls, qm = g['cls'][it], g['qm'][it]; nle = int((ev <= TD.TTR).sum())
        mv = ((Y.norm(dim=-1) > 0.5) & vfi); on = torch.where(mv.any(-1), mv.double().argmax(-1), torch.full(mv.shape[:2], 99., device=dev, dtype=torch.float64))
        tgm = qm & (cls == 2) & (on < 99); st = qm & ((cls == 0) | (cls == 2)); pn = pred.norm(dim=-1)
        pk = (pn * vfi.float()).amax(-1); pv = (pn > 0.5) & vfi; pon = torch.where(pv.any(-1), pv.double().argmax(-1), torch.full(pv.shape[:2], float(nle), device=dev, dtype=torch.float64))
        o['hit_auc'] = PC.auc(pk[st], (cls == 2)[st]); o['n_still'] = int(st.sum()); o['n_onset'] = int(tgm.sum())
        if bool(tgm.any()): o['onset_err_fr'] = float((pon[tgm] - on[tgm]).abs().mean() * 4.0); o['onset_pred_share'] = float(pv[tgm].any(-1).double().mean())
        sm = qm & (cls == 0); o['false_move_share'] = float(pv[sm].any(-1).double().mean()) if bool(sm.any()) else float('nan')
        if left is not None:                                                             # probe_h3 evrep / setst '_ev_*': the 'left' logit at the valid scored frames <= 68
            lg = left.masked_fill(~vfi, -1e9); said = (lg > 0) & vfi; sa_ = said.any(-1); pe = torch.where(sa_, said.double().argmax(-1), torch.full(sa_.shape, float(nle), device=dev, dtype=torch.float64))
            o['ev_auc'] = PC.auc(lg.amax(-1)[st], tgm[st]); o['ev_auc_cls2'] = PC.auc(lg.amax(-1)[st], (cls == 2)[st])
            if bool(tgm.any()): o['ev_onset_err_fr'] = float((pe[tgm] - on[tgm]).abs().mean() * 4.0); o['ev_pred_share'] = float(sa_[tgm].double().mean())
            o['ev_false_share'] = float(sa_[sm].double().mean()) if bool(sm.any()) else float('nan')
        e = (pred - Y).norm(dim=-1); w = vfi & (qm & (cls > 0))[..., None]; cnt = w.sum(-1); hs = []
        for i in range(len(clips)):
            hb = cnt[i] > 0
            if bool(hb.any()): hs.append(float((((e[i] <= 1.0) & w[i]).sum(-1)[hb].double() / cnt[i][hb]).mean()))
        o['hit1'] = float(np.mean(hs)) if hs else float('nan')
        if occ is not None:                                                              # test only: the simulator mask says hidden / visible
            pos = g['q'][it][:, :, None] + Y; inside = (pos[..., 0] >= 0) & (pos[..., 0] <= PC.GW) & (pos[..., 1] >= 0) & (pos[..., 1] <= PC.GH)
            for nm, sel in (('all', qm), ('dyn', qm & (cls > 0)), ('static', qm & (cls == 0))):
                eo, ev_, no, nv = [], [], 0, 0
                for i, c in enumerate(clips):
                    if int(c) not in occ: continue
                    cnts = torch.from_numpy(occ[int(c)]).to(dev)[:, :pos.shape[1]]; vis16 = cnts[0] > 0; hid = (cnts[1:] == 0).t()
                    base_ = vfi[i] & inside[i] & (sel[i] & vis16)[:, None]; mo = base_ & hid; mvv = base_ & ~hid
                    if bool(mo.any()): eo.append(float(e[i][mo].mean())); no += int(mo.sum())
                    if bool(mvv.any()): ev_.append(float(e[i][mvv].mean())); nv += int(mvv.sum())
                o['occ_%s' % nm] = dict(ade_hidden=float(np.mean(eo)) if eo else float('nan'), ade_visible=float(np.mean(ev_)) if ev_ else float('nan'), n_hidden=no, n_visible=nv, clips_hidden=len(eo))
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}

    def validate(self):
        a = self.a; pr = self.predict(self.D['val'], a.nref, [('k1', self.k1), ('k16', self.k16)])
        per = [self.metrics(p, self.D['val'], pr['left'][j]) for j, p in enumerate(pr['rounds'])]
        k1 = self.metrics(pr['kin']['k1'], self.D['val'], pr['kin_left']['k1']); k16 = self.metrics(pr['kin']['k16'], self.D['val'], pr['kin_left']['k16'])
        return dict(rounds=per, dh=pr['dh'], k1=k1, k16=k16)

    # ---------------- checkpoint
    def state(self):
        return dict(step=self.step, args=vars(self.a), sp=self.sp.state_dict(), k1=self.k1.state_dict(), k16=self.k16.state_dict(), opt=self.opt.state_dict(), ok1=self.ok1.state_dict(), ok16=self.ok16.state_dict(),
                    sch=[s.state_dict() for s in self.sch], best=self.best, bk1=self.bk1, bk16=self.bk16, hist=self.hist, perm=list(self.perm), tm=self.tm,
                    rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), cgen=self.cgen.get_state(), kgen=self.kgen.get_state()))

    def save(self, path):
        torch.save(self.state(), path + '.tmp'); os.replace(path + '.tmp', path)

    def load(self, path):
        ck = torch.load(path, map_location='cpu', weights_only=False); self.sp.load_state_dict(ck['sp']); self.k1.load_state_dict(ck['k1']); self.k16.load_state_dict(ck['k16'])
        self.opt.load_state_dict(ck['opt']); self.ok1.load_state_dict(ck['ok1']); self.ok16.load_state_dict(ck['ok16'])
        for s, sd in zip(self.sch, ck['sch']): s.load_state_dict(sd)
        self.step, self.best, self.bk1, self.bk16, self.hist, self.perm, self.tm = ck['step'], ck['best'], ck['bk1'], ck['bk16'], ck['hist'], list(ck['perm']), ck['tm']
        torch.set_rng_state(ck['rng']['torch']); torch.cuda.set_rng_state(ck['rng']['cuda']); self.cgen.set_state(ck['rng']['cgen']); self.kgen.set_state(ck['rng']['kgen']); return ck

    # ---------------- calibration (fresh runs only)
    @torch.no_grad()
    def calibrate(self, ncal=8):
        g = self.g; tr = self.D['train']; km, ks = PD.kin_stats(g, tr); cal = [tr[i] for i in torch.randperm(len(tr), generator=torch.Generator().manual_seed(7))[:ncal].tolist()]
        ms = [self.mem(c) for c in cal]; rms = float(np.mean([float(m['h0'].float().pow(2).mean().sqrt()) for m in ms])); self.sp.set_static(rms, km.to(self.dev), ks.to(self.dev)); taps = []
        for c, m in zip(cal, ms):
            bodies = PC.select_bodies(g['qm'][c], g['v0'][c], self.a.cap, torch.Generator().manual_seed(c)); tg, q, kin, base = self.inputs(c, bodies, m); B = len(bodies)
            taps.append(self.sp.s_pass(m, base, kin, torch.arange(B, device=self.dev), None, q[:, None].expand(B, NK, 2).contiguous(), self.geo, ret_taps=True))
        self.sp.calibrate(taps); log('calibration on %d training clips: appearance rms %.4f; S-row channel sd median per read block %s, max %s' % (
            ncal, rms, [round(float(s.median()), 3) for s in self.sp.ch_sd], [round(float(s.max()), 1) for s in self.sp.ch_sd]))


# ------------------------------------------------------------------ GPU checks (--smoke)
def smoke_checks(G, out):
    """returns a dict of measured numbers; asserts the hard properties"""
    T, rig, dev, g, a = G.T, G.rig, G.dev, G.g, G.a; res = {}; ci = G.D['train'][0]
    # (1) the mirror is H3's own forward: captured block inputs vs h3rig.Rig.tap on rig.forward at sigma 1
    tb = [1, 21, G.sp.nblk]; rig.tap(tb); eps, na = PD.mirror_noise(rig, ci); x0 = G.D['lat'](ci); held = PC.CTX_T * x0[:NC * P] + (1 - PC.CTX_T) * eps[:NC * P]
    sa = rig.audio_sigma(1.0); rig.forward(torch.cat([held, eps[NC * P:]], 0), sa * na, 1.0, sa); ref = {b: rig.taps_ctx[b].reshape(NC * P, -1).clone() for b in tb}; rig._tap_on = False
    lay = dict(G.lay, _cap=[b - 1 for b in tb]); m = PC.mirror(T, lay, x0[:NC * P], eps, na, rig.prm, 's1', G.sp.nblk)
    res['mirror_vs_rig_forward'] = {b: float(((m['cap'][b - 1] - ref[b]) / ref[b].std(0).clamp(min=1e-3)).abs().max()) for b in tb}; log('CHECK mirror vs Rig.forward (max diff in units of each channel sd, per block input):', res['mirror_vs_rig_forward'])
    assert all(v < 1e-3 for v in res['mirror_vs_rig_forward'].values()), res['mirror_vs_rig_forward']
    # (2) s_block (split: memory K / V + S queries) vs H3's own block on the joint sequence with the boolean mask
    l = 20; blk = T.transformer_blocks[l]
    mm = PC.mirror(T, dict(G.lay, _cap=[l]), x0[:NC * P], eps, na, rig.prm, 's1', G.sp.nblk); hM = mm['cap'][l].to(torch.bfloat16)[None]
    bodies = g['qm'][ci].nonzero()[:, 0][:4].cpu(); tg, q, kin, base = G.inputs(ci, bodies, mm); B = len(bodies)
    xs = G.sp.s_input(base, kin, torch.randn(B, NK, G.sp.dh, device=dev), torch.arange(B, device=dev)); ph = q[:, None].expand(B, NK, 2) + torch.randn(B, NK, 2, device=dev)
    posS = PC.s_positions(ph, G.geo); posM = G.lay['position_ids'][G.lay['vs']:G.lay['vs'] + NC * P].float(); temb = PC.time_emb(T, PC.clean_t()); mod = PC.block_mod(blk, temb, 0)
    ropeS, ropeM = T.rope(posS), T.rope(posM); maskS = PC.s_mask(B, NC * P, a.win, a.causal, dev)
    with torch.no_grad():
        ys = PC.s_block(blk, xs, PC.kv_mem(blk, hM, mod, ropeM), mod, ropeS, maskS, {})
        L = NC * P + B * NK; mfull = torch.zeros(L, L, dtype=torch.bool, device=dev); mfull[:NC * P, :NC * P] = True; mfull[NC * P:] = maskS
        yj = blk(torch.cat([hM, xs], 1), temb, torch.zeros(L, dtype=torch.long, device=dev), T.rope(torch.cat([posM, posS], 0)), mfull[None, None])[:, NC * P:]
    res['s_block_vs_h3_block'] = float((ys - yj).float().norm() / (yj - xs).float().norm()); log('CHECK s_block vs H3 block with mask (|difference| / |block update|): %.2e' % res['s_block_vs_h3_block']); assert res['s_block_vs_h3_block'] < 2e-2
    # (3) leak: the state does not depend on the sampling noise / RNG, nor on the clip's future latents; it does depend on the mirror noise
    def state_of(lat=None, ci_noise=None):
        if ci_noise is not None:
            e2, n2 = rig.draw(torch.Generator(device=dev).manual_seed(ci_noise)); mm_ = PC.mirror(T, G.lay, (lat or G.D['lat'])(ci)[:NC * P], e2, n2, rig.prm, a.mirror, G.sp.nblk)
        else: mm_ = G.mem(ci, lat)
        bb = g['qm'][ci].nonzero()[:, 0].cpu(); tg_, q_, k_, b_ = G.inputs(ci, bb, mm_); rr = G.rollout(mm_, b_, k_, q_, torch.arange(len(bb), device=dev), a.nref)
        return rr[-1][0], rr[-1][1]
    h1, o1 = state_of(); torch.manual_seed(12345); torch.cuda.manual_seed(999); _ = torch.randn(1000, device=dev); h2, o2 = state_of()
    fut = lambda c: torch.cat([G.D['lat'](c)[:NC * P], torch.randn(PC.NFU * P, 96, device=dev) * 3.0], 0); h3, o3 = state_of(fut); h4, o4 = state_of(None, 4242)
    res['leak'] = dict(rng_changed=float((h1 - h2).abs().max()), future_latents_replaced=float((h1 - h3).abs().max()), mirror_noise_changed=float((h1 - h4).abs().max()))
    log('CHECK leak (max |delta h|; first two must be 0, the third > 0 unless the pathway sees no image):', res['leak']); assert res['leak']['rng_changed'] == 0.0 and res['leak']['future_latents_replaced'] == 0.0
    assert res['leak']['mirror_noise_changed'] > 0 or (a.mirror == 'none' and a.s_app == 'none'), 'the check is not sensitive: the state does not depend on the mirror at all'
    # (4) mask causality inside one round: perturbing the state of rows k >= 14 leaves rows k < 14 unchanged; the bidirectional mask does not
    bb = g['qm'][ci].nonzero()[:, 0].cpu(); mm_ = G.mem(ci); tg_, q_, k_, b_ = G.inputs(ci, bb, mm_); B = len(bb); pe = torch.arange(B, device=dev)
    hp = torch.randn(B, NK, G.sp.dh, device=dev); php = q_[:, None].expand(B, NK, 2).contiguous(); hp2 = hp.clone(); hp2[:, 14:] += torch.randn_like(hp2[:, 14:])
    _, oa = G.sp.s_pass(mm_, b_, k_, pe, hp, php, G.geo); _, ob = G.sp.s_pass(mm_, b_, k_, pe, hp2, php, G.geo); cz = G.sp.causal; G.sp.causal = 'bidir'
    _, oc = G.sp.s_pass(mm_, b_, k_, pe, hp, php, G.geo); _, od = G.sp.s_pass(mm_, b_, k_, pe, hp2, php, G.geo); G.sp.causal = cz
    res['mask'] = dict(past_rows_change=float((oa[:, :14] - ob[:, :14]).abs().max()), future_rows_change=float((oa[:, 14:] - ob[:, 14:]).abs().max()), bidir_past_rows_change=float((oc[:, :14] - od[:, :14]).abs().max()))
    log('CHECK Markov mask (past rows must not change; head is zero-initialised, so the deltas are measured on the h features):', res['mask'])
    ha, _ = G.sp.s_pass(mm_, b_, k_, pe, hp, php, G.geo); hb, _ = G.sp.s_pass(mm_, b_, k_, pe, hp2, php, G.geo); G.sp.causal = 'bidir'; hc, _ = G.sp.s_pass(mm_, b_, k_, pe, hp, php, G.geo); hd, _ = G.sp.s_pass(mm_, b_, k_, pe, hp2, php, G.geo); G.sp.causal = cz
    res['mask_h'] = dict(past=float((ha[:, :14] - hb[:, :14]).abs().max()), future=float((ha[:, 14:] - hb[:, 14:]).abs().max()), bidir_past=float((hc[:, :14] - hd[:, :14]).abs().max()))
    log('CHECK Markov mask on h:', res['mask_h']); assert res['mask_h']['future'] > 0 and res['mask_h']['past'] <= 1e-3 * res['mask_h']['future'] and res['mask_h']['bidir_past'] > 1e-2 * res['mask_h']['future']
    # (5) gradients: S adapter and heads get them, H3 does not change
    w0 = {k: v.detach().float().sum().item() for k, v in list(T.named_parameters())[::200]}; nreq = sum(p.requires_grad for p in T.parameters())
    r = G.train_step(); gB = [float(b.grad.abs().sum()) if b.grad is not None else 0.0 for b in G.sp.lora.B]; gA = [float(x.grad.abs().sum()) if x.grad is not None else 0.0 for x in G.sp.lora.A]
    G.opt.zero_grad(set_to_none=True); r2 = G.train_step(); gB2 = [float(b.grad.abs().sum()) if b.grad is not None else 0.0 for b in G.sp.lora.B]
    w1 = {k: v.detach().float().sum().item() for k, v in list(T.named_parameters())[::200]}
    res['grad'] = dict(h3_params_requiring_grad=nreq, h3_weights_changed=sum(w0[k] != w1[k] for k in w0), lora_B_with_grad_step1=sum(x > 0 for x in gB), lora_A_with_grad_step1=sum(x > 0 for x in gA), lora_B_with_grad_step2=sum(x > 0 for x in gB2), note='step 1: the head is zero, so nothing below it gets a gradient; step 2: every B must', n_lora=len(gB), head_grad=float(G.sp.head.weight.grad.abs().sum()), loss=[r['loss'], r2['loss']])
    log('CHECK gradients:', res['grad']); assert nreq == 0 and res['grad']['h3_weights_changed'] == 0 and (a.rank == 0 or res['grad']['lora_B_with_grad_step2'] == len(gB))
    # (6) resume: steps 3-4 from a saved state twice
    p = out + '/ckpt_resume_test.pt'; G.save(p); G.train_step(); G.train_step(); sa_ = {k: v.detach().clone() for k, v in G.sp.state_dict().items()}; st_a = G.step
    G.load(p); G.train_step(); G.train_step(); sb_ = G.sp.state_dict(); res['resume'] = dict(max_param_diff=max(float((sa_[k].float() - sb_[k].float()).abs().max()) for k in sa_), steps=(st_a, G.step))
    tol = max(1e-3, 5 * max(a.lr, a.lr_lora)); res['resume']['tol'] = tol
    os.remove(p); log('CHECK resume (max |param difference| after replaying 2 steps from a checkpoint; 0 = bitwise; GPU backward is not deterministic):', res['resume']); assert res['resume']['max_param_diff'] < tol and st_a == G.step
    # (7) memory on the largest test clip (every body), inference
    allt = PD.load(a.cache, '', dev, 0)['test'] if a.limit else G.D['test']; nb = [int(g['qm'][c].sum()) for c in allt]; cmax = allt[int(np.argmax(nb))]
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); G.predict([cmax], a.nref); res['infer_largest_clip'] = dict(clip=int(cmax), bodies=max(nb), sec=round(time.time() - t0, 1), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    log('CHECK inference on the test clip with the most bodies:', res['infer_largest_clip']); return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--out', default=DW + '/runs/lpd-s5'); ap.add_argument('--model', default=DW + '/models/MiniMaxAI__MiniMax-H3')
    ap.add_argument('--cache', default=DW + '/data/nvsynth/mt3sub30/lpd'); ap.add_argument('--extra', default=DW + '/data/nvsynth/nvx30/lpd')
    ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--lr-lora', type=float, default=1e-4); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=float, default=16.0); ap.add_argument('--read', default='36,42'); ap.add_argument('--dh', type=int, default=256)
    ap.add_argument('--win', type=int, default=3); ap.add_argument('--causal', default='markov', choices=['markov', 'full']); ap.add_argument('--mirror', default='s1', choices=['s1', 'ctx', 'none'])
    ap.add_argument('--s-app', default='centre', choices=['centre', 'none']); ap.add_argument('--nref', type=int, default=4); ap.add_argument('--cap', type=int, default=24)
    ap.add_argument('--kin-bs', type=int, default=16); ap.add_argument('--val-every', type=int, default=500); ap.add_argument('--save-every', type=int, default=250); ap.add_argument('--log-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--budget-min', type=float, default=0); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = '%s/%s' % (a.out, a.name); os.makedirs(out, exist_ok=True); t_start = time.time()
    if os.path.exists(out + '/result.json'): log('done already:', out); return
    G = G1(a); ckl = out + '/ckpt_last.pt'; checks = None
    if os.path.exists(ckl) and not a.smoke:
        ck = G.load(ckl); log('RESUMED from %s at step %d (best val %.4f at %d)' % (ckl, G.step, G.best['val'], G.best['step']))
        assert {k: v for k, v in ck['args'].items() if k not in ('budget_min',)} == {k: v for k, v in vars(a).items() if k not in ('budget_min',)}, 'the checkpoint was written with other arguments'
    else: G.calibrate(4 if a.smoke else 8)
    if a.smoke:                                                                          # the checks take training steps: snapshot before, restore after (step, optimisers, schedules, RNG, data order)
        G.save(out + '/pre_checks.pt'); checks = smoke_checks(G, out); G.load(out + '/pre_checks.pt'); os.remove(out + '/pre_checks.pt')
    lf = open(out + '/log.jsonl', 'a'); acc = []; t_loop = time.time(); s0 = G.step; torch.cuda.reset_peak_memory_stats()
    while G.step < a.steps:
        r = G.train_step(); acc.append(r)
        if G.step % a.log_every == 0:
            mk = lambda k: float(np.mean([x[k] for x in acc[-a.log_every:]]))
            log('step %d loss %.4f (traj %.4f left %.4f vel %.4f dep %.4f) gn %.2f | K1 %.4f K16 %.4f | %.2f s/step (mirror %.2f, state %.2f), peak %.1f GB' % (G.step, mk('loss'), mk('traj'), mk('left'), mk('vel'), mk('dep'), mk('gn'), mk('k1'), mk('k16'),
                (time.time() - t_loop) / max(1, G.step - s0), G.tm['mirror'] / max(1, G.tm.get('nm', 1)), G.tm['spass'] / max(1, G.tm['n']), torch.cuda.max_memory_allocated() / 2 ** 30))
        if G.step % a.val_every == 0 or G.step == a.steps:
            tv = time.time(); v = G.validate(); va = v['rounds'][-1]['all']
            rec = dict(step=G.step, sec=round(time.time() - t_start), val_sec=round(time.time() - tv), train={k: round(float(np.mean([x[k] for x in acc[-a.val_every:]])), 4) for k in ('loss', 'traj', 'left', 'vel', 'dep', 'k1', 'k16')}, val=v,
                       s_per_step=round((time.time() - t_loop) / max(1, G.step - s0), 3), peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)); G.hist.append(rec)
            vl = v['rounds'][-1]; log('VAL step %d: state all %.4f triggered %.4f ev_auc %s disp_auc %s (rounds %s) | K1 %.4f / %.4f ev_auc %s | K16 %.4f / %.4f ev_auc %s | dh %s' % (G.step, va, vl['triggered'], vl.get('ev_auc'), vl['hit_auc'],
                [r_['all'] for r_ in v['rounds']], v['k1']['all'], v['k1']['triggered'], v['k1'].get('ev_auc'), v['k16']['all'], v['k16']['triggered'], v['k16'].get('ev_auc'), v['dh']))
            vv = va if va == va else float('inf')                                    # a NaN validation never becomes the best, but the first validation always writes ckpt_best
            if G.best['step'] < 0 or vv < G.best['val']:
                G.best = dict(val=vv, step=G.step); torch.save(dict(sp=G.sp.state_dict(), step=G.step, val=va, args=vars(a)), out + '/ckpt_best.pt.tmp'); os.replace(out + '/ckpt_best.pt.tmp', out + '/ckpt_best.pt')
            if v['k1']['all'] < G.bk1['val']: G.bk1 = dict(val=v['k1']['all'], step=G.step, state=copy.deepcopy(G.k1.state_dict()))
            if v['k16']['all'] < G.bk16['val']: G.bk16 = dict(val=v['k16']['all'], step=G.step, state=copy.deepcopy(G.k16.state_dict()))
            if not a.smoke: G.save(ckl)
            lf.write(json.dumps(rec) + '\n'); lf.flush()                                   # after ckpt_last (which holds hist): a crash in between loses this line, never duplicates it
        elif G.step % a.save_every == 0 and not a.smoke: G.save(ckl)
        if a.budget_min and (time.time() - t_start) > a.budget_min * 60 and G.step < a.steps:
            G.save(ckl); log('TIME_BUDGET_SAVED step %d -> rerun the same command to resume' % G.step); sys.exit(3)
    sps = (time.time() - t_loop) / max(1, G.step - s0); peak = torch.cuda.max_memory_allocated() / 2 ** 30
    # test, once, with the best checkpoints
    bk = torch.load(out + '/ckpt_best.pt', map_location='cpu', weights_only=False); G.sp.load_state_dict(bk['sp'])
    if G.bk1['state'] is not None: G.k1.load_state_dict(G.bk1['state'])
    if G.bk16['state'] is not None: G.k16.load_state_dict(G.bk16['state'])
    te = G.D['test']; occ = PD.occlusion_counts(a.cache, set(te), G.g['q'].shape[1], G.D['stems']); pr = G.predict(te, a.nref, [('k1', G.k1), ('k16', G.k16)])
    tst = [G.metrics(p, te, pr['left'][j], occ if j == a.nref - 1 else None) for j, p in enumerate(pr['rounds'])]
    tk1 = G.metrics(pr['kin']['k1'], te, pr['kin_left']['k1'], occ); tk16 = G.metrics(pr['kin']['k16'], te, pr['kin_left']['k16'], occ); fin = tst[-1]
    ea = fin.get('ev_auc', float('nan'))
    gate = dict(ref=REF, pass_all=fin['all'] <= REF['all'] + REF['margin'], pass_triggered=fin['triggered'] <= REF['triggered'] + REF['margin'], pass_auc=bool(ea == ea and ea >= REF['ev_auc']),
                auc_used='ev_auc: max over the valid scored frames <= 68 of the left logit of the latent row containing the frame; positives = still-in-context bodies (cls 2) that pass 0.5 token at a scored frame (probe_h3 hitm); differs from setst _ev_hit_auc only in reading the logit of the latent row (f1 within 3 frames of the scored frame)',
                disp_auc=fin['hit_auc'])
    gate['verdict'] = 'G1_PASS' if (gate['pass_all'] and gate['pass_triggered'] and gate['pass_auc']) else 'G1_FAIL_F0'
    gate['vs_K16'] = dict(all=round(fin['all'] - tk16['all'], 4), triggered=round(fin['triggered'] - tk16['triggered'], 4)); gate['vs_K1'] = dict(all=round(fin['all'] - tk1['all'], 4), triggered=round(fin['triggered'] - tk1['triggered'], 4))
    Q = G.g['q'].shape[1]; np.savez(out + '/pred_test.tmp.npz', clips=np.array(te, np.int64), stems=np.array([G.D['stems'][c] for c in te]), frames=np.array(EVF, np.int64), D=pr['rounds'][-1].cpu().numpy(),
                                     D_k16=pr['kin']['k16'].cpu().numpy(), step=G.best['step'], ade68_c=fin['all'], triggered=fin['triggered'], head='pst-g1', train_clips=len(G.D['train']))
    os.replace(out + '/pred_test.tmp.npz', out + '/pred_test.npz')
    res = dict(name=a.name, args=vars(a), sizes=dict(train=len(G.D['train']), val=len(G.D['val']), test=len(te)), best=G.best, best_k1=dict(val=G.bk1['val'], step=G.bk1['step']), best_k16=dict(val=G.bk16['val'], step=G.bk16['step']),
               test_rounds=tst, test=fin, test_dh=pr['dh'], test_k1=tk1, test_k16=tk16, gate=gate, hist=G.hist, checks=checks, s_per_step=round(sps, 3), peak_gb=round(peak, 1),
               mirror_s=round(G.tm['mirror'] / max(1, G.tm.get('nm', 1)), 3), state_s=round(G.tm['spass'] / max(1, G.tm['n']), 3), emb_rms=float(G.sp.emb_rms), sec=round(time.time() - t_start))
    json.dump(res, open(out + '/result.json', 'w'), indent=1)
    log('RESULT %s test (best val step %d): state all %.4f triggered %.4f ev_auc %s (ref 0.92) disp_auc %s (ref 0.827 / 0.87) onset_err %s hit1 %s | rounds all %s | K1 %.4f / %.4f | K16 %.4f / %.4f | ref set_hist_only %.3f / %.3f -> %s' % (
        a.name, G.best['step'], fin['all'], fin['triggered'], fin.get('ev_auc'), fin['hit_auc'], fin.get('onset_err_fr'), fin['hit1'], [t['all'] for t in tst], tk1['all'], tk1['triggered'], tk16['all'], tk16['triggered'], REF['all'], REF['triggered'], gate['verdict']))
    if 'occ_all' in fin: log('RESULT %s hidden vs visible frames (all bodies): %s | K16 %s' % (a.name, fin['occ_all'], tk16.get('occ_all')))
    log('RUN_DONE', a.name)


if __name__ == '__main__': main()

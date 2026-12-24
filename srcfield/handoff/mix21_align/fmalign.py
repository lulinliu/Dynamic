#!/usr/bin/env python3
"""mix21_align/fmalign.py -- session 8 (2026-12-20): the hidden-state alignment plugin of arm `fmalign` (TRAIN_CONTRACT_ADD2 row fmalign; ADD1 §A:
one runner with fm / fm1k = session 3's srcfield/handoff/mix21_fm/arm_fm.Arm; the trainer calls make_arm(E)). Design: DESIGN.md (this folder);
interface: runs/mix21/align/INTERFACE.md.

What it adds to fm (training only; inference = plain fm, the plugin is never called: inference_noop() is True):
  tap      the OUTPUT of 1-based block 40 = the INPUT of transformer_blocks[40] = tap 41 (ADD2 / h3rig convention). Probe evidence: srcfield/
           EXPERIMENTS.md M27-8 (future-token event AUC peaks at layer 40, 0.875 at sigma 1), M25-A (future-trajectory read-out best at layers
           35-42). Only the 27 FUTURE latents' video rows ([NC*P:]); the graph is kept (live gradient into the render LoRA of blocks 1-40).
  target   align_targets.py: per future latent k and token, 12 channels of the REAL clip's local dynamics over the latent's 4-frame window (local
           DIS motion in 2 x 2 cells, global motion, change energy, warp residual) + a type map (static / displacement / appear). Fixed data:
           it cannot collapse; loss side only; built only for ids of a training snapshot / whitelist.
  head     per token (no spatial mixing, so the information has to be IN the token): LayerNorm(HD) -> Linear(HD, 512) -> GELU -> [concat 2*8
           Fourier features of sigma] -> Linear(528, 512) -> GELU -> Linear(512, 2 D) = (mu, raw variance). The output layer is ZERO-initialised:
           at step 0 mu = 0, v = 1 and the gradient of the alignment loss into the tap is exactly 0, so the step-0 LoRA gradient equals fm's.
  loss     beta-NLL (Seitzer et al. 2022, beta = 0.5): per element 0.5 ((z - mu)^2 / v + log v) times stopgrad(v)^beta; at high sigma / sigma ~ 1
           the head can report a large variance where the future is not determined by the prefix instead of being pushed to guess the exact
           future (the gradient into mu scales as v^(beta-1)). Token weights: static tokens (type 0) and moving tokens (types 1, 2) are
           averaged separately and weigh 1/2 each (a sample with one class only: that class alone), so "predict no motion" is not a cheap
           minimum. Total: lam * L_align, lam from the no-update calibration (CFG; the formal arm refuses an uncalibrated lam).
  monitors (logs, every step unless noted; all with the SAME hidden = the same noise draw)
           L, L_mov, L_sta, mse_mov, mse_sta, v_mov, v_sta, share_mov, sigma;
           matching advantage vs a time-shuffled copy of the SAME clip (adv_time: derangement of the 27 latents) and vs ANOTHER training clip of
           the same domain (adv_cross), on the union of moving tokens of the two targets: adv = mse(mu, z_other) - mse(mu, z_own), rel = adv /
           (mse_other + mse_own) in [-1, 1]; ~0 in expectation for a static or position-only predictor, > 0 only if the hidden carries this
           clip's per-time dynamics; rel_time_null / rel_cross_null = the same for the no-motion predictor mu = 0 on the same tokens (reference);
           gtap = |d(lam L)/d tap| (own head only, one autograd.grad), head weight norms;
           every MON_EVERY steps: variance, effective rank (exp entropy, participation ratio), n95, top-1 / top-3 principal-component share,
           temporal / spatial variance share of the tap (fixed random projection to 256 dims) and of the head features.
Randomness: only draw['aux_seed'] (cross-clip pick, time derangement); the head init uses a fixed seed (identical on every rank).
Never: backward, optimizer, file writes, changes to the forward, PIQ / Verified data.
  python3 fmalign.py selftest      (CPU; last line ARM_SELFTEST_OK <n> checks)"""
import os, sys, json, math, hashlib, traceback

import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__)); FMD = DW + '/srcfield/handoff/mix21_fm'
for _p in (HERE, FMD):
    if _p not in sys.path: sys.path.insert(0, _p)
import align_targets as AT

VERSION = 'mix21_align_v1b'
SELF = 'srcfield/handoff/mix21_align/fmalign.py'
TAG = 'mix21_align/v1'
NC, NL, P, D = AT.NC, AT.NL, AT.P, AT.D
NFU = NL - NC
TAP = 41                        # = output of 1-based block 40 (input of transformer_blocks[40])
CFG = dict(lam=0.12113819527716002, lam_status='calibrated',   # no-update job 1741176: lam = 0.25 / weighted median |grad_LoRA L_align(ref)| / |grad_LoRA L_FM| (= 2.0638); DESIGN.md section 5
           beta=0.5, vmin=0.01, d=512, nsig=8, head_lr=1e-4, mon_every=25, nproj=256, zclip=8.0,
           targets=(('runs/mix21/align/targets_v1/pilot_v1_human/INDEX.json', 'bfaa32cd3154139e38f7db3b64d232cea48f86329ca7ffe16195439e5134ffd9'),))
           # targets: ((INDEX.json path relative to the project root, sha256), ...), every pinned target cache, read lazily in build(); v1 = the pilot
           # (16 training ids, for session 1's dry run); v1b adds the formal 10k whitelist's index once it exists


class Refused(Exception):
    pass


def u32(*parts): return int.from_bytes(hashlib.sha256(json.dumps(list(parts), separators=(',', ':')).encode()).digest()[:4], 'big')


def sig_feat(sig, nsig, dev):
    f = math.pi * (2.0 ** torch.arange(nsig, dtype=torch.float32, device=dev)) * float(sig)
    return torch.cat([torch.sin(f), torch.cos(f)])


class Head(nn.Module):
    def __init__(self, HD, d=512, nsig=8, vmin=0.01, seed=0):
        super().__init__(); self.nsig, self.vmin = nsig, vmin
        self.ln = nn.LayerNorm(HD); self.l1 = nn.Linear(HD, d); self.l2 = nn.Linear(d + 2 * nsig, d); self.out = nn.Linear(d, 2 * D)
        g = torch.Generator().manual_seed(u32(TAG, 'head_init', int(seed)))
        with torch.no_grad():
            for lin in (self.l1, self.l2):
                b = 1.0 / math.sqrt(lin.in_features); lin.weight.copy_((torch.rand(lin.weight.shape, generator=g) * 2 - 1) * b); lin.bias.zero_()
            self.out.weight.zero_(); self.out.bias.zero_()
        self.v0 = math.log(math.expm1(1.0 - vmin))                                    # softplus^-1(1 - vmin): v = 1 at init

    def forward(self, h, sig):
        a = F.gelu(self.l1(self.ln(h)))
        s = sig_feat(sig, self.nsig, h.device).expand(h.shape[0], -1)
        a2 = F.gelu(self.l2(torch.cat([a, s], -1))); o = self.out(a2)
        return o[:, :D], self.vmin + F.softplus(o[:, D:] + self.v0), a2


def bnll_terms(mu, v, z, typ, beta):
    """-> (L, dict(L_mov, L_sta)): beta-NLL per element, mean per token, static / moving classes averaged separately, 1/2 each"""
    nll = 0.5 * ((z - mu) ** 2 / v + torch.log(v)); l_tok = (v.detach() ** beta * nll).mean(-1)
    mov = typ > 0; sta = ~mov; nm, ns = int(mov.sum()), int(sta.sum())
    Lm = l_tok[mov].mean() if nm else None; Ls = l_tok[sta].mean() if ns else None
    L = 0.5 * (Lm + Ls) if (nm and ns) else (Lm if nm else Ls)
    return L, dict(L_mov=Lm, L_sta=Ls)


def spectrum(X):
    """X (N, d) float -> dict(var, erank, pr, n95, top1, top3) of the token covariance (centred over N)"""
    X = X.double(); X = X - X.mean(0, keepdim=True); C = X.T @ X / max(1, X.shape[0] - 1)
    ev = torch.linalg.eigvalsh(C).clamp(min=0).flip(0); tot = float(ev.sum())
    if tot <= 0: return dict(var=0.0, erank=0.0, pr=0.0, n95=0, top1=0.0, top3=0.0)
    p = ev / tot; ent = float(-(p[p > 0] * p[p > 0].log()).sum())
    return dict(var=tot, erank=math.exp(ent), pr=tot ** 2 / float((ev ** 2).sum()), n95=int((torch.cumsum(p, 0) < 0.95).sum()) + 1, top1=float(p[0]), top3=float(p[:3].sum()))


def var_shares(X):
    """X (NFU, P, d): share of the total variance that is temporal (deviation from each token's mean over k) and spatial (from each latent's mean over tokens)"""
    X = X.double(); tot = float((X - X.mean((0, 1), keepdim=True)).pow(2).mean())
    if tot <= 0: return 0.0, 0.0
    return float((X - X.mean(0, keepdim=True)).pow(2).mean()) / tot, float((X - X.mean(1, keepdim=True)).pow(2).mean()) / tot


def derange(n, seed):
    g = torch.Generator().manual_seed(int(seed)); p = torch.randperm(n, generator=g)
    for i in range(n):
        if int(p[i]) == i: j = (i + 1) % n; p[i], p[j] = p[j].clone(), p[i].clone()
    assert all(int(p[i]) != i for i in range(n)); return p


class MemStore:
    """in-memory TargetStore (self-test / synthetic): ids -> (z (NFU, P, D) float32, typ (NFU, P) uint8), domains"""
    def __init__(self, items): self.items = items
    def has(self, i): return i in self.items
    def ids(self, domain=None): return sorted(i for i, r in self.items.items() if domain is None or r[2] == domain)
    def get(self, i):
        if i not in self.items: raise AT.Refused('no alignment target for id %s' % i)
        return self.items[i][0].copy(), self.items[i][1].copy()


READY_VERSION = 'mix21_align_ready_v1'


def _abs(p): return p if p.startswith('/') else os.path.join(DW, p)


def resolve_binding(env=None):
    """the formal target binding of a training job (v1b; no code change after the gate): when the job environment carries GATE (exported by
    session 1's train_arm.sbatch together with GATESHA, WL, WLSHA), read <ALIGN_ROOT>/READY_<gate tag> (or MIX21_ALIGN_READY: the acceptance
    job's pending copy) and verify every bound hash; refuse on anything missing or different -- never fall back to the pilot pin.
    -> None (no GATE: dry runs use CFG['targets']) or (TargetStore of the formal index, READY dict)"""
    env = os.environ if env is None else env; g = env.get('GATE')
    if not g: return None
    gp = _abs(g); tag = os.path.basename(os.path.dirname(gp)); root = _abs(env.get('ALIGN_ROOT') or 'runs/mix21/align')
    rp = _abs(env['MIX21_ALIGN_READY']) if env.get('MIX21_ALIGN_READY') else os.path.join(root, 'READY_' + tag)
    if not os.path.isfile(rp): raise Refused('formal run (GATE %s) but no %s: v1b targets not accepted yet' % (tag, rp))
    R = json.loads(open(rp).read()); bad = []
    gsha = AT.sha256_file(gp); wl = _abs(env.get('WL') or os.path.join(os.path.dirname(gp), 'WHITELIST.jsonl')); wsha = AT.sha256_file(wl)
    if R.get('version') != READY_VERSION: bad.append('version')
    if R.get('gate_tag') != tag: bad.append('gate_tag')
    if R.get('gate_sha256') != gsha or (env.get('GATESHA') and env['GATESHA'] != gsha): bad.append('gate sha')
    if R.get('whitelist_sha256') != wsha or (env.get('WLSHA') and env['WLSHA'] != wsha): bad.append('whitelist sha')
    if R.get('fmalign_sha256') != AT.sha256_file(os.path.abspath(__file__)): bad.append('fmalign.py sha (this file is not the accepted one)')
    if R.get('align_targets_sha256') != AT.sha256_file(os.path.abspath(AT.__file__)): bad.append('align_targets.py sha')
    if bad: raise Refused('READY_%s does not bind this job: %s' % (tag, bad))
    st = AT.TargetStore(_abs(R['index_path']), R['index_sha256'])
    wids = [json.loads(l)['id'] for l in open(wl) if l.strip()]
    if sorted(wids) != st.ids() or len(wids) != int(R['n_ids']): raise Refused('formal target index ids differ from the whitelist')
    return st, R


class MultiStore:
    """several pinned TargetStores (e.g. the pilot and the formal whitelist); mix21 ids are unique, so an id is in at most one of them"""
    def __init__(self, stores):
        if not stores: raise Refused('no target store')
        self.stores = stores; seen = set()
        for st_ in stores:
            ids_ = set(st_.ids())
            if ids_ & seen: raise Refused('an id is in two pinned target caches')
            seen |= ids_
    def has(self, i): return any(st_.has(i) for st_ in self.stores)
    def ids(self, domain=None): return sorted(j for st_ in self.stores for j in st_.ids(domain))
    def get(self, i):
        for st_ in self.stores:
            if st_.has(i): return st_.get(i)
        raise AT.Refused('no alignment target for id %s in the pinned caches' % i)
    def peers(self, i, domain):
        """the ids of the same domain in the cache that holds i (cross-clip monitor partners stay inside one snapshot / whitelist)"""
        for st_ in self.stores:
            if st_.has(i): return st_.ids(domain)
        return []


class AlignPlugin:
    name = 'fmalign'

    def __init__(self, store=None, lam=None, tap=TAP, cfg=None, dry_run=False):
        self.version = VERSION; self.cfg = dict(CFG, **(cfg or {})); self.tap_blocks = (int(tap),); self.tap = int(tap)
        self.lam = self.cfg['lam'] if lam is None else float(lam)
        if self.lam is None or not (isinstance(self.lam, float) and self.lam > 0 and math.isfinite(self.lam)): raise Refused('lam must be a positive float (CFG lam_status %s)' % self.cfg['lam_status'])
        if lam is None and self.cfg['lam_status'] != 'calibrated' and not dry_run: raise Refused('CFG lam is %s; the formal arm needs the calibrated lam (dry runs pass dry_run=True)' % self.cfg['lam_status'])
        if store is None and not self.cfg['targets']: raise Refused('no target store given and CFG targets not set')
        self.store = store; self.head = None; self.R = None                            # no file is read here (import / construction stay light)

    def inference_noop(self): return True

    def build(self, ctx):
        if self.head is not None: raise Refused('build called twice')
        self.HD, self.dev = int(ctx['HD']), ctx['dev']
        self.binding = None
        if self.store is None:
            b = resolve_binding()
            if b is not None: self.store, self.binding = b                                  # formal: only the accepted whitelist index
            else: self.store = MultiStore([AT.TargetStore(os.path.join(DW, pth), sha) for pth, sha in self.cfg['targets']])
        if (int(ctx['NL']), int(ctx['NC']), int(ctx['P'])) != (NL, NC, P): raise Refused('layout NL / NC / P differs: %s' % ((ctx['NL'], ctx['NC'], ctx['P']),))
        self.head = Head(self.HD, self.cfg['d'], self.cfg['nsig'], self.cfg['vmin']).to(self.dev).float()
        g = torch.Generator().manual_seed(u32(TAG, 'proj', self.HD, self.cfg['nproj']))
        self.R = (torch.randn(self.HD, self.cfg['nproj'], generator=g) / math.sqrt(self.cfg['nproj'])).to(self.dev)
        return [dict(params=list(self.head.parameters()), lr=float(self.cfg['head_lr']), name='head', clip_group='fmalign')]

    def _target(self, i, dev):
        z, t = self.store.get(i)
        if z.shape != (NFU, P, D) or t.shape != (NFU, P): raise Refused('target layout %s %s' % (z.shape, t.shape))
        z = torch.from_numpy(z).to(dev).float().clamp(-self.cfg['zclip'], self.cfg['zclip']).reshape(NFU * P, D)
        return z, torch.from_numpy(t.astype(np.int64)).to(dev).reshape(NFU * P)

    def loss(self, taps, x, out, aux):
        if self.head is None: raise Refused('build first')
        if tuple(sorted(taps)) != self.tap_blocks: raise Refused('taps %s, declared %s' % (tuple(sorted(taps)), self.tap_blocks))
        h = taps[self.tap]
        if h.dim() != 2 or tuple(h.shape) != (NL * P, self.HD) or h.dtype != torch.float32: raise Refused('tap %d: %s %s (want (%d, %d) float32)' % (self.tap, tuple(h.shape), h.dtype, NL * P, self.HD))
        dr = aux['draw']; sig = float(aux['sig']); i = x['id']
        if dr.get('id', i) != i: raise Refused('draw id %r is not x id %r' % (dr.get('id'), i))
        if 'aux_seed' not in dr: raise Refused('draw lacks aux_seed (ADD2 section B)')
        hf = h[NC * P:]
        if not bool(torch.isfinite(hf.detach()).all()): raise Refused('non-finite tap')
        z, typ = self._target(i, hf.device)
        mu, v, a2 = self.head(hf, sig)
        L, parts = bnll_terms(mu, v, z, typ, float(self.cfg['beta'])); loss = self.lam * L
        logs = dict(L=float(L), sig=sig, share_mov=float((typ > 0).float().mean()))
        for k_, t_ in parts.items(): logs[k_] = float(t_) if t_ is not None else float('nan')
        with torch.no_grad():
            mu_d = mu.detach(); e_own = (mu_d - z).pow(2).mean(-1); mov = typ > 0
            for nm, m in (('mov', mov), ('sta', ~mov)):
                logs['mse_' + nm] = float(e_own[m].mean()) if bool(m.any()) else float('nan'); logs['v_' + nm] = float(v.detach()[m].mean()) if bool(m.any()) else float('nan')
            perm = derange(NFU, u32(TAG, 'time', int(dr['aux_seed'])))
            zt = z.view(NFU, P, D)[perm].reshape(NFU * P, D); tt = typ.view(NFU, P)[perm].reshape(NFU * P)
            logs.update(self._adv('time', mu_d, e_own, zt, mov | (tt > 0)))
            z0 = torch.zeros_like(mu_d); logs['rel_time_null'] = self._adv('t', z0, z.pow(2).mean(-1), zt, mov | (tt > 0))['rel_t']   # no-motion reference, same tokens
            dom_ = x.get('domain', dr.get('domain')); pool = [j for j in (self.store.peers(i, dom_) if hasattr(self.store, 'peers') else self.store.ids(dom_)) if j != i]
            if pool:
                jo = pool[u32(TAG, 'cross', int(dr['aux_seed'])) % len(pool)]; zo, to = self._target(jo, hf.device)
                logs.update(self._adv('cross', mu_d, e_own, zo, mov | (to > 0)))
                logs['rel_cross_null'] = self._adv('c', z0, z.pow(2).mean(-1), zo, mov | (to > 0))['rel_c']
            else: logs.update(adv_cross=float('nan'), rel_cross=float('nan'), rel_cross_null=float('nan'))
            logs['w_out'] = float(self.head.out.weight.norm()); logs['w_l1'] = float(self.head.l1.weight.norm()); logs['w_l2'] = float(self.head.l2.weight.norm())
        if torch.is_grad_enabled() and h.requires_grad and loss.requires_grad:
            g = torch.autograd.grad(loss, h, retain_graph=True, allow_unused=True)[0]
            logs['gtap'] = float(g[NC * P:].norm()) if g is not None else 0.0
            logs['gtap_prefix'] = float(g[:NC * P].norm()) if g is not None else 0.0
        if int(dr.get('step', 0)) % int(self.cfg['mon_every']) == 0:
            with torch.no_grad():
                Hp = hf.detach() @ self.R
                for pre, X in (('tap', Hp), ('hd', a2.detach())):
                    s_ = spectrum(X); logs.update({'%s_%s' % (pre, k_): float(v_) for k_, v_ in s_.items()})
                    t_, sp_ = var_shares(X.view(NFU, P, -1)); logs['%s_tshare' % pre] = t_; logs['%s_sshare' % pre] = sp_
                logs['mu_var'] = float(mu_d.var(0).mean())
        return dict(loss=loss, logs=logs)

    @staticmethod
    def _adv(nm, mu_d, e_own, z_o, U):
        """adv = mse(mu, z_other) - mse(mu, z_own) on the token set U; rel = adv / (mse_other + mse_own) in [-1, 1], antisymmetric under swapping
        own and other (a predictor that knows nothing averages ~0 over pairs; a normalisation by mse_other alone is biased negative)"""
        if not bool(U.any()): return {'adv_' + nm: float('nan'), 'rel_' + nm: float('nan')}
        e_o = float((mu_d - z_o).pow(2).mean(-1)[U].mean()); e_s = float(e_own[U].mean())
        return {'adv_' + nm: e_o - e_s, 'rel_' + nm: (e_o - e_s) / max(e_o + e_s, 1e-12)}

    def state_dict(self):
        return {'head.' + k: v.detach().clone() for k, v in self.head.state_dict().items()}

    def load_state_dict(self, d):
        own = self.head.state_dict()
        if set(d) != {'head.' + k for k in own}: raise Refused('plugin state keys differ')
        for k, v in own.items():
            if tuple(d['head.' + k].shape) != tuple(v.shape) or d['head.' + k].dtype != v.dtype: raise Refused('plugin state %s shape / dtype differs' % k)
        self.head.load_state_dict({k: d['head.' + k] for k in own})


def lora_block(name):
    """0-based block of a render-LoRA module name ('<block>.attn.to_q', lora_render.inject; or 'transformer_blocks.<block>....')"""
    seg = name.split('.')
    return int(seg[1]) if seg[0] == 'transformer_blocks' else int(seg[0])


ARM_FM_V2_SHA = '5c5ed28f7d908841ae35b09b482ca8ab978b263d3c9c330be45a67953400ebcc'   # session 3's frozen runner (mix21_data LossSide samples)


def make_arm(E, store=None, lam=None, dry_run=False):
    """the fmalign arm for mix21_ddp.py: session 3's frozen runner arm_fm_v2 (sha pinned) + this plugin (ADD1 section A). render_forward of v2 is
    v1's word for word (session 3's self-test compares the AST), so the no-update checks run through v1 hold for the forward / taps."""
    import arm_fm_v2 as A
    if AT.sha256_file(A.__file__) != ARM_FM_V2_SHA: raise Refused('arm_fm_v2.py sha256 differs from the pin %s' % ARM_FM_V2_SHA[:12])
    return A.Arm(E, 'fmalign', AlignPlugin(store=store, lam=lam, dry_run=dry_run))


# ------------------------------------------------------------------ CPU self-test
def _np_ref(mu, v, z, typ, beta):
    mu, v, z = (a.detach().double().numpy() for a in (mu, v, z)); typ = typ.numpy()
    l_tok = ((v ** beta) * 0.5 * ((z - mu) ** 2 / v + np.log(v))).mean(-1); m = typ > 0
    parts = [l_tok[m].mean() if m.any() else None, l_tok[~m].mean() if (~m).any() else None]
    return 0.5 * (parts[0] + parts[1]) if all(p is not None for p in parts) else [p for p in parts if p is not None][0]


def _synthetic_store(rng, ids_dom):
    items = {}
    for i, dom in ids_dom:
        z = rng.standard_normal((NFU, P, D)).astype(np.float32) * 0.3; typ = np.zeros((NFU, P), np.uint8)
        for k in range(NFU):                                                           # a moving blob whose position depends on k and the clip
            c = (u32('selftest', i) % 7 + 3 * k) % P; typ[k, c:c + 6] = 1 + (k % 2); z[k, c:c + 6, :8] += 1.5
        items[i] = (z, typ, dom)
    return MemStore(items)


def selftest():
    ok = []
    def case(n, g, info=''): ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    def run(n, fn):
        try: fn()
        except Exception: case(n, False, traceback.format_exc()[-900:])
    rng = np.random.default_rng(0); torch.manual_seed(0)
    st = _synthetic_store(rng, [('nv_a', 'nv'), ('nv_b', 'nv'), ('nv_c', 'nv'), ('wi_a', 'wisa')])
    HD = 64; ctx = dict(dev=torch.device('cpu'), HD=HD, NL=NL, NC=NC, P=P, world=8, rank=3)
    def mk(lam=0.5, tap=3): p = AlignPlugin(store=st, lam=lam, tap=tap); g = p.build(ctx); return p, g
    def draw(i='nv_a', step=0, aux=99, sig=0.7): return dict(step=step, rank=3, epoch=0, id=i, domain=i[:2] if i.startswith('nv') else 'wisa', sig=sig, fm_seed=1, txt_drop=False, mirror_seed=2, perm_seed=3, aux_seed=aux)
    def taps_of(seed=1, grad=True):
        g = torch.Generator().manual_seed(seed); h = torch.randn(NL * P, HD, generator=g) * 2.0; return {3: h.requires_grad_(grad)}, h
    def t_init():
        p1, g1 = mk(); p2, g2 = mk()
        case('init_identical', all(torch.equal(a, b) for a, b in zip(p1.head.parameters(), p2.head.parameters())))
        case('init_out_zero', float(p1.head.out.weight.abs().sum() + p1.head.out.bias.abs().sum()) == 0.0)
        case('group', len(g1) == 1 and g1[0]['clip_group'] == 'fmalign' and isinstance(g1[0]['lr'], float) and len(g1[0]['params']) == len(list(p1.head.parameters())))
        tp, h = taps_of(); r = p1.loss(tp, dict(id='nv_a', domain='nv'), None, dict(draw=draw(), sig=0.7))
        gh = torch.autograd.grad(r['loss'], h)[0]
        case('zero_init_tap_grad_exactly_zero', float(gh.abs().max()) == 0.0, 'max |dL/dtap| %.3e' % float(gh.abs().max()))
        mu, v, _ = p1.head(h[NC * P:].detach(), 0.7); case('init_mu0_v1', float(mu.abs().max()) == 0.0 and float((v - 1).abs().max()) < 1e-6)
        case('logs_have_monitors', all(k in r['logs'] for k in ('L', 'L_mov', 'L_sta', 'mse_mov', 'adv_time', 'adv_cross', 'rel_time', 'rel_cross', 'rel_time_null', 'rel_cross_null', 'gtap', 'tap_erank', 'tap_n95', 'tap_top1', 'tap_tshare', 'hd_erank')), sorted(r['logs'])[:8])
    run('init', t_init)
    def t_ref():
        p, _ = mk()
        with torch.no_grad(): p.head.out.weight.copy_(torch.randn(p.head.out.weight.shape, generator=torch.Generator().manual_seed(5)) * 0.3)
        tp, h = taps_of(2); x = dict(id='nv_b', domain='nv'); r = p.loss(tp, x, None, dict(draw=draw('nv_b'), sig=0.4))
        mu, v, _ = p.head(h[NC * P:], 0.4); z, typ = p._target('nv_b', torch.device('cpu')); ref = 0.5 * _np_ref(mu, v, z, typ, 0.5)
        case('loss_equals_numpy_reference', abs(float(r['loss']) - ref) < 1e-5 * max(1.0, abs(ref)), '%.8f vs %.8f' % (float(r['loss']), ref))
        gh = torch.autograd.grad(r['loss'], h)[0]
        case('tap_grad_future_only', float(gh[:NC * P].abs().max()) == 0.0 and float(gh[NC * P:].abs().max()) > 0, 'prefix %.2e future %.2e' % (float(gh[:NC * P].abs().max()), float(gh[NC * P:].abs().max())))
        case('gtap_logged_matches', abs(r['logs']['gtap'] - float(gh[NC * P:].norm())) < 1e-5 * float(gh.norm()) + 1e-12, '%.6g vs %.6g' % (r['logs']['gtap'], float(gh[NC * P:].norm())))
        r2 = p.loss(tp, x, None, dict(draw=draw('nv_b'), sig=0.4)); eq = lambda a, b: a == b or (a != a and b != b)
        case('deterministic', float(r2['loss']) == float(r['loss']) and sorted(r2['logs']) == sorted(r['logs']) and all(eq(r2['logs'][k], r['logs'][k]) for k in r['logs']))
        with torch.no_grad(): r3 = p.loss({3: h.detach()}, x, None, dict(draw=draw('nv_b'), sig=0.4))
        case('no_grad_path_same_value', float(r3['loss']) == float(r['loss']) and 'gtap' not in r3['logs'])
    run('reference', t_ref)
    def t_gradcheck():
        g = torch.Generator().manual_seed(3); N = 12
        mu = torch.randn(N, D, generator=g, dtype=torch.float64, requires_grad=True); raw = torch.randn(N, D, generator=g, dtype=torch.float64, requires_grad=True)
        z = torch.randn(N, D, generator=g, dtype=torch.float64); typ = torch.tensor([0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 0, 1])
        fn = lambda m, r: bnll_terms(m, 0.01 + F.softplus(r), z, typ, 0.0)[0]           # beta = 0: plain NLL (the stop-gradient weight is a constant otherwise)
        case('gradcheck_nll', torch.autograd.gradcheck(fn, (mu, raw), eps=1e-6, atol=1e-6))
        fb = lambda m: bnll_terms(m, 0.01 + F.softplus(raw.detach()), z, typ, 0.5)[0]
        case('gradcheck_beta_nll_mu', torch.autograd.gradcheck(fb, (mu,), eps=1e-6, atol=1e-6))
    run('gradcheck', t_gradcheck)
    def t_classes():
        g = torch.Generator().manual_seed(4); mu = torch.randn(10, D, generator=g); v = torch.rand(10, D, generator=g) + 0.5; z = torch.randn(10, D, generator=g)
        L1, _ = bnll_terms(mu, v, z, torch.zeros(10, dtype=torch.long), 0.5); L2, _ = bnll_terms(mu, v, z, torch.ones(10, dtype=torch.long), 0.5)
        lt = (v ** 0.5 * 0.5 * ((z - mu) ** 2 / v + v.log())).mean(-1)
        case('one_class_only', abs(float(L1) - float(lt.mean())) < 1e-6 and abs(float(L2) - float(lt.mean())) < 1e-6)
        typ = torch.tensor([0] * 9 + [1]); L3, pt = bnll_terms(mu, v, z, typ, 0.5)
        case('balanced_half_half', abs(float(L3) - 0.5 * (float(lt[:9].mean()) + float(lt[9]))) < 1e-6)
    run('classes', t_classes)
    def t_monitors():
        g = torch.Generator().manual_seed(6); A = torch.randn(2000, 5, generator=g) @ torch.randn(5, 64, generator=g); s = spectrum(A)
        case('spectrum_rank5', s['n95'] <= 5 and s['erank'] < 5.5 and s['top3'] < 1.0, json.dumps({k: round(float(v), 3) for k, v in s.items()}))
        s2 = spectrum(torch.randn(4000, 64, generator=g)); case('spectrum_isotropic', s2['erank'] > 55 and s2['top1'] < 0.04, 'erank %.1f top1 %.3f' % (s2['erank'], s2['top1']))
        Xs = torch.randn(1, P, 16, generator=g).expand(NFU, P, 16); ts, ss = var_shares(Xs); case('tshare_static_zero', ts < 1e-12 and ss > 0.99, '%.2e %.3f' % (ts, ss))
        Xt = torch.randn(NFU, 1, 16, generator=g).expand(NFU, P, 16); ts, ss = var_shares(Xt); case('sshare_time_only_zero', ss < 1e-12 and ts > 0.99)
        p = derange(NFU, 7); case('derangement', sorted(p.tolist()) == list(range(NFU)) and all(int(p[i]) != i for i in range(NFU)) and torch.equal(p, derange(NFU, 7)) and not torch.equal(p, derange(NFU, 8)))
    run('monitors', t_monitors)
    def t_advantage():
        p, _ = mk(); z, typ = p._target('nv_a', torch.device('cpu')); mov = typ > 0; e = lambda m: (m - z).pow(2).mean(-1)
        perm = derange(NFU, 11); zt = z.view(NFU, P, D)[perm].reshape(-1, D); tt = typ.view(NFU, P)[perm].reshape(-1); U = mov | (tt > 0)
        a_or = p._adv('time', z, e(z), zt, U)['adv_time']
        mu_st = z.view(NFU, P, D).mean(0, keepdim=True).expand(NFU, P, D).reshape(-1, D)   # per-position time average of the clip: a static predictor
        a_st = p._adv('time', mu_st, e(mu_st), zt, U)['adv_time']
        zo, to = p._target('nv_b', torch.device('cpu')); Uc = mov | (to > 0); mu_pos = 0.5 * (z + zo)       # a position-only predictor (mean of two clips)
        a_pos = p._adv('cross', mu_pos, e(mu_pos), zo, Uc)['adv_cross']; a_orc = p._adv('cross', z, e(z), zo, Uc)['adv_cross']
        case('adv_oracle_positive', a_or > 0.5 and a_orc > 0.5, 'time %.3f cross %.3f' % (a_or, a_orc))
        case('adv_static_and_position_near_zero', abs(a_st) < 0.15 * a_or and abs(a_pos) < 1e-6, 'static %.4f position %.2e (oracle %.3f)' % (a_st, a_pos, a_or))
        z0 = torch.zeros_like(z); r1 = p._adv('c', z0, z.pow(2).mean(-1), zo, Uc)['rel_c']; r2 = p._adv('c', z0, zo.pow(2).mean(-1), z, Uc)['rel_c']
        case('rel_antisymmetric_bounded', abs(r1 + r2) < 1e-6 and abs(r1) <= 1.0 and p._adv('c', z, e(z), zo, Uc)['rel_c'] == 1.0, 'rel %.4f / %.4f' % (r1, r2))
    run('advantage', t_advantage)
    def t_refuse():
        p, _ = mk(); tp, h = taps_of(); r = 0
        for fn in (lambda: p.loss({4: h}, dict(id='nv_a', domain='nv'), None, dict(draw=draw(), sig=0.7)),
                   lambda: p.loss({3: h[:-1]}, dict(id='nv_a', domain='nv'), None, dict(draw=draw(), sig=0.7)),
                   lambda: p.loss({3: h.double()}, dict(id='nv_a', domain='nv'), None, dict(draw=draw(), sig=0.7)),
                   lambda: p.loss(tp, dict(id='nv_zz', domain='nv'), None, dict(draw=draw('nv_zz'), sig=0.7)),
                   lambda: p.loss(tp, dict(id='nv_a', domain='nv'), None, dict(draw={k: v for k, v in draw().items() if k != 'aux_seed'}, sig=0.7)),
                   lambda: p.loss(tp, dict(id='nv_a', domain='nv'), None, dict(draw=draw('nv_b'), sig=0.7)),
                   lambda: p.loss({3: torch.full_like(h, float('nan'))}, dict(id='nv_a', domain='nv'), None, dict(draw=draw(), sig=0.7)),
                   lambda: AlignPlugin(store=st, cfg=dict(lam=None, lam_status='uncalibrated')), lambda: AlignPlugin(store=st, lam=-1.0), lambda: p.build(ctx)):
            try: fn()
            except (Refused, AT.Refused): r += 1
        case('refusals', r == 10, '%d of 10' % r)
        case('dry_run_needs_lam', AlignPlugin(store=st, lam=0.3, dry_run=True).lam == 0.3)
    run('refuse', t_refuse)
    def t_state():
        p, _ = mk()
        with torch.no_grad(): p.head.out.weight.normal_(generator=torch.Generator().manual_seed(8))
        q, _ = mk(); q.load_state_dict(p.state_dict()); case('state_roundtrip', all(torch.equal(a, b) for a, b in zip(p.head.parameters(), q.head.parameters())))
        bad = p.state_dict(); bad['head.out.weight'] = bad['head.out.weight'][:1]
        try: q.load_state_dict(bad); case('state_refuses_shape', False)
        except Refused: case('state_refuses_shape', True)
        case('inference_noop', p.inference_noop() is True)
    run('state', t_state)
    def t_arm():                                                                       # through session 3's runner on its tiny H3 (real diffusers classes)
        import arm_fm_selftest as AS, arm_fm as A
        E, H3, CFT = AS.tiny_setup(0); x = AS.sample(E['rig'], 0, xid='nv_a'); x['domain'] = 'nv'
        dr = dict(AS.draw_of(x), aux_seed=1234, step=0)
        fm = AS.TinyArm(E, 'fm'); out_fm = fm.step_loss(x, dr); g_fm = torch.autograd.grad(out_fm['loss'], fm.lora, allow_unused=True)
        pl = AlignPlugin(store=st, lam=0.5, tap=3); al = AS.TinyArm(E, 'fmalign', pl); out_al = al.step_loss(x, dr)
        g_al = torch.autograd.grad(out_al['loss'], al.lora, allow_unused=True)
        same = all((a is None and b is None) or (a is not None and b is not None and torch.equal(a, b)) for a, b in zip(g_fm, g_al))
        case('arm_step0_lora_grad_equals_fm_bitwise', same and out_al['fm'] == out_fm['fm'], 'fm %.6f / %.6f' % (out_fm['fm'], out_al['fm']))
        case('arm_logs_prefixed', 'plugin/adv_time' in out_al['logs'] and 'plugin/fmalign' in out_al['extra'])
        with torch.no_grad(): pl.head.out.weight.normal_(generator=torch.Generator().manual_seed(9)); pl.head.out.weight.mul_(0.2)
        out_al2 = al.step_loss(x, dr); out_fm2 = fm.step_loss(x, dr)
        ga = torch.autograd.grad(out_al2['loss'] - out_fm2['loss'], al.lora, allow_unused=True)   # = the alignment term's LoRA gradient
        by = {}
        for i_, k_ in enumerate(al.names):
            b = lora_block(k_); gg = [ga[2 * i_], ga[2 * i_ + 1]]
            by.setdefault(b, []).append(max(float(t.abs().max()) if t is not None else 0.0 for t in gg))
        case('align_grad_blocks_before_tap_only', sorted(by) == [0, 1, 2] and min(max(by[0]), max(by[1])) > 0 and max(by[2]) == 0.0, json.dumps({k: max(v) for k, v in by.items()}) + ' names %s' % al.names[:3])
        case('arm_param_groups', [g['clip_group'] for g in al.param_groups()] == ['lora', 'fmalign'])
        sd = al.state_dict(); al2 = AS.TinyArm(E, 'fmalign', AlignPlugin(store=st, lam=0.5, tap=3)); al2.load_state_dict(sd); case('arm_state_roundtrip_digest', al2.digest() == al.digest())
    run('arm', t_arm)
    def t_arm_v2():                                                                    # appended (v1 cases above unchanged): session 3's frozen arm_fm_v2
        import arm_fm_selftest as AS, arm_fm_v2_selftest as V2, arm_fm_v2 as A2
        case('arm_fm_v2_sha_pinned', AT.sha256_file(A2.__file__) == ARM_FM_V2_SHA, AT.sha256_file(A2.__file__)[:16])
        E, H3, CFT = AS.tiny_setup(0); x = V2.sample2(E['rig'], 0, xid='nv_a')
        fm = V2.TinyArm(E, 'fm'); o_fm = fm.step_loss(x); g_fm = torch.autograd.grad(o_fm['loss'], fm.lora, allow_unused=True)
        pl = AlignPlugin(store=st, lam=0.5, tap=3); al = V2.TinyArm(E, 'fmalign', pl); o_al = al.step_loss(x); g_al = torch.autograd.grad(o_al['loss'], al.lora, allow_unused=True)
        same = all((a is None and b is None) or (a is not None and b is not None and torch.equal(a, b)) for a, b in zip(g_fm, g_al))
        case('v2_step0_lora_grad_equals_fm_bitwise', same and o_al['fm'] == o_fm['fm'] and torch.equal(o_al['pred'], o_fm['pred']), 'fm %.6f' % o_fm['fm'])
        case('v2_plugin_reads_no_losside', 'plugin/L' in o_al['logs'] and 'plugin/fmalign' in o_al['extra'])
        with torch.no_grad(): pl.head.out.weight.normal_(generator=torch.Generator().manual_seed(9)); pl.head.out.weight.mul_(0.2)
        ga = torch.autograd.grad(al.step_loss(x)['loss'] - fm.step_loss(x)['loss'], al.lora, allow_unused=True); by = {}
        for i_, k_ in enumerate(al.names): by.setdefault(lora_block(k_), []).append(max(float(t.abs().max()) if t is not None else 0.0 for t in (ga[2 * i_], ga[2 * i_ + 1])))
        case('v2_align_grad_blocks_before_tap_only', sorted(by) == [0, 1, 2] and min(max(by[0]), max(by[1])) > 0 and max(by[2]) == 0.0, json.dumps({k: max(v) for k, v in by.items()}))
        with torch.no_grad(): r_ng = al.step_loss(x)
        case('v2_no_grad_skips_plugin', r_ng['logs'].get('plugin_skipped_no_grad') == 1 or r_ng['logs'].get('plugin/plugin_skipped_no_grad') == 1 or 'plugin/L' not in r_ng['logs'], sorted(r_ng['logs'])[:6])
        r = 0; old = dict(CFG); CFG.update(lam=None, lam_status='uncalibrated')
        try: make_arm(E)
        except (Refused, AT.Refused): r += 1
        finally: CFG.clear(); CFG.update(old)
        case('make_arm_refuses_uncalibrated', r == 1)
    run('arm_v2', t_arm_v2)
    def t_lazy():                                                                      # appended: construction reads no file; MultiStore
        p = AlignPlugin(lam=0.3, dry_run=True, cfg=dict(targets=(('runs/mix21/align/does_not_exist/INDEX.json', '0' * 64),)))
        case('construct_reads_no_file', p.store is None)
        try: p.build(ctx); case('build_reads_pinned_store', False)
        except (OSError, Refused, AT.Refused): case('build_reads_pinned_store', True)
        a = MemStore({'nv_a': st.items['nv_a'], 'wi_a': st.items['wi_a']}); b = MemStore({'nv_b': st.items['nv_b'], 'nv_c': st.items['nv_c']}); ms = MultiStore([a, b])
        z, _ = ms.get('nv_b'); case('multistore_get_peers', np.array_equal(z, st.items['nv_b'][0]) and ms.peers('nv_b', 'nv') == ['nv_b', 'nv_c'] and ms.peers('nv_a', 'nv') == ['nv_a'] and ms.ids('nv') == ['nv_a', 'nv_b', 'nv_c'])
        try: MultiStore([a, MemStore({'nv_a': st.items['nv_a']})]); case('multistore_refuses_overlap', False)
        except Refused: case('multistore_refuses_overlap', True)
    run('lazy', t_lazy)
    def t_frozen():                                                                    # appended at the v1 freeze: the calibrated, pinned no-argument plugin
        p = AlignPlugin(); case('frozen_noarg_constructs_without_reading', p.store is None and p.lam == CFG['lam'] and CFG['lam_status'] == 'calibrated' and p.tap_blocks == (41,))
        p.build(dict(ctx, HD=64)); z, t = p.store.get('m21_nv_000c8ea6f9e6')
        case('frozen_pinned_pilot_store', p.store.ids() == sorted(p.store.ids()) and len(p.store.ids()) == 16 and z.shape == (NFU, P, D) and t.shape == (NFU, P), '%d ids' % len(p.store.ids()))
    run('frozen', t_frozen)
    def t_binding():                                                                   # appended (v1b): the formal READY binding of a training job
        import tempfile
        td = tempfile.mkdtemp(prefix='fmalign_bind_'); ids = ['m21_nv_aa', 'm21_nv_bb', 'm21_wisa_cc']; cache = os.path.join(td, 'targets_v1', 'formal_t')
        os.makedirs(cache); Z = (np.random.default_rng(3).standard_normal((3, NFU, P, D)) * 0.3).astype(np.float16); T = np.zeros((3, NFU, P), np.uint8)
        np.save(os.path.join(cache, 'part_000_z.npy'), Z); np.save(os.path.join(cache, 'part_000_typ.npy'), T)
        items = {i: dict(z_file='part_000_z.npy', typ_file='part_000_typ.npy', row=j, domain=i.split('_')[1], z_sha256=AT.sha256_bytes(np.ascontiguousarray(Z[j]).tobytes()),
                         typ_sha256=AT.sha256_bytes(np.ascontiguousarray(T[j]).tobytes()), clip_sha256='0' * 64) for j, i in enumerate(ids)}
        I = dict(version=AT.VERSION, name='formal_t', n=3, shape_per_id=[NFU, P, D], channels=list(AT.CH), items=items, files={})
        ip = os.path.join(cache, 'INDEX.json'); raw = json.dumps(I, sort_keys=True).encode(); open(ip, 'wb').write(raw); isha = AT.sha256_bytes(raw)
        gd = os.path.join(td, 'gate', 'abc123def456'); os.makedirs(gd); gp = os.path.join(gd, 'GATE.json'); json.dump(dict(status='OK'), open(gp, 'w'))
        wl = os.path.join(gd, 'WHITELIST.jsonl'); open(wl, 'w').writelines(json.dumps(dict(id=i, domain=i.split('_')[1])) + '\n' for i in ids)
        def ready(**over):
            R = dict(version=READY_VERSION, gate_tag='abc123def456', gate_sha256=AT.sha256_file(gp), whitelist_sha256=AT.sha256_file(wl), n_ids=3, index_path=ip, index_sha256=isha,
                     fmalign_sha256=AT.sha256_file(os.path.abspath(__file__)), align_targets_sha256=AT.sha256_file(os.path.abspath(AT.__file__))); R.update(over)
            open(os.path.join(td, 'READY_abc123def456'), 'w').write(json.dumps(R) + '\n'); return R
        env = dict(GATE=gp, GATESHA=AT.sha256_file(gp), WL=wl, WLSHA=AT.sha256_file(wl), ALIGN_ROOT=td)
        case('binding_none_without_gate', resolve_binding(dict(ALIGN_ROOT=td)) is None)
        try: resolve_binding(env); case('binding_refuses_missing_ready', False)
        except Refused: case('binding_refuses_missing_ready', True)
        ready(); st_, R_ = resolve_binding(env); case('binding_good', st_.ids() == sorted(ids) and R_['gate_tag'] == 'abc123def456' and st_.get('m21_nv_bb')[0].shape == (NFU, P, D))
        nref = 0
        for over, e2 in ((dict(gate_sha256='1' * 64), env), (dict(whitelist_sha256='1' * 64), env), (dict(fmalign_sha256='1' * 64), env), (dict(align_targets_sha256='1' * 64), env),
                         (dict(index_sha256='1' * 64), env), (dict(gate_tag='zzz'), env), (dict(n_ids=4), env), ({}, dict(env, GATESHA='2' * 64)), ({}, dict(env, WLSHA='2' * 64))):
            ready(**over)
            try: resolve_binding(e2)
            except (Refused, AT.Refused): nref += 1
        case('binding_refuses_each_mismatch', nref == 9, '%d of 9' % nref)
        R0 = ready(); pend = os.path.join(td, 'READY.pending'); open(pend, 'w').write(json.dumps(R0) + '\n'); os.remove(os.path.join(td, 'READY_abc123def456'))
        st2, _ = resolve_binding(dict(env, MIX21_ALIGN_READY=pend)); case('binding_pending_override', st2.ids() == sorted(ids))
        ready(); old = {k: os.environ.get(k) for k in env}; os.environ.update(env)
        try:
            pb = AlignPlugin(); pb.build(dict(ctx, HD=64)); case('plugin_build_uses_formal_binding', pb.binding is not None and pb.store.ids() == sorted(ids))
        finally:
            for k, v in old.items():
                if v is None: os.environ.pop(k, None)
                else: os.environ[k] = v
    run('binding', t_binding)
    bad = [n for n, g in ok if not g]
    print('ARM_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True)
    return not bad


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['selftest']:
        assert os.environ.get('SLURM_JOB_ID'), 'compute nodes only (Slurm)'
        sys.exit(0 if selftest() else 8)
    print(__doc__); sys.exit(2)

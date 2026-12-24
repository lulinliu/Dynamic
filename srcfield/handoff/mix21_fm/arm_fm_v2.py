#!/usr/bin/env python3
"""mix21_fm/arm_fm_v2.py -- session 3 (2026-12-20), v2 of arm_fm.py (v1 3a5eb628..., committed 5d415d2, unchanged) for session 1's mix21_data /
mix21_env: (1) conditions only from mix21_data.cond_view(x) (id, prefix_rows, prm, tags); the FM target only from x['loss'].future_rows('fm_target')
(LossSide, which records each access); x has no top-level future_rows; (2) no layout key: the trainer's sample_step has called E['sw'].set(x['prm'],
x['tags']); the rig-prompt == x['prm'] check stays; (3) make_arm(E, name) for mix21_env.REGISTRY (fm / fm1k; fmalign = Arm(E, 'fmalign', session 8's
AlignPlugin())); (4) step_loss returns 'pred' (future rows of the prediction, detached) and follows the CALLER's grad mode (as mix21_env.BiArm;
under no_grad the training-only plugin is not called). render_forward / fm_loss / eval_forward / the LoRA and freeze checks are v1's, AST-identical
(self-test), so GPU check 1741172 covers them. v1 header follows.
mix21_fm/arm_fm.py -- session 3 (2026-12-20): the pure-FM render-LoRA arm of mix21. TRAIN_CONTRACT.md v1 section 1 row 'fm'; the object API
of TRAIN_CONTRACT_ADD1.md section B (sha256 40a6946b...890a3) and the generic interface of ADD2 section B (3a383587...7364); interface page
runs/mix21/fm/INTERFACE.md. Both call shapes work: ADD1 step_loss(x, draw) (the arm runs fm_batch + the forward itself) and ADD2 forward(ctx,
video, audio, sig, sa, extra, grad) -> (out, aux) then step_loss(x, draw, fm_out, aux, taps) (the arm re-draws fm_batch from (x, draw) with the
same seed and refuses if aux['video'] is not that batch's input). One runner, three arm ids:
  fm       H3 base + the render LoRA of arm_bi_step200.pt (put by the trainer); trainables = the render LoRA only; video FM on the 27 future latents
  fm1k     the same object; only the trainer's data list differs (ADD1 section C)
  fmalign  the same object + session 8's hidden-alignment plugin (training only): the plugin names taps (block INPUTS, 1-based, the h3rig.Rig.tap
           convention: tap b = input of transformer_blocks[b - 1]; 'after block 40' = tap 41), adds its loss and its own trainables, never
           changes the forward, and is not used at sampling (inference_noop() must be True)
Forward: render_forward = bidit.bi_forward(R3, video, audio, sig_v, sig_a, R=None, branch=None, ctx=None, grad) line for line, which is
  pst_render.RenderH3.forward with R None and skv None: the per-sample H3 text set by the trainer (TextSwitch.set), the 17-frame prefix rows as
  context, all 50 blocks with the same render LoRA (attn.to_q / to_k / to_v / to_out.0, rank 16, alpha 16). No S, no R rows, no typ_R, no
  PhysBranch, no geometry, no extra token, no auxiliary loss. A tap is a NEW tensor (index_select of the video rows, float32) with the graph kept.
FM: clean_fm_target.fm_batch(rig, prefix_rows, future_rows, Generator(dev).manual_seed(fm_seed), sig, torch); loss
  (o[NC P:] - (x0 - eps)[NC P:]).float().square().mean(), as bidit20 / mix21_train. The FM path reads ONLY these keys of x: prefix_rows,
  future_rows, and id / prm / tags / layout for identity checks; x['state'] and x['loss_side'] never reach it. future_rows enter only through
  fm_batch (the sigma-noised input and the target), as in every arm.
The arm never calls backward, the optimizer, all-reduce, the data loader or any file writer (ADD1 section B).
  python3 arm_fm.py selftest   (CPU, synthetic tiny H3 with the real diffusers classes; last line ARM_SELFTEST_OK <n> checks)"""
import os, sys, json, hashlib, inspect

import torch

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))); HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (DW + '/srcfield/lpd', DW + '/srcfield/handoff/session5_state', DW + '/srcfield/handoff/session3_B/clean_fm_target_v1',
           DW + '/srcfield/handoff/bidit20', HERE):
    if _p not in sys.path: sys.path.insert(0, _p)

VERSION = 'mix21_fm_v2'
SELF = 'srcfield/handoff/mix21_fm/arm_fm_v2.py'
if DW + '/srcfield/handoff/mix21' not in sys.path: sys.path.append(DW + '/srcfield/handoff/mix21')
import mix21_data as D                                                                            # cond_view, LossSide (session 1)
ARMS = ('fm', 'fm1k', 'fmalign')
NC, NL, P = 5, 32, 252
LORA = dict(pattern=r'^attn\.to_(q|k|v|out\.0)$', rank=16, alpha=16.0, n_blocks=50, kinds=('to_q', 'to_k', 'to_v', 'to_out.0'))
LR = 1e-4
COND_USED = ('id', 'prefix_rows', 'prm', 'tags')                                                # of D.cond_view(x); future rows: x['loss'].future_rows('fm_target')
DRAW_KEYS = ('step', 'rank', 'epoch', 'id', 'domain', 'sig', 'fm_seed', 'txt_drop', 'mirror_seed', 'perm_seed')
PARENT = DW + '/runs/lpd-s5/bidit20/train_formal_v2/arm_bi_step200.pt'
PARENT_SHA = '75c7db9364b107a8b1c593094583e5e531229459f1c4c97e031cb43e5e245c5a'


class Refused(Exception):
    pass


def norm_taps(tap_blocks, n_blocks):
    """1-based block numbers whose INPUT is tapped; ints in 1..n_blocks, no duplicates"""
    t = tuple(tap_blocks)
    if any(isinstance(b, bool) or not isinstance(b, int) or not 1 <= b <= n_blocks for b in t) or len(set(t)) != len(t):
        raise Refused('tap blocks must be distinct ints in 1..%d (tap b = input of transformer_blocks[b - 1]): %r' % (n_blocks, t))
    return tuple(sorted(t))


def render_forward(R3, video, audio, sig_v, sig_a, tap_blocks=(), grad=True):
    """bidit.bi_forward(R3, video, audio, sig_v, sig_a, None, None, None, grad) line for line (no R rows, no branch), plus read-only taps:
    taps[b] = the video rows of the INPUT of transformer_blocks[b - 1], (NL P, HD) float32, a new tensor, graph kept when grad.
    -> (out (NL P, 96) float32, taps)"""
    from diffusers.models.modeling_utils import get_parameter_dtype
    import pst_core as PC
    rig = R3.rig[0]; T = rig.T; dev = rig.dev; lay = rig.lay; S = rig.S; want = set(tap_blocks); taps = {}
    with torch.set_grad_enabled(grad):
        sr = torch.full((NL * P, 1), float(sig_v), device=dev); sr[:NC * P] = 1.0 - PC.CTX_T
        rt = torch.full((S,), 1.0 - float(sig_v), dtype=torch.float32); rt[rig.vi] = (1.0 - sr[:, 0]).cpu(); rt[rig.ai] = 1.0 - float(sig_a)
        pos, tags = lay['position_ids'], lay['token_tags']
        ts, tix = torch.unique(rt, sorted=True, return_inverse=True); ts, tix = ts.to(dev), tix.to(dev)
        rope = T.rope(pos); temb = PC.time_emb(T, ts); ada = tix * 3 + tags
        ve = T.proj_in(video[None].to(get_parameter_dtype(T.proj_in))); ae = T.audio_proj_in(audio[None].to(get_parameter_dtype(T.audio_proj_in)))
        te = T.token_refiner(T.context_embedder(rig.prm.to(get_parameter_dtype(T.context_embedder))))
        h = te.new_zeros((1, S, te.shape[-1])).index_copy(1, lay['text_indices'], te).index_copy(1, lay['video_indices'], ve.to(te.dtype)).index_copy(1, lay['audio_indices'], ae.to(te.dtype))
        for l, blk in enumerate(T.transformer_blocks):
            if l + 1 in want: taps[l + 1] = h[0].index_select(0, lay['video_indices']).float()
            h = blk(h, temb, ada, rope, None)
        h = T.norm_out(h, temb, tix).to(get_parameter_dtype(T.proj_out)); out = T.proj_out(h[:, :S]).index_select(1, lay['video_indices'])
    return out[0].float(), taps


def fm_loss(o, b):
    """the bidit20 / mix21_train FM loss on the 27 future latents"""
    return (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean()


def eval_forward(model):
    """the sampling forward for session 4: Rf(video, audio, s, sa) -> out, plain RenderH3 with the LoRA, R None, no plugin, no grad
    (bidit_run.Sampler(model.rig, x0c, gen).run(Rf), as bidit_run.sample does for 'bi')"""
    def Rf(video, audio, s, sa):
        with torch.no_grad(): return render_forward(model.R, video, audio, s, sa, (), grad=False)[0]
    return Rf


def lora_state(names, lora):
    """the format of bidit_run.lora_state: {name: {A, B}} on CPU"""
    return {k: dict(A=lora[2 * i].detach().cpu().clone(), B=lora[2 * i + 1].detach().cpu().clone()) for i, k in enumerate(names)}


def put_lora(names, lora, st):
    """bidit_run.put_lora"""
    if sorted(st) != list(names): raise Refused('render LoRA keys differ from the state')
    with torch.no_grad():
        for i, k in enumerate(names): lora[2 * i].copy_(st[k]['A']); lora[2 * i + 1].copy_(st[k]['B'])


def tensor_digest(items):
    h = hashlib.sha256()
    for n, t in items:
        a = t.detach().to('cpu', torch.float32).contiguous(); h.update(('%s|%s|' % (n, tuple(a.shape))).encode()); h.update(a.numpy().tobytes())
    return h.hexdigest()


def check_lora(T, names, lora, spec):
    """the render LoRA as bidit_run.setup lists it: names sorted, (A, B) per name, every block x every kind, the spec's rank / scale, trainable"""
    nb = len(T.transformer_blocks)
    if nb != spec['n_blocks']: raise Refused('H3 has %d blocks, %d expected' % (nb, spec['n_blocks']))
    want = sorted('%d.attn.%s' % (b, k) for b in range(nb) for k in spec['kinds'])
    if list(names) != want: raise Refused('render LoRA names differ from all %d blocks x %s (%d names given)' % (nb, spec['kinds'], len(names)))
    if len(lora) != 2 * len(names): raise Refused('lora must list (A, B) per name')
    for i, k in enumerate(names):
        b, sub = k.split('.', 1); m = T.transformer_blocks[int(b)].get_submodule(sub)
        if not (hasattr(m, 'A') and hasattr(m, 'B') and lora[2 * i] is m.A and lora[2 * i + 1] is m.B): raise Refused('lora[%d] is not the module %s' % (2 * i, k))
        if m.A.shape[0] != spec['rank'] or m.B.shape[1] != spec['rank'] or m.scale != spec['alpha'] / spec['rank'] or m.A.dtype != torch.float32 or m.B.dtype != torch.float32:
            raise Refused('%s: rank %d / %d, scale %r, dtypes %s %s (spec rank %d, alpha %g, float32)' % (k, m.A.shape[0], m.B.shape[1], m.scale, m.A.dtype, m.B.dtype, spec['rank'], spec['alpha']))
        if not (m.A.requires_grad and m.B.requires_grad): raise Refused('%s is not trainable' % k)


def check_frozen(model, rig, allowed):
    """every parameter of H3 (incl. its injected LoRA modules), RenderH3 (typ_R) and the state path (S, U_R) is frozen except `allowed`"""
    ids = {id(p) for p in allowed}; bad = []
    for tag, mod in [('T', rig.T)] + [(k, getattr(model, k)) for k in ('R', 'sp', 'inj') if getattr(model, k, None) is not None]:
        bad += ['%s.%s' % (tag, n) for n, p in mod.named_parameters() if p.requires_grad and id(p) not in ids]
    if bad: raise Refused('trainable parameters outside the arm: %s%s' % (bad[:5], ' ...' if len(bad) > 5 else ''))


def build_E(world=1, rank=0, main_self=SELF, extra_mods=None):
    """the E the trainer hands to Arm, built as mix21_train.setup_all does (bidit_run.setup + bidit_cli.check_full of arm_bi_step200.pt +
    bidit_run.put_lora of its 'lora' entry) MINUS the PhysBranch and the optimizer state, which no FM arm uses. For no-update checks (GPU)."""
    import bidit_run as BR, bidit_cli as C, film as FM, bidit as BD
    TS = FM.TS; _imp = TS.import_audit
    mods = {m: 'srcfield/handoff/bidit20/%s.py' % m for m in ('bidit', 'bidit_run', 'bidit_run_r1', 'bidit_cli')}   # bidit_cli imports bidit_run_r1 (job 1740918)
    mods.update(arm_fm_v2=SELF, mix21_data='srcfield/handoff/mix21/mix21_data.py'); mods.update(extra_mods or {})
    TS.import_audit = lambda extra=None: _imp(dict(extra or {}, **mods)); BR.SELF = main_self
    try: _FM, TS, _rd, _data, model, _cfg, names, lora, _ho1, meta = BR.setup()
    finally: TS.import_audit = _imp
    if BD.sha256_file(PARENT) != PARENT_SHA: raise Refused('arm_bi_step200.pt sha256 differs from the pin')
    d, _a, sn = C.ckpt_meta(PARENT); C.check_full(d, 'bi', sn, 200); BR.put_lora(names, lora, d['lora'])
    ok = all(torch.equal(lora[2 * i].detach().cpu(), d['lora'][k]['A']) and torch.equal(lora[2 * i + 1].detach().cpu(), d['lora'][k]['B']) for i, k in enumerate(names))
    if not ok: raise Refused('render LoRA not equal to the parent after put_lora')
    E = dict(model=model, rig=model.rig, TS=TS, BR=BR, names=names, lora=lora, HD=int(model.rig.HD), dev=model.dev, world=int(world), rank=int(rank))
    return E, dict(meta, parent=PARENT, parent_sha256=PARENT_SHA, parent_lora_digest=tensor_digest([(k + s, d['lora'][k][s[1]]) for k in names for s in ('.A', '.B')]),
                   not_loaded=['branch', 'opt'])


class Arm:
    """ADD1 section B. E = dict(model, rig, TS, BR, names, lora, HD, dev, world, rank); the trainer has put the LoRA of arm_bi_step200.pt"""
    SPEC = LORA

    def __init__(self, E, arm='fm', plugin=None):
        if arm not in ARMS: raise Refused('arm %r (one of %s)' % (arm, ARMS))
        if (arm == 'fmalign') != (plugin is not None): raise Refused('fmalign needs the alignment plugin; fm / fm1k take none')
        self.arm, self.model, self.rig, self.TS = arm, E['model'], E['rig'], E['TS']; self.name, self.version, self.inference_noop = arm, VERSION, True
        self.names, self.lora, self.dev, self.HD = list(E['names']), list(E['lora']), E['dev'], int(E['HD'])
        self.world, self.rank = int(E['world']), int(E['rank']); self.CFT = self.TS.CFT; self.R3 = self.model.R
        if self.R3.rig[0] is not self.rig: raise Refused('RenderH3 is bound to another rig')
        check_lora(self.rig.T, self.names, self.lora, self.SPEC)
        self.plugin, self._pg = plugin, []
        if plugin is not None:
            if plugin.inference_noop() is not True: raise Refused('the plugin must be a no-op at sampling (inference_noop() True)')
            self.tap_blocks = norm_taps(plugin.tap_blocks, len(self.rig.T.transformer_blocks))
            self._pg = plugin.build(dict(dev=self.dev, HD=self.HD, NL=NL, NC=NC, P=P, world=self.world, rank=self.rank))
            pp = [p for g in self._pg for p in g['params']]; core = {id(p) for p in self.rig.T.parameters()} | {id(p) for p in self.R3.parameters()}
            if not pp or any(id(p) in core for p in pp) or any(not isinstance(g.get('lr'), float) for g in self._pg): raise Refused('plugin groups must hold its own parameters only, each with a float lr')
            if any(g.get('clip_group', arm) == 'lora' for g in self._pg): raise Refused('a plugin group may not join the render LoRA clip group (ADD2 section B: clipped separately)')
        else: self.tap_blocks = ()
        check_frozen(self.model, self.rig, self.lora + [p for g in self._pg for p in g['params']])
        self.init_digest = self.digest()

    def param_groups(self):
        out = [dict(name='render_lora', params=list(self.lora), lr=LR, clip_group='lora')]
        return out + [dict(g, name='plugin:%s:%s' % (self.plugin.name, g.get('name', i)), clip_group=g.get('clip_group', self.arm)) for i, g in enumerate(self._pg)]   # extra keys kept

    def extra_rows(self, x, draw):
        return None                                                                               # ADD2: no rows appended (no R, no extra token)

    def forward(self, ctx, video, audio, sig, sa, extra, grad):
        """ADD2 optional forward: render_forward with this arm's taps -> (out, aux = dict(taps, video))"""
        if extra is not None: raise Refused('the FM arms append no rows')
        if ctx is not None and ctx.get('R3', self.R3) is not self.R3: raise Refused('ctx R3 is not this arm\'s RenderH3')
        out, taps = render_forward(self.R3, video, audio, sig, sa, self.tap_blocks, grad=grad); return out, dict(taps=taps, video=video)

    def _check_inputs(self, x, draw):
        miss = [k for k in DRAW_KEYS if k not in draw]
        if miss: raise Refused('draw lacks %s' % miss)
        xc = D.cond_view(x); xi = {k: xc[k] for k in COND_USED}                                    # conditions: the cond view only, and only these keys
        if int(draw['rank']) != self.rank or draw['id'] != xi['id']: raise Refused('draw (rank %r, id %r) is not this rank / sample (%d, %r)' % (draw['rank'], draw['id'], self.rank, xi['id']))
        p = torch.as_tensor(xi['prm']); p = p[0] if p.dim() == 3 else p; rp = self.rig.prm[0]
        if tuple(rp.shape) != tuple(p.shape) or torch.as_tensor(xi['tags']).numel() != rp.shape[0] or not torch.equal(rp, p.to(rp.device, rp.dtype)):
            raise Refused('the rig text is not this sample\'s prompt: the trainer must call TextSwitch.set(x) first')
        return xi

    def batch(self, xi, x, draw):
        """the FM batch of (x, draw): prefix rows from the cond view, the target from the loss side (role 'fm_target'), seed as mix21_env.BiArm"""
        g = torch.Generator(device=self.dev); g.manual_seed(int(draw['fm_seed']) % (2 ** 63))
        return self.CFT.fm_batch(self.rig, torch.as_tensor(xi['prefix_rows']), torch.as_tensor(x['loss'].future_rows('fm_target')), g, float(draw['sig']), torch)

    def step_loss(self, x, draw=None, fm_out=None, aux=None, taps=None):
        """ADD1: step_loss(x, draw); ADD2: step_loss(x, draw, fm_out, aux, taps) after forward(). -> dict(loss (scalar tensor; graph when the
        caller's grad mode is on), fm (float), extra ({name: float}), extra_total (float or None), logs, taps_used, pred (future rows, detached));
        no backward here"""
        draw = draw if draw is not None else x.get('draw')
        if draw is None: raise Refused('no draw (argument or x[draw])')
        grad = torch.is_grad_enabled(); xi = self._check_inputs(x, draw); b = self.batch(xi, x, draw)
        if fm_out is None: o, taps = render_forward(self.R3, b['video'], b['aud'], b['sig'], b['sa'], self.tap_blocks, grad=grad)
        else:
            o = fm_out; taps = taps if taps is not None else (aux or {}).get('taps', {})
            if aux is not None and 'video' in aux and not torch.equal(aux['video'], b['video']): raise Refused('the forward input is not the FM batch of this (x, draw)')
            if tuple(sorted(taps)) != self.tap_blocks: raise Refused('taps %s given, %s declared' % (tuple(sorted(taps)), self.tap_blocks))
        L = fm_loss(o, b); loss, extra = L, {}
        logs = dict(fm=float(L.detach()), sig=float(draw['sig']), txt_drop=float(bool(draw['txt_drop'])))
        if self.plugin is not None and not grad: logs['plugin_skipped_no_grad'] = 1.0             # training-only; never changes the prediction
        elif self.plugin is not None:
            r = self.plugin.loss(taps, x, o, dict(draw=dict(draw), sig=b['sig'], x0=b['x0'], eps=b['eps']))
            if r.get('loss') is not None:
                e = r['loss']
                if not (isinstance(e, torch.Tensor) and e.dim() == 0 and bool(torch.isfinite(e))): raise Refused('plugin loss must be a finite scalar tensor')
                loss = loss + e; extra['plugin/%s' % self.plugin.name] = float(e.detach())
            logs.update({'plugin/%s' % k: float(v) for k, v in (r.get('logs') or {}).items()})
        return dict(loss=loss, fm=float(L.detach()), extra=extra, extra_total=sum(extra.values()) if extra else None, logs=logs, taps_used=tuple(sorted(taps)), pred=o[NC * P:].detach())

    def _items(self):
        it = [(k + s, self.lora[2 * i + j]) for i, k in enumerate(self.names) for j, s in enumerate(('.A', '.B'))]
        if self.plugin is not None: it += [('plugin.' + k, v) for k, v in sorted(self.plugin.state_dict().items()) if isinstance(v, torch.Tensor)]
        return it

    def digest(self): return tensor_digest(self._items())

    def state_dict(self):
        pl = dict(name=self.plugin.name, version=self.plugin.version, state=self.plugin.state_dict()) if self.plugin is not None else None
        return dict(arm=self.arm, version=VERSION, names=list(self.names), lora=lora_state(self.names, self.lora), plugin=pl)

    def load_state_dict(self, d):
        if d.get('arm') != self.arm or d.get('version') != VERSION or list(d.get('names') or []) != self.names: raise Refused('state is for arm %r %r, not %r %r' % (d.get('arm'), d.get('version'), self.arm, VERSION))
        if (d.get('plugin') is None) != (self.plugin is None): raise Refused('plugin state presence differs')
        put_lora(self.names, self.lora, d['lora'])
        if self.plugin is not None:
            if (d['plugin']['name'], d['plugin']['version']) != (self.plugin.name, self.plugin.version): raise Refused('plugin name / version differ')
            self.plugin.load_state_dict(d['plugin']['state'])

    def sampler_spec(self):
        return dict(arm=self.arm, version=VERSION, code=SELF, forward='arm_fm.eval_forward(model): render_forward(R None, no branch, no taps) == bidit.bi_forward(R=None, branch=None, ctx=None) == pst_render.RenderH3.forward(R=None, skv=None)',
                    sampler='bidit_run.Sampler(model.rig, x0c, gen).run(arm_fm.eval_forward(model)), as bidit_run.sample (30 steps)', R=None, branch=None, state_path_used=False,
                    plugin_used=False, lora=dict(LORA, n_modules=LORA['n_blocks'] * len(LORA['kinds'])), text='set by the caller with TextSwitch.set before sampling (training: per-clip T2VA from frames 0..16, empty_space_t2va on txt_drop; PIQ eval by session 4: empty_space_t2va.pt for every arm, user-specified)',
                    base='bidit_run.setup() model (H3 base, M141 V step 200 frozen parts unused), LoRA from the checkpoint lora entry')


def make_arm(E, name):
    """mix21_env.REGISTRY factory: 'fm' / 'fm1k' -> Arm(E, name); 'fmalign' -> Arm(E, 'fmalign', AlignPlugin()) of srcfield/handoff/mix21_align/fmalign.py"""
    if name in ('fm', 'fm1k'): return Arm(E, name)
    if name == 'fmalign':
        if DW + '/srcfield/handoff/mix21_align' not in sys.path: sys.path.append(DW + '/srcfield/handoff/mix21_align')
        import fmalign as FA
        return Arm(E, 'fmalign', FA.AlignPlugin())
    raise Refused('make_arm: arm %r (fm, fm1k, fmalign)' % (name,))


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        import arm_fm_v2_selftest as AST_; sys.exit(0 if AST_.selftest() else 3)
    print(__doc__); sys.exit(2)

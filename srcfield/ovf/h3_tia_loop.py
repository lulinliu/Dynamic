"""h3_tia_loop.py (srcfield component test D, CLOSED LOOP, 2026-12-03) -- the internal route end to end, at sampling time only. At every
armed DiT forward, at the input of the first transport block (19):
  1 read     the motion field of the forming video, every latent transition 0 .. F-2, with a trained read-out head of test C
             (h3_tia_src.py, key 'b19_r0' / 'b19_c9' on this forward's block-19 input; 'b29_*' = the block-29 input of the PREVIOUS forward,
             since block 29 runs after the injection point) -> per row a vector field (tokens over the transition, (y, x)) and P(moving)
  2 correct  (variant != 'raw') the structured projection of srcfield/corr/corr_eval.py (Structure: groups, robust similarity fit, tracks,
             piecewise cv / ca in time). The context rows 0 .. nc-2 (read from the clean context latents) are anchors only; rows nc-1 ..
             F-2 are corrected. Moving mask = P(moving) > thr.
  3 inject   the trained transport of test B (h3_tia_dyn.py, dyn_mode oracle, scaled injection at blocks 19/29/39/49) driven by the
             (corrected) field x gain exactly as the simulator GT drove it in B (the dyn TIA's oracle path: D = v x mask).
Nothing trains here. Arms (one small checkpoint each, make_loop_bundle.py): raw = the DiT's own motion fed back unchanged (the old
'read-out + injection only' route), corr = with the correction (the new part), gain = magnitude control.
The checkpoint is {'_cfg': {inj_ckpt, src_ckpt, read, variant, thr, gain, sig_min, sig_max, name}}; the two trained checkpoints are read
in __init__. Sampling: srcfield/corr/gen_base.py --tia <loop ckpt> --tia-module srcfield/ovf/bundle_loop/h3train (h3e_core arms the plugin
for the first RTC_TIA_UNTIL steps; the loop also skips forwards whose sigma is outside [sig_min, sig_max]; gen_base calls attach_sampler).
The RTC_TIA_ORACLE_* env controls must be unset (asserted).
Dump (env RTC_LOOP_DUMP = a directory): per sample <stem>.npz with, for every armed forward, sigma, the read field and P(moving) and the
driving (corrected) field, all rows, (x, y) order like the label files -> srcfield/ovf/ovf_loop_eval.py scores them against the simulator."""
import os, sys, math, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import h3_tia_dyn as DYN    # noqa: E402  (test B plugin, unchanged copy)
import h3_tia_src as SRC    # noqa: E402  (test C plugin, unchanged copy)
import corr_eval as CE      # noqa: E402  (experiment A operator, unchanged copy)

OFF = (0, 4, 8, 12, 16)
tf = lambda k: 17 * (k // 5) + OFF[k % 5]


def parse_variant(s):
    """'raw' | 'S' | 'cv0.3' | 'ca1' -> corr_eval variant"""
    if s in ('raw', 'S'): return s
    assert s[:2] in ('cv', 'ca'), s
    return (s[:2], float(s[2:]))


class TIA(DYN.TIA):
    def __init__(self, c, model):
        for k in ('RTC_TIA_ORACLE_LABELS', 'RTC_TIA_ORACLE_SHUFFLE', 'RTC_TIA_ORACLE_DEGRADE', 'RTC_TIA_DIAG_LABELS', 'RTC_TIA_PRED_GAIN', 'RTC_TIA_ORACLE_MASK'):
            assert not os.environ.get(k), 'closed loop: unset %s' % k
        self.lc = dict(c); ci = torch.load(c['inj_ckpt'], map_location='cpu', weights_only=False)
        cfg_i = dict(ci['_cfg']); assert cfg_i.get('dyn_mode') == 'oracle', cfg_i.get('dyn_mode')
        super().__init__(cfg_i, model); DYN.TIA.load(self, ci)
        cs = torch.load(c['src_ckpt'], map_location='cpu', weights_only=False); cfg_s = dict(cs['_cfg'])
        D = model.transformer_blocks[0].attn.to_q.in_features if hasattr(model.transformer_blocks[0].attn, 'to_q') else 5376
        dev = next(model.parameters()).device
        bl = [int(b) for b in cfg_s.get('blocks', [19, 29])]; kinds = list(cfg_s.get('kinds', ['r0', 'c9']))
        self.src = SRC.SrcNet(D, bl, kinds, int(cfg_s.get('dq', 64))).to(dev, torch.float32).eval()
        self.src.load_state_dict({k: v for k, v in cs.items() if not k.startswith('_')})
        for p in self.src.parameters(): p.requires_grad_(False)
        self.read = str(c.get('read', 'b19_c9')); assert self.read in self.src.r, (self.read, list(self.src.r.keys()))
        self.read_blk = int(self.read.split('_')[0][1:]); assert self.read_blk in (self.tr_blocks[0], 29), self.read_blk
        self.variant = parse_variant(str(c.get('variant', 'raw'))); self.thr = float(c.get('thr', 0.5)); self.gain = float(c.get('gain', 1.0))
        self.sig_min, self.sig_max = float(c.get('sig_min', 0.0)), float(c.get('sig_max', 1.0)); self.name = str(c.get('name', ''))
        self.dump_dir = os.environ.get('RTC_LOOP_DUMP', ''); self.smp = None; self.oracle_labels = ''
        self.feat_late = None; self.step = -1; self.rec = []; self.stem_cur = None
        if self.read_blk != self.tr_blocks[0]:
            def late(mod, args):
                if not self.armed or self.lay is None: return None
                L = self.lay; self.feat_late = args[0][0, L['vs']: L['vs'] + L['Fn'] * L['P']].detach().to(torch.bfloat16).clone()
                return None
            model.transformer_blocks[self.read_blk - 1].register_forward_pre_hook(late)
        print('TIA_LOOP %s read %s variant %s thr %.2f gain %.2f sigma [%.2f, %.2f] inj %s src %s' % (self.name, self.read, self.variant, self.thr,
              self.gain, self.sig_min, self.sig_max, c['inj_ckpt'], c['src_ckpt']), flush=True)

    def load(self, sd): return self   # both trained checkpoints were read in __init__
    def state(self): return dict(_cfg=self.lc)
    def attach_sampler(self, smp): self.smp = smp
    def end_sample(self): self._write_dump()

    def _sigma(self):
        try:
            sc = self.smp.sched; i = sc.step_index if sc.step_index is not None else (sc.begin_index or 0); return float(sc.sigmas[i])
        except Exception:
            return float('nan')

    def prepare_infer(self, lay, ctx_rows, GH, GW):
        self._write_dump(); self.oracle_labels = ''
        super().prepare_infer(lay, ctx_rows, GH, GW)
        self.oracle_labels = 'closed-loop'; self.lab = None; self.step = -1; self.feat_late = None; self.rec = []; self.stem_cur = self.infer_stem
        if self.armed: assert self.lay['nc'] - 1 == CE.K0, ('corr_eval K0 assumes nc = 5', self.lay['nc'])

    def compute(self, h):
        L = self.lay; P, nc, vs, GH, GW, Fn = L['P'], L['nc'], L['vs'], L['GH'], L['GW'], L['Fn']; self.step += 1; sig = self._sigma(); t0 = time.time()
        X = h[0, vs: vs + Fn * P].detach().to(torch.bfloat16) if self.read_blk == self.tr_blocks[0] else self.feat_late
        on = X is not None and (math.isnan(sig) or self.sig_min - 1e-6 <= sig <= self.sig_max + 1e-6)
        if not on:
            self.inj = None; self.out = None; self.lab = None
            print('TIA_LOOP_STEP %s %d sigma %.4f off' % (self.infer_stem, self.step, sig), flush=True); return
        dev = h.device; R = Fn - 1
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            X = X.view(Fn, P, -1); dts = torch.tensor([float(tf(r + 1) - tf(r)) for r in range(R)], device=dev)
            rowf = torch.stack([dts / 4.0, torch.arange(R, device=dev, dtype=torch.float32) / 30.0], 1)
            vec, mlog = self.src.r[self.read](X[:R], X[1:], rowf, GH, GW)
            pm = torch.sigmoid(mlog.float()).cpu().numpy(); Vr = vec.float().cpu().numpy()[..., ::-1].copy()   # (R, P, 2) (x, y)
        M = pm > self.thr; info = {}
        Vc, info = (Vr, {}) if self.variant == 'raw' else CE.Structure(Vr, M, GH, GW).field(self.variant)
        Vd = Vc * self.gain
        self.lab = dict(v=torch.from_numpy(np.ascontiguousarray(Vd[nc - 1:Fn - 1][..., ::-1])).float().to(dev),
                        valid=torch.from_numpy(M[nc - 1:Fn - 1].astype(np.float32)).to(dev))
        gm = M[nc - 1:]; sp = np.linalg.norm(Vr[nc - 1:], axis=-1)[gm]; ch = np.linalg.norm((Vc - Vr)[nc - 1:], axis=-1)[gm]
        print('TIA_LOOP_STEP %s %d sigma %.4f moving %d mean|v| %.3f mean|corr-raw| %.3f %s %.2fs' % (self.infer_stem, self.step, sig, int(gm.sum()),
              float(sp.mean()) if sp.size else 0.0, float(ch.mean()) if ch.size else 0.0, info or '', time.time() - t0), flush=True)
        if self.dump_dir: self.rec.append(dict(step=self.step, sigma=sig, v=Vr.astype(np.float16), p=pm.astype(np.float16), vd=Vd.astype(np.float16)))
        super().compute(h)

    def _write_dump(self):
        if not (self.dump_dir and self.rec and self.stem_cur): return
        os.makedirs(self.dump_dir, exist_ok=True); f = os.path.join(self.dump_dir, '%s.npz' % self.stem_cur)
        np.savez_compressed(f + '.tmp.npz', step=np.array([r['step'] for r in self.rec]), sigma=np.array([r['sigma'] for r in self.rec]),
                            v=np.stack([r['v'] for r in self.rec]), p=np.stack([r['p'] for r in self.rec]), vd=np.stack([r['vd'] for r in self.rec]),
                            name=np.array(self.name), read=np.array(self.read), variant=np.array(str(self.variant)), thr=self.thr, gain=self.gain)
        os.replace(f + '.tmp.npz', f); self.rec = []

    def finish(self): raise RuntimeError('closed loop: sampling only, nothing trains')

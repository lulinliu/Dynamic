"""CPU unit test of train/h3_tia_probe.py (MOTION-DISC frozen-feature probes) on a tiny stand-in model. Checks: the hooks copy prev / ref /
fut0 rows of every probed block once per forward and the forward output is unchanged; a training clip gives a finite loss whose gradient
reaches every readout; a held-out clip trains nothing (loss 0) and its metrics are written; a correlation readout with matching
projections recovers a known shift (soft-argmax); the speed classes; the heads fit one clip (losses fall); state round trip.
Usage: python train/test_probe.py"""
import copy, json, os, sys, tempfile, types
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3_tia_probe as T

torch.manual_seed(0)
D, NB, GH, GW, Fn, nc = 32, 6, 6, 8, 9, 5
P = GH * GW


class Attn(nn.Module):
    def __init__(self): super().__init__(); self.to_q = nn.Linear(D, D)


class Block(nn.Module):
    def __init__(self): super().__init__(); self.attn = Attn(); self.lin = nn.Linear(D, D)
    def forward(self, h, *a): return h + 0.1 * torch.tanh(self.lin(h))


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.transformer_blocks = nn.ModuleList(Block() for _ in range(NB))
        for p in self.parameters(): p.requires_grad_(False)
    def forward(self, h):
        for b in self.transformer_blocks: h = b(h)
        return h


base = Model(); ntext, vs = 3, 3; S = ntext + Fn * P
pos = torch.zeros(S, 3); spans = [1, 4, 4, 4, 4, 4, 4, 4, 4]
t = np.concatenate([[0], np.cumsum([5 / 3 * s for s in spans[:-1]])]) + ntext
for n in range(Fn): pos[vs + n * P: vs + (n + 1) * P, 0] = float(t[n])
stems = ['nv_t_%d' % i for i in range(200)]
s_tr = next(s for s in stems if not T.heldout(s)); s_ho = next(s for s in stems if T.heldout(s))
root = tempfile.mkdtemp(); os.makedirs(f'{root}/nvpool/labels'); os.makedirs(f'{root}/nvpool/ctxlabels')
Tn = Fn - 1; v = np.zeros((Tn, P, 2), np.float32)
for r in range(Tn): v[r, 10:14] = [0.8, 0.1]; v[r, 30] = [0.0, 1.5]           # (dx, dy): a fast and a slow mover
m = np.linalg.norm(v, axis=-1) > 0.06; c1 = np.full((Tn, P), 0.8, np.float16)
for s in (s_tr, s_ho):
    np.savez(f'{root}/nvpool/labels/{s}.npz', v=v, c1=c1, m=m, nvalid=m.astype(np.int8))
    np.savez(f'{root}/nvpool/ctxlabels/{s}.npz', v=v[:nc - 1], m=m[:nc - 1])
def smp(stem, sigma=0.6):
    return types.SimpleNamespace(mode='v2v', nctx=nc, item=dict(height=GH * 32, width=GW * 32, stem=stem), P=P, F=Fn, ncond=0,
                                 layout=dict(position_ids=pos, video_indices=torch.arange(vs, S)), sigma_v=sigma)
h0 = torch.randn(1, S, D)
with torch.no_grad(): ref = base(h0.clone())
out_d = tempfile.mkdtemp()
CFG = dict(blocks=[1, 3, 5], labels=root, probe_out=out_d, flush_every=2, dq=16)
def make(**kw):
    torch.manual_seed(1); mdl = copy.deepcopy(base); return mdl, T.TIA(dict(CFG, **kw), mdl)

# 1. hooks: one copy of prev / ref / fut0 per probed block, the forward unchanged
mdl, tia = make(); tia.prepare(smp(s_tr)); out = mdl(h0.clone())
assert torch.allclose(out, ref), 'the probe must not change the forward'
assert sorted(tia.feats) == [1, 3, 5] and all(tia.feats[b]['prev'].shape == (P, D) for b in tia.feats)
assert torch.allclose(tia.feats[1]['ref'].float(), h0[0, vs + (nc - 1) * P: vs + nc * P], atol=3e-2), 'block 1 input = the model input rows of latent nc - 1'
assert abs(tia.lab['fut']['v'][10, 1] - 0.8 / tia.lay['dtn0']) < 1e-5 and tia.lab['obs']['v'][10, 1] == 0.8, ('(y, x) order and the dt normalisation', tia.lay)
mdl(h0.clone()); assert len(tia.feats) == 3, 'second forward (recompute) copies nothing'
print('hooks ok', 'dtn0', round(tia.lay['dtn0'], 3))
# 2. training clip: finite loss, gradient reaches every readout
loss = tia.finish(); assert torch.isfinite(loss) and float(loss) > 0, float(loss); loss.backward()
for key, r in tia.net.r.items():
    g = sum(float(p.grad.abs().sum()) for p in r.parameters() if p.grad is not None); assert g > 0, ('no gradient', key)
assert len(tia.net.keys) == 3 * 9, len(tia.net.keys)
print('train clip ok', len(tia.net.keys), 'readouts, loss', round(float(loss), 3), 'stats', len(tia.stats))
# 3. held-out clip: loss 0, metrics accumulated and flushed every 2 held-out samples
for sg in (0.1, 0.9):
    tia.prepare(smp(s_ho, sg)); mdl(h0.clone()); l = tia.finish(); assert float(l) == 0.0
recs = [json.loads(x) for x in open(out_d + '/metrics_r0.jsonl')]
acc = recs[-1]['acc']; a = acc['b3_obs_c9']['0']; b = acc['b3_obs_c9']['3']
assert a['n'] == 1 and b['n'] == 1 and sum(a['cnt']) == int(m[nc - 2].sum()) and 'cv_fut' in acc, (a['cnt'], list(acc)[:3])
assert sum(map(sum, a['conf'])) == P and sum(a['hm']) == int(m[nc - 2].sum()) and sum(a['hs']) == P - int(m[nc - 2].sum())
print('held-out metrics ok', len(acc), 'heads')
# 4. correlation readout: matching projections recover a known shift
r9 = T.Readout(D, 'c9', dq=D); rms = T.Readout(D, 'ms', dq=D)
for r in (r9, rms):
    with torch.no_grad(): r.qa.weight.copy_(torch.eye(D) * 20); r.kb.weight.copy_(torch.eye(D) * 20); r.qa.bias.zero_(); r.kb.bias.zero_()
xa = torch.randn(P, D); xb = torch.randn(P, D); dy, dx = 1, 3
g = [(y, x) for y in range(GH) for x in range(GW)]
for i, (y, x) in enumerate(g):
    if 0 <= y + dy < GH and 0 <= x + dx < GW: xb[(y + dy) * GW + x + dx] = xa[i]
for r in (r9, rms):
    o = r(xa, xb, GH, GW); inner = [i for i, (y, x) in enumerate(g) if y + dy < GH and x + dx < GW]
    err = (o['vec'][inner] - torch.tensor([dy, dx]).float()).norm(dim=-1)
    assert float(err.median()) < 0.05, (r.kind, float(err.median()))
print('correlation soft-argmax ok')
# 5. speed classes
cl = T.speed_class(torch.tensor([0.0, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 1.0]), torch.tensor([False, True, True, True, True, True, True, False]))
assert cl.tolist() == [0, 1, 2, 3, 4, 5, 6, 0], cl.tolist()
print('speed classes ok')
# 6. the heads fit one clip
mdl, tia = make(blocks=[3], tasks={'obs': ['r0', 'c9'], 'fut': ['x9']}, head_lr=3e-3)
opt = torch.optim.Adam(tia.net.parameters(), lr=3e-3); first = None
for it in range(150):
    tia.prepare(smp(s_tr)); mdl(h0.clone()); l = tia.finish(); opt.zero_grad(); l.backward(); opt.step()
    if first is None: first = float(l)
assert float(l) < 0.5 * first, (first, float(l))
print('fit ok', round(first, 3), '->', round(float(l), 3))
# 7. state round trip
st = tia.state(); m2, t2 = make(blocks=[3], tasks={'obs': ['r0', 'c9'], 'fut': ['x9']}); t2.load(st)
assert all(torch.equal(st[k], t2.net.state_dict()[k].cpu()) for k in st if not k.startswith('_')); print('state round trip ok')
# 8. eval on Physics-IQ: load() returns the TIA (the eval worker chains it); prepare_infer + armed steps score every forward against the
#    eval labels, forward unchanged, one record per sample after RTC_PROBE_STEPS forwards (step-index bins 0 .. 2 for 3 steps)
ed = tempfile.mkdtemp(); os.environ.update(RTC_TIA_DIAG_LABELS=root, RTC_TIA_DUMP_D=ed, RTC_PROBE_STEPS='3')
m3, t3 = make(); t3 = t3.load(st0 := t3.state()); assert isinstance(t3, T.TIA) and float(t3.net.gate) == 0.0
for k_ in ('RTC_TIA_DIAG_LABELS', 'RTC_TIA_DUMP_D', 'RTC_PROBE_STEPS'): os.environ.pop(k_)
lay = dict(P=P, F=Fn, vs=vs, position_ids=pos); t3.infer_stem = s_ho; t3.prepare_infer(lay, torch.zeros(nc * P, D), GH, GW)
for i in range(3):
    t3.armed = True; o_ = m3(h0.clone()); assert torch.allclose(o_, ref) and t3.feats == {}, 'eval: forward unchanged, features consumed'
t3.armed = False
rec = [json.loads(x) for x in open(ed + '/probe_metrics_%d.jsonl' % os.getpid())]
assert len(rec) == 1 and rec[0]['stem'] == s_ho and rec[0]['nfwd'] == 3 and sorted(rec[0]['acc']['b3_obs_r0']) == ['0', '1', '2'] and 'cv_fut' in rec[0]['acc'], rec[0].keys()
assert rec[0]['acc']['b5_fut_x9']['1']['n'] == 1 and sum(rec[0]['acc']['b1_obs_c9']['0']['cnt']) == int(m[nc - 2].sum())
t3.infer_stem = s_tr; t3.prepare_infer(lay, torch.zeros(nc * P, D), GH, GW); t3.armed = True; m3(h0.clone()); t3.armed = False
t3.prepare_infer(lay, torch.zeros(nc * P, D), GH, GW)   # the next sample flushes the unfinished one
assert len(open(ed + '/probe_metrics_%d.jsonl' % os.getpid()).readlines()) == 2
print('eval path ok')
print('PROBE_OK')

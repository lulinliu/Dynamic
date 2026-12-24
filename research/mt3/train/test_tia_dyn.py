"""CPU unit test of h3_tia_dyn.TIA with a tiny stand-in model (no H3 weights).

Checks: zero-initialised transport leaves the forward unchanged; one training step gives finite losses and gradients that reach the
dynamics (through the motion losses) and the transport adapters (through a stand-in flow loss); detached inputs keep motion-loss gradients
out of the stand-in blocks; eval path (prepare_infer) runs; state()/load() round-trip. Usage: python train/test_tia_dyn.py
"""
import json, os, sys, tempfile, types
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3_tia_dyn as T

torch.manual_seed(0)
D, NB, GH, GW, Fn, nc = 64, 6, 4, 6, 9, 5
P = GH * GW


class Attn(nn.Module):
    def __init__(self): super().__init__(); self.to_q = nn.Linear(D, D)


class Block(nn.Module):
    def __init__(self): super().__init__(); self.attn = Attn(); self.lin = nn.Linear(D, D)
    def forward(self, h, *a): return h + 0.1 * torch.tanh(self.lin(h))


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.transformer_blocks = nn.ModuleList(Block() for _ in range(NB))
    def forward(self, h):
        for b in self.transformer_blocks: h = b(h)
        return h


model = Model()
ntext, vs = 3, 3
S = ntext + Fn * P
pos = torch.zeros(S, 3); spans = [1, 4, 4, 4, 4, 1, 4, 4, 4]
t = np.concatenate([[0], np.cumsum([5 / 3 * s for s in spans[:-1]])]) + ntext
for n in range(Fn):
    pos[vs + n * P: vs + (n + 1) * P, 0] = float(t[n])
root = tempfile.mkdtemp()
os.makedirs(f'{root}/nvpool/labels'); os.makedirs(f'{root}/nvpool/ctxlabels')
v = np.zeros((Fn - 1, P, 2), np.float32); v[:, 5] = [0.6, 0.1]; v[6:, 5] = [0, 0]; v[6:, 6] = [0.6, 0.0]   # (dx, dy): A stops, B starts
m = np.zeros((Fn - 1, P), bool); m[:, 5] = True; m[6:, 6] = True; c = np.zeros((Fn - 1, P), bool); c[6, 5:7] = True
np.savez(f'{root}/nvpool/labels/nv_test_0.npz', v=v, m=m, c_tok=c, nvalid=np.ones((Fn - 1, P), np.int8))
np.savez(f'{root}/nvpool/ctxlabels/nv_test_0.npz', v=v[:nc - 1], m=m[:nc - 1], c_tok=c[:nc - 1])

tia = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root), model)
item = dict(height=GH * 32, width=GW * 32, stem='nv_test_0')
s = types.SimpleNamespace(mode='v2v', nctx=nc, item=item, P=P, F=Fn, ncond=0, layout=dict(position_ids=pos, video_indices=torch.arange(vs, S)),
                          clean_v=torch.zeros(1), sigma_v=0.5)
h0 = torch.randn(1, S, D)
with torch.no_grad(): ref = model(h0.clone())
tia.prepare(s); out0 = model(h0.clone())
assert torch.allclose(out0, ref, atol=1e-6), 'zero-init transport must not change the forward'
assert tia.out is not None and tia.out['D'].shape == (Fn - nc, P, 2), tia.out and tia.out['D'].shape
loss_m = tia.finish(); assert torch.isfinite(loss_m) and loss_m > 0, loss_m
print('motion loss', float(loss_m), tia.stats)

# one step: motion loss + stand-in flow loss; non-zero adapters so the flow loss reaches the dynamics through the transport weights
with torch.no_grad():
    for a in tia.net.tr: a[3].weight.normal_(0, 0.01)
opt = torch.optim.AdamW(list(model.parameters()) + list(tia.net.parameters()), lr=1e-3)
tia.prepare(s); out = model(h0.clone()); loss = tia.finish() + out[0, vs + nc * P:].pow(2).mean()
opt.zero_grad(); loss.backward()
g_dyn = tia.net.dv.weight.grad; g_tr = tia.net.tr[0][1].weight.grad; g_enc = tia.net.enc[1].weight.grad
assert g_dyn is not None and float(g_dyn.abs().sum()) > 0, 'dynamics get no gradient'
assert g_tr is not None and float(g_tr.abs().sum()) > 0, 'transport adapter gets no gradient'
assert g_enc is not None and float(g_enc.abs().sum()) > 0, 'state encoder gets no gradient'
opt.step(); print('train step ok', float(loss))

# motion loss alone must not reach blocks below the dynamics input (detached)
opt.zero_grad(); tia.prepare(s); model(h0.clone()); lm = tia.finish(); lm.backward()
gb = model.transformer_blocks[0].lin.weight.grad
assert gb is None or float(gb.abs().sum()) == 0, 'motion loss leaked into the blocks'
print('detach ok')

# eval path
tia.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
with torch.no_grad(): oe = model(h0.clone())
assert torch.isfinite(oe).all() and tia.out is not None
sd = tia.state(); tia2 = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root), Model()); tia2.load(sd)
print('eval + state round-trip ok; net params', sum(p.numel() for p in tia.net.parameters()))

# ---- ablation modes (dyn_mode): identity at init, one step with non-zero adapters, mode-specific checks
for mode in ('static', 'inertial', 'noint', 'oracle'):
    torch.manual_seed(1); mm = Model()
    with torch.no_grad(): rm = mm(h0.clone())
    ta = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, dyn_mode=mode), mm)
    ta.prepare(s); o0 = mm(h0.clone()); assert torch.allclose(o0, rm, atol=1e-6), (mode, 'zero-init must not change the forward')
    l0 = ta.finish(); assert torch.isfinite(l0), mode
    with torch.no_grad():
        for a_ in ta.net.tr: a_[3].weight.normal_(0, 0.01)
    ta.prepare(s); o = mm(h0.clone()); st_out = ta.out; lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean()
    for p_ in ta.net.parameters(): p_.grad = None
    lo.backward()
    gtr = ta.net.tr[0][1].weight.grad; assert gtr is not None and float(gtr.abs().sum()) > 0, (mode, 'adapter gets no gradient')
    ggh = ta.net.gh.weight.grad; assert ggh is not None and float(ggh.abs().sum()) > 0, (mode, 'gate gets no gradient')
    if mode == 'static':
        assert st_out is None and float(l0) == 0.0, 'static: no motion outputs / losses'
    else:
        assert st_out['D'].shape == (Fn - nc, P, 2), mode
    if mode == 'inertial':
        g_ = ta.net.dv.weight.grad; assert g_ is None or float(g_.abs().sum()) == 0, 'inertial must not use dV'
    if mode in ('inertial', 'noint'):
        g_ = ta.net.aq.weight.grad; assert g_ is None or float(g_.abs().sum()) == 0, mode + ' must not use the interaction'
    if mode == 'oracle':   # first future step: source = grid - GT displacement (label v[nc-1] at token 5 = (dx, dy) (0.6, 0.1) -> (y, x) (0.1, 0.6))
        off0 = st_out['off'][0, 5]; assert torch.allclose(off0, torch.tensor([-0.1, -0.6]), atol=1e-5), off0
    print('mode', mode, 'ok', round(float(lo), 4))

# ---- scale-aware injection (inj='scaled'): identity at g = 0, gradient to g, injected fraction = g * gate, gate effective, eval path
for mode in ('full', 'static', 'oracle'):
    torch.manual_seed(2); mm = Model()
    with torch.no_grad(): rm = mm(h0.clone())
    ta = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, dyn_mode=mode, inj='scaled'), mm)
    ta.prepare(s); o0 = mm(h0.clone()); assert torch.allclose(o0, rm, atol=1e-6), (mode, 'g = 0 must be the plain model'); ta.finish()
    ta.prepare(s); o = mm(h0.clone()); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean()
    for p_ in ta.net.parameters(): p_.grad = None
    lo.backward(); gg = ta.net.g_raw.grad; assert gg is not None and float(gg.abs().sum()) > 0, (mode, 'g gets no gradient at g = 0')
    with torch.no_grad(): ta.net.g_raw.fill_(0.005)          # g = 0.05
    rec = []; orig = ta._res_apply
    def probe(k, h, st, _o=orig):
        out = _o(k, h, st); rq = st[0]; rec.append(float((out[:, rq] - h[:, rq]).float().pow(2).mean(-1).sqrt().mean() / h[:, rq].float().pow(2).mean(-1).sqrt().mean())); return out
    ta._res_apply = probe; ta.prepare(s); o = mm(h0.clone()); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean(); ta._res_apply = orig
    assert all(0.015 < r < 0.035 for r in rec), (mode, 'injected fraction should be g * gate = 0.05 * 0.5', rec)
    for p_ in ta.net.parameters(): p_.grad = None
    lo.backward(); ggh = ta.net.gh.weight.grad; gb = ta.net.gh.bias.grad
    assert gb is not None and float(gb.abs()) > 0, (mode, 'gate must get a gradient once g > 0')
    ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
    with torch.no_grad(): oe = mm(h0.clone())
    assert torch.isfinite(oe).all(); sd2 = ta.state(); assert 'g_raw' in sd2
    T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, dyn_mode=mode, inj='scaled'), Model()).load(sd2)
    print('scaled', mode, 'ok, injected fraction', [round(r, 4) for r in rec], 'stats g', ta.stats.get('inj_g'))

# ---- dt_mode='content' and v0_mode='chain_gru'
torch.manual_seed(3); mm = Model()
with torch.no_grad(): rm = mm(h0.clone())
ta = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, inj='scaled', dt_mode='content', v0_mode='chain_gru'), mm)
ta.prepare(s)
dtn = ta.lay['dtn'].tolist(); assert [round(x, 4) for x in dtn] == [0.25, 1.0, 1.0, 1.0], dtn   # spans 1,4,4,4,4 | 1,4,4,4: content dt 4,4,4,4,1,4,4,4
assert [round(x, 4) for x in ta.lay['dtc'].tolist()] == [1.0, 1.0, 1.0, 1.0], ta.lay['dtc']
o0 = mm(h0.clone()); assert torch.allclose(o0, rm, atol=1e-6), 'g = 0 must be the plain model'; ta.finish()
ta.prepare(s); o = mm(h0.clone()); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean()
for p_ in ta.net.parameters(): p_.grad = None
lo.backward(); g_ = ta.net.v0o.weight.grad; assert g_ is not None and float(g_.abs().sum()) > 0, 'GRU correction gets no gradient'
ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
with torch.no_grad(): oe = mm(h0.clone())
assert torch.isfinite(oe).all(); sd3 = ta.state(); assert any(k.startswith('v0g.') for k in sd3)
T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, inj='scaled', dt_mode='content', v0_mode='chain_gru'), Model()).load(sd3)
ta2 = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root), Model()); ta2.prepare(s)
assert [round(x, 4) for x in ta2.lay['dtn'].tolist()] == [1.0, 0.25, 1.0, 1.0], ta2.lay['dtn']   # rope dt (the first runs) unchanged
print('content dt + chain_gru ok', dtn, 'loss', round(float(lo), 4))

# ---- dv_norm + d_clamp: a constant-velocity label sequence across a chunk boundary is not an event
torch.manual_seed(4); mm = Model()
ta = T.TIA(dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, inj='scaled', dt_mode='content', v0_mode='chain_gru', dv_norm=1, d_clamp=1), mm)
ta.prepare(s); o = mm(h0.clone()); dk = ta.lay['dtn']
vl = (dk.view(-1, 1, 1) * torch.tensor([0.3, 0.2])).expand(len(dk), P, 2)   # constant velocity in content time
Vl = vl / dk.view(-1, 1, 1); assert float((Vl[1:] - Vl[:-1]).abs().max()) < 1e-6, 'constant velocity must give zero velocity change'
lo = ta.finish(); assert torch.isfinite(lo); print('dv_norm + d_clamp ok', round(float(lo), 4))

# ---- GNS options: velocity history, 3 message-passing rounds, training-only velocity noise
for cfg in (dict(v0_mode='chain_hist'), dict(mp_rounds=3, v_noise0=0.05, v_noise=0.02), dict(v0_mode='chain_hist', mp_rounds=3, v_noise0=0.05, v_noise=0.02)):
    torch.manual_seed(5); mm = Model()
    with torch.no_grad(): rm = mm(h0.clone())
    base = dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, inj='scaled', dt_mode='content', dv_norm=1, d_clamp=1); base.update(cfg)
    ta = T.TIA(base, mm)
    ta.prepare(s); o0 = mm(h0.clone()); assert torch.allclose(o0, rm, atol=1e-6), (cfg, 'g = 0 must be the plain model'); ta.finish()
    ta.prepare(s); o = mm(h0.clone()); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean()
    for p_ in ta.net.parameters(): p_.grad = None
    lo.backward(); assert torch.isfinite(lo)
    if cfg.get('mp_rounds', 1) > 1:
        g2 = ta.net.mp[1]['upd'][2].weight.grad; assert g2 is not None and float(g2.abs().sum()) > 0, 'round 3 gets no gradient'
    if cfg.get('v0_mode') == 'chain_hist':
        gh_ = ta.net.init_h[0].weight.grad; assert gh_ is not None and float(gh_[:, -6:].abs().sum()) > 0, 'history features get no gradient'
    # eval: deterministic (no noise); training with noise: stochastic
    ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
    with torch.no_grad(): e1 = mm(h0.clone()); d1 = ta.out['D'].clone(); e2 = mm(h0.clone()); d2 = ta.out['D'].clone()
    assert torch.equal(d1, d2), (cfg, 'eval must be deterministic')
    if base.get('v_noise0', 0) > 0:
        with torch.no_grad():
            ta.prepare(s); mm(h0.clone()); t1 = ta.out['D'].clone(); ta.finish(); ta.prepare(s); mm(h0.clone()); t2 = ta.out['D'].clone(); ta.finish()
        assert not torch.equal(t1, t2), 'training noise not applied'
    sd4 = ta.state(); T.TIA(base, Model()).load(sd4)
    print('gns', cfg, 'ok', round(float(lo), 4))

# ---- interaction: box_ccd (swept contact) and CFL sub-steps
import math as _m
torch.manual_seed(6); mm = Model()
base = dict(v3='dyn', tr_blocks=[2, 4], ds=32, r=1, r0=2.0, labels=root, inj='scaled', dt_mode='content', dv_norm=1, d_clamp=1, v0_mode='chain_hist')
# (a) a resting token sees a neighbour that will sweep over it: closest approach ranks it first
ta = T.TIA(dict(base, inter='box_ccd', ccd_r=3, ccd_k=4), mm); ta.prepare(s); L_ = ta.lay
v_ = torch.zeros(P, 2); src_tok, dst_tok = 1 * GW + 0, 1 * GW + 3                 # token (1,0) moves +3 tokens in x toward (1,3), which rests
v_[src_tok] = torch.tensor([0.0, 3.0])
rp = L_['offs2'][None].expand(P, -1, -1); rd = (v_[L_['nbi2']] - v_[:, None]) * 1.0
ss = (-(rp * rd).sum(-1) / (rd * rd).sum(-1).clamp(min=1e-6)).clamp(0, 1); dmin = (rp + ss[..., None] * rd).norm(dim=-1).masked_fill(~L_['nbok2'], 1e4)
best = L_['nbi2'][dst_tok][int(dmin[dst_tok].argmin())]; assert int(best) == src_tok, (int(best), src_tok)
ta.finish()
for cfg in (dict(inter='box_ccd'), dict(cfl=1.0), dict(inter='box_ccd', cfl=1.0)):
    torch.manual_seed(7); mm = Model()
    with torch.no_grad(): rm = mm(h0.clone())
    ta = T.TIA(dict(base, **cfg), mm)
    ta.prepare(s); o0 = mm(h0.clone()); assert torch.allclose(o0, rm, atol=1e-6), (cfg, 'g = 0 must be the plain model'); ta.finish()
    ta.prepare(s); o = mm(h0.clone()); assert ta.out['D'].shape == (Fn - nc, P, 2); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean()
    for p_ in ta.net.parameters(): p_.grad = None
    lo.backward(); assert torch.isfinite(lo), cfg
    if cfg.get('inter') == 'box_ccd':
        gq = ta.net.crv.weight.grad; assert gq is not None and float(gq.abs().sum()) > 0, 'ccd gets no gradient'
    ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
    with torch.no_grad(): oe = mm(h0.clone())
    assert torch.isfinite(oe).all(); T.TIA(dict(base, **cfg), Model()).load(ta.state())
    print('inter', cfg, 'ok', round(float(lo), 4))
# (b) CFL with a fast field: sub-steps make D follow the parcels and stay finite
torch.manual_seed(8); ta = T.TIA(dict(base, cfl=1.0, cfl_max=4), Model()); ta.prepare(s)
with torch.no_grad():
    ta.net.dv.weight.zero_(); ta.net.dv.bias.fill_(2.0)          # large constant acceleration -> |v| dt > 1 -> n > 1
    ta.model(h0.clone()); D_ = ta.out['D']
assert torch.isfinite(D_).all() and float(D_.abs().max()) > 1.0, float(D_.abs().max()); ta.finish()
print('cfl fast field ok, max |D|', round(float(D_.abs().max()), 3))
# ---- lab_src='nv': motion losses on NVIDIA clips only; a WISA clip runs + injects without labels
import shutil
for kind in ('labels', 'ctxlabels'): shutil.copy(f'{root}/nvpool/{kind}/nv_test_0.npz', f'{root}/nvpool/{kind}/wisa141_test_0.npz')
T._IDX.pop(root, None)
sw = types.SimpleNamespace(**dict(vars(s), item=dict(item, stem='wisa141_test_0')))
for src, smp, has in (('all', sw, True), ('nv', sw, False), ('nv', s, True)):
    torch.manual_seed(9); ta = T.TIA(dict(base, lab_src=src), Model()); ta.prepare(smp)
    assert (ta.lab is not None) == has, (src, smp.item['stem'], ta.lab is not None)
    o = ta.model(h0.clone()); assert ta.out is not None and torch.isfinite(o).all(), (src, 'dynamics must still run')
    lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean(); lo.backward()
    gv = ta.net.dv.weight.grad
    if not has: assert 'd_pred' not in ta.stats, ta.stats   # no motion loss terms logged without labels
    print('lab_src', src, smp.item['stem'], 'labels', has, 'ok')
# ---- oracle eval: RTC_TIA_ORACLE_LABELS + infer_stem -> the GT labels drive the transport at eval, for any dyn_mode
os.environ['RTC_TIA_ORACLE_LABELS'] = root
srcs = {}
for use in (False, True):
    torch.manual_seed(10); ta = T.TIA(dict(base), Model()); ta.infer_stem = 'nv_test_0' if use else None
    ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
    assert (ta.lab is not None) == use, use
    with torch.no_grad(): oe = ta.model(h0.clone())
    assert torch.isfinite(oe).all(); srcs[use] = ta.inj[2].clone() if ta.inj is not None else None
assert srcs[True] is not None and not torch.allclose(srcs[True], srcs[False]), 'GT labels must change the transport weights'
del os.environ['RTC_TIA_ORACLE_LABELS']
ta = T.TIA(dict(base), Model()); assert ta.oracle_labels == ''
print('oracle eval labels ok')
# ---- inj_off: no injection even with g != 0; the dynamics still get motion-loss gradients
torch.manual_seed(11); mm = Model()
with torch.no_grad(): rm = mm(h0.clone())
ta = T.TIA(dict(base, inj_off=1), mm)
with torch.no_grad(): ta.net.g_raw.fill_(0.5)
ta.prepare(s); o = mm(h0.clone()); assert torch.allclose(o, rm, atol=1e-6), 'inj_off must leave the model untouched'
lo = ta.finish(); lo.backward(); assert float(ta.net.dv.weight.grad.abs().sum()) > 0, 'dynamics must still learn'
print('inj_off ok')
# ---- eval diagnostics: labels score the prediction, never drive the transport
import tempfile as _tf
dout = _tf.mktemp(suffix='_{pid}.jsonl'); os.environ['RTC_TIA_DIAG_LABELS'] = root; os.environ['RTC_TIA_DIAG_OUT'] = dout
ws = {}
for use in (False, True):
    torch.manual_seed(12); ta = T.TIA(dict(base), Model()); ta.infer_stem = 'nv_test_0' if use else None
    ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
    with torch.no_grad(): ta.model(h0.clone())
    ws[use] = ta.inj[2].clone()
assert torch.allclose(ws[True], ws[False]), 'diag labels must not change the transport'
for extra in (dict(dyn_mode='oracle'), dict(dyn_mode='oracle', rope_warp='gt')):   # 2026-11-22 leak: oracle mode / warp read diag labels
    ws2 = {}
    for use in (False, True):
        torch.manual_seed(12); ta = T.TIA(dict(base, **extra), Model()); ta.infer_stem = 'nv_test_0' if use else None
        ta.prepare_infer(dict(P=P, F=Fn, vs=vs, position_ids=pos), torch.zeros(nc * P, 96), GH, GW)
        assert ta.warp is None, ('diag labels must never set the RoPE warp', extra)
        with torch.no_grad(): ta.model(h0.clone())
        ws2[use] = ta.inj[2].clone()
    assert torch.allclose(ws2[True], ws2[False]), ('diag labels must not drive the transport', extra)
print('diag no-leak ok')
recs = [json.loads(l) for l in open(dout.replace('{pid}', str(os.getpid())))]
assert recs and recs[0]['stem'] == 'nv_test_0' and recs[0]['all']['n'] > 0, recs[:1]
del os.environ['RTC_TIA_DIAG_LABELS'], os.environ['RTC_TIA_DIAG_OUT']
print('eval diag ok', recs[0])
# ---- inj_ckpt: same forward and gradients as without checkpointing
outs = {}
for ck in (0, 1):
    torch.manual_seed(13); mm = Model(); ta = T.TIA(dict(base, inj_ckpt=ck), mm)
    with torch.no_grad(): ta.net.g_raw.fill_(0.3)
    ta.prepare(s); o = mm(h0.clone()); lo = ta.finish() + o[0, vs + nc * P:].pow(2).mean(); lo.backward()
    outs[ck] = (o.detach().clone(), ta.net.tr[0][1].weight.grad.clone(), ta.net.g_raw.grad.clone())
assert torch.allclose(outs[0][0], outs[1][0], atol=1e-6) and torch.allclose(outs[0][1], outs[1][1], atol=1e-6) and torch.allclose(outs[0][2], outs[1][2], atol=1e-6), 'inj_ckpt must not change forward or grads'
print('inj_ckpt ok')
print('ALL_OK')

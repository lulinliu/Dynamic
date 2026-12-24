#!/usr/bin/env python3
"""mix21/mix21_train.py -- session 1 (2026-12-20): the mix21 fine-tune of the bidirectional DiT (bidit20 arm 'bi', same architecture) on
mixed NVIDIA-synthetic + WISA training clips with per-sample MiniMax-H3 T2VA text.

Start: M141 V step 200 (bidit_run.setup, unchanged: H3 base, S, U_R, typ frozen; render LoRA loaded) + bidit20 arm_bi_step200.pt
  (sha256 75c7db93...: render LoRA, PhysBranch, AdamW state; bidit_cli.check_full). Trainables: render LoRA + PhysBranch (AdamW lr 1e-4,
  clip 1.0 over both), FM objective on the 27 future latents only.
Data: a training SNAPSHOT (json; INCREMENTAL_v1.md section 5/6) listing per id: domain, source_id, group_id, the prompt embedding
  (text shard + index), the base-VAE prefix / future rows (latent shard + index) and the prefix-only DIS state (state shard + index).
Per step (one sample; one pass without replacement over the snapshot, domains interleaved):
  TextSwitch.set (the sample's prompt rows + H3 layout rebuilt: rig / model.lay / model.geo)  ->  state entry: mirror (render LoRA scale 0,
  layout + prompt of THIS sample, mirror noise from the sample identity), rollout of the frozen S on the DIS bodies, R rows in geometry A
  (frozen ph_ref head) with carriers B0, R clock asserted against the current layout; B = 0 -> R None + zero-body branch context  ->
  FM batch (clean_fm_target.fm_batch; FM noise from the step seed, checked unequal to the mirror noise)  ->  bidit.bi_forward(mode 'bi')
  -> loss, backward, clip, AdamW.
Schedule (mix21 namespace, no replay of M141 / bidit20 seeds): order = seeded permutation per domain, interleaved; per step rounds 1..4,
  sigma = sig_of_u(clamp(u, 0.02, 0.98)), fm_seed, perm_seed from u32('mix21/schedule_v1', ...).
Checkpoints: mix21_bi_step<N>.pt (never overwritten): render LoRA, branch, optimiser, step, consumed ids, snapshot sha256, parent sha256.
  --resume continues from the newest checkpoint of --out; a larger snapshot (appended batches) continues with its unconsumed ids only.
Storage: before every checkpoint the mix21 tree + the new file must stay < 1e12 bytes and the project >= 700 GB free (hard stop, exit 9).
Modes: selftest (CPU) | train --snapshot S --out DIR --steps N [--resume] [--ckpt-every K] [--max-sec T] | check (gradient / clock / text tests)."""
import os, sys, json, time, math, hashlib, argparse, traceback
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))); BDIR = DW + '/srcfield/handoff/bidit20'
for _p in (HERE, BDIR):
    if _p not in sys.path: sys.path.insert(0, _p)
import bidit as BD
import mix21_text as MT
SELF = 'srcfield/handoff/mix21/mix21_train.py'
TAG = 'mix21/schedule_v1'; MTAG = 'mix21/mirror_v1'
PARENT = DW + '/runs/lpd-s5/bidit20/train_formal_v2/arm_bi_step200.pt'
PARENT_SHA = '75c7db9364b107a8b1c593094583e5e531229459f1c4c97e031cb43e5e245c5a'
CAP, KEEP = 10 ** 12, 700 * 10 ** 9
NC, NL, P, NK = BD.NC, BD.NL, BD.P, BD.NK
MODS = {m: 'srcfield/handoff/bidit20/%s.py' % m for m in ('bidit', 'bidit_run', 'bidit_run_r1', 'bidit_cli', 'bidit_cli_r1', 'bidit_cli_r2')}
MODS.update({m: 'srcfield/handoff/mix21/%s.py' % m for m in ('mix21_text', 'mix21_train', 'prefix_pack', 'prefix_dis')})


def u32(*a): return BD.u32(*a)


# ------------------------------------------------------------------ schedule
def order_of(snap_ids, seed=0):
    """domain-interleaved seeded permutation of the snapshot ids (stable: depends only on the id set per domain and the seed)"""
    by = {}
    for i, d in snap_ids: by.setdefault(d, []).append(i)
    perm = {}
    for d, ids in sorted(by.items()):
        ids = sorted(ids); g = torch.Generator().manual_seed(u32(TAG, 'order', seed, d)); perm[d] = [ids[j] for j in torch.randperm(len(ids), generator=g).tolist()]
    out, doms, k = [], sorted(perm), 0
    while any(perm[d] for d in doms):
        d = doms[k % len(doms)]; k += 1
        if perm[d]: out.append(perm[d].pop(0))
    return out


def step_draw(step, seed=0, nref=4):
    import h3rig as H3
    g = torch.Generator().manual_seed(u32(TAG, 'step', seed, int(step)))
    rounds = 1 + int(torch.randint(int(nref), (1,), generator=g)); u = float(torch.rand((), generator=g))
    return dict(rounds=rounds, sig=float(H3.sig_of_u(min(max(u, 0.02), 0.98), H3.VSHIFT)), fm_seed=u32(TAG, 'fm', seed, int(step)), perm_seed=u32(TAG, 'perm', seed, int(step)))


def plan(snapshot_ids, consumed, seed=0):
    """the ids still to train in this pass: the snapshot order minus the consumed ones; consumed ids must all be in the snapshot"""
    ids = {i for i, _ in snapshot_ids}; miss = [c for c in consumed if c not in ids]
    if miss: raise ValueError('snapshot lacks %d consumed ids (e.g. %s): refused' % (len(miss), miss[:3]))
    done = set(consumed); return [i for i in order_of(snapshot_ids, seed) if i not in done]


def no_replay(n=2048, seed=0):
    """mix21 fm / perm seeds vs M141 (train_short schedule steps 0..199) and bidit20 (256..455): disjoint"""
    import film as FM
    TS = FM.TS; old = set()
    for s in list(range(200)) + list(range(256, 456)):
        old.add(TS.u32(TS.SCHED_TAG, 'fm', 0, s)); old.add(TS.u32(TS.SCHED_TAG, 'perm', 0, s))
    new = {u32(TAG, k, seed, s) for s in range(n) for k in ('fm', 'perm')}
    return dict(ok=not (old & new), shared=len(old & new), n_new=len(new))


# ------------------------------------------------------------------ data
class Mix21Data:
    """everything per id from the snapshot's shards; no clip, raw video, label or caption text is opened here"""
    def __init__(self, snap_path):
        raw = open(snap_path, 'rb').read(); self.sha = hashlib.sha256(raw).hexdigest(); S = json.loads(raw); self.S = S; root = os.path.join(DW, S['root'])
        self.items = {r['id']: r for r in S['items']}; self.ids = [(r['id'], r['domain']) for r in S['items']]
        if len(self.items) != len(S['items']): raise ValueError('duplicate ids in snapshot')
        for k in ('source_id', 'group_id'):
            v = [r[k] for r in S['items']]
            if len(set(v)) != len(v): raise ValueError('a %s occurs twice in the snapshot' % k)
        cache = {}
        def load(ref):
            p, j = ref.split('#'); j = int(j); f = os.path.join(root, p)
            if f not in cache: cache[f] = dict(np.load(f, allow_pickle=False))
            return cache[f], j
        self.text, self.rows, self.state = {}, {}, {}
        for r in S['items']:
            z, j = load(r['text_ref']); o = z['offsets']; e = torch.from_numpy(z['emb_bf16_as_int16'][o[j]:o[j + 1]].copy()).view(torch.bfloat16)
            if str(z['ids'][j]) != r['id'] or str(z['prompt_sha256'][j]) != r['prompt_sha256']: raise ValueError('text row / prompt sha differs for %s' % r['id'])
            self.text[r['id']] = (e, torch.full((len(e),), int(z['text_tag']), dtype=torch.long))
            z, j = load(r['latent_ref'])
            if str(z['ids'][j]) != r['id']: raise ValueError('latent row is not %s' % r['id'])
            self.rows[r['id']] = (torch.from_numpy(z['prefix_rows'][j].copy()), torch.from_numpy(z['future_rows'][j].copy()))
            z, j = load(r['state_ref'])
            if str(z['ids'][j]) != r['id']: raise ValueError('state row is not %s' % r['id'])
            a, b = int(z['offsets'][j]), int(z['offsets'][j + 1])
            self.state[r['id']] = dict(q=z['q'][a:b].copy(), kin_raw=z['kin_raw'][a:b].copy(), carrier_b0=z['carrier_b0'][a:b].copy(), ph_ref=z['ph_ref'][a:b].copy(), B=b - a)
        cache.clear()

    def ident(self, i): r = self.items[i]; return dict(label='train', run=i, stem=i, dataset='mix21_' + r['domain'], camera='-')


# ------------------------------------------------------------------ one step
def clip_state(TS, model, ts_switch, data, i, rounds, perm_seed, HD):
    import bidit_cli_r2 as C2
    PC, CA, CFT = TS.PC, TS.CA, TS.CFT; dev = model.dev
    x0p = CFT.assert_state_input(data.rows[i][0], torch).to(dev); eps_m, na_m = TS.PD.mirror_noise(model.rig, u32(MTAG, i))
    ts_switch.check_mirror_inputs(); old = PC.render_lora_scale(model.T, 0.0)
    try: m = PC.mirror(model.T, model.lay, x0p, eps_m, na_m, model.rig.prm, 's1', model.sp.nblk)
    finally: PC.restore_scale(old)
    st_ = data.state[i]
    if st_['B'] == 0: return None, C2.zero_ctx(dev, HD=HD), eps_m, 0
    q = torch.from_numpy(st_['q']).to(dev); kin = torch.from_numpy(st_['kin_raw']).to(dev); B = int(st_['B'])
    perm = torch.randperm(model.sp.eid.shape[0], generator=torch.Generator().manual_seed(int(perm_seed)))[:B].to(dev)
    with torch.no_grad():
        st = CA.rollout(model.sp, model.geo, m, CA.base_b0(m, q), kin, q, int(rounds), perm)
        ph_ref = torch.from_numpy(st_['ph_ref']).to(dev); R = CA.make_rows(model.inj, st, q, model.geo, 'A', ph_ref, torch.from_numpy(st_['carrier_b0']))
        us = model.inj.U(st['h'].float())
    nR = MT.check_R_clock(R, model.rig)
    ctx = dict(h_prior=st['h'].detach().float(), kin=kin.float(), pos=ph_ref.float(), uself=us.detach(), perm=BD.derange(B, u32(TAG, 'wrong', i)) if B >= 2 else None)
    return R, ctx, eps_m, nR


def setup_all():
    import bidit_run as BR, bidit_run_r1 as G, bidit_cli as C, film as FM
    TS = FM.TS; _imp = TS.import_audit; TS.import_audit = lambda extra=None: _imp(dict(extra or {}, **MODS))
    BR.SELF = SELF
    FM_, TS, rd, data_old, model, cfg, names, lora, ho1, meta = BR.setup()
    d, arm, sn = C.ckpt_meta(PARENT); C.check_full(d, 'bi', sn, 200)
    if BD.sha256_file(PARENT) != PARENT_SHA: raise RuntimeError('parent checkpoint sha differs')
    HD = int(model.rig.HD); br = G.GuardedBranch(HD, dh=256, d=256, heads=4, nkin=10, seed=0).to(model.dev); br.load_state_dict(d['branch']); br.train()
    BR.put_lora(names, lora, d['lora'])
    opt = torch.optim.AdamW([dict(params=lora, lr=1e-4, weight_decay=0.0), dict(params=list(br.parameters()), lr=1e-4, weight_decay=0.0)]); opt.load_state_dict(d['opt'])
    return dict(FM=FM_, TS=TS, BR=BR, model=model, names=names, lora=lora, br=br, opt=opt, meta=meta, parent=d, HD=HD, ho1=ho1, rd=rd)


def train_step(E, data, sw, i, step, update=True):
    TS, model, br, opt, lora = E['TS'], E['model'], E['br'], E['opt'], E['lora']; dev = model.dev; t0 = time.time()
    if update and not E.get('gate_verified'): raise RuntimeError('optimizer updates are locked: no verified data-ready gate record for this snapshot')
    e, tags = data.text[i]; cur = sw.set(e, tags, key=i)
    dr = step_draw(step); R, ctx, eps_m, nR = clip_state(TS, model, sw, data, i, dr['rounds'], dr['perm_seed'], E['HD'])
    g = torch.Generator(device=dev); g.manual_seed(int(dr['fm_seed'])); pr, fu = data.rows[i]; b = TS.CFT.fm_batch(model.rig, pr, fu, g, dr['sig'], torch)
    if torch.equal(b['eps'], eps_m): raise RuntimeError('FM noise equals mirror noise')
    opt.zero_grad(set_to_none=True)
    o, stt = BD.bi_forward(model.R, b['video'], b['aud'], b['sig'], b['sa'], R, br, dict(ctx, mode='bi'), True)
    L = (o[NC * P:] - (b['x0'] - b['eps'])[NC * P:]).float().square().mean(); L.backward()
    gl = float(torch.stack([p.grad.norm() for p in lora if p.grad is not None]).norm()) if any(p.grad is not None for p in lora) else 0.0
    gb = float(torch.stack([p.grad.norm() for p in br.parameters() if p.grad is not None]).norm()) if any(p.grad is not None for p in br.parameters()) else 0.0
    gn = float(torch.nn.utils.clip_grad_norm_(lora + list(br.parameters()), 1.0))
    if not (math.isfinite(float(L)) and math.isfinite(gn)): raise RuntimeError('non-finite loss / gradient at step %d (%s)' % (step, i))
    if update: opt.step()
    else: opt.zero_grad(set_to_none=True)
    return dict(step=step, id=i, domain=data.items[i]['domain'], N_text=cur['N'], S=cur['S'], vs=cur['vs'], B=int(data.state[i]['B']), nR=nR, sig=round(dr['sig'], 5), rounds=dr['rounds'],
                L=float(L), grad_norm=gn, grad_lora=gl, grad_branch=gb, read_norm=float(stt.get('read_norm', 0.0)), write_norm=float(stt.get('write_norm', 0.0)), sec=round(time.time() - t0, 2),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))


# ------------------------------------------------------------------ checkpoints
def ckpt_name(step): return 'mix21_bi_step%d.pt' % int(step)


def latest(out):
    st = [int(f[len('mix21_bi_step'):-3]) for f in os.listdir(out) if f.startswith('mix21_bi_step') and f.endswith('.pt') and f[len('mix21_bi_step'):-3].isdigit()] if os.path.isdir(out) else []
    return max(st) if st else None


def storage_ok(need):
    import prefix_pack as PK
    free, used = PK.project_free(), PK.tree_bytes(DW + '/runs/mix21')
    return free - need >= KEEP and used + need <= CAP, dict(project_free=free, mix21_bytes=used, need=need)


def save(E, out, step, consumed, snap_sha, parent_sha, log_rows):
    import bidit_run as BR
    obj = dict(version='mix21_v1', arm='bi', step=int(step), branch=E['br'].state_dict(), lora=BR.lora_state(E['names'], E['lora']), opt=E['opt'].state_dict(),
               base_ckpt_sha256=E['meta']['ckpt_sha'], L_MID=BD.L_MID, consumed=list(consumed), snapshot_sha256=snap_sha, parent_sha256=parent_sha, start_parent=PARENT_SHA,
               self_sha256=BD.sha256_file(os.path.join(DW, SELF)))
    ok, ev = storage_ok(600 * 10 ** 6)
    if not ok: print('STORAGE_STOP', json.dumps(ev), flush=True); raise SystemExit(9)
    p = os.path.join(out, ckpt_name(step)); sha = E['BR'].save_new(obj, p)
    lp = os.path.join(out, 'log_to_step%d.jsonl' % step)
    with open(lp, 'x') as f:
        for r in log_rows: f.write(json.dumps(r) + '\n')
    print('M21_CKPT step %d sha %s consumed %d storage %s' % (step, sha, len(consumed), json.dumps(ev)), flush=True); return sha


def verify_gate(gate_path, gate_sha, data):
    """the data-ready gate record (data_gate.py, written by its own CPU job after every check passed) bound to THIS snapshot; an environment
    variable is never a credential. data_gate.verify recomputes the checks it can from the snapshot itself."""
    if not gate_path or not gate_sha: raise RuntimeError('training needs --gate and --gate-sha (data-ready gate record)')
    import data_gate as DG                                                                              # not written yet: training is impossible until it exists
    return DG.verify(gate_path, gate_sha, data)


def train(snapshot, out, steps, resume, every, max_sec, gate=None, gate_sha=None):
    t_start = time.time(); E = setup_all(); data = Mix21Data(snapshot); model = E['model']
    E['gate_verified'] = bool(verify_gate(gate, gate_sha, data)); print('M21_GATE verified for snapshot %s' % data.sha[:16], flush=True)
    nr = no_replay(max(2048, steps + 1)); print('M21_NO_REPLAY', json.dumps(nr), flush=True)
    if not nr['ok']: raise RuntimeError('schedule seeds replay M141 / bidit20')
    sw = MT.TextSwitch(model.rig, model, E['TS'].PC); consumed, step, parent_sha = [], 0, PARENT_SHA
    os.makedirs(out, exist_ok=True); k = latest(out)
    if k is not None:
        if not resume: raise RuntimeError('checkpoints exist in %s: pass --resume' % out)
        p = os.path.join(out, ckpt_name(k)); d = torch.load(p, map_location='cpu', weights_only=False)
        if d['base_ckpt_sha256'] != E['meta']['ckpt_sha'] or d['start_parent'] != PARENT_SHA or int(d['step']) != k: raise RuntimeError('resume checkpoint lineage differs')
        E['br'].load_state_dict(d['branch']); E['BR'].put_lora(E['names'], E['lora'], d['lora']); E['opt'].load_state_dict(d['opt'])
        consumed, step, parent_sha = list(d['consumed']), int(d['step']), BD.sha256_file(p)
        astep = sorted({int(float(v['step'])) for v in E['opt'].state_dict()['state'].values()})
        print('M21_RESUME from step %d consumed %d snapshot %s -> %s adam steps %s' % (step, len(consumed), d['snapshot_sha256'][:16], data.sha[:16], astep), flush=True)
    todo = plan(data.ids, consumed)
    if steps <= step: raise RuntimeError('--steps %d <= current step %d' % (steps, step))
    todo = todo[:steps - step]
    if not todo: raise RuntimeError('nothing left to train in this snapshot')
    log = []; s0 = step
    for i in todo:
        r = train_step(E, data, sw, i, step); log.append(r); consumed.append(i); step += 1
        print('M21_STEP %d %s %s N %d B %d nR %d sig %.3f L %.5f gn %.3g gl %.3g gb %.3g w %.3g %.1fs' % (r['step'], r['domain'], i, r['N_text'], r['B'], r['nR'], r['sig'], r['L'], r['grad_norm'],
              r['grad_lora'], r['grad_branch'], r['write_norm'], r['sec']), flush=True)
        if step % every == 0 or step == steps or (max_sec and time.time() - t_start > max_sec):
            parent_sha = save(E, out, step, consumed, data.sha, parent_sha, log); log = []
            if max_sec and time.time() - t_start > max_sec and step < steps: print('M21_TIME_BUDGET step %d' % step, flush=True); return 3
    if log: save(E, out, step, consumed, data.sha, parent_sha, log)
    print('M21_TRAIN_DONE steps %d-%d consumed %d' % (s0, step, len(consumed)), flush=True); return 0


# ------------------------------------------------------------------ dry run (no optimizer update)
def state_digest(E):
    h = hashlib.sha256()
    for t in list(E['lora']) + list(E['br'].parameters()): h.update(t.detach().float().cpu().numpy().tobytes())
    for k, v in sorted(E['opt'].state_dict()['state'].items()):
        for kk in sorted(v): h.update(str(kk).encode()); h.update(torch.as_tensor(v[kk]).detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def dryrun(snapshot, out, n):
    """forward + backward on n snapshot samples WITHOUT optimizer steps, plus the text / layout tests; ends with the state digest unchanged"""
    t0 = time.time(); E = setup_all(); data = Mix21Data(snapshot); model = E['model']; rig = model.rig; dev = model.dev; R3 = model.R
    sw = MT.TextSwitch(rig, model, E['TS'].PC); dg0 = state_digest(E); C = {}; rec = dict(snapshot_sha256=data.sha)
    lay0 = {k: v.clone() for k, v in rig.lay.items()}; prm0 = rig.prm.clone(); vs0, S0 = rig.vs, rig.S; geo0 = dict(model.geo)
    tags0 = torch.load(DW + '/probe_prep/bundle/h3train/empty_space_t2va.pt', map_location='cpu', weights_only=True)['text_token_tags'].reshape(-1).long()
    ids = [i for i, _ in data.ids]; i0 = ids[0]; pr, fu = data.rows[i0]
    g = torch.Generator(device=dev); g.manual_seed(12345); b = E['TS'].CFT.fm_batch(rig, pr, fu, g, 0.6, torch)
    def fwd():
        with torch.no_grad(): return R3(b['video'], b['aud'], b['sig'], b['sa'], None, None, False)
    o_orig = fwd()
    sw.set(prm0[0], tags0, key='empty'); o_empty = fwd()
    C['empty_prompt_layout_equal'] = all(torch.equal(lay0[k].cpu(), rig.lay[k].cpu()) for k in lay0) and (rig.vs, rig.S) == (vs0, S0) and model.geo == geo0
    C['empty_prompt_forward_bitwise'] = bool(torch.equal(o_orig, o_empty))
    # long / short / long and different prompts on the same video
    lens = sorted(((len(data.text[i][0]), i) for i in ids)); i_s, i_l = lens[0][1], lens[-1][1]
    sw.set(*data.text[i_l], key=i_l); f1 = fwd(); sw.set(*data.text[i_s], key=i_s); f2 = fwd(); sw.set(*data.text[i_l], key=i_l); f3 = fwd()
    C['long_short_long_bitwise'] = bool(torch.equal(f1, f3)); d12 = float((f1 - f2).abs().mean() / f1.abs().mean())
    C['different_prompt_changes_forward'] = d12 > 0; rec['prompt_change_rel_mean_abs'] = d12; rec['prompt_lengths'] = [lens[0][0], lens[-1][0]]
    C['prompt_change_beyond_text'] = float((f1 - o_empty).abs().mean() / o_empty.abs().mean()) > 0
    # per-sample dry steps (forward + backward, no update), both domains
    rows = []
    for j, i in enumerate(ids[:n]):
        r = train_step(E, data, sw, i, j, update=False); rows.append(r)
        print('M21_DRY %d %s N %d S %d vs %d B %d nR %d L %.5f gl %.3g gb %.3g %.1fs' % (j, r['domain'], r['N_text'], r['S'], r['vs'], r['B'], r['nR'], r['L'], r['grad_lora'], r['grad_branch'], r['sec']), flush=True)
    C['all_finite'] = all(math.isfinite(r['L']) for r in rows); C['grad_reaches_lora'] = all(r['grad_lora'] > 0 for r in rows)
    C['grad_reaches_branch_when_bodies'] = all(r['grad_branch'] > 0 for r in rows if r['B'] > 0) and any(r['B'] > 0 for r in rows)
    C['both_domains'] = {r['domain'] for r in rows} >= {'nv', 'wisa'}
    C['state_unchanged_no_update'] = state_digest(E) == dg0
    # checkpoint round trip of the (unchanged) state, reloaded into fresh objects
    import bidit_run as BR, bidit_run_r1 as G
    import io
    os.makedirs(out, exist_ok=False); buf = io.BytesIO()                                              # in memory: the dry run writes no checkpoint file
    torch.save(dict(branch=E['br'].state_dict(), lora=BR.lora_state(E['names'], E['lora']), opt=E['opt'].state_dict()), buf); buf.seek(0); d = torch.load(buf, map_location='cpu', weights_only=False)
    br2 = G.GuardedBranch(E['HD'], dh=256, d=256, heads=4, nkin=10, seed=7).to(dev); br2.load_state_dict(d['branch'])
    C['ckpt_roundtrip_branch'] = all(torch.equal(a, c) for a, c in zip(E['br'].parameters(), br2.parameters()))
    C['ckpt_roundtrip_lora'] = all(torch.equal(d['lora'][k]['A'], E['lora'][2 * q].detach().cpu()) and torch.equal(d['lora'][k]['B'], E['lora'][2 * q + 1].detach().cpu()) for q, k in enumerate(E['names']))
    rec.update(checks=C, ok=all(bool(v) for v in C.values()), rows=rows, digest=dg0, sec=round(time.time() - t0, 1), job=os.environ.get('SLURM_JOB_ID'))
    json.dump(rec, open(os.path.join(out, 'dryrun.json'), 'w'), indent=1, default=str)
    print('M21_DRYRUN_%s %s' % ('OK' if rec['ok'] else 'CHECK_FAILED', json.dumps(C)), flush=True); return 0 if rec['ok'] else 8


# ------------------------------------------------------------------ CPU self-test
def selftest():
    ok = []
    def case(n, g, info=''): ok.append((n, bool(g))); print('%s %s %s' % ('ok' if g else 'FAIL', n, info), flush=True)
    ids = [('n%02d' % j, 'nv') for j in range(5)] + [('w%02d' % j, 'wisa') for j in range(4)]
    o = order_of(ids); case('order_is_permutation', sorted(o) == sorted(i for i, _ in ids))
    case('order_interleaves', [x[0] for x in o[:8]] == ['n', 'w'] * 4, o)
    case('order_stable_under_input_order', order_of(list(reversed(ids))) == o)
    rest = plan(ids, o[:3]); case('plan_drops_consumed', rest == o[3:])
    big = ids + [('n99', 'nv'), ('w99', 'wisa')]; rest2 = plan(big, o[:3]); case('larger_snapshot_continues_without_repeats', not set(rest2) & set(o[:3]) and set(rest2) | set(o[:3]) == {i for i, _ in big})
    try: plan(ids[1:], o[:3] + ['n00']); case('snapshot_missing_consumed_refused', False)
    except ValueError: case('snapshot_missing_consumed_refused', True)
    try:
        d0, d1 = step_draw(0), step_draw(1); case('step_draw_deterministic', step_draw(0) == d0 and d0 != d1 and 1 <= d0['rounds'] <= 4 and 0 < d0['sig'] < 1)
    except ImportError as e: case('step_draw_import', False, str(e))
    case('ckpt_names', ckpt_name(256) == 'mix21_bi_step256.pt')
    case('text_selftest', MT.selftest())
    bad = [n for n, g in ok if not g]
    print('MIX21TRAIN_SELFTEST_%s %d checks%s' % ('OK' if not bad else 'FAIL', len(ok), '' if not bad else ' failed: %s' % bad), flush=True); return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=('selftest', 'train', 'dryrun')); ap.add_argument('--snapshot'); ap.add_argument('--out'); ap.add_argument('--steps', type=int)
    ap.add_argument('--n', type=int, default=8); ap.add_argument('--gate'); ap.add_argument('--gate-sha')
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--ckpt-every', type=int, default=256); ap.add_argument('--max-sec', type=float, default=0)
    a = ap.parse_args(argv)
    if a.mode == 'selftest': return 0 if selftest() else 3
    try:
        if a.mode == 'dryrun': return dryrun(a.snapshot, a.out, a.n)
        return train(a.snapshot, a.out, a.steps, a.resume, a.ckpt_every, a.max_sec, a.gate, a.gate_sha)
    except SystemExit as e: raise
    except Exception as e: traceback.print_exc(); print('M21_REFUSED %s: %s' % (type(e).__name__, e), flush=True); return 7


if __name__ == '__main__': sys.exit(main())

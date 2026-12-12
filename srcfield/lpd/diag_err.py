#!/usr/bin/env python3
"""diag_err.py CKPT -- where does the error of an object state model (train_obj.py checkpoint, source h3ctx) come from? (user 2026-12-07: the
error is far too large, find out why.) On the 73 held-out clips and on every 5th training clip of mt3sub, dynamic bodies only, tokens (32 px):
  1 horizon      the error at future frames 4 .. 88 next to 'not moving' (zero) and constant velocity from the context (cv)
  2 events       a body has an EVENT at the first future frame where the truth leaves the constant-velocity path by more than 1 token
                 (a collision, a bounce, a fall, a stop). Bodies without one up to frame 68 are 'predictable' (cv is right). The model's
                 error on predictable bodies, and before / after the event on the others.
  3 who          the per-body error distribution, the share of the summed error carried by the worst 10 % / 25 % of the bodies, the error
                 relative to the path the body really travels
  4 start        the velocity the model starts with (its displacement at frame 2 / 2) against the true one and against the observed one
GPU job (model forward on cached features). Prints a report and writes <ckpt dir>/diag_err.json."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_dyn as TD, model_obj as MO
T = 90; EV = 1.0


def q(x, ps=(50, 75, 90)): return [round(float(np.percentile(x, p)), 3) for p in ps] if len(x) else None


@torch.no_grad()
def main():
    ckp = sys.argv[1]; dev = torch.device('cuda'); cache = TD.DW + '/data/nvsynth/mt3sub/lpd'
    ck = torch.load(ckp, map_location='cpu', weights_only=True); ca = ck['args']; assert ca['variant'] == 'obj' and ca['source'] == 'h3ctx' and ca.get('geom', '2d') == '2d', ca
    g, stems, scene, held = TD.load_gt(cache, dev); sp = TD.splits('id', stems, scene, held, g)
    assert not ca.get('geo_in', False), 'a --geo-in control needs the simulator geometry as input: not supported here'
    net = MO.ObjLPD(ck['dims'], ck['tc'], ca['dim'], 8, True, False, ca['step'], ca['k'], ca['hist'], 2, ca['dyn_layers'], mix=ca.get('mix', 'global'), inert=ca.get('inert', False), rad=ca.get('rad', False), geo_in=ca.get('geo_in', False), geo_aux=ca.get('geo_aux', False), modes=ca.get('modes', 1)).to(dev); net.load_state_dict(ck['state']); net.eval()
    fr = net.dyn.frames(T); st = ca['step']; assert fr == list(range(st, T + 1, st)) and 68 in fr, fr[:4]; fe = ck.get('feat'); assert fe is not None, 'the checkpoint has no input statistics'
    mm = [np.load('%s/feat_h3ctx_l%02d.npy' % (cache, int(l)), mmap_mode='r') for l in ca['layers'].split(',')]
    sets = dict(test=[int(i) for i in sp['test_id']], train=[int(i) for i in sp['train'][::5]]); rep = dict(ckpt=ckp, name=ca['name'], frames=fr[:3], sets={k: len(v) for k, v in sets.items()})
    for sname, idx in sets.items():
        P = []
        for i in range(0, len(idx), 8):
            j = idx[i:i + 8]; jt = torch.tensor(j, device=dev)
            xs = [((torch.from_numpy(np.ascontiguousarray(m[j])).to(dev).float()) - mu.to(dev)) / sd.to(dev) for m, (mu, sd) in zip(mm, fe)]
            D = net(xs, g['q'][jt], g['qm'][jt], g['tok'][jt], T, g['hist'][jt] if ca['hist'] else None)[0]
            if D.dim() == 5: D = D[torch.arange(len(D), device=dev), net.dyn.aux['logits'].argmax(1)]                # --modes: the mode the scorer picks
            assert D.shape[1] == len(fr), D.shape
            P.append(D.transpose(1, 2).float().cpu())                                                  # (B, Q, F, 2)
        P = torch.cat(P).numpy(); it = torch.tensor(idx, device=dev); fi = [f - 1 for f in fr]
        G = g['d'][it][:, :, fi].cpu().numpy(); V = g['val'][it][:, :, fi].cpu().numpy(); cls = g['cls'][it].cpu().numpy(); v0 = -g['hist'][it][:, :, 0].cpu().numpy() / 4.0
        fa = np.array(fr, np.float32); CV = v0[:, :, None, :] * fa[None, None, :, None]; dyn = cls > 0; sc = [scene[i] for i in idx]
        em = np.linalg.norm(P - G, axis=-1); ez = np.linalg.norm(G, axis=-1); ec = np.linalg.norm(CV - G, axis=-1); M = V & dyn[..., None]         # (n, Q, F)
        cm = lambda e, m: float(np.mean([(e[c] * m[c]).sum() / m[c].sum() for c in range(len(e)) if m[c].any()]))          # per clip, then over clips
        R = dict(clips=len(idx), bodies=int(dyn.sum()))
        # 1 horizon
        R['horizon'] = {int(f): dict(model=round(cm(em[:, :, k:k + 1], M[:, :, k:k + 1]), 3), zero=round(cm(ez[:, :, k:k + 1], M[:, :, k:k + 1]), 3), cv=round(cm(ec[:, :, k:k + 1], M[:, :, k:k + 1]), 3),
                                    valid=round(float(M[:, :, k].sum() / max(1, dyn.sum())), 3)) for k, f in enumerate(fr) if f in (2, 4, 8, 12, 20, 28, 36, 52, 68, 88)}                 # T = 90: with step 4 the last predicted frame is 88
        # 2 events: the first frame <= 68 where the truth is more than EV tokens off the constant-velocity path
        k68 = fr.index(68) + 1; off = (ec > EV) & V; off[:, :, k68:] = False; has = off.any(-1); first = np.where(has, off.argmax(-1), 10 ** 6)               # index into fr
        ki = np.arange(len(fr))[None, None, :]; w68 = M & (ki < k68); pre = w68 & (ki < first[..., None]); post = w68 & (ki >= first[..., None])
        pred = dyn & ~has & V[:, :, 0]; evb = dyn & has
        R['events'] = dict(threshold_tokens=EV, predictable_bodies=int(pred.sum()), event_bodies=int(evb.sum()),
                           event_frame_q25_50_75=q(np.array(fr)[first[evb]], (25, 50, 75)) if evb.any() else None,
                           predictable=dict(model=round(cm(em, w68 & pred[..., None]), 3), zero=round(cm(ez, w68 & pred[..., None]), 3), cv=round(cm(ec, w68 & pred[..., None]), 3)),
                           before_event=dict(model=round(cm(em, pre & evb[..., None]), 3), zero=round(cm(ez, pre & evb[..., None]), 3), cv=round(cm(ec, pre & evb[..., None]), 3)),
                           after_event=dict(model=round(cm(em, post & evb[..., None]), 3), zero=round(cm(ez, post & evb[..., None]), 3), cv=round(cm(ec, post & evb[..., None]), 3)),
                           share_of_summed_error=dict(predictable=round(float((em * (w68 & pred[..., None])).sum() / (em * w68).sum()), 3), before_event=round(float((em * (pre & evb[..., None])).sum() / (em * w68).sum()), 3),
                                                      after_event=round(float((em * (post & evb[..., None])).sum() / (em * w68).sum()), 3)))
        # timing: when does the MODEL leave the cv path, for the bodies that truly do
        offm = (np.linalg.norm(P - CV, axis=-1) > EV) & V; offm[:, :, k68:] = False; hm = offm.any(-1); fm = np.where(hm, offm.argmax(-1), 10 ** 6)
        both = evb & hm; R['events']['model_also_leaves_cv'] = round(float(hm[evb].mean()), 3) if evb.any() else None
        R['events']['model_event_minus_true_frames_q25_50_75'] = q((np.array(fr)[fm[both]] - np.array(fr)[first[both]]).astype(np.float32), (25, 50, 75)) if both.any() else None
        R['events']['predictable_but_model_leaves_cv'] = round(float(hm[pred].mean()), 3) if pred.any() else None
        # 3 who carries the error
        nb = w68.sum(-1); ok = dyn & (nb > 0); ade = (em * w68).sum(-1)[ok] / nb[ok]; path = (ez * w68).sum(-1)[ok] / nb[ok]; srt = np.sort(ade)[::-1]; n = len(srt)
        R['bodies'] = dict(n=int(n), ade_q50_75_90=q(ade), mean=round(float(ade.mean()), 3), share_worst_10pct=round(float(srt[:max(1, n // 10)].sum() / srt.sum()), 3), share_worst_25pct=round(float(srt[:max(1, n // 4)].sum() / srt.sum()), 3),
                           relative_error_q50_75_90=q(ade / np.maximum(path, 0.05)), below_half_token=round(float((ade < 0.5).mean()), 3), below_one_token=round(float((ade < 1.0).mean()), 3))
        R['by_speed'] = {}
        sp0 = np.linalg.norm(v0, axis=-1)[ok]
        for lo, hi in ((0, 0.015), (0.015, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 99)):
            s_ = (sp0 >= lo) & (sp0 < hi)
            if s_.any(): R['by_speed']['%.3f-%.3f tok/frame' % (lo, hi)] = dict(n=int(s_.sum()), model=round(float(ade[s_].mean()), 3), zero=round(float(path[s_].mean()), 3), rel_median=round(float(np.median(ade[s_] / np.maximum(path[s_], 0.05))), 3))
        # 4 the starting velocity (tokens / frame): frame st
        m0 = M[:, :, 0]; vt = G[:, :, 0] / st; vm = P[:, :, 0] / st
        R['start'] = dict(true_speed_mean=round(float(np.linalg.norm(vt, axis=-1)[m0].mean()), 4), model_err=round(float(np.linalg.norm(vm - vt, axis=-1)[m0].mean()), 4), observed_err=round(float(np.linalg.norm(v0 - vt, axis=-1)[m0].mean()), 4))
        # per scene: predictable / after event
        R['scene'] = {}
        for s_ in sorted(set(sc)):
            c = np.array([x == s_ for x in sc]); a_, b_ = w68 & pred[..., None] & c[:, None, None], post & evb[..., None] & c[:, None, None]; w_ = w68 & c[:, None, None]
            R['scene'][s_] = dict(clips=int(c.sum()), bodies=int((dyn & c[:, None]).sum()), event_bodies=round(float(evb[c].sum() / max(1, dyn[c].sum())), 3), all=round(cm(em[c], w68[c]), 3), zero=round(cm(ez[c], w68[c]), 3),
                                  predictable=round(cm(em[c], (w68 & pred[..., None])[c]), 3) if a_.any() else None, after_event=round(cm(em[c], (post & evb[..., None])[c]), 3) if b_.any() else None,
                                  after_event_share=round(float((em * b_).sum() / max(1e-9, (em * w_).sum())), 3))
        rep[sname] = R; print('==', sname, json.dumps({k: v for k, v in R.items() if k != 'scene'}, indent=1), flush=True)
        for s_, v in R['scene'].items(): print('  ', s_, json.dumps(v), flush=True)
    f = os.path.dirname(os.path.abspath(ckp)) + '/diag_err.json'; json.dump(rep, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f); print('DIAG_ERR_DONE', f, flush=True)


if __name__ == '__main__': main()

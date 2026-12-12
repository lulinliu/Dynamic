#!/usr/bin/env python3
"""piq_pred.py CKPT ROOT OUT.npz [THR,THR...] -- the PREDICTED state field of the Physics-IQ clips, in the form of piq_fields.py (dashboard M23-3).

A train_obj.py checkpoint trained on real video (every token its own node: train_obj.load_wisa) predicts, from the 17 context frames alone
(the H3 context features of ROOT/lpd + each token's tracked motion over the context), the displacement of every node token over the 90
future frames (predicted every `step` frames, linear in between, as sample.py --state-from).
-> OUT.npz {'<stem>': (90, 252, 2) float32, '<stem>__valid': (90, 252) all True (a prediction is never 'lost'), '__fps__'} for the 198 take-1
   clips, for piq_eval.py --fields; OUT.json (per threshold: carried tokens per clip, overlap with the tracked field, size of the motion).
THR (token units; default 0; several -> OUT_thr<THR>.npz for each one after the first): a token whose largest predicted displacement is below
THR gets field 0 (told nothing), as sample.py --state-thr. Nothing else is changed.
Self-check: ade68_c of the exported take-1 predictions must reproduce the checkpoint's result.json (test_piq) to 0.01."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M, model_obj as MO, train_dyn as TD, train_obj as TO, piq_fields as PF
from piq_fields import P, TRO


@torch.no_grad()
def main():
    ckp, root, out = sys.argv[1:4]; thrs = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0.0]; assert out.endswith('.npz') and M.GH * M.GW == P; dev = torch.device('cuda')
    ck = torch.load(ckp, map_location='cpu', weights_only=True); ca = ck['args']
    assert ca['variant'] == 'obj' and ca['source'] == 'h3ctx' and ck.get('feat') is not None and ca.get('modes', 1) == 1 and ca['geom'] == '2d' and TRO % ca['step'] == 0 and not ca.get('geo_in', False), ca
    tk = np.load(root + '/lpd/tracks.npz'); fps = np.unique(tk['fps']); assert len(fps) == 1, fps; fps = float(fps[0])
    assert fps == 30.0 and 'mt3sub30' in ca['cache'] and '/nat/' in ca['wisa_cache'], 'time base: the clips are at %g fps, the state model was trained on %s / %s' % (fps, ca['cache'], ca['wisa_cache'])
    g, stems, lab = TO.load_wisa(root + '/lpd', dev, P, 0); n = len(stems); keep = [i for i, s in enumerate(stems) if s.endswith('_t1')]; assert len(keep) == 198, len(keep)
    xs = []
    for l_, lay in enumerate(ca['layers'].split(',')):
        x = torch.from_numpy(np.load('%s/lpd/feat_h3ctx_l%02d%s.npy' % (root, int(lay), ca['tag']), mmap_mode='r')[:]); assert x.shape == (n, ck['tc'], P, ck['dims'][l_]), x.shape
        f = TD.Feat(x.to(dev), np.arange(n), dev); mu, sd = ck['feat'][l_]; assert mu.shape == f.mu.shape, (mu.shape, f.mu.shape); f.mu, f.sd = mu.to(dev), sd.to(dev); xs.append(f); del x      # the standardisation the model was trained with
    net = MO.ObjLPD(ck['dims'], ck['tc'], ca['dim'], 8, True, False, ca['step'], ca['k'], ca['hist'], 2, ca['dyn_layers'], mix=ca.get('mix', 'global'), geom=ca.get('geom', '2d'), grav=not ca.get('no_grav', False),
                    inert=ca.get('inert', False), rad=ca.get('rad', False), geo_in=False, geo_aux=ca.get('geo_aux', False), modes=1).to(dev)
    net.load_state_dict(ck['state']); net.eval(); fr = net.dyn.frames(TRO); assert fr[-1] == TRO and all(f in fr for f in TD.EVF), fr
    it = torch.tensor(keep, device=dev); preds = []
    for i in range(0, len(it), 16):
        j = it[i:i + 16]; D, _ = TO.run(net, xs, g, j, TRO, ca['hist']); assert D.shape == (len(j), len(fr), P, 2) and bool(torch.isfinite(D).all()), D.shape; preds.append(D)
    Db = torch.cat(preds); sc = TD.score(Db[:, [fr.index(f) for f in TD.EVF]].transpose(1, 2), g, it); a68 = float(sc['dyn']['ade68_c']); z68 = float(TD.score(torch.zeros(len(it), P, len(TD.EVF), 2, device=dev), g, it)['dyn']['ade68_c'])
    rj = os.path.dirname(os.path.abspath(ckp)) + '/result.json'; ref = json.load(open(rj))['test_piq']['model']['dyn']['ade68_c'] if os.path.exists(rj) else None
    print('check: take-1 ade68_c %.4f (zero %.4f); result.json test_piq %s' % (a68, z68, ref), flush=True)
    assert ref is None or abs(a68 - ref) < 0.01, 'the exported prediction does not reproduce the test_piq score of the checkpoint'
    fa = torch.arange(1, TRO + 1, device=dev); lo = fa // ca['step'] * ca['step']; k0 = lo // ca['step']; wt = ((fa - lo).float() / ca['step'])[None, :, None, None]
    full = torch.cat([torch.zeros_like(Db[:, :1]), Db], 1); Df = full[:, k0] + wt * (full[:, (k0 + 1).clamp(max=len(fr))] - full[:, k0]); qm = g['qm'][it]; Df = Df * qm[:, None, :, None].to(Df.dtype)      # (198, 90, 252, 2); 0 where the token is not a node
    assert Df.shape == (len(it), TRO, P, 2) and float((Df[:, [f - 1 for f in fr]] - Db * qm[:, None, :, None]).abs().max()) < 1e-5
    Dt = np.ascontiguousarray(tk['D'][keep].transpose(0, 2, 1, 3)); Vt = np.ascontiguousarray(tk['valid'][keep].transpose(0, 2, 1)); mx = Df.norm(dim=-1).amax(1); allv = np.ones((TRO, P), bool); rep = {}
    for ti, thr in enumerate(thrs):
        F = (Df * (mx > thr)[:, None, :, None].to(Df.dtype)).float().cpu().numpy(); Z = {'__fps__': np.float32(fps)}; nc, nt, both, rat = [], [], 0, []
        for b, i in enumerate(keep):
            Z[stems[i]] = F[b]; Z[stems[i] + '__valid'] = allv; cp = set(PF.carried(F[b], allv).tolist()); ct = set(PF.carried(Dt[b], Vt[b]).tolist()); nc.append(len(cp)); nt.append(len(ct)); both += len(cp & ct)
            for t_ in ct:
                if Vt[b][67, t_] and np.linalg.norm(Dt[b][67, t_]) > 0.5: rat.append(float(np.linalg.norm(F[b][67, t_]) / np.linalg.norm(Dt[b][67, t_])))
        rep['%g' % thr] = dict(carried_pred=dict(mean=round(float(np.mean(nc)), 2), median=float(np.median(nc)), max=int(np.max(nc)), clips_with_none=int((np.array(nc) == 0).sum())), carried_tracked_mean=round(float(np.mean(nt)), 2),
                               recall=round(both / max(1, sum(nt)), 3), precision=round(both / max(1, sum(nc)), 3), size_ratio_at_68=dict(n=len(rat), median=round(float(np.median(rat)), 3), mean=round(float(np.mean(rat)), 3)) if rat else None)
        o = out if ti == 0 else out[:-4] + '_thr%g.npz' % thr; np.savez_compressed(o + '.tmp.npz', **Z); os.replace(o + '.tmp.npz', o); print('wrote', o, 'thr %g' % thr, json.dumps(rep['%g' % thr]), flush=True)
    json.dump(dict(ckpt=ckp, root=root, fps=fps, clips=len(keep), ade68_c=a68, zero=z68, result_json=ref, thresholds=rep), open(out[:-4] + '.json', 'w'), indent=1); print('PRED_FIELDS_DONE', out, flush=True)


if __name__ == '__main__':
    assert len(sys.argv) in (4, 5), __doc__
    main()

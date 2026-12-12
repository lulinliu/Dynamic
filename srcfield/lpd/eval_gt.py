#!/usr/bin/env python3
"""eval_gt.py NAME ARM[,ARM...] -- where did the objects end up in a GENERATED video, measured with the simulator ground truth and WITHOUT
optical flow (user 2026-12-07: "你的仿真是可以获得GT的 ... 就别用光流了 光流容易丢"). The flow-based object error of sample.py reads 3.64 tokens
on the real video itself; here the real video scores exactly 0.

Per test clip, per DYNAMIC body, per scored future frame t (clip frame 16 + f, f in EVF), from lpd/maskseq_test.npz (maskseq.py):
  localisation  the true appearance of the body at frame t (the REAL frame inside the body's true mask) is searched in the generated frame t
                within +-R px of where it should be (masked sum of squared differences over every offset, computed on the GPU in float64; among near-ties the one closest
                to the truth). error = the offset of the best match; the body counts as FOUND when the match is good (RMS colour difference
                <= TAU); a body that is not found gets the cap R. -> loc (tokens of 32 px, mean per body over frames <= 68, per clip, over
                clips = the aggregation of ade68_c), found share, the error of the found ones.
                HEADLINE: hit1 = the share of (body, frame <= 68) that is FOUND within 1 token (32 px) of the truth = the object is at the right place
                AND looks right (hit05: within half a token). The real video 1.0, the codec 0.93, a video that never moves 0.13 (the full-set loc
                saturates: about half the bodies are 'not found' in every generated version, 2026-12-07).
  fidelity      mean |generated - real| over (true mask at t) + (true mask at 16), relative to a video that never moves (frame 16 repeated):
                1 - e / e_static. 1 = the real video, 0 = nothing moved, < 0 = worse than not moving.
Bodies: dynamic (cls > 0), valid at t, mask at t >= MINPX px; at most MAXB per clip (largest at frame 16).
References scored the same way: real (must be 0 / 1), vae (the clip through the codec: the best any sample can do), static (frame 16
repeated), shift16 (the real video shifted 16 px: must read 0.5 token).
Arms: runs/lpd-s1/<arm>/samples.npy (LPD_S1 for another folder; LPD_SUB selects the clip set). GPU (VAE decode and the search).
-> runs/lpd-evalgt/<NAME>.json"""
import os, sys, json, time, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3rig as H3, train_dyn as TD, cache_lat as CL
from h3rig import NL, P, NF, LH, LW, H, W, log
DW = H3.DW; S1 = os.environ.get('LPD_S1', DW + '/runs/lpd-s1'); EVF = TD.EVF; R, TAU, MINPX, MAXB, TOK = 128, 30.0, 64, 40, 32.0


@torch.no_grad()
def main():
    name, arms = sys.argv[1], [a for a in sys.argv[2].split(',') if a]; lim = int(os.environ.get('EVALGT_LIMIT', '0')); dev = torch.device('cuda'); out = DW + '/runs/lpd-evalgt'; os.makedirs(out, exist_ok=True)
    cache = H3.SUB + '/lpd'; g, stems, scene, held = TD.load_gt(cache, torch.device('cpu')); n = len(stems); zm = np.load(cache + '/maskseq_test.npz'); mci = [int(c) for c in zm['ci']]; fr = [int(f) for f in zm['frames']]
    assert [str(s) for s in zm['stems']] == [stems[c] for c in mci] and fr == [TD.REF] + [TD.REF + f for f in EVF], 'maskseq_test.npz does not match this set'
    Rj = {a: json.load(open('%s/%s/result.json' % (S1, a))) for a in arms}; clips = Rj[arms[0]]['clips'] if arms else mci; assert all(set(clips) <= set(Rj[a]['clips']) for a in arms), 'an arm lacks a clip of the first arm'      # the FIRST arm defines the clips (an arm may be 'sub/folder/arm' under LPD_S1: seed-variance runs)
    assert set(clips) <= set(mci), 'a sampled clip has no body maps'; mm = {a: np.load('%s/%s/samples.npy' % (S1, a), mmap_mode='r') for a in arms}; PC = {a: {p['ci']: p for p in Rj[a]['per_clip']} for a in arms}
    dump = os.environ.get('EVALGT_DUMP', ''); stride = int(os.environ.get('EVALGT_STRIDE', '1')); clips_ = clips[int(os.environ.get('EVALGT_OFF', '0'))::stride]; ROWS = []; shown = set(); STILL = os.environ.get('EVALGT_STILL', '') == '1'; ROWS2 = []; MAXS = 60      # EVALGT_STILL=1 (dump mode): per body still in the context (cls 0 or 2, the MAXS largest), per scored frame, per version: RMS between the frame and frame 16 inside the body's frame-16 mask ('is it still there?')    # EVALGT_DUMP=<dir>: per (body, frame) rows + annotated stills, no json (diagnostic)
    use = clips_[:lim] if lim else clips_; smp = CL.load_sampler(DW + '/models/MiniMaxAI__MiniMax-H3', dev); lat = H3.lat_loader(cache, n, torch.device('cpu')); vers = ['real', 'vae', 'static', 'shift16'] + arms
    dec = lambda rows: np.ascontiguousarray(smp.decode(smp.unpatchify(rows.reshape(1, NL * P, 96).float().to(dev), NL, LH, LW)))
    MASK = zm['mask']; rec = {v: [] for v in vers}; t0 = time.time(); ax = torch.arange(-R, R + 1, device=dev, dtype=torch.float64); DIST = (ax[:, None] ** 2 + ax[None] ** 2).flatten(); le68 = np.array([f <= TD.TTR for f in EVF])
    for k, ci in enumerate(use):
        M = MASK[mci.index(ci)]; real = CL.read_frames(stems[ci]); assert real.shape == (NF, H, W, 3) and M.shape == (len(fr), H, W)
        cls, val = g['cls'][ci].numpy(), g['val'][ci].numpy(); a16 = np.bincount(M[0].ravel().astype(np.int64), minlength=len(cls) + 1)[1:len(cls) + 1]; dyn = [b for b in np.argsort(-a16) if cls[b] > 0 and a16[b] >= MINPX][:MAXB]
        tasks = []                                                           # (body, frame index j >= 1, mask at t, bbox, union region with frame 16)
        for b in dyn:
            for j in range(1, len(fr)):
                if not val[b, EVF[j - 1] - 1]: continue
                m = M[j] == b + 1
                if int(m.sum()) < MINPX: continue
                ys, xs = np.nonzero(m); bb = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
                if bb[1] - bb[0] < 4 or bb[3] - bb[2] < 4: continue
                tasks.append((b, j, m, bb, m | (M[0] == b + 1)))
        if not tasks:
            for v in vers: rec[v].append(dict(ci=int(ci), stem=stems[ci], scene=scene[ci], n=0))
            continue
        js = sorted(set(t[1] for t in tasks)); jx = {j: i for i, j in enumerate(js)}; fidx = [fr[j] for j in js]; V_ = []
        for v in vers:
            if v == 'real': vid = real
            elif v == 'static': vid = np.repeat(real[TD.REF:TD.REF + 1], NF, 0)
            elif v == 'shift16': vid = np.roll(real, 16, axis=2)
            elif v == 'vae': vid = dec(lat(ci))
            else: vid = dec(torch.from_numpy(np.ascontiguousarray(mm[v][Rj[v]['clips'].index(ci)])))
            if v in Rj and Rj[v].get('i2v_shift', 0): sh_ = int(Rj[v]['i2v_shift']); vid = np.concatenate([real[:sh_], vid[:NF - sh_]])      # an image-to-video arm (i2v_sample.py): generated frame t is clip frame sh_ + t
            assert vid.shape == (NF, H, W, 3), (v, vid.shape); V_.append(torch.from_numpy(np.ascontiguousarray(vid[fidx])))
        G = torch.stack(V_).to(dev).permute(0, 1, 4, 2, 3).float(); NVs, J = G.shape[:2]; RT = torch.from_numpy(np.ascontiguousarray(real[fidx])).to(dev).permute(0, 3, 1, 2).float()      # (V, J, 3, H, W), (J, 3, H, W)
        AD = (G - RT[None]).abs().mean(2); AS = (torch.from_numpy(real[TD.REF]).to(dev).permute(2, 0, 1).float()[None] - RT).abs().mean(1)                           # |generated - real| (V, J, H, W); |frame 16 - real| (J, H, W)
        GP = F.pad(G.view(NVs * J, 3, H, W), (R, R, R, R), mode='reflect').view(NVs, J, 3, H + 2 * R, W + 2 * R); del G; pers = [dict() for _ in vers]; marks = []; R16 = torch.from_numpy(real[TD.REF]).to(dev).permute(2, 0, 1).double()
        c16 = {b: (lambda yx: (float(yx[0].mean()), float(yx[1].mean())) if len(yx[0]) >= MINPX else None)(np.nonzero(M[0] == b + 1)) for b in dyn}
        for b, j, m, bb, u in tasks:
            # masked sum of squared differences of the true appearance against every offset within +-R, all versions at once (= cv2.TM_SQDIFF with a mask, float64)
            i = jx[j]; y0, y1, x0, x1 = bb; mk = torch.from_numpy(m[y0:y1, x0:x1]).to(dev).double(); tp = RT[i, :, y0:y1, x0:x1].double(); n = 3.0 * float(mk.sum()); g_ = GP[:, i, :, y0:y1 + 2 * R, x0:x1 + 2 * R].double()
            res = (F.conv2d(g_ * g_, mk[None, None].expand(3, 1, -1, -1), groups=3).sum(1) - 2.0 * F.conv2d(g_, (tp * mk)[:, None], groups=3).sum(1) + float((mk * tp * tp).sum())).clamp(min=0); assert res.shape == (NVs, 2 * R + 1, 2 * R + 1), res.shape
            fl = res.flatten(1); mn = fl.amin(1); kk = torch.where(fl <= (mn * 1.05 + 1.0 * n)[:, None], DIST[None], torch.full_like(fl, 1e18)).argmin(1)                 # near-ties (within 5 % or 1 grey level^2 per px): the closest to the truth
            d = DIST[kk].sqrt() / TOK; rms = (fl.gather(1, kk[:, None])[:, 0] / n).sqrt(); rms0 = (res[:, R, R] / n).sqrt(); ut = torch.from_numpy(u).to(dev); es = float(AS[i][ut].mean()); eg = AD[:, i][:, ut].mean(1)
            if dump:                                                         # ghost: is the body's frame-16 appearance still at its frame-16 place in this frame? (RMS inside the frame-16 mask)
                m16 = torch.from_numpy(M[0] == b + 1).to(dev); gh = ((GP[:, i, :, R:R + H, R:R + W].double() - R16[None]) ** 2)[:, :, m16].mean((1, 2)).sqrt() if c16[b] is not None else torch.full((NVs,), float('nan'), device=dev, dtype=torch.float64)
                ys_, xs_ = np.nonzero(m); disp = math.hypot(ys_.mean() - c16[b][0], xs_.mean() - c16[b][1]) if c16[b] is not None else float('nan'); oy = (kk // (2 * R + 1)).cpu().numpy() - R; ox = (kk % (2 * R + 1)).cpu().numpy() - R
                ROWS.append([ci, b, EVF[j - 1], int(m.sum()), disp] + [x for vi in range(NVs) for x in (float(d[vi]), float(rms[vi]), float(rms0[vi]), float(gh[vi]), float(oy[vi]), float(ox[vi]))]); marks.append((b, j, m, oy, ox, (rms <= TAU).cpu().numpy(), d.cpu().numpy()))
            for vi in range(NVs):
                found = float(rms[vi]) <= TAU; dd = float(d[vi]); pers[vi].setdefault(b, []).append((j, (min(dd, R / TOK) if found else R / TOK), found, dd, float(rms[vi]), float(rms0[vi]), (1.0 - float(eg[vi]) / es) if es > 1.0 else None))
        if dump and scene[ci] not in shown:                                  # one annotated still per scene: the true outline of every scored body (green found within 1 token, yellow found farther, red not found) + a line to the match
            import cv2; shown.add(scene[ci]); os.makedirs(dump, exist_ok=True); show = [v for v in vers if v not in ('vae', 'static', 'shift16')]; rows_ = []
            for f in (24, 48, 68):
                j = EVF.index(f) + 1
                if j not in jx: continue
                tiles = []
                for v in show:
                    vi = vers.index(v); im = np.ascontiguousarray(GP[vi, jx[j], :, R:R + H, R:R + W].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()[:, :, ::-1]); im = cv2.resize(im, (2 * W, 2 * H), interpolation=cv2.INTER_NEAREST)
                    for b_, j_, m_, oy, ox, fd, dd_ in marks:
                        if j_ != j: continue
                        col = (0, 0, 255) if not fd[vi] else ((0, 220, 0) if dd_[vi] <= 1.0 else (0, 220, 255)); cs, _ = cv2.findContours(m_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(im, [c * 2 for c in cs], -1, col, 1)
                        if fd[vi] and v != 'real':
                            ys_, xs_ = np.nonzero(m_); p0 = (int(2 * xs_.mean()), int(2 * ys_.mean())); cv2.line(im, p0, (p0[0] + 2 * int(ox[vi]), p0[1] + 2 * int(oy[vi])), col, 1)
                    cv2.putText(im, '%s  +%d' % (v[:40], f), (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2); tiles.append(im)
                rows_.append(np.concatenate(tiles, 1))
            if rows_: cv2.imwrite('%s/%s_%s.jpg' % (dump, scene[ci], stems[ci][-24:].replace('/', '_')), np.concatenate(rows_, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if dump and STILL:
            sb = [b for b in np.argsort(-a16) if cls[b] in (0, 2) and a16[b] >= MINPX][:MAXS]; m16s = [torch.from_numpy(M[0] == b + 1).to(dev) for b in sb]
            for j in js:
                D2 = ((GP[:, jx[j], :, R:R + H, R:R + W].double() - R16[None]) ** 2).mean(1)                                   # (V, H, W)
                for b, m16 in zip(sb, m16s): ROWS2.append([ci, b, EVF[j - 1], int(a16[b]), int(cls[b])] + D2[:, m16].mean(1).sqrt().tolist())
        del GP, AD
        for v, per in zip(vers, pers):
            bl, bl88, bf, bd, bfid, brms0, bh1, bh05 = [], [], [], [], [], [], [], []
            for b, v_ in per.items():
                a_ = [x for x in v_ if le68[x[0] - 1]]
                if a_: bl.append(np.mean([x[1] for x in a_])); bh1.append(np.mean([x[2] and x[3] <= 1.0 for x in a_])); bh05.append(np.mean([x[2] and x[3] <= 0.5 for x in a_]))
                bl88.append(np.mean([x[1] for x in v_])); bf.append(np.mean([x[2] for x in v_])); bd += [x[3] for x in v_ if x[2]]; bfid += [x[6] for x in v_ if x[6] is not None]; brms0.append(np.mean([x[5] for x in v_]))
            rec[v].append(dict(ci=int(ci), stem=stems[ci], scene=scene[ci], n=len(tasks), bodies=len(per), loc=float(np.mean(bl)) if bl else None, hit1=float(np.mean(bh1)) if bh1 else None, hit05=float(np.mean(bh05)) if bh05 else None, loc88=float(np.mean(bl88)), found=float(np.mean(bf)),
                               loc_found=float(np.mean(bd)) if bd else None, fid=float(np.mean(bfid)) if bfid else None, rms_true_place=float(np.mean(brms0)),
                               old_obj_ade=PC[v][ci].get('obj_ade') if v in PC else None, psnr=PC[v][ci].get('psnr') if v in PC else None))
        if k % 10 == 0: log('clip %d / %d (%s, %d bodies x frames): %.0f s' % (k + 1, len(use), stems[ci], len(tasks), time.time() - t0))
    mean = lambda v, key, sel=None: (lambda x: float(np.mean(x)) if x else None)([r[key] for r in rec[v] if r.get(key) is not None and (sel is None or r['scene'] in sel)])
    summ = {}
    for v in vers:
        s = dict(clips=sum(1 for r in rec[v] if r['n'] > 0), hit1=mean(v, 'hit1'), hit05=mean(v, 'hit05'), loc=mean(v, 'loc'), loc88=mean(v, 'loc88'), found=mean(v, 'found'), loc_found=mean(v, 'loc_found'), fid=mean(v, 'fid'), old_obj_ade=mean(v, 'old_obj_ade'), psnr=mean(v, 'psnr'),
                 per_scene={sc: dict(hit1=mean(v, 'hit1', {sc}), hit05=mean(v, 'hit05', {sc}), loc=mean(v, 'loc', {sc}), found=mean(v, 'found', {sc}), fid=mean(v, 'fid', {sc}), n=sum(1 for r in rec[v] if r['scene'] == sc and r['n'] > 0)) for sc in sorted(set(scene[c] for c in use))})
        summ[v] = s; log('EVALGT %-46s HIT within 1 token %s (0.5 token %s) | loc %s tokens (found %s, error of the found %s) | fidelity %s | flow-based obj_ade %s | PSNR %s' % tuple([v] + [('%.3f' % x if x is not None else '-') for x in (s['hit1'], s['hit05'], s['loc'], s['found'], s['loc_found'], s['fid'], s['old_obj_ade'], s['psnr'])]))
    ok = summ['real']['loc'] == 0.0 and summ['real']['found'] == 1.0 and summ['real']['hit05'] == 1.0 and abs((summ['shift16']['loc_found'] or 0) - 0.5) < 0.08
    log('self-check: real loc %s found %s (must be 0 / 1); shift16 error of the found %s (must be 0.5) -> %s' % (summ['real']['loc'], summ['real']['found'], summ['shift16']['loc_found'], 'OK' if ok else 'FAILED')); assert ok
    if dump and not lim:
        np.savez_compressed('%s/tasks_%s.npz' % (dump, name), rows=np.array(ROWS, np.float64), vers=np.array(vers), cols=np.array(['ci', 'body', 'f', 'npx', 'disp_px'] + ['%s|%s' % (v, c) for v in vers for c in ('err_tok', 'rms', 'rms_true', 'rms_ghost', 'oy_px', 'ox_px')]), scene=np.array([scene[int(r[0])] for r in ROWS])); log('EVALGT_DUMP_DONE %s (%d rows)' % (dump, len(ROWS)))
        RA = np.array(ROWS, np.float64)
        if STILL and ROWS2:                                                  # EVENT confusion per (still body, frame <= 68): truth = the REAL video no longer shows the body at its frame-16 place (RMS > TAU); a version 'fires' when it does the same
            S2 = np.array(ROWS2, np.float64); np.savez_compressed('%s/still_%s.npz' % (dump, name), rows=S2, vers=np.array(vers), cols=np.array(['ci', 'body', 'f', 'npx16', 'cls'] + ['%s|rms16' % v for v in vers])); le = S2[:, 2] <= TD.TTR; gone = S2[:, 5:] > TAU; tru = gone[:, vers.index('real')]; ev = {}
            for v in vers:
                p = gone[:, vers.index(v)]; ev[v] = dict(tp=int((le & tru & p).sum()), fn=int((le & tru & ~p).sum()), fp=int((le & ~tru & p).sum()), tn=int((le & ~tru & ~p).sum()))
            if len(arms) > 1:
                pa = gone[:, [vers.index(a_) for a_ in arms]]; ev['_seeds'] = dict(n_true=int((le & tru).sum()), true_all=int((le & tru & pa.all(1)).sum()), true_none=int((le & tru & ~pa.any(1)).sum()), n_stay=int((le & ~tru).sum()), stay_any=int((le & ~tru & pa.any(1)).sum()), stay_all=int((le & ~tru & pa.all(1)).sum()))
                pc = {}
                for ci_ in np.unique(S2[:, 0]).astype(int).tolist():
                    m_ = le & (S2[:, 0] == ci_); pc[str(ci_)] = dict(scene=scene[ci_], stem=stems[ci_], n_true=int((m_ & tru).sum()), n_stay=int((m_ & ~tru).sum()), tp=[int((m_ & tru & pa[:, k_]).sum()) for k_ in range(pa.shape[1])], fp=[int((m_ & ~tru & pa[:, k_]).sum()) for k_ in range(pa.shape[1])])
                ev['_per_clip'] = pc
            json.dump(dict(name=name, arms=arms, ev=ev), open('%s/ev_%s.json' % (dump, name), 'w')); log('EV_SUMMARY %s %s' % (name, json.dumps({k_: v_ for k_, v_ in ev.items() if k_ != '_per_clip'})))
        if len(arms) > 1 and len(RA):                                        # the arms are ONE model under different noise seeds: how far apart do the seeds put a body? (sums + counts, to be pooled over jobs)
            va = [vers.index(a_) for a_ in arms]; S_ = len(va); e_ = np.stack([RA[:, 5 + 6 * vi] for vi in va], 1); fd = np.stack([RA[:, 5 + 6 * vi + 1] for vi in va], 1) <= TAU; o_ = np.stack([RA[:, [5 + 6 * vi + 4, 5 + 6 * vi + 5]] for vi in va], 1) / TOK      # (N, S) error in tokens, (N, S) found, (N, S, 2) matched offset from the true place in tokens
            mo = o_.mean(1, keepdims=True); spread = np.sqrt(((o_ - mo) ** 2).sum(-1).mean(1)); bias = np.sqrt((mo[:, 0] ** 2).sum(-1)); iu = np.triu_indices(S_, 1); pair = np.sqrt(((o_[:, :, None] - o_[:, None]) ** 2).sum(-1))[:, iu[0], iu[1]]; sd = {}
            for nm, sel in (('all_le68', RA[:, 2] <= TD.TTR), ('moved_le68', (RA[:, 2] <= TD.TTR) & (RA[:, 4] >= TOK)), ('moved_f68', (RA[:, 2] == TD.TTR) & (RA[:, 4] >= TOK))):
                a4 = sel & fd.all(1); sd[nm] = dict(n=int(sel.sum()), n_found_all=int(a4.sum()), n_found_none=int((sel & ~fd.any(1)).sum()), sum_found=float(fd[sel].sum()), sum_hit1=float((fd & (e_ <= 1.0))[sel].sum()), sum_spread=float(spread[a4].sum()), sum_bias=float(bias[a4].sum()),
                                            sum_pair=float(pair[a4].mean(1).sum()) if a4.any() else 0.0, n_same1=int((pair[a4].max(1) <= 1.0).sum()) if a4.any() else 0, sum_err=float(e_[a4].mean(1).sum()) if a4.any() else 0.0, sum_spread_anyfound=float(spread[sel].sum()))
            json.dump(dict(name=name, arms=arms, seeds=S_, sd=sd), open('%s/sd_%s.json' % (dump, name), 'w')); log('SD_SUMMARY %s %s' % (name, json.dumps(sd)))
        return
    if lim: log('EVALGT_SMOKE_OK'); return
    json.dump(dict(name=name, set=H3.SUB, s1=S1, R=R, tau=TAU, minpx=MINPX, maxb=MAXB, summary=summ, per_clip=rec), open('%s/%s.tmp.json' % (out, name), 'w')); os.replace('%s/%s.tmp.json' % (out, name), '%s/%s.json' % (out, name)); log('EVALGT_DONE %s/%s.json' % (out, name))


if __name__ == '__main__': main()

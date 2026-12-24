#!/usr/bin/env python3
"""sample_report.py -- tables of the sampling evaluation (sample.py): <dir>/<arm>/result.json -> <dir>/report.md. File reading only.
usage: sample_report.py [runs/lpd-s1]"""
import os, sys, json, glob, math

DW = os.environ.get("DYNAMIC_WORLD_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
ORDER = ['base', 'ctrl', 'gtd', 'lpd-v1', 'lpd-v2', 'lpd-v3', 'lpd-v3-frz', 'lpd-v3-free']


def f(x, d=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)): return '-'
    return ('%.' + str(d) + 'f') % x


def rate(fl, k, den): return f(fl.get(k, 0) / fl[den], 3) if fl.get(den) else '-'


def motion_row(name, kind, n, A, lat=None, psnr=None):
    t, o, fl = A['tok_sim'], A['obj'], A['flags']; w = lambda k, q: f(t.get(k, {}).get(q), 4 if q == 'epe4' else 3)
    return '| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
        name, kind, n, f(lat['all'], 4) if lat else '-', f(lat['mov'], 4) if lat else '-', f(lat['rest'], 4) if lat else '-', f(psnr['mean'], 2) if psnr else '-',
        w('4-8', 'epe4'), w('9-18', 'epe4'), w('19-30', 'epe4'), w('all', 'epe4'), w('all', 'cos'), w('all', 'speed_ratio'),
        f(o['raw'].get('ade')), f(o['raw'].get('fde')), f(o['raw'].get('pre')), f(o['raw'].get('post')), f(A['path_ratio']['median']),
        rate(fl, 'missed', 'bodies') + ' / ' + rate(fl, 'wrong_dir', 'bodies'), rate(fl, 'spurious', 'static_bodies'))


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else DW + '/runs/lpd-s1'; R = {}
    for p in sorted(glob.glob(d + '/*/result.json')):
        r = json.load(open(p)); R[r['name']] = r
    if not R: print('no result.json under', d); return
    names = [n for n in ORDER if n in R] + sorted(n for n in R if n not in ORDER); r0 = R[names[0]]; L = []
    L += ['# LPD sampling evaluation (M4): what the frozen H3 generates, with and without the injected state', '',
          'Held-out NVIDIA clips; 107 frames = 17 context + 90 generated; %d forwards; one sample per clip, the same noise in every arm (seed %s).' % (r0['steps'], r0['seed_rule']),
          'Motion is measured on the decoded video with the DIS rule of labels_dis (label_base.run_labeler) and scored with corr_eval\'s functions, unchanged.',
          '`real (decoded)` = the same measurement on the VAE-decoded real clip: the floor of the measurement, not of the model.', '',
          '## 1. Is the generated motion right?', '',
          'latent = squared error of the sampled future rows against the real ones (all / moving / other tokens). PSNR against the decoded real clip (frames 17..106).',
          'Token level against the simulator field: EPE4 (token per 4 frames) on rows 4-8 / 9-18 / 19-30 / all, cos and speed ratio on tokens moving in both.',
          'Object level: every rigid body followed through the field from its exact COM at frame 16: ADE / FDE (token, clip-weighted) against the exact COM track, before / after the body\'s first event.',
          'path ratio = median over GT-moving bodies of |generated net displacement| / |GT net displacement|. missed / wrong direction per moving body, spurious per static body.', '',
          '| arm | kind | clips | latent all | latent mov | latent rest | PSNR | EPE4 4-8 | EPE4 9-18 | EPE4 19-30 | EPE4 all | cos | speed ratio | obj ADE | obj FDE | before event | after event | path ratio | missed / wrong dir | spurious |',
          '|' + ' --- |' * 20]
    for n in names:
        r = R[n]; L.append(motion_row(n, r['kind'], r['n_clips'], r['agg'], r['agg']['latent'], r['agg']['psnr']))
    L.append(motion_row('real (decoded)', 'reference', r0['n_clips'], r0['real']))
    o0 = r0['agg']['obj']
    L += ['', 'Object-level references on the same bodies (arm %s): no motion ADE %s FDE %s; constant velocity from the context field ADE %s FDE %s.' % (
        names[0], f(o0['zero'].get('ade')), f(o0['zero'].get('fde')), f(o0['cv_ctx'].get('ade')), f(o0['cv_ctx'].get('fde'))), '']
    ok_sets = len(set(tuple(R[n]['clips']) for n in names)) == 1
    if not ok_sets: L += ['**WARNING: the arms were not run on the same clips; rows are not paired.**', '']

    # ---------------- paired differences against base
    if 'base' in R and len(names) > 1:
        B = {(p['ci'], p['k']): p for p in R['base']['per_clip']}
        L += ['## 2. Paired differences against base (same clip, same noise; mean of arm - base, +- standard error, clips where the arm is better)', '',
              '| arm | latent mov | obj ADE | token EPE4 | PSNR (higher = better) |', '| --- | --- | --- | --- | --- |']
        for n in names:
            if n == 'base': continue
            row = []
            for key, sign in (('latent_mov', -1), ('obj_ade', -1), ('tok_epe4_sim', -1), ('psnr', 1)):
                dd = [p[key] - B[(p['ci'], p['k'])][key] for p in R[n]['per_clip'] if (p['ci'], p['k']) in B and p[key] is not None and B[(p['ci'], p['k'])][key] is not None]
                if not dd: row.append('-'); continue
                m = sum(dd) / len(dd); se = (sum((x - m) ** 2 for x in dd) / max(1, len(dd) - 1) / len(dd)) ** 0.5
                row.append('%+.4f +- %.4f (%d / %d)' % (m, se, sum(1 for x in dd if sign * x > 0), len(dd)))
            L.append('| %s | %s |' % (n, ' | '.join(row)))
        L.append('')

    # ---------------- adherence
    sa = [n for n in names if R[n]['agg'].get('adherence')]
    if sa:
        L += ['## 3. Does the video follow the injected state?', '',
              'Per generated row and per frame-16 token whose state moves: the generated vector under the material\'s current place against the state\'s step. followed = that token moves in the video;',
              'cos / speed ratio where it does; uncovered = share of the generated moving tokens with no state-moving material on them. (ctrl injects D = 0: nothing to follow.)', '',
              '| arm | state-moving samples | EPE4 | followed | cos | speed ratio | ratio of sums | uncovered |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for n in sa:
            x = R[n]['agg']['adherence']; L.append('| %s | %d | %s | %s | %s | %s | %s | %s |' % (n, x['n'], f(x['epe4'], 4), f(x['followed']), f(x['cos']), f(x['speed_ratio']), f(x['speed_ratio_of_sums']), f(x['uncovered'])))
        L.append('')
        sc = [n for n in sa if R[n].get('counterfactual')]
        if sc:
            L += ["Counterfactual: the same noise with D' = 0 and D' = 1.5 D (a video that follows the state: ratios ~0 and ~1.5; a video that ignores it: ~1 and ~1).", '',
                  "| arm | clips | motion mass 0x / 1x (median, ratio of means) | mass 1.5x / 1x | body path 0x / 1x | body path 1.5x / 1x | speed ratio of the 1.5x sample to 1.5 D | obj ADE 0x / 1.5x | latent change 0x / 1.5x |",
                  '|' + ' --- |' * 9]
            for n in sc:
                c = R[n]['counterfactual']; a_ = c['adherence_1p5_to_own_state']
                L.append('| %s | %d | %s, %s | %s, %s | %s | %s | %s | %s / %s | %s / %s |' % (n, len(c['clips']), f(c['mass_ratio_0']['median']), f(c['mass_ratio_0']['ratio_of_means']),
                         f(c['mass_ratio_1p5']['median']), f(c['mass_ratio_1p5']['ratio_of_means']), f(c['body_path_ratio_0']['median']), f(c['body_path_ratio_1p5']['median']),
                         f(a_['speed_ratio']), f(c['obj_ade']['0']), f(c['obj_ade']['1.5']), f(c['latent_diff']['0'], 5), f(c['latent_diff']['1.5'], 5)))
            L.append('')

    # ---------------- per scene
    scenes = sorted(r0['per_scene'])
    L += ['## 4. Object ADE per scene (token; clip-weighted)', '', '| arm | ' + ' | '.join('%s (%d)' % (s, r0['per_scene'][s]['n']) for s in scenes) + ' |', '|' + ' --- |' * (len(scenes) + 1)]
    for n in names: L.append('| %s | %s |' % (n, ' | '.join(f(R[n]['per_scene'].get(s, {}).get('gen', {}).get('obj', {}).get('raw', {}).get('ade')) for s in scenes)))
    L.append('| real (decoded) | %s |' % ' | '.join(f(r0['per_scene'][s]['real']['obj']['raw'].get('ade')) for s in scenes))
    L.append('| no motion | %s |' % ' | '.join(f(r0['per_scene'][s]['gen']['obj']['zero'].get('ade')) for s in scenes))
    L.append('')

    # ---------------- seam and checks
    L += ['## 5. Seam and checks', '', 'Seam = mean |frame 17 - frame 16| (grey levels) over the median frame step of the generated part (median over clips; p90).', '',
          '| arm | seam MAE | generated step | context step | seam ratio | p90 | VAE decode vs clip file (PSNR) | decoded-real field vs labels_dis (EPE4) | parity with render.py (max rel. diff) | seconds | peak GB |', '|' + ' --- |' * 11]
    for n in names:
        r = R[n]; s = r['agg']['seam']; c = r['checks']; par = c.get('parity')
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (n, f(s['seam_mae'], 2), f(s['gen_step_med'], 2), f(s['ctx_step_med'], 2), f(s['ratio'], 2), f(s['ratio_p90'], 2),
                 f(c.get('vae_recon_psnr', {}).get('mean'), 2), f((c.get('real_field_vs_labels_dis') or {}).get('epe4'), 4), ('%.2g' % par['max_rel_diff']) if par else 'not run', r['sec'], r['peak_gb']))
    s = r0['real']['seam']; L.append('| real (decoded) | %s | %s | %s | %s | %s | | | | | |' % (f(s['seam_mae'], 2), f(s['gen_step_med'], 2), f(s['ctx_step_med'], 2), f(s['ratio'], 2), f(s['ratio_p90'], 2)))
    pj = d + '/base/parity.json'
    if os.path.exists(pj): L += ['', 'base parity (separate run): max relative difference %.2g.' % json.load(open(pj))['max_rel_diff']]
    L += ['', 'Files per arm: result.json (all numbers, per clip), samples.npy (final latent rows), fields.npz (measured fields), sheet.mp4 (8 clips, real | generated).']
    tmp = '%s/report.md.%d.tmp' % (d, os.getpid()); open(tmp, 'w').write('\n'.join(L) + '\n'); os.replace(tmp, d + '/report.md'); print('\n'.join(L))


if __name__ == '__main__':
    main()

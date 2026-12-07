#!/usr/bin/env python3
"""make_bundle.py -- the run bundle and configs of the MOTION-DISC probe (mt3-probe-s0) for this cluster. Same as build_mt3.py does for the probe
job (lines 193-216): train/h3_tia_probe.py deployed as h3train/h3_tia.py, no LoRA, held-out metrics into the run dir. Nothing is submitted.
  probe_prep/bundle/h3train/   h3_tia.py (= h3-motion-adaptive/train/h3_tia_probe.py + ONE patch, below), h3qres.py, h3_raa.py, h3_rel.py,
                               empty_space_t2va.pt
      Patch (OBS_VALID): the obs task's valid mask = ctxlabels 'c1' > 0 when the ctxlabels file has 'c1', else all tokens (the original). The
      DIS ctxlabels have no 'c1', so the DIS job runs the original code path exactly. The simulator-GT ctxlabels carry c1 = 0 on UNKNOWN tokens
      (visibly moving masks with no usable motion); without the patch the obs task would train and score them as static. The fut task already
      reads 'c1' from labels (unchanged).
  probe_prep/configs/cfg_probe_<labels>.json   = deps/.../cdiag/mt3/cfg_mt3-probe-s0.json with every /mnt/localssd path remapped:
      empty_prompt -> bundle/h3train/empty_space_t2va.pt; data_list.list -> runs/<job>/train_cached.txt (written by the job from
      lists/train_sub_nv.txt and the cache present); data_list.dirs.nv_ -> data/nvsynth/mt3sub/cache; tia.labels -> labels_dis | labels_simgt;
      tia.probe_out -> runs/<job>/probe. Every other key (blocks 1/9/19/29/39, readouts, head_lr 3e-4, dq 64, cosine horizon 15000, save_every 250,
      V2V with 5 context latents, no_lora) is unchanged.
Job names: mt3sub-probe-dis-s0, mt3sub-probe-simgt-s0."""
import json, os, shutil
DW = '/scratch/project/prj-02-phai-lab/lulin/Dynamic_World'; SNAP = DW + '/mt3-motion-inference-20261124'; R = SNAP + '/deps/rtc_20261017'
PP = DW + '/probe_prep'; SUB = DW + '/data/nvsynth/mt3sub'; RUNS = DW + '/runs'


def main():
    hb = PP + '/bundle/h3train'; os.makedirs(hb, exist_ok=True)
    src = open(SNAP + '/h3-motion-adaptive/train/h3_tia_probe.py').read()
    a = "        self.lab = dict(obs=dict(v=vo.to(dev), m=mo.to(dev), valid=torch.ones(P, dtype=torch.bool, device=dev)),\n"
    b = ("        co = torch.from_numpy(zc['c1'][nc - 2].astype(np.float32)) if 'c1' in zc.files else torch.ones(P)   # OBS_VALID patch (probe_prep/make_bundle.py)\n"
         "        self.lab = dict(obs=dict(v=vo.to(dev), m=mo.to(dev), valid=(co > 0).to(dev)),\n")
    assert src.count(a) == 1, 'h3_tia_probe.py changed: OBS_VALID patch site not found'
    open(hb + '/h3_tia.py', 'w').write(src.replace(a, b)); shutil.copystat(SNAP + '/h3-motion-adaptive/train/h3_tia_probe.py', hb + '/h3_tia.py')
    for f in ('h3qres.py', 'h3_raa.py', 'h3_rel.py', 'empty_space_t2va.pt'): shutil.copy2('%s/h3train/%s' % (R, f), '%s/%s' % (hb, f))
    base = json.load(open(R + '/cdiag/mt3/cfg_mt3-probe-s0.json')); os.makedirs(PP + '/configs', exist_ok=True); os.makedirs(RUNS + '/_empty_cache', exist_ok=True)
    for lab in ('dis', 'simgt'):
        job = 'mt3sub-probe-%s-s0' % lab; c = json.loads(json.dumps(base))
        c['empty_prompt'] = hb + '/empty_space_t2va.pt'
        c['data_list'] = dict(list='%s/%s/train_cached.txt' % (RUNS, job), dirs={'nv_': SUB + '/cache'})
        c['tia']['labels'] = '%s/labels_%s' % (SUB, lab); c['tia']['probe_out'] = '%s/%s/probe' % (RUNS, job)
        c['note'] = ('%s: mt3-probe-s0 (MOTION-DISC DISC-1/2/3, frozen base H3, probe heads only) rebuilt on the TAMU cluster: NVIDIA subset = HF video shard 5 '
                     'of 9 scenes intersected with train_mt3_nv.txt (677 of 2,339 clips), labels = %s (see probe_prep/README.md), 1 node x 8 H200, '
                     'stop at 2000 of the 15000-step cosine (= the original steps_cap), save every 250' % (job, {'dis': 'DIS mov rule (piq_labels_v2)', 'simgt': 'simulator GT (object COM motion)'}[lab]))
        json.dump(c, open('%s/configs/cfg_probe_%s.json' % (PP, lab), 'w'), indent=1)
    diff = {k: (base.get(k), c.get(k)) for k in set(base) | set(c) if base.get(k) != c.get(k)}
    print('BUNDLE', hb, os.listdir(hb)); print('config keys changed vs cfg_mt3-probe-s0.json (simgt shown):', sorted(diff))


if __name__ == '__main__':
    main()

#!/bin/bash
# lpd_viz_push.sbatch -- stills of the viz videos (to check them by eye) and, with HF_TOKEN + SPACE set, the upload of VIZDIR/space to a
# Hugging Face static Space (user 2026-12-07). The token comes from the environment only and is never written to a file.
# To run: HF_TOKEN=... SPACE=lpd-dit-video-viz VOUT=_viz1 sbatch --export=ALL srcfield/slurm/lpd_viz_push.sbatch
#SBATCH --job-name=lpd-viz-push
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; V=$DW/runs/lpd-s1/${VOUT:?VOUT}; export PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I - "$V" <<'PY'
import os, sys, json, av
V = sys.argv[1]; z = json.load(open(V + '/viz.json')); os.makedirs(V + '/stills', exist_ok=True)
for v in z['videos']:
    c = av.open('%s/space/%s' % (V, v['file'])); s = c.streams.video[0]; n = 0
    for i, f in enumerate(c.decode(video=0)):
        n += 1
        if i == 70: f.to_image().save('%s/stills/%s_f70.jpg' % (V, v['file'][:-4]), quality=88)
    print('checked', v['file'], s.codec_context.name, s.codec_context.pix_fmt, '%dx%d' % (s.width, s.height), n, 'frames'); assert n == 107 and s.codec_context.name == 'h264', (n, s.codec_context.name)
    c.close()
tok, space = os.environ.get('HF_TOKEN', ''), os.environ.get('SPACE', '')
if tok and space:
    from huggingface_hub import HfApi
    api = HfApi(token=tok); me = api.whoami()['name']; rid = '%s/%s' % (me, space)
    api.create_repo(rid, repo_type='space', space_sdk='static', private=os.environ.get('PRIVATE', '1') == '1', exist_ok=True)
    api.upload_folder(folder_path=V + '/space', repo_id=rid, repo_type='space', commit_message='video comparison page')
    info = api.repo_info(rid, repo_type='space'); print('SPACE_DONE https://huggingface.co/spaces/%s private=%s files=%d' % (rid, info.private, len(info.siblings)))
else: print('no HF_TOKEN / SPACE: stills only')
PY

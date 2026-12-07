#!/bin/bash
# corr_wisa_clips.sbatch -- WISA candidates (data/wisa/raw, 408 videos) -> 107-frame 672 x 384 clips + data/wisa/wisa_set.jsonl
# (probe_prep/scripts/wisa_clips.py: camera / cut / motion checks, 10 per label). CPU only. Finished clips are skipped; finished checks are
# kept in data/wisa/clip_checks.partial.jsonl, so a rerun continues. (2026-12-03: 96G run OOM-hung on 4K sources -> two-pass decode.)
# To run:  sbatch srcfield/slurm/corr_wisa_clips.sbatch      (corr_gen.sbatch includes WISA only if wisa_set.jsonl exists when it starts)
#SBATCH --job-name=corr-wisa-clips
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1
"$PY" -I -u "$DW/probe_prep/scripts/wisa_clips.py"
wc -l "$DW/data/wisa/wisa_set.jsonl"; ls "$DW/data/wisa/clips" | wc -l
echo CORR_WISA_CLIPS_DONE

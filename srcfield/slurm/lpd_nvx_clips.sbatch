#!/bin/bash
# lpd_nvx_clips.sbatch -- data/nvsynth/nvx: camera selection on the simulator-GT labels + clips of the selected camera (probe_prep/scripts/nvx_clips.py)
# -> data/nvsynth/nvx/{clips/, manifest.jsonl, skipped.jsonl, lists/, summary.json}. CPU (video decode + H.264 encode). Finished runs are skipped.
# To run: sbatch srcfield/slurm/lpd_nvx_clips.sbatch
#SBATCH --job-name=lpd-nvx-clips
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I $DW/probe_prep/scripts/nvx_clips.py --procs 16 ${ARGS:---compare-mt3sub}
ls $DW/data/nvsynth/nvx/clips | wc -l; du -sh $DW/data/nvsynth/nvx/clips

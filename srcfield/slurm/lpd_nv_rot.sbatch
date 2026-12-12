#!/bin/bash
# lpd_nv_rot.sbatch -- rotation (quaternion) and velocity of every object, for the runs of mt3sub (= mt3sub30) and of nvx (= nvx30), streamed from
# HF by probe_prep/scripts/dl_nv_rot.py -> <set>/meta/physrot_<scene>.npz. Anonymous requests (empty HF home); ~6.5 GB streamed, a few hundred MB kept.
# User 2026-12-08 ("我觉得你现在去做吧", after I listed the rotation / depth download as undecided). DEPTH is NOT downloaded (1.3 TB for one scene).
#SBATCH --job-name=lpd-nv-rot
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; NVX=$DW/data/nvsynth/nvx; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=$NVX/_nohf; mkdir -p "$HF_HOME"
NV_META=$DW/data/nvsynth/meta NV_RUNS=$DW/data/nvsynth/mt3sub/runs.txt "$PY" -I "$DW/probe_prep/scripts/dl_nv_rot.py"; r1=$?
NV_META=$NVX/meta NV_RUNS=$NVX/runs.txt "$PY" -I "$DW/probe_prep/scripts/dl_nv_rot.py"; r2=$?
ls -la $DW/data/nvsynth/meta/physrot_* $NVX/meta/physrot_* 2>/dev/null | awk '{print $5, $9}'; du -shc $DW/data/nvsynth/meta/physrot_* $NVX/meta/physrot_* 2>/dev/null | tail -1
echo "LPD_NV_ROT_DONE rc=$r1/$r2"; [ $r1 -eq 0 ] && [ $r2 -eq 0 ]

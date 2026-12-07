#!/bin/bash
# lpd_nvx_simgt.sbatch -- data/nvsynth/nvx: simulator-GT motion labels of one shard's runs, all 4 cameras (probe_prep/scripts/simgt_labels.py, 18 processes,
# reading the local segmentation tars of lpd_nvx_dl.sbatch MODE=seg) -> data/nvsynth/nvx/simgt_allcam/<stem>.npz + _log_s<N>/. Finished runs are skipped.
# To run: SHARD=6 sbatch --export=ALL --job-name=lpd-nvx-simgt6 srcfield/slurm/lpd_nvx_simgt.sbatch
#SBATCH --job-name=lpd-nvx-simgt
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; NVX=$DW/data/nvsynth/nvx
PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python; : "${SHARD:?SHARD}"
export SEG_LOCAL=${SEG:-/scratch/user/zzh021015_tamu.edu/nvseg}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HOME=$NVX/_nohf_s$SHARD; mkdir -p "$HF_HOME"       # no token is sent (public dataset); only shard listings and tar headers are requested
for sc in billiards bowling dominoes objects_falling obstruction rolling_ramp_objects rolling_ramp_obstruct towers wrecking_ball; do
  [ -s "$SEG_LOCAL/segmentation/$sc/segmentation-$sc-$(printf '%05d' "$SHARD").tar" ] || { echo "MISSING local segmentation shard of $sc"; exit 3; }
done
NV_META=$NVX/meta NV_SIMGT_OUT=$NVX/simgt_allcam NV_RUNS=$NVX/runs_s$SHARD.txt NV_SIMGT_LOG=_log_s$SHARD "$PY" -I "$DW/probe_prep/scripts/simgt_labels.py"
rmdir "$HF_HOME" 2>/dev/null || true
n=$(wc -l < "$NVX/runs_s$SHARD.txt"); k=0; while read -r r; do [ -e "$NVX/simgt_allcam/nv_$r.npz" ] && k=$((k + 1)); done < "$NVX/runs_s$SHARD.txt"
echo "NVX_SIMGT shard $SHARD labelled $k of $n runs"; grep -h "stream\|SIMGT_SCENE" "$DW/srcfield/logs/slurm-$SLURM_JOB_NAME-$SLURM_JOB_ID.out" | grep -c "retry" || true

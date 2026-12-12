#!/bin/bash
# lpd_nv30_post.sbatch -- after the clips and the simulator labels of a set exist: [FINALIZE=1: finalize_labels.py -> labels_simgt + lists, which
# must equal REFSET's lists] -> gt_tracks.py (gt.npz, depth, all cameras, their depth) -> mask16.py (6 clips first, then all) -> diag_vel.py. CPU.
# To run: DSTSET=mt3sub30 META=meta LIST=train_sub_nv.txt FINALIZE=1 REFSET=mt3sub SEG=<dir with segmentation/> sbatch --export=ALL --job-name=lpd-nv30-post-m srcfield/slurm/lpd_nv30_post.sbatch
#SBATCH --job-name=lpd-nv30-post
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; N=$DW/data/nvsynth; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
: "${DSTSET:?DSTSET}" "${META:?META}" "${LIST:?LIST}" "${SEG:?SEG}"
export LPD_SUB=$N/$DSTSET LPD_META=$N/$META LPD_LIST=$LIST SEG_LOCAL=$SEG PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; O=$LPD_SUB/lpd; mkdir -p "$O"
if [ "${FINALIZE:-0}" = 1 ]; then NV_REF_SET=$N/${REFSET:?REFSET} "$PY" -I -B "$DW/probe_prep/scripts/finalize_labels.py"; fi
[ -e "$O/gt.npz" ] || "$PY" -I -B "$SF/lpd/gt_tracks.py"
[ -e "$O/gt_depth.npz" ] || "$PY" -I -B "$SF/lpd/gt_tracks.py" --depth gt.npz
[ -e "$O/gt_allcam.npz" ] || "$PY" -I -B "$SF/lpd/gt_tracks.py" --allcam
[ -e "$O/gt_allcam_depth.npz" ] || "$PY" -I -B "$SF/lpd/gt_tracks.py" --depth gt_allcam.npz
if [ ! -e "$O/mask16.npz" ]; then
  head -6 "$LPD_SUB/lists/$LIST" > "$O/_mask_smoke.txt"; MASK_LIST=$O/_mask_smoke.txt "$PY" -I -B "$SF/lpd/mask16.py" | tail -3; rm -f "$O/_mask_smoke.txt" "$O/mask16.npz"
  "$PY" -I -B "$SF/lpd/mask16.py"
fi
"$PY" -I -B "$SF/lpd/diag_vel.py"
ls -la "$O"; echo "NV30_POST_DONE $DSTSET"

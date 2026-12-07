#!/bin/bash
# corr_post.sbatch -- correction experiment, step 2 (CPU only): label_base.py (DIS fields of every generated and real video, one rule)
# then corr_eval.py (structured correction, controls, token- and object-level metrics). Run after corr_gen.sbatch:
#   jid=$(sbatch --parsable srcfield/slurm/corr_gen.sbatch); sbatch --dependency=afterok:$jid srcfield/slurm/corr_post.sbatch
# Output: runs/corr-base/labels/*.npz, runs/corr-base/report/corr_report.{md,json}. Existing label files are skipped.
#SBATCH --job-name=corr-post
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield/corr; PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
OUT=${OUT:-$DW/runs/corr-base}
export PYTHONUNBUFFERED=1
[ -e "$DW/runs/corr-base/com_tracks.npz" ] || "$PY" -I -u "$SF/com_tracks.py"
"$PY" -I -u "$SF/label_base.py" --gen "$OUT" || echo "LABEL FAILURES (listed above, also in the npz key failed): evaluating what was labelled"
"$PY" -I -u "$SF/corr_eval.py" --gen "$OUT"
echo CORR_POST_DONE

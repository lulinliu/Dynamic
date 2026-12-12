#!/bin/bash
# lpd_obj_smoke.sbatch -- 30-step runs of every 2026-12-07 option of train_obj.py on 48 clips (kinematics-only input, features on the GPU),
# one after the other on one GPU: exercises the loss, the validation, the final scoring and the result file of each code path before the
# long host-memory runs are submitted with NOSMOKE=1. Outputs go to runs/_smoke_obj/j<jobid>/ and are removed when everything passed.
#SBATCH --job-name=lpd-obj-smoke
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield; PY=/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
SM=$DW/runs/_smoke_obj/j$SLURM_JOB_ID; LOG=$SF/logs/obj_$SLURM_JOB_ID; mkdir -p "$LOG"; fail=0
"$PY" "$SF/lpd/model_obj.py" || { echo "SELFTEST FAILED"; exit 3; }
run() { n=$1; shift; "$PY" "$SF/lpd/train_obj.py" --name $n --out "$SM" --source oracle --k 8 --hist --lr 1e-4 --step 4 --limit 48 --steps 30 --val-every 15 "$@" > "$LOG/$n.log" 2>&1; rc=$?
        if [ $rc -ne 0 ] || [ ! -e "$SM/$n/result.json" ]; then echo "SMOKE FAILED $n rc=$rc"; tail -25 "$LOG/$n.log"; fail=1; else echo "SMOKE_OK $n $(grep -h 'RESULT' "$LOG/$n.log" | cut -c12-150) | $(grep -h '"step": 30' "$LOG/$n.log" | cut -c12-330)"; fi; }
run base
run inert --inert
run rad --rad
run geoaux --rad --geo-aux
run geoin --geo-in
run modes4 --modes 4
run all --inert --rad --geo-aux --modes 4
run base2 --step 2
[ $fail -eq 0 ] && case "$SM" in "$DW"/runs/_smoke_obj/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_obj" 2>/dev/null || true
echo "LPD_OBJ_SMOKE_DONE fail=$fail"; exit $fail

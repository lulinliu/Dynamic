#!/bin/bash
# lpd_obj3.sbatch -- as lpd_obj2.sbatch, with SMOKE_ARGS (the 30-step run may use a smaller configuration, e.g. without --extra: host-memory features of 4 shards take long to load twice). One run of the object-organised state (lpd/train_obj.py) with the 3D geometry and / or the WISA rows, one GPU
#   -> runs/lpd-obj/<NAME>/{result.json, log.jsonl, ckpt.pt}
# Phase 1 = model_obj.py self-test (geometry identities, gradients) + a 30-step run of the SAME configuration and source (full data, so the
# peak memory and the WISA / depth code paths are exercised), phase 2 = the real run. A finished run is skipped.
# LPD_CODE=<dir with train_obj.py, train_dyn.py, model_obj.py, model.py>: run from a frozen copy (default: srcfield/lpd).
# To run:  NAME=id-obj3-h3ctx-hist SRC=h3ctx ARGS="--k 8 --hist --lr 1e-4 --geom 3d" sbatch --export=ALL --job-name=lpd-obj-$NAME srcfield/slurm/lpd_obj2.sbatch
#SBATCH --job-name=lpd-obj3
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; OUT=${OUT:-$DW/runs/lpd-obj}; LOG=$SF/logs/obj_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
: "${NAME:?NAME}" "${SRC:?SRC}"; ARGS=${ARGS:-}
CODE=${LPD_CODE:-$SF/lpd}
if [ "$CODE" = snap ]; then CODE=$OUT/_code/j$SLURM_JOB_ID; mkdir -p "$CODE"; cp -p "$SF"/lpd/train_obj.py "$SF"/lpd/train_dyn.py "$SF"/lpd/model_obj.py "$SF"/lpd/model.py "$CODE"/; fi   # LPD_CODE=snap: the live modules as they are when the job starts
echo "code: $CODE"; md5sum "$CODE"/train_obj.py "$CODE"/train_dyn.py "$CODE"/model_obj.py "$CODE"/model.py   # LPD_CODE: a frozen copy of the four modules (the live ones may be edited while a job waits or runs)
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -e "$OUT/$NAME/result.json" ]; then echo "done already: $OUT/$NAME"; exit 0; fi
"$PY" "$CODE/model_obj.py" || { echo "SELFTEST FAILED"; exit 3; }
SM=$DW/runs/_smoke_obj/j$SLURM_JOB_ID
if [ "${NOSMOKE:-0}" != 1 ]; then   # NOSMOKE=1: skip the 30-step run (host-memory features take long to load twice)
"$PY" "$CODE/train_obj.py" --name sm --out "$SM" --source "$SRC" ${SMOKE_ARGS:-$ARGS} --steps 30 --val-every 15 > "$LOG/smoke.log" 2>&1; rc=$?
grep -h "WISA\|PIQ\|REPEAT\|geom 3d\|RESULT\|peak_gb" "$LOG/smoke.log" | cut -c1-420 | tail -8
if [ $rc -ne 0 ] || [ ! -e "$SM/sm/result.json" ]; then echo "SMOKE FAILED rc=$rc (see $LOG/smoke.log)"; tail -30 "$LOG/smoke.log"; exit 4; fi
case "$SM" in "$DW"/runs/_smoke_obj/j[0-9]*) rm -rf "$SM";; esac; rmdir "$DW/runs/_smoke_obj" 2>/dev/null || true
fi
"$PY" "$CODE/train_obj.py" --name "$NAME" --out "$OUT" --source "$SRC" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v '^\[..:..:..\] {"step"' ; rc=${PIPESTATUS[0]}
grep -h '"step"' "$LOG/$NAME.log" | awk 'NR%5==0' | cut -c1-300
echo "LPD_OBJ_DONE $NAME rc=$rc"; exit $rc

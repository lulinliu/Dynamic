#!/bin/bash
# dw016_r3.sbatch -- session 3 (2026-12-24): DW-016 r3. MODE=cand -> dw016_first_r3.py cand first_r3_<job>; MODE=pack (CAND=<cand dir>, EYE=<eye tsv>)
# -> dw016_first_r3.py pack pack_r3_<job> CAND EYE. Read only on project data; writes only srcfield/handoff/dw016_wisa/. CPU only.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
# Template only. Supply site-specific scheduler settings and log paths externally.
set -uo pipefail
: "${SLURM_JOB_ID:?Run in an allocated job}"
DW="${DW_ROOT:?Set DW_ROOT to the private project checkout}"; PY="${DW_ENV_ROOT:?Set DW_ENV_ROOT}"/envs/h3probe/bin/python; H=$DW/srcfield/handoff/dw016_wisa
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "params MODE=${MODE:-} CAND=${CAND:-} EYE=${EYE:-} N_TARGET=${N_TARGET:-64} N_SHOW=${N_SHOW:-88} cpus=${SLURM_CPUS_PER_TASK:-} host=$(hostname)"
"$PY" -I -B -c 'import sys, numpy, av, cv2; print("ENV_OK", sys.version.split()[0], numpy.__version__, av.__version__, cv2.__version__)' || { echo "ENV_FAIL host=$(hostname) $(/usr/bin/python3 -V 2>&1)"; exit 3; }
"${DW_ENV_ROOT:?Set DW_ENV_ROOT}"/envs/piq_scorer_par20/bin/python -I -B -c 'import cv2; print("PIQ_ENV_OK", cv2.__version__)' || { echo "PIQ_ENV_FAIL host=$(hostname)"; exit 3; }
case "${MODE:-}" in
  cand) "$PY" -I -B -u "$H/dw016_first_r3.py" cand "$H/first_r3_$SLURM_JOB_ID"; rc=$?; du -sh "$H/first_r3_$SLURM_JOB_ID" ;;
  pack) "$PY" -I -B -u "$H/dw016_first_r3.py" pack "$H/pack_r3_$SLURM_JOB_ID" "$CAND" "$EYE"; rc=$?; du -sh "$H/pack_r3_$SLURM_JOB_ID" ;;
  *) rc=2 ;;
esac
echo "DW016_R3_JOB_DONE mode=${MODE:-} rc=$rc $(date '+%F %T %Z')"; exit $rc

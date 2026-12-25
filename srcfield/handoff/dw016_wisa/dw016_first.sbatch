#!/bin/bash
# dw016_first.sbatch -- session 3 (2026-12-24): DW-016 quick batch (dw016_first.py first <out>). Read only on project data; writes only
# srcfield/handoff/dw016_wisa/first_<job>/ (+ a node-local temp dir removed at the end). CPU only.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
# Template only. Supply site-specific scheduler settings and log paths externally.
set -uo pipefail
: "${SLURM_JOB_ID:?Run in an allocated job}"
DW="${DW_ROOT:?Set DW_ROOT to the private project checkout}"; PY="${DW_ENV_ROOT:?Set DW_ENV_ROOT}"/envs/h3probe/bin/python; H=$DW/srcfield/handoff/dw016_wisa
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "params N_TARGET=${N_TARGET:-64} N_DECODE=${N_DECODE:-160} N_CHUNK=${N_CHUNK:-96} cpus=${SLURM_CPUS_PER_TASK:-} host=$(hostname) TMPDIR=${TMPDIR:-} $(df -h ${TMPDIR:-/tmp} | tail -1)"
"$PY" -I -B -c 'import sys, numpy, av, cv2; print("ENV_OK", sys.version.split()[0], numpy.__version__, av.__version__, cv2.__version__)' || { echo "ENV_FAIL host=$(hostname) $(/usr/bin/python3 -V 2>&1)"; exit 3; }
"${DW_ENV_ROOT:?Set DW_ENV_ROOT}"/envs/piq_scorer_par20/bin/python -I -B -c 'import cv2; print("PIQ_ENV_OK", cv2.__version__)' || { echo "PIQ_ENV_FAIL host=$(hostname)"; exit 3; }
"$PY" -I -B -u "$H/dw016_first.py" first "$H/first_$SLURM_JOB_ID"; rc=$?
du -sh "$H/first_$SLURM_JOB_ID" 2>/dev/null
echo "DW016_JOB_DONE rc=$rc $(date '+%F %T %Z')"; exit $rc

#!/bin/bash
# dw015_probe_r3.sbatch -- r3 (runs dw015_probe_r3.py; r2 job 1837345 failed only in the wrapper branch: missing no_grad). r2 of dw015_probe.sbatch (1837288 failed on excluded-node: numpy import failed, same node had Errno 5 in job 1831190); only changes: excluded-node excluded, import preflight (exit 9 before any model load), output cap 8 MB, conservative storage line. DW-015 PROBE (session 1, 2026-12-24): forward-only H3 Qwen3-VL video interface + V-JEPA 2 A/C on 4 real WISA
# training-candidate clips, ONE H200, <= 50 min. Writes only runs/dw015_qwen/ (outputs capped at 30 MB) and its log.
# Submit only through srcfield/handoff/submit_checked_v3.sh with srcfield/handoff/dw015_qwen/SUMS_dw015.sha256 (this script last).
# Start check: exit 8 (nothing run) unless the guard census is error-free and
# 10^12 - census(underlying) - RESERVE_s1 - Z need - dw015 bytes >= 100,000,000 (DW-008 formula). HF offline, no download, no training.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=00:50:00
#SBATCH --no-requeue
# Template only. Supply site-specific scheduler settings and log paths externally.
set -uo pipefail
: "${SLURM_JOB_ID:?Run in an allocated job}"; umask 027
DW="${DW_ROOT:?Set DW_ROOT to the private project checkout}"; S=$DW/srcfield/handoff/dw015_qwen; PY="${DW_ENV_ROOT:?Set DW_ENV_ROOT}"/envs/h3probe/bin/python
export DW015_ROOT="$DW"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 TRITON_CACHE_DIR=${TMPDIR:-/tmp}/dw015_triton
export DW015_OUT_CAP=8000000
echo "DW015_START $(date '+%F %T %Z') job ${SLURM_JOB_ID:-?} node $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
cd $DW || exit 2
L=runs/mix21/launch/storage/HEADROOM_s1_guard_effective.json; ZC=runs/mix21/z13/chain
num() { grep -o "\"$1\": *[0-9]*" "$2" | head -1 | grep -o '[0-9]*$'; }
U=$(grep -o '"file": *"[^"]*"' $L | sed 's/.*: *"//;s/"$//'); MS=$(num root_alloc_bytes $U); R1=$(num reserve_bytes $ZC/RESERVE_s1.json)
ZR=0; [ -f $ZC/RESERVATION.json ] && ZR=$(num reserve_bytes $ZC/RESERVATION.json); ZL=$((8670785120 + ZR)); grep -q '"stage": *"train' $ZC/STATE.json && ZL=$ZR
ERR=$(num errors $L); D15=$(du -sB1 runs/dw015_qwen | cut -f1); LEFT=$((1000000000000 - MS - R1 - ZL - D15))
echo "DW015_STORAGE census $MS ($U, measured $(stat -c %y $U)) RESERVE_s1 $R1 Z_need $ZL dw015_bytes $D15 errors $ERR left $LEFT need_at_start 100000000"
if [ "${ERR:-1}" != 0 ] || [ "$LEFT" -lt 100000000 ]; then echo "DW015_STORAGE_REFUSED: nothing run"; exit 8; fi
X=$(num next_arm_full_minus_first $L); echo "DW015_STORAGE_CONSERVATIVE guard_extra_reservation $X left_minus_extra $((LEFT - X))"
$PY -I -B -c "import numpy, torch, transformers, diffusers, av, safetensors; print(\"DW015_IMPORT_OK\", numpy.__version__, torch.__version__, transformers.__version__)" || { echo "DW015_IMPORT_FAIL on $(hostname): nothing run"; exit 9; }
$PY -I -B $S/dw015_probe_r3.py; rc=$?
echo "DW015_END $(date '+%F %T %Z') rc $rc dw015_bytes $(du -sB1 $DW/runs/dw015_qwen | cut -f1)"
exit $rc

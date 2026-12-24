#!/bin/bash
# bidit_formal_r3.sbatch -- session 1 (2026-12-20): FORMAL paired bi / uni training (bidit_cli_r3.py = r2 + original schedule during the ckpt binding) on the 64-run training
# whitelist, then the guarded 30-step sampling of the training prefix BIDIT_RUN with BIDIT_MODES. Env: BIDIT_STEPS (total), BIDIT_TRAIN (dir name),
# BIDIT_RESUME (optional dir name to resume from: numeric latest step per arm), BIDIT_SAMPLE (NEW dir name), BIDIT_RUN, BIDIT_MODES.
# Weights stay on the cluster: runs/lpd-s5/bidit20/$BIDIT_TRAIN/arm_{bi,uni}_step<N>.pt. Codes: 3 self-test, 7 refused, 8 check failed.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --exclude=dgx003,dgx011,dgx013,dgx009
#SBATCH --output=srcfield/handoff/bidit20/logs/slurm-%x-%j.out
set -uo pipefail
DW="${DYNAMIC_WORLD_ROOT:?set DYNAMIC_WORLD_ROOT}"; BD=$DW/srcfield/handoff/bidit20; PY="${PY:-python3}"; RT=$DW/runs/lpd-s5/bidit20
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
done_rc() { echo "BF_JOB_DONE rc=$1 ($2) $(date '+%F %T %Z')"; exit "$1"; }
ST=${BIDIT_STEPS:-}; TR=${BIDIT_TRAIN:-}; RS=${BIDIT_RESUME:-}; RUN=${BIDIT_RUN:-}; MODES=${BIDIT_MODES:-}; SA=${BIDIT_SAMPLE:-}
[[ "$ST" =~ ^[0-9]+$ ]] && [[ "$TR" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$SA" =~ ^[A-Za-z0-9_.-]+$ ]] && [[ "$RUN" =~ ^[A-Za-z0-9_]+$ ]] && [[ "$MODES" =~ ^[a-z_,]+$ ]] && { [ -z "$RS" ] || [[ "$RS" =~ ^[A-Za-z0-9_.-]+$ ]]; } || done_rc 7 "env"
RSARG=(); [ -n "$RS" ] && RSARG=(--resume "$RT/$RS")
echo "host $(hostname) job ${SLURM_JOB_ID:-none} bidit FORMAL train $ST -> $TR resume '$RS' | sample $RUN [$MODES] -> $SA $(date '+%F %T %Z') | r3 $(sha256sum $BD/bidit_cli_r3.py | cut -c1-16) cli $(sha256sum $BD/bidit_cli.py | cut -c1-16)"
export TMPDIR=$(mktemp -d "$BD/logs/tmp_${SLURM_JOB_ID:-none}_XXXX")
for t in bidit.py bidit_run_r1.py bidit_cli_r3.py; do
  L0=$BD/logs/selftest_${t%.py}_${SLURM_JOB_ID:-none}.log; CUDA_VISIBLE_DEVICES= "$PY" -I -B -u "$BD/$t" selftest 2>&1 | tee "$L0"; ps=("${PIPESTATUS[@]}")
  [ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] && [[ "$(tail -n 1 "$L0")" =~ _SELFTEST_OK\ [0-9]+\ checks$ ]] || done_rc 3 "self-test $t"
done
"$PY" -I -B -u "$BD/bidit_cli_r3.py" train --out "$RT/$TR" --steps "$ST" "${RSARG[@]}" --dry-run || done_rc 7 "train dry run"
declare -F JOB_GUARD_RECHECK >/dev/null && JOB_GUARD_RECHECK 'train'
L1=$BD/logs/formal_train_${SLURM_JOB_ID:-none}.log; t0=$(date +%s)
"$PY" -I -B -u "$BD/bidit_cli_r3.py" train --out "$RT/$TR" --steps "$ST" "${RSARG[@]}" 2>&1 | tee "$L1"; ps=("${PIPESTATUS[@]}")
echo "STAGE train rc=${ps[0]} seconds=$(( $(date +%s) - t0 ))"
[ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] && grep -q "^BC_TRAIN_DONE OK " "$L1" || done_rc 8 "train"
( cd "$RT/$TR" && sha256sum arm_bi_step$ST.pt arm_uni_step$ST.pt train_*_$ST.json train_*_$ST.csv ) > "$BD/logs/products_formal_train_${SLURM_JOB_ID:-none}.sha256"
"$PY" -I -B -u "$BD/bidit_cli_r3.py" sample --ckpt-dir "$RT/$TR" --step "$ST" --run "$RUN" --modes "$MODES" --out "$RT/$SA" --dry-run || done_rc 7 "sample dry run"
declare -F JOB_GUARD_RECHECK >/dev/null && JOB_GUARD_RECHECK 'sample'
L2=$BD/logs/formal_sample_${SLURM_JOB_ID:-none}.log
"$PY" -I -B -u "$BD/bidit_cli_r3.py" sample --ckpt-dir "$RT/$TR" --step "$ST" --run "$RUN" --modes "$MODES" --out "$RT/$SA" 2>&1 | tee "$L2"; ps=("${PIPESTATUS[@]}")
rc=${ps[0]}; [ "$rc" -eq 0 ] && { grep -q "^BR_SAMPLE_DONE OK " "$L2" || rc=8; }
( cd "$RT/$SA" 2>/dev/null && sha256sum * ) > "$BD/logs/products_formal_sample_${SLURM_JOB_ID:-none}.sha256" 2>/dev/null
rm -rf "$TMPDIR"; done_rc "$rc" "train+sample"

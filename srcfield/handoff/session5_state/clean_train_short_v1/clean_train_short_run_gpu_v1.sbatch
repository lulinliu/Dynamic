#!/bin/bash
# clean_train_short_run_gpu_v1.sbatch -- session 5, clean training: the 3 x 200-step SHORT RUN of clean_train_short_v1/train_short.py on one H200 with
# its replay and acceptance (M135; PREREG_clean_train_short_v1.md; static, never run). Submit only after the v6 integration gate has passed and the
# short version's own CPU job (clean_train_short_v1_cpu.sbatch) has passed; the lead authorised the short run after the gate (session 1 submits).
#   prep         a fresh calibration (no weight of the gate is reused)
#   train E/N/V  200 steps each, one fresh process per arm; full checkpoints ONLY at steps 50 / 100 / 150 / 200 (named by arm and step, storage checked
#                first); one light line per step (read audit, written-row digest, digest_after on the update after each checkpoint); one coupling line
#                per checkpoint (gradient coupling, v6 response, response against the repeat floor, causal future check, curves at 100 / 200)
#   replay E/N/V one fresh process per arm from step_000100.pt: the checkpoint diagnostics and the 101st update (forward bit for bit; update reported)
#   accept       the 14 structural checks over the three arms' records (CPU)
# Session 1 exports before sbatch:
#   CTS_VERIFY_JSON / _SHA  the short version's accepted CPU report (verify_inputs.json) and its sha256 (every python stage re-checks the binding)
#   CTS_OUT                 a NEW folder under runs/lpd-s5/
#   CTS_ARM_BUDGET_MIN      per-arm time budget in minutes (optional, default 60; a budget stops only right after a checkpoint -> exit 3, resumable)
# Codes pass through (3 budget, 5 environment, 6 missing, 7 refused / check failed, 9 storage); a 0 whose DONE line or files do not check out becomes 7.
# Gradients, losses and render responses carry no film conclusion; the time mapping is unresolved (M135).
#SBATCH --job-name=s5-clean-train-short-run-v1
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=03:30:00
#SBATCH --output=srcfield/handoff/session5_state/logs/slurm-%x-%j.out
set -uo pipefail
DW="${DYNAMIC_WORLD_ROOT:?set DYNAMIC_WORLD_ROOT}"; CT=$DW/srcfield/handoff/session5_state/clean_train_short_v1; PY="${PY:-python3}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
BUD=${CTS_ARM_BUDGET_MIN:-60}
echo "host $(hostname) job ${SLURM_JOB_ID:-none} clean train short run v1 $(date '+%F %T %Z') | gpu ${CUDA_VISIBLE_DEVICES:-unset} | per-arm budget ${BUD} min"
for v in CTS_VERIFY_JSON CTS_VERIFY_SHA CTS_OUT; do
  if [ -z "${!v:-}" ]; then echo "CTS_MISSING_DEPENDENCY $v is not set (session 1 pins it)"; echo "CTS_SHORT_JOB_DONE rc=6 $(date '+%F %T %Z')"; exit 6; fi
done
VS=$(sha256sum "$CTS_VERIFY_JSON" 2>/dev/null | cut -d' ' -f1); VOK=$("$PY" -I -B -c "import json, sys; print(json.load(open(sys.argv[1])).get('ok') is True)" "$CTS_VERIFY_JSON" 2>/dev/null)
if [ "$VS" != "$CTS_VERIFY_SHA" ] || [ "$VOK" != "True" ]; then echo "CTS_VERIFY_NOT_ACCEPTED sha=$VS ok=$VOK"; echo "CTS_SHORT_JOB_DONE rc=6 $(date '+%F %T %Z')"; exit 6; fi
case "$(realpath -m "$CTS_OUT")/" in "$DW/runs/lpd-s5/"?*) ;; *) echo "CTS_OUT_NOT_UNDER_RUNS_LPD_S5 $CTS_OUT"; echo "CTS_SHORT_JOB_DONE rc=7 $(date '+%F %T %Z')"; exit 7 ;; esac
if [ -e "$CTS_OUT" ]; then echo "CTS_OUTPUT_EXISTS $CTS_OUT"; echo "CTS_SHORT_JOB_DONE rc=2 $(date '+%F %T %Z')"; exit 2; fi
mkdir -p "$CTS_OUT/logs" || { echo "CTS_SHORT_JOB_DONE rc=5 (cannot create $CTS_OUT)"; exit 5; }
echo "DF_BEFORE $(df -B1 --output=avail,pcent "$CTS_OUT" | tail -1)"
"$PY" -I -B -c "import torch; assert torch.cuda.is_available(); print('IMPORT_OK torch', torch.__version__, torch.cuda.get_device_name(0))"; rc=$?
[ $rc -eq 0 ] || { echo "ENVIRONMENT_FAILED rc=$rc"; echo "CTS_SHORT_JOB_DONE rc=5 $(date '+%F %T %Z')"; exit 5; }
PINS=(--write-mode A --verify-json "$CTS_VERIFY_JSON" --verify-sha "$CTS_VERIFY_SHA" --steps 200 --ckpt-steps 50,100,150,200)
stage() {   # stage <name> <expected DONE prefix> <python args...>; sets SRC and SLAST
  local name=$1 want=$2; shift 2; local log="$CTS_OUT/logs/$name.log"; local t0=$(date +%s)
  declare -F JOB_GUARD_RECHECK >/dev/null && JOB_GUARD_RECHECK "$name"
  "$PY" -I -B -u "$CT/train_short.py" "$@" 2>&1 | tee "$log"; local ps=("${PIPESTATUS[@]}")
  if [ ${#ps[@]} -ne 2 ]; then echo "STAGE $name status array ${#ps[@]} entries"; SRC=7; SLAST=""; return 1; fi
  SRC=${ps[0]}; SLAST=$(tail -n 1 "$log"); echo "STAGE $name rc=$SRC tee_rc=${ps[1]} last_line='$SLAST' seconds=$(( $(date +%s) - t0 ))"
  if [ "$SRC" -ne 0 ]; then return 1; fi
  if [ "${ps[1]}" -ne 0 ]; then SRC=7; return 1; fi
  case "$SLAST" in "$want"*) return 0 ;; *) SRC=7; return 1 ;; esac
}
done_rc() { echo "DF_NOW $(df -B1 --output=avail,pcent "$CTS_OUT" | tail -1)"; echo "CTS_SHORT_JOB_DONE rc=$1 ($2) $(date '+%F %T %Z')"; exit "$1"; }
stage prep "CTS_DONE OK prep calib_sha256=" prep --out "$CTS_OUT" "${PINS[@]}" || done_rc $SRC prep
CSHA=${SLAST##*calib_sha256=}; [[ "$CSHA" =~ ^[0-9a-f]{64}$ ]] && [ "$CSHA" = "$(sha256sum "$CTS_OUT/calib.pt" | cut -d' ' -f1)" ] || done_rc 7 "calib sha mismatch"
for ARM in E N V; do
  stage train_$ARM "CTS_DONE OK train arm=$ARM step=200" train --arm $ARM --out "$CTS_OUT" --calib "$CTS_OUT/calib.pt" --calib-sha "$CSHA" --budget-min "$BUD" "${PINS[@]}" || done_rc $SRC "train $ARM"
  n=$(wc -l < "$CTS_OUT/steps_$ARM.jsonl"); k=$(ls "$CTS_OUT/ckpt_$ARM"/step_*.pt 2>/dev/null | wc -l); cl=$(wc -l < "$CTS_OUT/coupling_$ARM.jsonl")
  [ "$n" = "200" ] && [ "$k" = "4" ] && [ "$cl" = "4" ] || done_rc 7 "arm $ARM: $n step lines, $k checkpoints, $cl coupling lines (want 200, 4, 4)"
done
for ARM in E N V; do
  CK="$CTS_OUT/ckpt_$ARM/step_000100.pt"; CKS=$("$PY" -I -B -c "import json, sys; print(json.load(open(sys.argv[1]))['sha256'])" "$CK.json" 2>/dev/null)
  [[ "$CKS" =~ ^[0-9a-f]{64}$ ]] && [ "$CKS" = "$(sha256sum "$CK" | cut -d' ' -f1)" ] || done_rc 7 "checkpoint pin of $ARM at step 100"
  stage replay_$ARM "CTS_DONE OK replay arm=$ARM step=100 forward_equal=True diagnostics_equal=True" replay --arm $ARM --out "$CTS_OUT/replay" --run-dir "$CTS_OUT" \
    --calib "$CTS_OUT/calib.pt" --calib-sha "$CSHA" --ckpt "$CK" --ckpt-sha "$CKS" "${PINS[@]}" || done_rc $SRC "replay $ARM"
done
stage accept "CTS_DONE OK accept ok=True" accept --out "$CTS_OUT/accept" --run-dir "$CTS_OUT" --replay-json "$CTS_OUT/replay/replay_E.json" "$CTS_OUT/replay/replay_N.json" "$CTS_OUT/replay/replay_V.json" \
  --write-mode A --steps 200 --ckpt-steps 50,100,150,200 || done_rc $SRC accept
sha256sum "$CTS_OUT"/calib.pt "$CTS_OUT"/ckpt_*/step_*.pt "$CTS_OUT"/replay/replay_*.json "$CTS_OUT"/accept/accept.json; du -sb "$CTS_OUT"
echo "DF_AFTER $(df -B1 --output=avail,pcent "$CTS_OUT" | tail -1)"
echo "CTS_SHORT_JOB_DONE rc=0 $(date '+%F %T %Z')"; exit 0

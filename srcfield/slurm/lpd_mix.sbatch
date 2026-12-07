#!/bin/bash
# lpd_mix.sbatch -- one run of the token-state trainer (lpd/train_dyn.py) on one GPU -> runs/lpd-e0n/<NAME>/{result.json, log.jsonl, ckpt.pt}.
# Used for the layer-selection runs (2026-12-06): more layers and --mix token (the extractor chooses the layer weights per token).
# Phase 1 = unit check of the per-token layer mix on random tensors (at initialisation it equals the global mix; the gate receives gradient),
# phase 2 = the real run. A finished run is skipped.
# To run:  NAME=id-h3ctx-l4tok-v3-s0 ARGS="--source h3ctx --layers 9,19,29,39 --variant v3 --split id --mix token" sbatch --export=ALL --job-name=lpd-mix-<name> srcfield/slurm/lpd_mix.sbatch
#SBATCH --job-name=lpd-mix
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; OUT=${OUT:-$DW/runs/lpd-e0n}; LOG=$SF/logs/mix_$SLURM_JOB_ID; mkdir -p "$OUT" "$LOG"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
: "${NAME:?NAME}" "${ARGS:?ARGS}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -e "$OUT/$NAME/result.json" ]; then echo "done already: $OUT/$NAME"; exit 0; fi
"$PY" - "$SF/lpd" > "$LOG/unit.log" 2>&1 <<'PYEOF'
import sys, torch
sys.path.insert(0, sys.argv[1]); import model as M
torch.manual_seed(0); dev = 'cuda'; dims = [48, 64, 80]; N = M.GH * M.GW; xs = [torch.randn(2, 5, N, c, device=dev) for c in dims]; grid = M.grid_xy(dev)
a = M.Extractor(dims, 5, 64, 8, 2, True, False, 'global').to(dev); b = M.Extractor(dims, 5, 64, 8, 2, True, False, 'token').to(dev)
miss = b.load_state_dict(a.state_dict(), strict=False); assert sorted(miss.missing_keys) == ['gate.bias', 'gate.weight'] and not miss.unexpected_keys, miss
with torch.no_grad(): a.alpha.copy_(torch.tensor([0.3, -0.2, 0.5])); b.alpha.copy_(a.alpha)
Sa, Ga = a(xs, grid); Sb, Gb = b(xs, grid); assert torch.allclose(Sa, Sb, atol=1e-5) and torch.allclose(Ga, Gb, atol=1e-5), (float((Sa - Sb).abs().max()), float((Ga - Gb).abs().max()))
assert b.last_w.shape == (2, 5, N, 3) and torch.allclose(b.last_w.sum(-1), torch.ones(2, 5, N, device=dev), atol=1e-5), b.last_w.shape
Sb.pow(2).mean().backward(); gw = float(b.gate.weight.grad.abs().sum()); assert gw > 0, gw
with torch.no_grad(): b.gate.weight.normal_(0, 0.5)
S2, _ = b(xs, grid); sd = float(b.last_w.flatten(0, 2).std(0).mean()); assert sd > 1e-3 and not torch.allclose(S2, Sa, atol=1e-4), sd
print('UNIT_OK: token mix = global mix at init (max diff %.2e), gate grad %.3e, weights vary over tokens after a random gate (std %.3f)' % (float((Sa - Sb).abs().max()), gw, sd))
PYEOF
rc=$?; tail -3 "$LOG/unit.log"
if [ $rc -ne 0 ] || ! grep -q UNIT_OK "$LOG/unit.log"; then echo "UNIT CHECK FAILED rc=$rc (see $LOG/unit.log)"; tail -30 "$LOG/unit.log"; exit 4; fi
"$PY" "$SF/lpd/train_dyn.py" --name "$NAME" --out "$OUT" $ARGS 2>&1 | tee "$LOG/$NAME.log" | grep -v '^\[..:..:..\] {"step"' ; rc=${PIPESTATUS[0]}
grep -h '"step"' "$LOG/$NAME.log" | awk 'NR%5==0' | cut -c1-260
echo "LPD_MIX_DONE $NAME rc=$rc"; exit $rc

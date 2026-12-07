#!/bin/bash
# lpd_r1_smoke.sbatch -- code check before the long jobs (1 GPU, ~45 min). Nothing here is a result.
#   1. E0 with the per-clip weighting (train_dyn.py --norm clip): 30 steps x 3 variants on 64 clips + the seed-aggregating report
#   2. R1 (render.py): every arm for a few steps on 4 clips (latents encoded live if lat_full.npy does not exist yet), then render_report.py
# To run:  sbatch srcfield/slurm/lpd_r1_smoke.sbatch
#SBATCH --job-name=lpd-smoke
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "${SKIP_E0:-0}" != 1 ]; then
O=$DW/runs/_smoke_e0n; rm -rf "$O"
for v in v1 v2 v3; do for s in 0 1; do "$PY" "$SF/lpd/train_dyn.py" --name sm-h3ctx-$v-s$s --out "$O" --source h3ctx --layers 19,29,39 --variant $v --seed $s --steps 30 --val-every 15 --limit 64; done; done
"$PY" "$SF/lpd/report.py" "$O"
fi
O=$DW/runs/_smoke_r1; rm -rf "$O"; E0=${E0:-$DW/runs/lpd-e0}
C="--out $O --limit 4 --nval 2 --steps 6 --log-every 2 --val-every 3"
"$PY" "$SF/lpd/render.py" --name sm-base --arm base $C
"$PY" "$SF/lpd/render.py" --name sm-lpd-v3 --arm lpd --variant v3 --ckpt "$E0/id-h3ctx-v3/ckpt.pt" $C
"$PY" "$SF/lpd/render.py" --name sm-lpd-v1 --arm lpd --variant v1 --ckpt "$E0/id-h3ctx-v1/ckpt.pt" $C
"$PY" "$SF/lpd/render.py" --name sm-lpd-v2 --arm lpd --variant v2 --ckpt "$E0/id-h3ctx-v2/ckpt.pt" $C
"$PY" "$SF/lpd/render.py" --name sm-gtd --arm gtd --ckpt "$E0/id-h3ctx-v3/ckpt.pt" $C
"$PY" "$SF/lpd/render.py" --name sm-ctrl --arm ctrl --ckpt "$E0/id-h3ctx-v3/ckpt.pt" $C
"$PY" "$SF/lpd/render.py" --name sm-frz --arm lpd --variant v3 --ckpt "$E0/id-h3ctx-v3/ckpt.pt" --freeze-dyn $C
"$PY" "$SF/lpd/render.py" --name sm-free --arm lpd --variant v3 --w-state 0 --lr-dyn 1e-4 $C
"$PY" "$SF/lpd/render_report.py" "$O"
echo LPD_SMOKE_DONE

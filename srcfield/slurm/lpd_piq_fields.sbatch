#!/bin/bash
# lpd_piq_fields.sbatch -- the oracle (tracked) token fields of the Physics-IQ clips for carrier tokens (lpd/piq_fields.py export), CPU only, about a minute.
#   ROOT=<DW>/data/physiq (24 fps clips) or <DW>/data/physiq/nat (native 30 fps); needs ROOT/lpd/tracks.npz (slurm/lpd_wisa_tracks.sbatch with LPD_WISA_ROOT / LPD_WISA_SET=piq_set.jsonl)
#   -> runs/lpd-piq/fields_<p24|nat>.npz + .json (the convention check on the pictures is in the log and the json)
# To run: ROOT=$DW/data/physiq TAG=p24 sbatch --export=ALL --exclude=dgx003,dgx011,dgx013 --job-name=lpd-piq-fields-p24 srcfield/slurm/lpd_piq_fields.sbatch
#SBATCH --job-name=lpd-piq-fields
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -euo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; : "${ROOT:?ROOT}" "${TAG:?TAG}"; mkdir -p "$DW/runs/lpd-piq"
export OMP_NUM_THREADS=4
/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python -I -u -B "$DW/srcfield/lpd/piq_fields.py" export "$ROOT" "$DW/runs/lpd-piq/fields_$TAG.npz"
echo "LPD_PIQ_FIELDS_DONE $TAG"

#!/bin/bash
# lpd_gen_smoke.sbatch -- CPU-only smoke test of lpd/gen_dyn.py (LPD experiment G1 / M5, generative Evolve). No GPU: starts at once.
# Both forms (traj, rec) on the VAE features, split loso:billiards with --limit 6 (so train, val, test_id and test_ood all exist), a tiny model:
# the start-up checks (interp, sampler, preconditioning, dense target against gt.npz), training, sampling, every metric, the per-scene tables,
# the other sampler step counts and the checkpoint reload all run. Output: runs/_smoke_g1/ (removed first: it is this test's own folder).
# To run:  sbatch srcfield/slurm/lpd_gen_smoke.sbatch
#SBATCH --job-name=lpd-g1-smoke
#SBATCH --account=prj-02-phai-lab
#SBATCH --partition=def
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World/srcfield/logs/slurm-%x-%j.out
set -uo pipefail
DW=/scratch/project/prj-02-phai-lab/lulin/Dynamic_World; SF=$DW/srcfield
PY=${PY:-/scratch/user/zzh021015_tamu.edu/envs/h3probe/bin/python}; OUT=$DW/runs/_smoke_g1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
rm -rf "$OUT"; mkdir -p "$OUT"; fail=0
for form in traj rec; do
  "$PY" "$SF/lpd/gen_dyn.py" --name smoke-$form --form $form --out "$OUT" --device cpu --source vae --split loso:billiards --limit 6 \
      --steps ${STEPS:-40} --bs 2 --blocks 2 --val-every 20 --val-ks 2 --ks 3 --n 4 --alt-n 2 || { echo "FAILED smoke-$form"; fail=1; }
done
ls -la "$OUT"/*/
[ $fail -eq 0 ] && echo LPD_G1_SMOKE_OK || echo LPD_G1_SMOKE_FAILED
exit $fail

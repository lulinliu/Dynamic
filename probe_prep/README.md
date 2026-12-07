# MOTION-DISC probe on the TAMU cluster: data subset and run preparation

Prepared 2026-12-01. **No job has been submitted.** Everything up to the first GPU step is done. The GPU steps are ready as Slurm scripts.

The probe is `mt3-probe-s0` from the mt3 snapshot (`h3-motion-adaptive/train/h3_tia_probe.py`, MOTION-DISC DISC-1/2/3). It trains small heads on the
frozen base MiniMax-H3 at blocks 1/9/19/29/39 to read three things:
- **obs**: motion that has already happened (frames 12→16).
- **fut**: the first future step from the context alone (16→17).
- **futf**: the first future step from the noisy future latent.

Metrics are computed on held-out NVIDIA clips.

## What is where

| Path | What |
| --- | --- |
| `data/nvsynth/raw_rgb/<scene>/<run>/<Camera>.mp4` | Raw RGB, 1920×1080, 30 fps, 150 frames: HF video shard `00005` of 9 scenes, all 4 cameras (3,600 files, 15 GB). Only needed to rebuild clips |
| `data/nvsynth/meta/` | Per-scene packs (36 files): physics COM tracks (`physics_*.npz`), object properties (`static_*.json`), cameras, captions |
| `data/nvsynth/mt3sub/runs.txt` | The 677 runs = shard 5 ∩ `train_mt3_nv.txt` |
| `data/nvsynth/mt3sub/clips/<stem>.mp4` | Rebuilt training clips: 107 frames, 24 fps, 672×384 |
| `data/nvsynth/mt3sub/labels_dis/nvpool/{labels,ctxlabels}/` | Label set 1: DIS optical-flow labels |
| `data/nvsynth/mt3sub/labels_simgt/nvpool/{labels,ctxlabels}/` | Label set 2: simulator ground truth |
| `data/nvsynth/mt3sub/simgt_allcam/` | Simulator GT for all 4 cameras of every run (staging; lets you re-select cameras) |
| `data/nvsynth/mt3sub/captions/` | H3-format captions and the cache builders' input files |
| `data/nvsynth/mt3sub/lists/` | `train_sub_nv.txt` (677), `heldout_sub_nv.txt` (73, the probe's md5 rule) |
| `data/nvsynth/mt3sub/manifest.jsonl` | Per run: chosen camera, per-camera motion statistics, source frame indices, crop |
| `data/nvsynth/mt3sub/report_labels.json` | DIS vs simulator GT comparison |
| `models/MiniMaxAI__MiniMax-H3/` | H3 at HF revision `42ed227` (the project's): `transformer/`, `vae/`, `text_encoder/`, tokenizer/processor/schedulers, `audio_vae/`. 135 GB, size-verified against HF |
| `probe_prep/scripts/` | Everything that produced the above (each file's docstring explains its rules) |
| `probe_prep/bundle/h3train/` | The job bundle: `h3_tia.py` = `h3_tia_probe.py` + the one-line `OBS_VALID` patch (below), plus the other `h3train` modules and `empty_space_t2va.pt` |
| `probe_prep/configs/cfg_probe_{dis,simgt}.json` | `cfg_mt3-probe-s0.json` with only the paths remapped |
| `probe_prep/slurm/` | `cache_h3.sbatch`, `probe_train.sbatch` (not submitted) |
| `/scratch/user/zzh021015_tamu.edu/envs/h3probe` | Python env: torch 2.14.1+cu126, diffusers at git `7ecb1e1b` (the commit `h3_train_k.py` was ported to), transformers 5.20.2, peft 0.21.2 |

## How to run (in order)

```bash
cd /scratch/project/prj-02-phai-lab/lulin/Dynamic_World
sbatch probe_prep/slurm/cache_h3.sbatch                                    # VAE latents + 4 prompt embeddings -> data/nvsynth/mt3sub/cache/
sbatch --export=ALL,LABELS=dis   probe_prep/slurm/probe_train.sbatch       # -> runs/mt3sub-probe-dis-s0/
sbatch --export=ALL,LABELS=simgt probe_prep/slurm/probe_train.sbatch       # -> runs/mt3sub-probe-simgt-s0/
python3 probe_prep/scripts/probe_report_local.py --job mt3sub-probe-dis-s0 # held-out report (original probe_report.py, local paths)
```

Both training jobs read the same cache, so they can run at the same time once the cache job has finished. Each takes 1 node × 8 H200 (account
`prj-02-phai-lab`, partition `def`). The probe job uses the original command line and config: frozen H3, no LoRA, lr 2e-4 / head_lr 3e-4,
cosine horizon 15000, stopped at 2000 steps (the original `steps_cap`). It resumes from `resume-*.pt`. Set `STEPS=` to change the stop.
Our subset is about 3.5× smaller than the original, so 2000 steps is about 26 epochs (about 7 in the original). `tia-<step>.pt` is saved every 250 steps
and held-out metrics are flushed continuously, so you can compare earlier points.

## Differences from the original mt3-probe-s0, and why

| | Original | Here | Why |
| --- | --- | --- | --- |
| Clips | 2,339 NVIDIA clips (nvpool) | 677 of the same stems (HF video shard 5 of 9 scenes ∩ `train_mt3_nv.txt`); 73 held out by the same md5 rule | "a subset"; shard 5 is the start of the original pool (its first run = the list's first stem) |
| Clip builder | `nvsynth_build` (not in the snapshot) | `prep_nv_clips.py`: 107 frames at 24 fps, nearest source frame, window centred (t0 = 0.29 s), cover-resize (INTER_AREA) + centre crop to 672×384 | the rules RULES_nvwisa states for the same pipeline |
| Camera per run | 1, rule lost | the camera with the most moving token-steps (DIS); per-camera stats in `manifest.jsonl` | the builder's selection rule is not in the snapshot |
| Labels | v1 pbr2 pixel tracker + label_v2 `c1` | two sets (below) | the v1 tracker imports `cdiag/rgblabels/code/m1f_v2.py`, which is not in the snapshot |
| Captions | Qwen3-VL-32B + simulator facts (h3cap_nv_v2c) | the dataset's own VLM caption of the chosen camera, through `nvcap_post`'s setup rule and `h3rules.assemble` (h3cap_nv_hf1) | the original caption pass is a GPU job not reproduced here |
| Probe code | `h3_tia_probe.py` | the same, plus one line (`OBS_VALID`, applied by `make_bundle.py`): the obs task's valid mask = `ctxlabels` `c1 > 0` when that key exists, otherwise all tokens | The original obs task treats every token as valid. The GT set has unknown tokens (moving, motion unusable) that would otherwise be trained as static. The DIS ctxlabels have no `c1`, so the DIS job runs the original code path exactly |
| Env | `/mnt/localssd/ctxprior_20261016/h3_venv` (package list not in the snapshot) | `envs/h3probe` (above) | — |
| Data source | Adobe S3 caches | public HF dataset `nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes` | the S3 bucket is not reachable from this cluster |

### Label set 1: DIS (`labels_dis`)

This is the repo's own Physics-IQ eval-label rule (`viz/piq_labels_v2.py`, `Labeler.step_mov`), run on the decoded clip:
- DIS MEDIUM tracking of 16 points per token over each latent transition.
- Displacement = the mean of the points that moved.
- `m` = speed per 4 frames > 0.06 token.

The repo validated this rule against the original NVIDIA training labels: |v|/|v1| 0.80, cos 0.85.

`c1` is a stub (1 where valid). The probe only uses `c1 > 0` as the fut validity mask, and label_v2's confidence is > 0 on the same tokens.

### Label set 2: simulator ground truth (`labels_simgt`)

This set uses object centres only, not per-pixel depth. (An earlier version of this file said the depth videos hold only 3 frames. That was wrong. They hold all 150 frames, FFV1 gray16, with a container rate tag of 60 fps that should be 30. The values are scaled per file: 10,300–13,600 units per metre on three cameras of one run, saturated near the far end on TopDown. So the scale must be calibrated per file, for example against object centres. See "Rigid-body data" below.) The labels:
- A token's motion is the image motion of the centre of mass (COM) of the moving body covering it. The COM tracks come from PhysX, are given in
  camera coordinates, and are projected into the image.
- Pixels per object come from the instance-segmentation PNGs on the 32 latent content frames.

Three things in the dataset's metadata turned out to be unreliable. The labeler works around each:
1. **Segmentation colour tables.** The physics `segmentation_colors` equal the render's colours in some runs and are permuted in others. The
   prim-path join through `raw.json` fixes some runs and breaks others. Masks are therefore matched to bodies by **trajectory**: a mask belongs
   to the moving body whose projected COM track explains the mask's centroid track up to a constant offset.
2. **Multi-mesh props.** Props have several meshes, one colour each (an armchair has back, seat and sides). The match is therefore
   many-masks-to-one-body.
3. **Camera intrinsics.** The camera JSON focal length is ~6–7% off in some runs. It is refitted per run and camera on single-mesh objects.

On billiards the matched masks sit 1–14 px (1080p) from their projected COM, and the projection corrections are 0.94–1.06.

Tumbling multi-part props, whose offset from the COM rotates, fall back to their own mask-centroid displacement. This fallback requires:
- the mask is unclipped,
- its area is stable,
- its **bounding box moves with the centroid**.

The box test matters. Without it, a large static surface with moving objects on it counts as moving: occlusion shifts its visible centroid but
not its extent. The first full run made exactly this mistake on the rolling_ramp_objects TopDown camera, where the whole ramp (~160 of 252
tokens) was labelled as moving.

Anything else that visibly moves is marked **unknown** (`unk`, `c1 = 0`). Both probe tasks then skip it instead of treating it as static: fut
through `labels` `c1`, obs through `ctxlabels` `c1` (bundle patch, below).

This label set measures **object (silhouette) translation**. It does not include rotation about the COM or rolling texture, and shadows never move in it.

DIS vs GT on the chosen cameras: see `report_labels.json` (summary at the end of this file).

## Not done / next steps

- **Physics-IQ evaluation of the probe** (`probe_piq_*` in the original): needs the Physics-IQ benchmark videos plus `viz/piq_labels_v2.py`
  labels, and the `h3eval_ctx` runner adapted to this cluster. Not downloaded.
- **The full 2,339-clip probe set**: run `probe_prep/scripts/dl_nv_rgb.sh 6` and `... 7`, then re-run `dl_nv_meta.py` and `prep_nv_clips.py`.
  Download the matching segmentation shards with `dl_seg_shards.sh DEST 6` (and 7), then run `SEG_LOCAL=DEST simgt_labels.py`. Streaming the
  shards from HF drops the connection repeatedly. On 18 login-node processes it takes ~35 min per shard. Then run `build_captions.py`,
  `finalize_labels.py` and the cache job. Every step skips finished items.
- **Original-style captions** (Qwen3-VL-32B + simulator facts): `deps/rtc_20261017/cdiag/nvwisa/code/nvcap_pool.py` is the original pass. It needs its
  missing `cap_nv4` helper and a GPU job.
- `data/nvsynth/raw_rgb/` (15 GB, 3,600 files) and `data/nvsynth/mt3sub/simgt_allcam/` (22 MB, staging for all 4 cameras) can be deleted once
  the clips and labels are final. The VAE-only cache `data/nvsynth/mt3sub/cache_vae/` can be deleted after the text pass. The downloaded
  segmentation shards (27 GB) sit in the session scratchpad under user scratch, not in the project.
- Storage: the lab project is at ~93 of 96 TB and ~99.2M of 100M files. Everything here is kept to few files (per-scene packs). The Python env
  lives in user scratch.

## Label comparison: DIS vs simulator GT (`report_labels.json`)

677 clips, selected camera, all 31 label rows. Row 4 is the probe's fut row (frames 16→17, a **1-frame** step). Row 3 is obs (frames 12→16).

| Scene | IoU all | DIS-only share | GT-only share | \|v_DIS\|/\|v_GT\| | cos all | cos row 4 | GT from mask centroid | GT unknown / moving | row 3→4 cos DIS | row 3→4 cos GT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| billiards | 0.45 | 0.53 | 0.09 | 0.83 | 0.96 | 0.97 | 0.03 | 0.03 | 0.85 | 0.96 |
| bowling | 0.37 | 0.54 | 0.36 | 0.91 | 0.87 | 0.84 | 0.15 | 0.45 | 0.78 | 0.84 |
| dominoes | 0.59 | 0.37 | 0.09 | 1.04 | 0.86 | 0.87 | 0.10 | 0.13 | 0.90 | 0.95 |
| objects_falling | 0.34 | 0.63 | 0.22 | 0.97 | 0.71 | 0.63 | 0.62 | 0.57 | 0.38 | 0.53 |
| obstruction | 0.46 | 0.47 | 0.22 | 0.70 | 0.90 | 0.81 | 0.09 | 0.05 | 0.61 | 0.71 |
| rolling_ramp_objects | 0.45 | 0.51 | 0.15 | 0.80 | 0.89 | 0.79 | 0.40 | 0.07 | 0.75 | 0.63 |
| rolling_ramp_obstruct | 0.44 | 0.52 | 0.15 | 0.84 | 0.69 | 0.33 | 0.26 | 0.17 | 0.14 | 0.41 |
| towers | 0.29 | 0.68 | 0.27 | 0.95 | 0.61 | 0.58 | 0.15 | 0.12 | 0.32 | 0.73 |
| wrecking_ball | 0.52 | 0.44 | 0.10 | 0.97 | 0.91 | 0.94 | 0.39 | 0.32 | 0.94 | 0.90 |
| **all** | **0.44** | **0.52** | **0.17** | **0.89** | **0.83** | **0.70** | **0.29** | **0.20** | **0.55** | **0.70** |

Columns:
- DIS-only / GT-only share: the share of DIS-moving tokens that GT calls static, and the share of GT-moving tokens that DIS misses.
- \|v\| ratio and cos: computed on tokens moving in both sets.
- row 3→4 cos: each set's own consistency on tokens moving in both rows. This is what the probe's constant-velocity baseline `cv_fut` relies on.

What the numbers say:
- **Direction and speed agree where both see motion.** The median speed ratio is 0.89. On the 4-frame rows the cosine is 0.87–0.90 for
  anything moving faster than 0.3 token per step, 0.81 at 0.15–0.3, and 0.64 below 0.15 (binned by GT speed).
- **DIS marks about twice as many tokens as moving.** Half of its moving tokens are static in GT: shadows, 1–2 token spill around objects, and
  background on textured floors. DIS misses 17% of GT motion, mostly slow or textureless parts.
- **The fut row is the weak point of DIS.** It is a 1-frame step, so slow motion is sub-pixel, and fast falling objects are 20–30 px per frame.
  On rolling_ramp_obstruct (Behind camera) DIS often reports the opposite direction of the falling objects. GT follows them down, which a visual
  check of the clips confirms. Each set's own row 3→4 consistency is 0.55 for DIS and 0.70 for GT. Expect a weaker `cv_fut` baseline and noisier
  fut targets with the DIS labels.
- **GT is weakest on tumbling props** (objects_falling, bowling, wrecking_ball). Many of their moving masks match no body: the offset of a part
  from the COM rotates. Those masks use their own centroid motion (29% of all GT motion) or become unknown (20%, excluded via `c1`). GT also
  never includes rotation about the COM: a spinning prop or rolling texture counts as moving only if its silhouette translates.

QA of the GT itself, in `simgt_allcam/_log/*.jsonl` per run and camera:
- billiards: matched masks sit a median 2 px from their projected COM.
- Camera refit: kept in 56–100% of runs per scene; 10 of 677 selected cameras end below 0.8× the JSON focal length.
- The bounding-box fix removed 53,772 falsely moving token-steps from the first run (10% of all GT motion; 42,349 on rolling_ramp_objects) and
  added none.

## Rigid-body data in the NVIDIA set (checked 2026-12-01, for twist / source-field labels)

Per run and camera, the physics folder holds `<cam>_com.npz`, `<cam>_rot.npz`, `<cam>_spin.npz` and `<cam>_velocity.npz`. Each has one row per
segmentation colour and 150 frames. The checks used one run of each of the 9 scenes and compared the 4 cameras of a run.

| File | Content | Frame | Usable |
| --- | --- | --- | --- |
| `_com` `data` (N, 150, 3) | centre of mass, metres | camera (USD: y up, −z forward) | yes: projects onto the masks |
| `_velocity` `velocities` (N, 150, 3) | linear velocity, m/s | camera | yes: equals the COM difference (cos 0.95–0.99, ratio 1.00) |
| `_rot` `data` (N, 150, 4) | orientation quaternion, **w x y z** | camera | yes: the angular velocity from quaternion differences maps between cameras by exactly the rotation that maps the velocities (0.0° difference, all 9 scenes) |
| `_spin` `data` (N, 150, 3) | angular velocity, **deg/s** | **not** the camera frame | direction no: its camera-to-camera rotation is 14–180° off the velocity's. Magnitude roughly: it agrees with the quaternions on tumbling props (ratio 0.8–1.0), but is too high on resting dominoes (non-zero while the quaternion does not change) |

- **Fast spin aliases.** Billiard balls turn up to ~180° per frame. A rate taken from consecutive quaternions is then ambiguous. The pose-to-pose
  transform of a latent step, R = R_b R_aᵀ and t = c_b − R c_a, is exact. It is also what a source field needs.
- **Depth:** `depths/<scene>/<run>/<cam>.mkv` holds 150 frames, FFV1 gray16, 1920×1080. The scale is per file (see above). Camera JSONs give
  per-frame intrinsics and `pose_world2cam`.
- **Result:** a per-object rigid motion (R, t) for every latent step is available in camera coordinates, so a per-pixel twist map can be built
  from the existing mask-to-body matching. A per-pixel 3D source field (back-project, move, project) also needs the per-file depth scale.


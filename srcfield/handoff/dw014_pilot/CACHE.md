# DW-014 pilot v1: visual predictor + MLLM residual corrector (cached features, CPU)

Session 1, 2026-12-24. Independent cached-feature code: predictor A, the shared corrector, and evaluation.
The real feature adapter (V-JEPA / MLLM → NPZ) is a separate job (Codex).
**Every number produced here so far comes from a SYNTHETIC fixture (smoke run). It is not a scientific result.**

## 1. Input contract (one NPZ, `allow_pickle=False`, one row per segment)

| key | type | shape | meaning |
|---|---|---|---|
| `id, event, rig, view, phase, split, category` | 1-D Unicode (`<U`) | [N] | `id` unique; `phase` ∈ {pre, near, post}; `split` ∈ {train, test} |
| `a` | float32 | [N, T, D] | visual history of the 17 frames only; `a[:, -1]` is in the target space; T ≥ 2 |
| `b_desc`, `b_motion`, `b_phys` | float32 | [N, H] | the same frozen MLLM, the same 17 frames, three instructions: general future / motion future / physical-interaction future |
| `c` | float32 | [N, K, D] | K segment features of the real next 90 frames, encoded independently; supervision and evaluation only |

T, D, K and H are inferred from the arrays.

**Rejected:**
- missing or extra keys;
- any dtype other than float32 or `<U`;
- wrong rank or a shape mismatch;
- non-finite values;
- empty strings;
- duplicate ids;
- phase or split values outside their sets;
- **any event or rig present in both splits** (rigs are held out as whole groups);
- no test rows, or fewer than 3 training events.

An event spanning several rigs is accepted with a warning.

**Metadata is never a model input.** It is used only for:
- grouping: OOF folds and the shuffled-control donors;
- reporting.

## 2. Method

- **Baselines:**
  - `last` = `a[:, -1]` repeated over K.
  - `cv` = constant-velocity feature extrapolation `a_last + f_k (a_last − a_{T−2})`. The history windows are assumed evenly spaced over the 17 frames and segment k is centred at (k+½)·90/K frames; see `models.cv_factors`. Set `--prefix-frames` / `--future-frames` if the adapter uses another layout.
- **A** (reads only `a`): a GRU over (x_t, Δx_t) followed by an MLP that predicts `c = a_last + residual`. Standardised per dimension with statistics from the fold's training rows. Fixed-step AdamW with a seeded batch order.
- **OOF:**
  - Training groups (default `event`; `--oof-group rig` is available) are split into 3 folds.
  - For each fold, A_f is trained on the other two folds and predicts the held-out fold, so every training row gets a prediction from a model that never saw its event.
  - Test base = **the mean of the 3 fixed A_f**. This is the same base for every corrector arm.
- **Corrector** (one class shared by all arms):
  - Input: standardised flattened `a` plus one auxiliary input of width H.
  - Path: `Linear` → GELU MLP → **continuous tanh bottleneck** (default 8) → `Linear(K·D)`. The output layer is zero-initialised.
  - Target: the OOF residual `(c − A_oof)/sd`. The output is added to the A base.
  - Arms (same seed, so the same initial weights, same parameter count, same steps and same batch order; checked at run time):
    - `vis`: a fixed random projection of `a` to H. This is the equal-capacity pure-visual control.
    - `desc`: `b_desc`.
    - `motion`: `b_motion`.
    - `phys`: `b_phys`.
    - `phys_shuf`: `b_phys` taken from a donor row with the **same split, same category and a different event**. A within-group permutation is used when one exists; otherwise donors are drawn with replacement. If a row has no donor at all, the run raises an error by default; `--shuffle-policy mark` instead flags those rows invalid and excludes them from that arm's training and evaluation.
- **No preprocessing is fitted on test rows.** All scalers, the projection and the residual scale are fitted on training rows.
- **Evaluation:**
  - MSE is averaged over D for each segment k, and over k for "all".
  - It is reported separately for each phase (**pre is primary**), plus near, post and all.
  - Summaries average rows within an event, then weight events equally.
  - **Paired event bootstrap** of `control − phys` for A, vis, desc, motion and phys_shuf: per-row difference → event mean → resample events → 95 % percentile CI (NaN when fewer than 2 events), with event and row counts. A positive value means phys has the lower error.
  - Nothing in the code or tests uses a positive result as an acceptance criterion.

## 3. Commands

Run from this folder. Python ≥ 3.10, numpy, torch; CPU only, 1 or 2 threads.

```
python -m dw014 make-fixture --out fixtures/synthetic_seed0.npz --seed 0     # reproducible SYNTHETIC fixture
python -m dw014 validate --npz <cache.npz>                                   # contract check only (exit 3 on failure)
python -m dw014 run --npz <cache.npz> --out <new_dir> --threads 1 --seed 0 [--preset smoke|default] [--label ...]
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v                    # 25 tests, about 10 s
```

Every `Config` field is also a flag: `--a-steps`, `--corr-steps`, `--a-hidden`, `--corr-width`, `--corr-bottleneck`, `--n-boot`, `--oof-group`, `--shuffle-policy` and so on. `run` refuses to overwrite an existing output directory.

### Outputs (`<out>/`)
- `per_row_errors.csv`:
  - one row per input row with its metadata and `fold` (−1 = test);
  - the config seed, A fold seeds and corrector seed;
  - the shuffle donor id and whether it is valid;
  - `mse_<arm>_k<k>` and `mse_<arm>_mean`.
  - Corrector arms on training rows are NaN, because those predictions are in-sample and are not reported. A on training rows is its OOF prediction.
- `predictions.npz`: `pred_<arm>` [N, K, D] for every arm, plus `id`, `split` and `fold`.
- `summary_arms.csv`: phase × arm × segment, event-equal MSE, with row and event counts.
- `comparisons_bootstrap.csv`: phase × control × segment, giving `mean`, `ci_lo`, `ci_hi`, `n_events`, `n_rows`, `n_boot` and `primary`.
- `train_oof_A.csv`: A (OOF), last and cv on training rows.
- `config.json`:
  - the config and input sha256;
  - T / D / K / H;
  - versions;
  - per-fold training and OOF events;
  - init, final and scaler hashes;
  - loss traces;
  - shuffle modes.
- `report.md`.

## 4. Tests (`tests/test_dw014.py`, all on the synthetic fixture)

- **Contract:** loading without pickle (object arrays are rejected); missing or extra key; NaN or inf; float64 / bytes; T < 2; shape mismatch; duplicate id; bad phase or split; **event leak across splits**; **rig leak across splits**; no test rows.
- **Shuffle:** every donor has the same split and category and a different event; an unmatched group raises `ShuffleError`, and in `mark` mode it is flagged and excluded (n_events − 1).
- **Pipeline:**
  - every parameter tensor of every A fold and every corrector arm changes, i.e. real updates;
  - OOF folds are disjoint by event;
  - the arms have identical initial hashes, parameter counts and step counts;
  - corrector predictions exist only on test rows;
  - **replacing only the test `c` leaves every prediction of every arm byte-identical**, while the test errors do change;
  - **replacing every numeric input of the test rows leaves all scalers and trained weights byte-identical**;
  - renaming view and rig and shuffling phase changes no prediction;
  - bootstrap table structure, with the paired mean equal to the difference of event-equal means;
  - more than 2 threads is refused.
- **Mutation check of the leak tests** (run once, recorded in the delivery notes, not part of the suite): four planted test-row fits each made the leak tests fail, and the unmodified code passed:
  - the A scaler on all `a`;
  - the corrector `a` scaler on all rows;
  - the auxiliary scaler on all rows;
  - the residual scaler on test `c`.

## 5. Smoke run (`logs/smoke_cpu1_synthetic.log`, `smoke_out_synthetic/`)

Synthetic fixture, seed 0:
- N = 144: 8 rigs (2 held out for test), 48 events, 3 views each;
- T = 4, D = 12, K = 3, H = 16;
- 1 CPU thread, default preset: A takes 800 steps per fold and each arm 800 steps.

**SYNTHETIC SMOKE: code path check only.** The fixture is tiny and the correctors overfit it. No conclusion about MLLM features should be drawn from these tables.

## 6. Versions

Python 3.12.3, numpy 2.5.4, torch 2.14.1 (run on the CPU only; CUDA was hidden). Package `dw014` 1.0.0.

## 7. Gaps (what this pilot does not do)

- **Real cache not built.** Real features need the adapter: V-JEPA 2 / MLLM hidden states, GPU encoding and the segment layout. No real-data number exists yet.
- **`phase`** must come from the adapter. Locally there is no contact or event timestamp for the NVIDIA simulation (only per-body trajectories) or for WISA, so pre/near/post has to be derived, for example from motion onset in the physics trajectories (NV) or annotated (WISA). The derivation rule should be frozen before the real run.
- **`rig`:**
  - In the local NVIDIA set the only group above a run is the scene (9 scene setups × 300 runs). Holding out whole rigs then means holding out whole scene types, which are also the natural `category`. With rig = scene, `phys_shuf` donors stay inside the test scene, and the test split has only as many rigs as held-out scenes.
  - WISA has no rig field; its nearest grouping is the project's event / occasion map.
  - The adapter must choose these groupings and document them.
- **The `cv` time layout** assumes evenly spaced history windows; check it against the adapter's real windows.
- **Statistics:** a single seed and a single split. The bootstrap resamples events only; it does not cover the variance from training seeds. Use more seeds (`--seed`) for any real reading.
- No GPU path, no weight download, no training at scale (by design for this task).

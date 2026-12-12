# State following and object state: does the rendered video follow a given physical state? (literature check, 2025 – 8 Dec 2026)

Extends `../LPD DiT 相关工作调研/closest_prior_art.md` and `motion_conditioned_video_diffusion.md`; papers already described there (MotionCore, Physical Registry, Phantom, NewtonGen, VLIPP, ViMoLa, DeTAR, WHN, Envisioning the Future, ...) are only referenced, not re-described.

Verification legend
- **[F]** arXiv HTML full text opened through the fetch tool. The tool returns a machine summary and truncates pages at 100k characters, so appendix-level details can be missing and every number should be re-checked against the PDF before it is cited in a paper.
- **[A]** abstract / listing page only.
- **[S]** search-result snippet only.
- **[M]** from prior knowledge or from the earlier notes, not re-read in this session.

Reference measurement being checked (own result, simulator rigid bodies, instance masks as ground truth, "object found within 1 token = 32 px"): real video 1.00, VAE round trip 0.95, generation with TRUE state 0.27–0.35, predicted state 0.21–0.26, no state 0.18–0.20, static frame 0.15; translation-only objects follow (0.4–0.9 in billiards), appearance-changing objects 0.09 with or without the state.

---

## 1. The twelve unverified titles

All twelve exist. One has no arXiv entry that I could find ("Seeing the Unseen", NeurIPS 2026 poster page only). "PhysVideo" is the system name of arXiv 2612.03471, whose title is different.

| Name in the survey | Identity | Read |
|---|---|---|
| FORCE | "FORCE: Factorized Object Relations for Counterfactual Editing in Video World Models", arXiv 2611.00023 (page stamp 2 Oct 2026) | [F] |
| Particle Forcing | "Particle Forcing: Guiding Spatio-Temporal Layouts, Learning Physics-Aware Generation" (ParForce), arXiv 2611.37479, 27 Nov 2026 | [F] |
| MMPhysVideo | arXiv 2604.02817 (v1 3 Apr 2026; v2 Aug 2026, title changed to "...Through Joint RGB–Perception Modeling") | [F] |
| PhysOPSD | "PhysOPSD: Code as Privilege for Physically Plausible Video Generation", arXiv 2611.12411, 9 Nov 2026 | [F] |
| SPAR | "SPAR: Self-Referenced World-Model Rewards for Physical Alignment in Video Generation", arXiv 2611.31958, 24 Nov 2026 | [F] |
| PhysVideo / PhysSpec | "Simulate, Render, Measure: A Video Generation Agent That Measures Its Own Physics", arXiv 2612.03471, 2 Dec 2026 | [F] |
| PHANTOM | Same paper as "Phantom" arXiv 2604.08503 in the earlier notes; confirmed CVPR 2026 (proceedings pp. 11185–11194, title in capitals) | [S] for the venue, earlier notes for content |
| Seeing the Unseen | "Seeing the Unseen: Unified Visible–Invisible Motion for Physically Consistent Video Generation", NeurIPS 2026 poster 149881; no arXiv / OpenReview link found | [A] |
| PhysStream | arXiv 2609.17521 (15 Sep 2026); linked DOI 10.1145/3829340.3842176; secondary sources say SIGGRAPH Asia 2026 (venue not on the arXiv page) | [F] |
| PVBench | "PVBench: Quantifying Physical Plausibility in Video Generation with Object-Level Physical Measurements", arXiv 2610.26711, 19 Oct 2026 | [F] |
| StEvo-Bench | "Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models", arXiv 2603.13215, 13 Mar 2026 | [F] |
| World Models' Last Exam in Physics | arXiv 2610.08791, 6 Oct 2026 | [F] |

### 1.1 Per-paper mechanics

**FORCE (2611.00023) [F]**
- State: K = 5 slots (slot attention on frozen DINOv2-S/14); per-entity 2D position = centroid of the slot attention map; velocity from Farnebäck flow pooled under the slot; one 8-d latent per ordered object pair, computed from a 16-frame window (distance, squared distance, relative velocity along the pair direction) and held fixed during the rollout.
- Source: everything inferred from video; simulator state is used only as the reference answer at evaluation.
- Dynamics: linear head maps the pair latent to coefficients of a central force; fixed (not learned) integrator that mirrors the simulator.
- Video model: none in the loop. A conditional diffusion decoder renders frames for figures only ("no quantity reported in this paper passes through it").
- Data / evaluation: own 2D environment, four balls joined by two springs; score D_fixed = coverage × cosine between the model's edit-induced change and the simulator's. From video: 0.19 (remove) / 0.37 (change) / 0.20 (transfer) / 0.29 (introduce). From exact positions: 0.63 / 0.63 / 0.57 / 0.85.
- Relevant details: adding the TRUE start velocity raises the score by +0.127, the true position changes it by −0.028; estimated start velocity is off by about 65% of its magnitude; centroid error 3.80 px against a precision threshold of about 1.7 px. "Distance-only" pair selection beats the learned relation on three of four edits. Collisions are explicitly out of scope (persistent relations only).

**Particle Forcing / ParForce (2611.37479) [F]**
- State: (a) PSS, a "perspective particle state sequence": 3D points attached to the body (rigid: local coordinates; deformable: barycentric on the mesh), projected with the camera and drawn as small discs whose intensity encodes camera-space depth; back-facing and occluded points are kept (no visibility culling). (b) SDS, a surface-depth video on the same camera. Tested with 64–1024 points.
- Source: not predicted by the generator. An offline "constructor" (VLM action planning + SAM 2.1 + MoGe-1 geometry + MuJoCo contact dynamics) produces them; real training clips have depth but no particles (particle latent set to zero).
- Injection: both videos are VAE-encoded, concatenated on the feature dimension and fed to a ControlNet-style branch whose residuals are added at selected layers of a FROZEN backbone; LoRA (rank 128 on H3) in the control branch plus input / residual projections are trained. Backbones: MiniMax-H3 33B (main), Wan2.1 1.3B, Wan2.2 14B, CogVideoX 5B.
- Distillation (AP-DMD): the student starts from the H3 Turbo four-step LoRA and receives only first frame + text; the teacher is the frozen particle/depth-conditioned H3. The student never sees particles.
- Evaluation: Physics-IQ Verified 32.64 (H3 Turbo) → 40.00 (+7.36); VBench "Dynamic" falls 31.51 → 12.33 and "Imaging" 60.06 → 50.06 (not discussed by the authors). Teacher vs matched baselines on 150 paired cases (RAFT EPE, px): original H3 8.83 → 3.18; Wan2.1 (RealWonder 5.64) → 2.42. Control ablation on 30 cases: full 9.05 px, without particles 12.96, without surface depth 14.06.
- Not reported: oracle-vs-predicted states, any object-level position metric, rotation- or collision-specific numbers.

**MMPhysVideo (2604.02817) [F]**
- State: three pseudo-RGB videos — instance segmentation (SAM3), pointmap with (x, y, 1/z) in RGB, and 3D point tracks coloured by first-frame coordinates (VGGT / SpatialTrackerV2 cited).
- Injection: JOINT generation, not conditioning. Teacher with weight-shared parallel DiT branches and zero-initialised bidirectional control links; distilled by relational (token-similarity) distillation into a single-stream RGB-only student. Backbones Wan2.1-1.3B, CogVideoX-2B / 5B; frozen vs fine-tuned not stated clearly in the text I read.
- Evaluation: VLM-scored only (VideoPhy, PhyGenBench); CogVideoX-5B VideoPhy PC 32.3 → 44.2. Modality ablation (CogVideoX-2B, PC): segmentation 26.7, pointmap 29.7, point tracks 30.8, all three 32.3. No Physics-IQ, no trajectory measurement.

**PhysOPSD (2611.12411) [F]**
- Privileged information: a coding agent turns a reference video into an executable scene program (MuJoCo / Genesis / Blender); the simulation is rendered into two "drafts": dense (geometry, materials, lighting) and abstract (wireframes + centroid trajectories).
- Training: on-policy self-distillation. The student rolls out from text only; the teacher is an EMA copy conditioned on the drafts and gives the velocity target; two steps (dense → abstract → text). Paired scenes that differ in one physical parameter share the initial noise. LoRA on UniVideo 13B and OmniWeaving 8.3B. At inference the simulator and drafts are discarded.
- Evaluation: VideoPhy-2 63.1 → 67.3; PhyGround 64.9 → 66.5 / 68.3. The paper does not measure how closely the teacher's video follows the simulation. (Sample count is inconsistent in the paper: 3K in a table, 33K in the text.)

**SPAR (2611.31958) [F]**
- No explicit state. Inference-time best-of-3 selection with a reward from the frozen V-JEPA 2 ViT-g encoder + predictor (prediction error, self-referenced against static clips built from the candidate's own frames). Generator (MiniMax-H3) untouched. Physics-IQ Verified 44.47 vs WMReward 42.88. Not relevant to state following.

**PhysVideo / PhysSpec (2612.03471) [F] — the paper that names "render drift"**
- State: a JSON scene program (shapes, sizes, masses, initial states, restitution, friction, pendulum constraints, camera) simulated by PyBullet (3D rigid bodies).
- Injection: Blender renders a DEPTH VIDEO of the simulation; a FROZEN Wan2.2-Fun-A14B-Control renders RGB from it at full control strength. Only the planner LLM is fine-tuned.
- Measurement of the generated video: Grounding DINO + SAM 2.1 mask centroid and equivalent diameter per frame (known diameter is the ruler); a second, independent measurer uses CoTracker3. Quantities: free-fall acceleration, projectile apex/range and flight time, rebound ratio and interval, pendulum period, collision speed ratio. No position-error or rotation metric.
- Numbers: the measurer reads 98.8% of 340 held-out simulated clips within 5% of the truth; it reads 92.3% of depth-controlled renders of 300 curated programs within tolerance of their simulation (tolerance 10% relative). "It can still deviate from the depth video, which we call render drift"; "most measured videos that miss the targets come from a correct program whose render drifted" (figure values not readable). One controlled render of the planner's program passes 49.4% (test) / 49.7% (unseen); the full agent 86.3% with about 2.9 generator calls; text-to-video best-of-8 1.6%. Verified pass is 54.0 in a table and 55.7% in the text (not reconciled by the authors).
- Limits: rigid bodies only; no per-event-type drift rate, nothing on rotation or occlusion; the measurer both steers and scores the agent.

**PHANTOM (2604.08503)** — same paper as in the earlier notes (joint denoising of a V-JEPA2 latent with a frozen Wan2.2-TI2V-5B visual branch, dual cross-attention). Now confirmed as CVPR 2026.

**Seeing the Unseen (NeurIPS 2026) [A]** — two stages: a lightweight "Particle-based Graph Dynamics Simulator" predicts 3D motion trajectories; a "Visible–Invisible Motion Field" carries both motion visible in the input frame and motion that only emerges later from object dynamics; the trajectories guide a diffusion generator. State format, backbone, training and numbers are NOT on the poster page; I could not find a full text.

**PhysStream (2609.17521) [F]**
- State: three per-frame 3-channel maps, VAE-encoded: (i) velocity-increment map — a 3D Δv per kicked object painted on its FIRST-frame instance mask; (ii) positional map — per-pixel camera-frame 3D coordinates from Depth-Anything-3 run online on the last generated frames; (iii) object-tracking map — instance colours propagated by SAM2 on generated frames.
- Injection: channel concatenation with zero-initialised extra patch-embedding branches; Wan2.2-TI2V-5B, FULL fine-tuning in two stages (bidirectional, then causal autoregressive). 100k PyBullet + Blender tabletop clips.
- Evaluation with simulator ground-truth videos: CoTracker3 on 32 query points per dynamic object in both the generated and the GT video; Traj-ADE in px at 480×832; "failure" = point lost or more than 30 px from GT (called "deliberately strict").
- Limitation stated: "still struggles with extremely complex motion, particularly tumbling". No rotation / occlusion / struck-object analysis. See §2 for the baseline rows that received the true trajectory.

**PVBench (2610.26711) [F]** — measurement without ground truth. Per-dimension specialist models on generated videos: SAM 3, SpatialTracker V2, Depth Anything 3, VGGT-Ω, Any6D (3D pose, angular velocity); hand-set thresholds map quantities to 1–5 scores. 25 physical dimensions (displacement, velocity/acceleration, angular velocity, momentum, energy, permanence, ...). No simulator reference ("except for a few dimensions, lacks ground-truth references"), no trajectory-conditioned model, no validation of the measurements against known states (only human-rating correlation: ρ = 0.77 overall, 0.125 for object permanence).

**StEvo-Bench (2603.13215) [F]** — 225 tasks; the process is hidden mid-way (occluder, lights off, camera look-away). Scoring by VLM verifiers only (no object-level ground truth). State progress falls from 84.6% to 17.4% for Veo 3 / Sora 2 Pro when observation is interrupted; open models below 1% task success; camera-controlled models 0%. "State" here means the world keeps evolving while unobserved; no explicit-state generator is evaluated quantitatively except GEN3C (0%).

**World Models' Last Exam in Physics (2610.08791) [F]** — 40 controlled image+prompt tasks, 8 I2V models; task-specific extractors (CoTracker3, SAM 2, colour segmentation, flow, line fitting) and ratio-based residuals that cancel unknown scale; no reference videos and no simulator ground truth; validated on 480 synthetic 2D animations (97.5 average). Best overall 57.76 (Seedance 2.5), MiniMax H3 54.89; equal-mass collision task: 26.1 (H3), 25.4 (Seedance), 14.8 (Wan2.2-A14B). No trajectory-conditioned model.

---

## 2. Has anyone measured "true state in, video still does not follow" against simulator ground truth?

### Takeaway
Yes, but only as baseline rows or as a side remark, never as the headline and never in the form of my ladder. Four papers condition generators on simulator-true trajectories / control and score the generated video against simulator ground truth at object level (SCENARIO, PhysStream, TrajectoryMover, KineMask); a fifth names the phenomenon ("render drift", PhysVideo). None splits the result by translation-only vs appearance-changing objects, none reports a VAE round-trip ceiling in the same metric, and none uses a frozen backbone with a centre-displacement state.

### Cited findings — simulator ground truth, true control given

- **SCENARIO (arXiv 2611.39719, 29 Nov 2026) [F], Table S6** — closest precedent. PyBullet + Blender scenes with 1–3 dynamic objects. SAM 2 propagates first-frame instance masks through each generated video; mask centres are compared with centres of simulator-rendered masks (tracker error on GT videos: 95th percentile ≤ 0.72 px). Average centre distance, base videos in which the tracker keeps every object: SCENARIO 2.4 px; VACE with simulated depth maps 8.2; VACE with 16 point trajectories per object 11.1; Wan-Move (object trajectories + background anchors) 29.5; FlashMotion (boxes of the simulated objects) 51.3; Diffusion-as-Shader (tracking video from simulated points) 78.3; PhysGen 83.3; Wan2.2-TI2V-5B without control 122.1. All baselines received simulator-true control. Caveats: survivors only (videos where an object is lost are excluded), no per-object or per-motion-type breakdown, frame resolution not captured in my read. — [arXiv HTML](https://arxiv.org/html/2611.39719)
- **PhysStream (2609.17521) [F], Table 2 (multi-object test set, 64 videos, 480×832)** — footnote: "Tora and FlashMotion do not support interactive control; we strengthen their setting by providing the ground-truth center-of-mass trajectory as control input." With the true centre-of-mass trajectory: Tora Traj-ADE 66.79 px, 72.0% of points lost or > 30 px off; FlashMotion 45.67 px, 44.3%. PhysStream itself (full fine-tune, velocity-increment control rather than a trajectory) 40.24 px, 43.2%. So even the best system leaves about 43% of tracked points more than 30 px from the simulator at 480p. Whether the baselines were fine-tuned on the dataset is not stated in what I read; the authors give no explanation for the baseline error. — [arXiv HTML](https://arxiv.org/html/2609.17521v2)
- **TrajectoryMover (2603.29092) [F]** — PyBullet + Blender pairs; IoU_traj = box IoU between SAM3 masks in the generated video and GT target masks. ATI 0.18, DaS 0.16, VACE 0.16 (baselines given trajectories), own model 0.27; the authors write that precise path following remains hard. — [arXiv HTML](https://arxiv.org/html/2603.29092v2)
- **KineMask (2510.02284, ECCV 2026 per the poster listing) [F]** — frozen CogVideoX-5B + ControlNet on the first 8 layers; Blender cubes and cylinders; IoU of SAM2 masks against GT masks. First-frame velocity mask only: 0.355–0.367; no control: 0.05–0.19; **full per-frame masks at test time ("upper bound"): 0.684**. Objects set in motion by a collision are deliberately left blank in the control. — [arXiv HTML](https://arxiv.org/html/2510.02284v2)
- **PhysVideo (2612.03471) [F]** — see §1.1: frozen depth-controlled generator; 92.3% of renders of curated programs stay within 10% on the measured physical quantities; drift named and repaired by re-rendering; no positional number.
- **ParForce (2611.37479) [F]** — frozen H3 + control-branch LoRA with true particles + depth: RAFT EPE 3.18 px vs 8.83 unconditioned. Flow-level only.
- **"Video Models as Native 4D Renderers" (DAR, 2608.00094) [F]** — off-the-shelf Wan2.2-Depth given ORACLE ground-truth depth reaches 21.68 dB PSNR against Blender frames; their 9-channel G-buffer adapter 23.22 (LoRA) / 25.36 (full fine-tune). Pixel metrics only; tracking IoU explicitly deferred. — [arXiv HTML](https://arxiv.org/html/2608.00094v2)
- **VidPhysOracle (2612.11319, 7 Dec 2026) [F]** — depth-conditioned appearance translation (Cosmos-Transfer2.5) scored against its simulation source: IoU 0.94–0.95 on easy scenarios, 0.48 for the rigid body in a water tank. LoRA fine-tuning of Wan2.2-5B on oracle futures moves centroid distance / H from 0.097 to 0.0058 on a held-out soft-body scenario. Benchmark models themselves get only image + prompt. — [arXiv HTML](https://arxiv.org/html/2612.11319)
- **IMPACT (2611.01372) [F]** — frozen LTX-Video + pretrained Motion-Track IC-LoRA fed the projected SPHERE CENTRE only. "Sparse trajectory conditioning alone cannot fully enforce physical consistency" (human overall score 2.38 vs 3.61 with dense latent-guidance energies); "it does not guarantee exact agreement between the generated video and the underlying physical trajectory"; rotation "remains under-constrained". Evidence is human / VLM ratings; no positional measurement of the generated video; the only "oracle" row concerns the state predictor's initial state. — [arXiv HTML](https://arxiv.org/html/2611.01372)
- **MotionCore (2611.08904 v1) [F, re-read for this question]** — the adapter is trained on ground-truth states, but there is NO evaluation row that renders from ground-truth states and compares the video with them; the 20 native-VACE fallbacks are not explained.
- Already in the notes: ViMoLa's oracle-vs-predicted-vs-none ladder (direction accuracy 0.531 / 0.442 / 0.287; real video, non-spatial tokens) and FORCE's exact-position vs from-video gap (state space only) are the nearest ladders in form.

### Cited findings — what trajectory-controlled models report (real video, pseudo ground truth)

| Paper | Following metric | Tracker / ground truth | Reported values | Read |
|---|---|---|---|---|
| Wan-Move (2512.08765) | EPE, px, 480×832 | GT tracks = CoTracker on real MoveBench videos; tracker on generated video not named | 2.6 (Tora 3.3, MagicMotion 3.2, LeviTor 3.4, ImageConductor 15.6); 0 tracks 12.4, 1 track 2.6, 16 → 2.2, 512 → 1.5, 1024 → 1.1; large-motion subset 3.0 | [F] |
| Motion Prompting (2412.02700) | EPE, px | BootsTAP tracks of DAVIS val as condition; tracker on output not named | N=1: 14.6, N=16: 8.3, N=64: 4.1, N=2048: 3.9; DragAnything 9.1 at N=1, 12.5 at N=2048; sparse-only training fails (26.7–30.7) | [F] |
| Tora (2407.21705) | TrajError (mean L1) | GT = centre of annotated object masks; extraction from generated video not described | 7.23 / 8.45 / 11.72 at 16 / 64 / 128 frames; MotionCtrl 9.42 / 16.46 / 38.39 | [F] |
| MagicMotion (2503.16421) | Mask IoU, Box IoU | SAM2 prompted with GT first-frame mask on the generated video | mask control 91.6 / 87.8%; box control 76.6 / 81.5%; Tora 59.0 / 64.0; DragAnything 66.3 / 70.9; LeviTor 40.0 / 46.4; box IoU falls to 0.765 with more than 5 objects | [F] |
| FlashMotion (2603.12146, CVPR 2026) | Mask / Box IoU (as MagicMotion) | — | 69.2 / 75.4 (ControlNet adapter), MagicMotion 68.1 / 73.7, Tora 48.2 / 53.7 on FlashBench | [F] |
| ATI (2505.22944) | Acc at 1% / 5% of image diagonal, appearance rate | TAP-Net on generated video; hand-drawn trajectories | 59.0 / 36.0 / 67.9 (Seaweed-7B; column order unclear in my read — the 36.0 must be the 1% threshold) | [F] |
| TrajLoc (2607.00861) | EPE | "following Wan-Move" | MOVi-Extended 0.57 vs Wan-Move 2.18, Tora 1.50; Pool (2–3 balls) 0.08 vs 0.29; DAVIS 2.31 vs 4.96 | [F] |
| FlexTraj (2510.08527, CVPR 2026) | TrajError (normalised) | tracker not named | dense 0.017 vs DaS 0.029; sparse (10 points) 0.025 vs Tora 0.058; ControlNet-style injection 0.131 vs LoRA sequence-concat 0.024 | [F] |
| 3DTrajMaster (2412.07759) | TransErr (m), RotErr | GVHMR human pose on generated video, HUMANS only | 0.398 m / 0.277; Tora 1.848 / 1.471; rigid-object rotation not evaluated | [F] |
| ObjCtrl-2.5D (2412.07721) | ObjMC | SpatialTracker | 91.4 (DAVIS) vs DragNUWA 37.6, DragAnything 46.1 | [F] |
| PoseTraj (2503.16068) | ObjMC | — | 29.9 (DAVIS) vs DragAnything 47.0 | [F] |
| SceneDesigner++ (2611.34461) | Trans / Size / Rot error | SAM 3D pose re-estimation | 0.08 / 0.27 / 0.29; 2D-box control 0.42 / 0.78 / 1.92 | [F] |
| 4Director (2610.02160) | IG-IoU, rotation error | mask IoU gated by a VLM judge | 60.4, 3.65°; LoRA variant 57.3 | [F] |
| DaS (2501.03847) | camera Rot/Trans error only; object manipulation qualitative | — | — | [F] |
| MotionCtrl, LeviTor, TrajectoryCrafter | ObjMC (MotionCtrl); camera-trajectory metrics (TrajectoryCrafter) | — | not re-read | [M] |

### Cited findings — measurement-based benchmarks (no control input)

- **PisaBench [M + S]**: falling objects; SAM 2 masks; trajectory L2, Chamfer distance, IoU against real (and simulated) reference videos; RigidBench states it adapted its mask metrics from PISA. — [arXiv 2503.09595](https://arxiv.org/abs/2503.09595)
- **Physics-IQ [M]**: motion-mask spatial IoU, spatio-temporal IoU, weighted spatial IoU and MSE against real continuations, normalised by the agreement between two real takes.
- **RigidBench (2608.15555) [F]**: Bullet + Cycles reference rollouts; SAM 2 + CoTracker3 (20 points per mask) + Video Depth Anything; IoU, centroid L2, Chamfer, ATE, ATE-3D; eight I2V models, none control-conditioned; SSIM and 3D error anti-correlate across models (r = −0.89). — [arXiv HTML](https://arxiv.org/html/2608.15555)
- **TrajPhysBench (2612.06538, 3 Dec 2026) [F]**: instrument only, no generator scores. Validation on rendered GT: median position error 0.93% of motion extent; **the second body of a two-body collision — at rest until struck — is lost in 58% of collision clips, the first body in 0 of 126**. — [arXiv HTML](https://arxiv.org/html/2612.06538)
- **VidPhysOracle (2612.11319) [F]**: 960 simulated scenes; IoU, centroid distance / H, Chamfer, boundary metrics, CoTracker3 surface points (kept because silhouettes miss rotation); falling objects hardest rigid scenario (mean 32.7).
- **PhysResponse (2611.24419) [F]**: SAM 3.1 tracks + simulator replay to recover the effective gravity / friction / speed of a generated video; GT videos give 1–4% parameter error, the best model 53–74%.
- **Motion Without State (2610.05135) [F]**: tracker vs a 64-member simulator ensemble; exact three-contact sequences occur in 0% of open-weight videos; conclusion that a propagating physical state is "largely absent".
- **The Latent Clock (2611.39271) [F]**: ball tracked by profile fitting against MuJoCo records; **up to 58.3% of collisions already fail through existing video tokenizers** (reconstruction alone), 64% of failed collisions have a wrong post-collision speed. This is the only tokenizer round-trip physics number I found.
- PVBench, World Models' Last Exam, StEvo-Bench: see §1.1 (no ground-truth trajectories; VLM or law-consistency scoring).

### Inferences
- On real-video benchmarks, controllers report errors of a few pixels (Wan-Move 1–3 px, FlexTraj, TrajLoc). On SIMULATOR scenes with object-level control the same family is at 30–80 px (SCENARIO S6) or 44–72% of points beyond 30 px (PhysStream). My 0.27–0.35 hit rate at 32 px with the true state is in the same regime as Tora given the true centre of mass in PhysStream (28% of points within 30 px), although the metrics are not identical (point tracks vs "object found").
- The real-video numbers are not comparable to mine: the conditioning tracks are extracted from a real video of the same distribution, are usually dense, and the backbone is fully fine-tuned on millions of clips.
- Nobody reports a metric ceiling chain (real video → VAE round trip → oracle state → predicted state → no state → static frame). Pieces exist separately: tracker error on GT video (SCENARIO, PhysVideo, PhysResponse, TrajPhysBench), tokenizer loss (Latent Clock), oracle vs none (several), predicted vs oracle (ViMoLa).

### Gaps
- SCENARIO Table S6 was read through a summary of the appendix; resolution and the survivor fraction per method were not captured.
- PhysStream's baseline protocol (zero-shot or fine-tuned Tora / FlashMotion) is not stated in the text I read.
- I did not find the "render drift" rate per event type in PhysVideo (figure-only).
- MotionCtrl, LeviTor, TrajectoryCrafter were not re-opened.

---

## 3. What state do the strongest controllable methods give the renderer, and does it work with a frozen backbone?

### Takeaway
Methods that handle rotation, scale and occlusion feed a DENSE, image-aligned, depth-aware signal with persistent surface identity (surface-point track maps with inverse depth, rendered depth / G-buffers of the simulated geometry, coloured 3D tracking videos), not a per-object centre. Several of them keep the backbone frozen and train only a control branch / LoRA. No paper ablates exactly "2D centre vs full pose vs dense points" on rigid-body simulator data with a frozen backbone; the nearest controlled ablations are 4Director, SceneDesigner++, Wan-Move and Motion Prompting.

### Cited findings

| Method | State given to the renderer | Backbone status | Evidence on rotation / occlusion / following | Read |
|---|---|---|---|---|
| SCENARIO (2611.39719) | Persistent 3D SURFACE points per rigid object → image-aligned track maps (identity code, inverse depth, occupancy) + "interaction maps" (per-point features from attention over neighbouring environment / object points, mass, friction, restitution) | Wan2.2-TI2V-5B weights fixed; zero-initialised heads before each DiT block + LoRA on cross-attention | 2.4 px centre distance vs simulator; ablation of sweep score: tracks only 0.763, + local relations 0.785, + physical parameters 0.802, both 0.851; failure: touching balls share a few latent tokens and swap appearance | [F] |
| ParForce (2611.37479) | Depth-shaded perspective particles (occluded / back-facing kept) + surface-depth video | FROZEN MiniMax-H3 33B (also Wan, CogVideoX); ControlNet branch with LoRA | EPE 3.2 px vs 8.8; both signals needed (9.05 vs 12.96 / 14.06) | [F] |
| PhysVideo (2612.03471) | Blender depth video of the simulation | FROZEN off-the-shelf Wan2.2-Fun-A14B-Control, no training | 92.3% within tolerance; drift remains | [F] |
| 4Director (2610.02160) | Depth video rendered from a complete canonical mesh per object + one SE(3) transform per frame (carries viewpoint, rigid motion, occlusion) | Wan2.1-VACE-14B DiT untouched; context branch 3.05B trainable, or rank-16 LoRA on the context blocks (15.3M) | IG-IoU 60.4 (LoRA 57.3). **Control ablation: 2D box 48.5 / rot. err 9.61°; 3D box 50.3 / 5.00°; mesh without rotation 53.0 / 4.84°; full rigid geometry 60.4 / 3.65°**; recognition rate unchanged (91.9–95.0), so the loss is placement | [F] |
| DAR (2608.00094) | 9-channel G-buffer from the animated mesh: persistent surface tracking id + world position + normal (+ camera rays) | Wan2.2-Fun-5B; frozen + rank-256 LoRA + small adapter, or full fine-tune | PSNR: depth only 20.93, tracking only 19.36, tracking + depth 20.94, full 23.22 (LoRA), 25.36 (full FT); binary mask instead of tracking −1.60 dB | [F] |
| Diffusion as Shader (2501.03847) | Coloured 3D tracking video (4,900 points, colour = first-frame coordinates) | CogVideoX frozen; trainable copy of 18 of 42 blocks | depth-map control PSNR 18.08 / FVD 645 vs tracking 19.27 / 551; fails when the tracking video does not match the image; on SCENARIO-Bench it is at 78 px | [F] |
| FlexTraj (2510.08527) | Point clouds with segmentation id + trajectory id + colour, rendered as two condition videos | CogVideoX-5B frozen; rank-128 LoRA applied only to condition tokens (sequence concatenation) | without trajectory id 0.029, without segmentation id 0.040, full 0.024; "large rotations are difficult for the base generator" | [F] |
| WorldLifter (2612.00969, 1 Dec 2026) | Simulator 6-DoF trajectories → rendered geometry sequence + "3D anchor" (first-frame pixels warped to simulated positions) + entity tokens (cached first-frame latent patches, visibility, local position, normal, id) that move with the entity's SE(3) pose inside self-attention | Wan2.2-5B, training status not stated in the part read | Billiards with rigid-body-simulation GT: trajectory accuracy (error < 15 cm) 54.2% vs RealWonder 34.5%; collision timing within 100 ms 62.7% vs 46.6%; removing the entity memory −8.5% PSNR | [F, appendix C truncated] |
| MotionCore (2611.08904) | v1: instance-coloured projected occupancy video + features splatted at projected centres; v3 (per earlier notes): rendered depth video | VACE control branch LoRA, backbone frozen | no control-representation ablation; no oracle-render row | [F] / notes |
| 3DTrajMaster (2412.07759) | Per-entity 6-DoF pose sequence as tokens, fused by gated self-attention | base T2V frozen; LoRA "domain adaptor" + injector trained on 54k Unreal clips | cross-attention fusion worse than gated self-attention (0.453 vs 0.398 m); at most about 3 entities; pose accuracy measured on humans only | [F] |
| SceneDesigner++ (2611.34461) | CNOCS map (normalised object coordinates of an oriented cuboid) + pose-dependent rotary embedding | Wan-T2V-1.3B, trained (regime not stated) | **2D box: rot. err 1.92; 3D box: 1.45; CNOCS: 0.35; + pose RoPE: 0.29** | [F] |
| PhysStream (2609.17521) | Velocity-increment map on the first-frame mask + online positional map + tracking map | FULL fine-tuning | tumbling fails; positional map helps objects moving in depth (top-10%: 25.4 → 21.5 px); tracking map needed once the object is far from its first-frame mask | [F] |
| Wan-Move (2512.08765), ATI (2505.22944) | 2D point tracks; first-frame latent features copied along the tracks | FULL fine-tuning of Wan-I2V-14B (ATI: 50k iterations, 64 GPUs) | 1 track 2.6 px → 1024 tracks 1.1 px; 3D rotation shown only by supplying depth-projected dense tracks; long occlusion loses control | [F] |
| Motion Prompting (2412.02700) | Dense 2D tracks with visibility flags | ControlNet-style trainable encoder copy on Lumiere | "single tracks cannot express" rotation; N=1 14.6 px vs N=2048 3.9 px | [F] |
| MagicMotion (2503.16421) | masks → boxes → sparse boxes | trainable copy of ALL DiT blocks (ControlNet) | mask control 91.6% IoU vs box 76.6% | [F] |
| KineMask (2510.02284) | per-frame velocity masks (first frame only at inference) | CogVideoX-5B frozen; ControlNet on 8 layers | per-frame masks 0.684 IoU vs first-frame 0.36 | [F] |
| TrajLoc (2607.00861) | object token whose cross-attention column is replaced by a Gaussian heat-map (σ = 30 px) at the object's target location; depth in the token | rank-64 LoRA | EPE on Pool 0.08 vs Wan-Move 0.29; baselines lose identity at occlusions / crossings | [F] |
| IMPACT (2611.01372) | projected sphere CENTRE only | frozen LTX + pretrained IC-LoRA | insufficient without latent guidance; rotation unconstrained | [F] |
| PoseTraj (2503.16068) | 2D trajectory; 3D boxes as intermediate training target | SVD + trajectory ControlNet | "inherently ill-posed to infer potential rotations from 2D trajectories"; box stage lowers synthetic ObjMC 0.266 → 0.196 | [F] |
| MMPhysVideo (2604.02817) | (joint generation) segmentation / pointmap / 3D tracks | — | tracks > pointmap > segmentation for physical commonsense | [F] |

### Inferences
- Frozen backbone + light adapter is NOT the limiting factor in the published evidence: SCENARIO (frozen Wan2.2-5B, zero-init heads + cross-attention LoRA) reaches 2.4 px, ParForce and PhysVideo use frozen H3 / Wan control models, 4Director's 15M-parameter LoRA variant loses only 3 IG-IoU points, FlexTraj and DAR work with LoRA. What these have in common is a dense, depth-aware, surface-attached signal.
- Centre-only or box-only control on a frozen or adapter-tuned model is repeatedly reported as weak: IMPACT (centre track), SCENARIO S6 (boxes 51 px vs 16 tracks per object 11 px vs depth 8 px, cross-method), 4Director and SceneDesigner++ (2D box worst), Motion Prompting / Wan-Move (one track several times worse than dense).
- Works that fully fine-tune (Wan-Move, ATI, PhysStream, Motion Prompting-style) are the ones using sparse 2D signals; they buy following with training scale rather than with a richer state.

### Gaps
- No controlled ablation "object centre vs 6-DoF pose vs dense surface points" with everything else fixed on rigid-body simulator data was found. The 4Director ablation is on real monocular video with a VLM-gated IoU; SceneDesigner++ is text-to-video.
- WorldLifter's training regime and SCENARIO's parameter count for the trainable heads were not in the text I could read.

---

## 4. Object-centric dynamics with interaction, coupled to video diffusion (2026)

### Takeaway
I found no 2026 paper that couples an object-level state predictor to a video diffusion renderer AND shows, by ablation, that attention / message passing between objects is what makes collisions work. The evidence is indirect: renderer-side interaction features help modestly (SCENARIO), independent-object models admit they cannot do collisions (NewtonGen), and several works find the bottleneck in perception / state accuracy rather than in the relational model (FORCE, "Better Slots, Better Worlds"). Objects that are static in the context and get hit later are evaluated only qualitatively (InterDyn) or appear as a measurement / generation failure note (TrajPhysBench, PhysResponse).

### Cited findings
- **FORCE (2611.00023) [F]**: pairwise latents + central forces; true velocity matters (+0.127), true position does not (−0.028); with exact positions the same architecture reaches 0.57–0.85 vs 0.19–0.37 from video; no "without pair latent" ablation, and a distance-only heuristic matches or beats the learned relation; collisions out of scope; no video model in the loop.
- **SCENARIO (2611.39719) [F]**: per-surface-point "local relation" features from attention over neighbouring environment and object points; adding them lifts the sweep score 0.763 → 0.785 (physical parameters alone 0.802; both 0.851). Dynamics come from PyBullet, so this is interaction information for the RENDERER, not a learned predictor.
- **KineMask (2510.02284) [F]**: training on the "Interactions" set vs the collision-free "Simple Motion" set: IoU 0.355 vs 0.334, FVD 250.7 vs 301.1; Simple-Motion-only training gives hallucinations instead of collisions. Objects moved by a collision carry no control; evaluated only through the aggregate mask IoU.
- **InterDyn (2412.11785, CVPR 2025) [F]**: frozen SVD + ControlNet branch; CLEVRER; control = mask sequence of ENTERING objects only; objects already present are stationary and uncontrolled, and must be moved by the generator. Evaluation of those objects is qualitative only (force-propagation chain, counterfactual removal); struggles with non-translational interactions.
- **TrajPhysBench (2612.06538) [F]**: the struck, initially resting body is lost by the tracking / grouping pipeline in 58% of GT collision clips — a warning for any evaluation of such objects.
- **PhysResponse (2611.24419) [F]**: in simulation only the faster book tips the can; a generator leaves the can on the table at both speeds; causal order correct in 1–28% of pairs for nine models, 54% for MiniMax-H3.
- **Seeing the Unseen (NeurIPS 2026) [A]**: particle graph simulator + a motion field that includes motion "that emerges later from object dynamics" — by its abstract the closest 2026 work to "GNS-style predictor → video diffusion, including not-yet-moving objects"; no details or numbers available.
- **WorldLifter (2612.00969) [F]**: billiards benchmark with simulator ground truth (trajectory and collision-timing accuracy), but dynamics come from MuJoCo and there is no interaction ablation.
- **Inertial Video World Models (2611.22314) [F]**: 16 persistent Lagrangian carriers with (translation, rotation, log-scale) coordinates and a persistent velocity updated by action- and contact-conditioned increments; trained end-to-end with its own predictor (not a pretrained diffusion renderer); coordinates are "learned representational variables"; no test that decoded motion follows a given carrier trajectory.
- **Better Slots, Better Worlds (2608.12078) [F]**: planning success of slot world models tracks slot quality (r = 0.96 with FG-ARI); frozen pretrained features give the robustness; inter-slot interaction is not analysed.
- **The Latent Clock (2611.39271) [F]**: collision failure is partly a tokenizer / frame-timing problem (non-uniform frame times + rebound loss: failure 28.1% → 4.8%).
- From the earlier notes [M]: MotionCore (explicit impulse contact operator; pilot ablation with near-identical errors across dynamics processors), NewtonGen (objects independent; "less effective for ... collisions"), Envisioning the Future (billiards planning 78% vs simulator oracle 84% vs 8–16% for video diffusion), WHN, OCVP / SlotFormer / RPIN / Interaction Networks (classic relational predictors; interaction ablations there are pre-2025 and were not re-read).

### Gaps
- No full text for "Seeing the Unseen".
- The classic interaction ablations (Interaction Networks, RPIN, OCVP) were not re-opened; I did not find a 2025–2026 paper repeating them with a video-diffusion renderer attached.
- No paper found reports a metric restricted to objects that are static in the conditioning frames and move only after contact, for a state-conditioned generator.

---

## 5. What is still open

Conservative reading; "no precedent found" means not found in these searches (late-Nov / Dec 2026 arXiv coverage by search engines is thin, and five relevant papers appeared between 27 Nov and 7 Dec 2026).

### Has a direct precedent
1. **"Give the generator the simulator-true trajectory, measure object position in the generated video against simulator ground truth, and it is still far off."** SCENARIO Table S6 (centre distance of SAM 2 masks vs simulator: Wan-Move 29.5 px, FlashMotion 51.3, DaS 78.3, VACE 8–11); PhysStream Table 2 (Tora / FlashMotion with the true centre-of-mass trajectory: 46–67 px, 44–72% of points beyond 30 px); TrajectoryMover (IoU 0.16–0.27); KineMask (IoU 0.684 with per-frame oracle masks). These are baseline rows, not framed as a finding.
2. **Naming the gap and treating it as a separate error source from the simulation.** PhysVideo ("render drift"; most failures come from a correct program whose render drifted). IMPACT states the same limitation in words.
3. **A centre / box is not enough for rotation; dense geometry is needed.** PoseTraj (ill-posed), 4Director ablation (2D box → 3D box → mesh without rotation → full), SceneDesigner++ (2D box → 3D box → CNOCS), Motion Prompting and Wan-Move (one track vs dense), IMPACT and PhysStream (rotation / tumbling listed as limitations).
4. **Predicted state is worse than oracle state, which is better than no state.** ViMoLa (0.442 / 0.531 / 0.287, direction accuracy on real video), FORCE (state space), KineMask (first-frame vs per-frame control).
5. **Perception / state accuracy, not the relational model, is the bottleneck; velocity is the missing quantity.** FORCE (true velocity +0.127 vs true position −0.028); Better Slots, Better Worlds; WHN and Envisioning the Future (trajectory space beats pixel space).
6. **A frozen backbone with a light adapter can follow a state closely** — if the state is dense and depth-aware: SCENARIO (2.4 px), ParForce (frozen H3), PhysVideo, 4Director-LoRA, FlexTraj, DAR-LoRA. This is a precedent AGAINST reading my 0.27–0.35 as a limit of frozen backbones.
7. **Tokenizer round trip loses physical events.** The Latent Clock (up to 58.3% of collisions fail through existing tokenizers) — a stronger loss than my 0.95 round-trip figure, on a different metric.
8. **Internal physical information that the output does not express.** "The Invisible Hand of Physics: When Video Diffusion Models Know More Than They Show" (2606.05328) and "Seeking Physics in Diffusion Noise" (2603.14294) for pretrained models [S in this session, covered in the probing notes]; VideoJAM's inner guidance [M] exists because a jointly predicted motion is otherwise not exploited.

### No precedent found
1. **The full ladder in one object-level metric on simulator data**: real video 1.00 → VAE round trip 0.95 → true state 0.27–0.35 → predicted state 0.21–0.26 → no state 0.18–0.20 → static frame 0.15. Each rung exists somewhere, never together, and never as "fraction of moving objects found within one token".
2. **The split by motion type**: translation-only objects follow the true state (0.4–0.9), objects whose appearance changes (rotation, scale, occlusion) are found 0.09 of the time with OR without the state. Papers say rotation is hard; none quantifies that the state contributes nothing for those objects. PhysStream, SCENARIO, RigidBench, VidPhysOracle and TrajPhysBench all lack a rotation / occlusion breakdown.
3. **A quantified negative result for a per-object 2D centre-displacement state on a frozen DiT with adapters / LoRA.** IMPACT is the nearest (centre track on frozen LTX judged insufficient by human scores), with no positional measurement.
4. **"A state head inside the DiT is read out correctly, but the video does not use it"** measured with simulator ground truth. The pretrained-model analogues above are about plausibility probes, not about an added, trained state head; "Does Physics Live in the Activations?" (2610.03154, earlier notes) even reports that probe directions steer generation, which is the opposite direction of evidence and should be discussed.
5. **"The DiT's features add nothing on top of positions + observed velocities + attention between objects" for the state predictor.** MotionForesight and DreamTraj (earlier notes) use DiT features for forecasting but have no kinematics-only baseline; FORCE supports the velocity part only.
6. **An interaction ablation (with vs without attention between objects) for a learned state predictor that feeds a video diffusion renderer, scored on collisions**, and any metric restricted to **objects static in the context that are hit later**. InterDyn is qualitative; TrajPhysBench shows that such objects are also the hardest to measure.

### Practical consequences for the next step (inference, not a literature fact)
- The published systems that close the gap change the STATE GIVEN TO THE RENDERER, not the backbone: surface-attached points with inverse depth and identity (SCENARIO), particles including occluded ones + surface depth (ParForce, same H3 backbone), or a rendered depth / G-buffer of the posed geometry (PhysVideo, 4Director, DAR). A per-object pose (rotation, scale) or a handful of surface points per object rendered into an image-aligned map is the smallest change consistent with that evidence.
- SCENARIO is the paper to read in full before the next experiment: frozen Wan2.2-5B, zero-init heads, LoRA only on cross-attention, simulator data, object-centre metric against simulator masks, and a baseline table that already contains the "true trajectory, existing controller" rows.
- A reviewer can cite SCENARIO S6 and PhysStream Table 2 against a claim that the oracle-state gap is new; the defensible new parts are the ladder, the motion-type split and the two negative results (in-DiT state head unused; DiT features redundant for the predictor).

---

## Source list (all opened in this session unless marked)

- FORCE — https://arxiv.org/html/2611.00023
- Particle Forcing — https://arxiv.org/html/2611.37479
- MMPhysVideo — https://arxiv.org/html/2604.02817
- PhysOPSD — https://arxiv.org/html/2611.12411
- SPAR — https://arxiv.org/html/2611.31958
- PhysVideo / PhysSpec — https://arxiv.org/html/2612.03471
- PHANTOM (CVPR 2026 page, snippet) — https://openaccess.thecvf.com/content/CVPR2026/html/Shen_PHANTOM_Physics-Infused_Video_Generation_via_Joint_Modeling_of_Visual_and_CVPR_2026_paper.html
- Seeing the Unseen — https://neurips.cc/virtual/2026/poster/149881
- PhysStream — https://arxiv.org/html/2609.17521v2
- PVBench — https://arxiv.org/html/2610.26711
- StEvo-Bench — https://arxiv.org/html/2603.13215
- World Models' Last Exam in Physics — https://arxiv.org/html/2610.08791
- SCENARIO — https://arxiv.org/html/2611.39719
- TrajectoryMover — https://arxiv.org/html/2603.29092v2
- KineMask — https://arxiv.org/html/2510.02284v2
- IMPACT — https://arxiv.org/html/2611.01372
- MotionCore — https://arxiv.org/html/2611.08904v1
- 4Director — https://arxiv.org/html/2610.02160v1
- Video Models as Native 4D Renderers (DAR) — https://arxiv.org/html/2608.00094v2
- WorldLifter — https://arxiv.org/html/2612.00969v1
- SceneDesigner++ — https://arxiv.org/html/2611.34461
- TrajLoc — https://arxiv.org/html/2607.00861v1
- PoseTraj — https://arxiv.org/html/2503.16068
- Wan-Move — https://arxiv.org/html/2512.08765v1
- Motion Prompting — https://arxiv.org/html/2412.02700
- Tora — https://arxiv.org/html/2407.21705
- ATI — https://arxiv.org/html/2505.22944
- MagicMotion — https://arxiv.org/html/2503.16421
- FlashMotion — https://arxiv.org/html/2603.12146
- FlexTraj — https://arxiv.org/html/2510.08527
- 3DTrajMaster — https://arxiv.org/html/2412.07759
- ObjCtrl-2.5D — https://arxiv.org/html/2412.07721
- Diffusion as Shader — https://arxiv.org/html/2501.03847
- InterDyn — https://arxiv.org/html/2412.11785v3
- RigidBench — https://arxiv.org/html/2608.15555
- TrajPhysBench — https://arxiv.org/html/2612.06538
- VidPhysOracle — https://arxiv.org/html/2612.11319
- PhysResponse — https://arxiv.org/html/2611.24419
- Motion Without State — https://arxiv.org/html/2610.05135
- The Latent Clock — https://arxiv.org/html/2611.39271
- Physical Laws without Physics Loss? (forced response; LoRA-adapted I2V models follow an edited excitation in 53–63 of 63 branches, not object-state conditioning) — https://arxiv.org/html/2611.25626
- Inertial Video World Models — https://arxiv.org/html/2611.22314
- Better Slots, Better Worlds — https://arxiv.org/html/2608.12078
- PISA (snippet + memory) — https://arxiv.org/abs/2503.09595
- The Invisible Hand of Physics (snippet) — https://arxiv.org/abs/2606.05328
- Seen only as search snippets, not opened: Video Models as Generative Renderers survey (arXiv 2612.02428), TrackTok (2610.33857), ActTrail (2611.40621, in earlier notes), UniCaMo (2611.00810), Learning a Particle Dynamics Model with Real-world Videos (2605.23845), PSC-Gen (2611.28756).

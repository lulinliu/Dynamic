# Verification of MotionCore (arXiv 2611.08904) and Physical Registry (arXiv 2610.16365), plus Phantom and PhysVideoGenerator

Provenance legend used throughout:
- **[RAW]** = I read the sentence / table row myself in the arXiv LaTeXML HTML full text (fetched as plain text, math rendered from the `alttext` attribute). Quotes are verbatim, including the authors' typos.
- **[SUMMARISER]** = came from a summarising fetch tool or a search result, not text I saw directly.
- PDFs were **not** read; everything below is from the arXiv HTML versions (`arxiv.org/html/<id>vN`), which were read end to end for the sections named. Figures (images) were not inspected, only their captions.
- Checked on 2026-12-02.

---

## Q1. MotionCore: which earlier note is right? (and the full results tables as printed)

### Takeaway
Both notes are accurate, but for **different arXiv versions**: Note 2 describes v1/v2 (6 and 9 Nov 2026), Note 1 describes v3 (25 Nov 2026, the current version), which is a substantial rewrite with a different interface (rendered depth video instead of label-colour control video + splatting adapter/LoRA), a different initial-state source (a GPT-6-Astra scene-reconstruction agent instead of "observation history"), new numbers (30.27 instead of 28.14) and MiniMax-H3 promoted from baseline-only to a second driven backbone. The v1 caveats (20 fallbacks, "do not isolate a causal benefit of the simulator") were deleted in v3, not answered.

### Cited Findings

Version history
- Three versions exist: v1 Fri 6 Nov 2026 (5,148 KB), v2 Mon 9 Nov 2026 (5,148 KB), v3 Wed 25 Nov 2026 (13,696 KB). **[SUMMARISER]** (arXiv abs page read through the fetch tool) — [arXiv abs](https://arxiv.org/abs/2611.08904). The v3 HTML header itself reads "arXiv:2611.08904v3 [cs.CV] 25 Nov 2026" **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v2 carries the v1 content: a string check of the v2 HTML finds "28.14" (2x), "control-branch LoRA" (2x), "native-VACE fallbacks" (1x) and no occurrence of "44.62", "30.27", "SolarRenderer" or "Astra". **[RAW]** — [v2 HTML](https://arxiv.org/html/2611.08904v2)
- Title (all versions): "MotionCore: A Latent Neural Simulator for Video Generation with Rigid-Body Dynamics". Authors and affiliations as printed in v3: Zheng Wang (The University of Tokyo; TeleAI, "Work done during an internship at TeleAI"), Zhengwei Gong (Shanghai Jiao Tong University; TeleAI), Yuanzhi Liang, Haibin Huang, Chi Zhang (Institute of Artificial Intelligence, China Telecom (TeleAI)). **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

Note 2 = v1/v2 (every claim found verbatim in v1)
- Backbone: "Our generator is Wan 2.1-VACE-1.3B [46, 12] with base weights." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- H3 is a baseline only in v1: "Baselines. We choose general-purpose models of comparable scale CogVideoX-5B-I2V [54], HunyuanVideo-1.5-480P-I2V [44], MiniMax-H3 [31], Wan2.2-TI2V-5B [46], Cosmos-Predict-2.5 2B [35] to complete the quality axis. Baseline numbers are copied from the cited papers where benchmark, split, and backbone match, and re-run otherwise." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- Headline number, fallbacks and causal caveat: "On the strict81 Physics-IQ-Verified subset of 27 scenes and three views, the R2 sphere model obtains an IQ score of 28.14 ± 0.41, a raw ST-IoU of 0.3734 ± 0.0117, and a raw RGB MSE of 0.008633 ± 0.000268 (Table 1). Values are the mean and sample standard deviation over four diffusion-seed rounds, not independent training runs. All 81 scene-view samples are retained in each round, including the 20 native-VACE fallbacks. Known contact and support failures in the control cache limit the physical interpretation of these aggregate scores; they do not isolate a causal benefit of the simulator." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- Splatting adapter: "Stage 3 needs no training for the rendered interface. The learned adapter A_θ (6.7×10^4 parameters), designed for states without renderable geometry, splats object attributes and operator features at the projected centres and is trained with the flow-matching loss of the frozen generator on ground-truth states." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- Control-branch LoRA is named only twice in v1, with no rank/target/training description: Fig. 2 caption "“VACE-1.3B w/o simulator” denotes native VACE without our adapter or control-branch LoRA. These are selected examples rather than a controlled simulator ablation." and Conclusion "A latent neural simulator produces object-state rollouts, and a spatial adapter with control-branch LoRA conveys them to a video generator whose main backbone remains frozen." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- v1 Conclusion: "These results characterize the current pipeline without establishing a causal simulator benefit." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)

v1 Table 1 as printed ("Table 1: Physical plausibility on the subset of Physics-IQ-Verified[38] and RigidBench[11]. Physics-IQ-Verified block uses the rigid-body subset. Both are tested on four random seeds (0, 42, 1989704766, 177674710).") **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1). Columns Score/ST-IoU/MSE are under "Physics-IQ-Verified subset"; IoU…SI-MSE are under "RigidBench [11]".

| Method | #Params | Score ↑ | ST-IoU ↑ | MSE ↓ | IoU ↑ | L2 ↓ | Cham. ↓ | ATE ↓ | ATE-3D ↓ | SI-MSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| CogVideoX-5B-I2V | 5B | 30.59 | .297 | .0046 | .146 | .222 | .361 | .186 | 2.63 | .0349 |
| HunyuanVideo1.5-480P-I2V | 8.3B | 30.08 | .151 | .0057 | .170 | .211 | .345 | .181 | 2.19 | .0372 |
| MiniMax-H3 | 33B | 39.36 | .236 | .0048 | .202 | .198 | .328 | .186 | 2.00 | .0375 |
| Wan2.2-TI2V | 5B | 24.70 | .165 | .0057 | .183 | .220 | .370 | .200 | 2.64 | .0288 |
| Cosmos-Predict-2.5 2B | 2B | 27.05 | .190 | .0060 | .171 | .300 | .527 | .282 | 2.84 | .0331 |
| MotionCore | 1.3B | 28.14 | .373 | .0086 | .191 | .133 | .197 | .086 | 2.50 | .0349 |

(v1 has no native Wan2.1-VACE row and no physics-aware baselines in Table 1.)

Note 1 = v3 (every claim found verbatim in v3)
- Two driven backends: "For Wan2.1-VACE-1.3B [13], the condition contains real RGB input at initial time and predictes depth thereafter. The native mask is zero at the first frame and one for future frames. We also use SolarRenderer with its native MiniMax-H3 backbone [27]. It receives the same initial RGB and predicted depth through its native encoding pipeline. The video backends are frozen for these evaluations." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Depth interface: "Its predicted positions drive a depth sequence, which conditions a pretrained video model. The same dynamics can therefore be paired with different video backends." and "A common inverse-depth scale over the clip yields a three-channel grayscale condition, with no-hit pixels black. Thus the video condition is rendered from predicted geometry, rather than obtained by decoding the occupancy latent into an image." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- No adapter/LoRA in v3: "This method uses pretrained video conditioning; it does not require a new video-adapter training stage." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Subset: "we select the scenes whose prompts describe rigid-body motion such as collision, rolling, sliding, and free fall, and finally get 81 five-second videos, annotated as Physics-IQ-Rigid; and RigidBench [12], a public benchmark built for rigid-body dynamics, which provides 100 two-second videos." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

v3 Table 1 as printed ("Table 1: Physical plausibility on the subset of Physics-IQ-Verified [34] and RigidBench [12]. Physics-IQ-Verified block uses the rigid-body subset. Both are tested on four random seeds (0, 42, 1989704766, 177674710). “–” means there is no compatible result.") **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3). Parenthesised deltas and arrow directions are copied exactly as printed.

| Method | #Params | Score ↑ | ST-IoU ↑ | MSE ↓ | IoU ↑ | L2 ↓ | Cham. ↓ | ATE ↓ | ATE-3D ↓ | SI-MSE ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| CogVideoX-5B-I2V [51] | 5B | 30.59 | .297 | .0046 | .146 | .222 | .361 | .186 | 2.63 | .0349 |
| HunyuanVideo1.5-480P-I2V [40] | 8.3B | 30.08 | .151 | .0057 | .170 | .211 | .345 | .181 | 2.19 | .0372 |
| Wan2.2-TI2V [42] | 5B | 24.70 | .165 | .0057 | .183 | .220 | .370 | .200 | 2.64 | .0288 |
| Cosmos-Predict-2.5-2B [30] | 2B | 27.05 | .190 | .0060 | .171 | .300 | .527 | .282 | 2.84 | .0331 |
| PhysGen [20] | 0.9B | - | - | - | .106 | .272 | .464 | .190 | 2.63 | .0338 |
| PhyT2V [48] | 5B | 12.09 | .196 | .165 | .124 | .240 | .409 | .287 | 4.36 | .1631 |
| NewtonGen [52] | 5B | - | - | - | .066 | .211 | .339 | .225 | 2.78 | .2028 |
| VideoREPA [54] | 5B | 15.64 | .313 | .129 | .117 | .264 | .451 | .279 | 3.42 | .1745 |
| Wan2.1-VACE [13] | 1.3B | 20.05 | .178 | .0112 | .167 | .229 | .382 | .180 | 2.71 | .0323 |
| Wan2.1-VACE [13] + MotionCore | 1.3B | 30.27 (↑10.22) | .270 (↑.092) | .0095 (↑.0017) | .272 (↑.105) | .148 (↑.081) | .238 (↑.144) | .152 (↑.028) | 2.77 (↓.06) | .0307 (↑.0016) |
| MiniMax-H3 [27] | 33B | 39.36 | .236 | .0048 | .202 | .198 | .328 | .186 | 2.00 | .0375 |
| MiniMax-H3 [27] + MotionCore | 33B | 44.62 (↑5.26) | .424 (↑0.188) | .0051 (↓.0003) | .303 (↑.101) | .150 (↑.048) | .241 (↑.087) | .174 (↑.012) | 2.01 (↓.01) | .0311 (↑.064) |

- v3 contains no "fallback" statement, no ± standard deviations for the headline numbers, and no "causal benefit" sentence; the v3 Conclusion reads "We evaluate video agreement on the strict 81 Physics-IQ subset and RigidBench. These results shows the current pipeline is a promising research direction . However, state-estimation uncertainty, contact and support failures, and imperfect object persistence remain limitations; stable long-horizon physical control is an open goal." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Only other table in either version, Table 2 "Shared latent-slot early-optimization pilot. All learned variants use 50 updates and seed 0; rollouts span 20 steps at 60 Hz. Test errors use the same 16 scenes, normalized by equivalent radius R_eq (floor 1 mm). Parameters count the active processor." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3); row labels in v1 are "Full dynamics (LNO) / Analytic, same priors / Transolver processor / GNOT-CGPT processor", in v3 "Ours / MPM [4] / Transolver [47] / GNOT-CGPT [10]" with identical numbers — [v1 HTML](https://arxiv.org/html/2611.08904v1)

| Dynamics (v3 label / v1 label) | Params (M) | ADE/R_eq ↓ | FDE/R_eq ↓ |
|---|---|---|---|
| Ours / Full dynamics (LNO) | 1.283 | 0.5181 | 0.9699 |
| MPM [4] / Analytic, same priors | 0 | 0.5204 | 0.9823 |
| Transolver [47] / Transolver processor | 1.298 | 0.5189 | 0.9715 |
| GNOT-CGPT [10] / GNOT-CGPT processor | 1.338 | 0.5184 | 0.9702 |

- Authors on Table 2 (v3): "These preliminary results, obtained with a single random seed and only 50 training updates, do not establish convergence or statistically significant differences. They also do not support conclusions about the relative performance of the final models or improvements in downstream video control. This state-space evaluation is distinct from the Physics-IQ evaluation and the partially completed RigidBench evaluation." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

Cross-check of the MiniMax-H3 baseline
- The official Physics-IQ Verified leaderboard (GitHub README) lists "MiniMax H3 (FL2VA) … i2v | 39.8 ± 0.4 | 2026-09-04" and "MiniMax H3 Max … i2v | 36.2 ± 0.7" on the full 198-video benchmark; there is no H3 V2V row and no rigid-subset row. **[RAW]** — [physics-IQ-benchmark README](https://raw.githubusercontent.com/google-deepmind/physics-IQ-benchmark/main/README.md)
- The Physics-IQ Verified paper itself (arXiv 2606.18943) contains no occurrence of "MiniMax", "Hailuo" or "H3"; it evaluates "six I2V VGM : three open-source, Wan 2.2, HunyuanV-1.5 and Cosmos3-N, and three closed-source, Sora 2 (v2025-10), P-Video and Grok Imagine Video". **[RAW]** — [Physics-IQ Verified HTML](https://arxiv.org/html/2606.18943)

### Inferences
- Note 1 is the right description of the paper as it stands today (v3); Note 2 is the right description of v1/v2. Neither note is "wrong", but each is silent about the version, and they should not be merged: 28.14 and 30.27 are different pipelines (v1: label-colour control video and/or splat adapter + control-branch LoRA, initial state from observation history, 20 fallbacks to native VACE; v3: depth video rendered from an LLM-agent-reconstructed mesh, no adapter, no fallbacks reported).
- Note 2 is slightly imprecise even for v1: v1 describes two interfaces (a training-free rendered label-colour control video, and a 6.7e4-parameter splatting adapter "designed for states without renderable geometry"); it never states which one (or which LoRA) produced the 28.14 row.
- The MiniMax-H3 baseline (39.36) is identical in v1 and v3 and is on the authors' own 81-clip rigid subset, so it cannot be checked against the leaderboard's full-benchmark 39.8 ± 0.4; the two are at least mutually plausible.
- v3 Table 1 has internal errors visible from its own numbers: ATE-3D gets worse for both backbones (2.71→2.77, 2.00→2.01) yet is printed with a delta in the same parenthesised style as improvements; H3 MSE gets worse (.0048→.0051); the H3 SI-MSE delta is printed ".064" although .0375−.0311 = .0064. On Wan2.1-VACE the Physics-IQ MSE improves (.0112→.0095) but remains the worst of all general models, and VACE+MotionCore (30.27) is still below CogVideoX-5B-I2V (30.59), which contradicts the abstract's "outperforms larger general and physics-aware video generators".
- In v3 the comparison "backbone vs. backbone + MotionCore" is not an equal-information ablation: the MotionCore arm additionally receives a GPT-6-Astra scene reconstruction (mesh, camera, materials, per-frame centre estimates). There is no arm with an analytic simulator or a hand-drawn depth trajectory, so the v1 sentence "do not isolate a causal benefit of the simulator" still applies in substance.

### Gaps
- "SolarRenderer" is not defined, cited or described anywhere in v3 (2 occurrences, both quoted above), so how depth actually enters MiniMax-H3 ("its native encoding pipeline") could not be determined.
- v3 does not say whether any of the 81 clips fell back to the native backbone, nor give seed standard deviations.
- Whether 39.36 for H3 was re-run by the authors or copied is not stated per row (v1 only gives the blanket rule quoted above; v3 dropped that sentence).
- Figures were not inspected (HTML text and captions only); the PDF was not fetched.

---

## Q2. MotionCore fact sheet (state, transition, initial state, interface, training, data, evaluation, limitations, code, task)

### Takeaway
MotionCore is an explicit per-object rigid-body state rollout (position, velocity, angular velocity, shape proxy) coupled to a 256×32 scene occupancy latent, advanced one frame at a time by a shared latent-neural-operator step with explicit kinematic integration plus bounded learned residuals and analytic impulse contacts; it is trained only on simulator state losses, never through the video loss, and reaches the frozen video generator purely as a rendered control video (v3: inverse-depth). The task is text + first-frame conditioned generation (I2V), with the initial physical state coming from an external estimator, not from the diffusion model.

### Cited Findings

State definition
- v3 main text: "For each dynamic object, the operator uses S_i = (p_i, v_i, ω_i, r_i, a_i, u_i) ∈ R^14, where r_i, a_i are axisymmetric proxy radii and u_i is a unit symmetry axis. Mass and material coefficients are separate attributes. The evaluated sphere model replaces the proxy by its volume-equivalent sphere, r_i = a_i = (r_i^2 a_i)^{1/3}, with a fixed axis convention." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v3 Appendix B (and v1 Appendix B.1) give a different, 10-D state: "Each object state s^i = (p^i, v^i, ω^i, r^i) ∈ R^10 stores the normalized position, the velocity as a normalized displacement per frame, the angular velocity multiplied by the frame interval, and the radius normalized by the mean box extent. Mass, restitution, and friction are read from the scene metadata and enter only the collision operator." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3), [v1 HTML](https://arxiv.org/html/2611.08904v1)
- Scene latent: "A frozen occupancy encoder [53] maps 2048 scene-level proxy-volume samples to Z ∈ R^{256×32}. Each input sample has four coordinates (x,y,z,t), with t=0 at initialization." (v3). Architecture: "The encoder uses one cross-attention block from 256 learned query tokens to the points, followed by eight pre-norm self-attention blocks with eight heads and feed-forward ratio 4. Two linear heads produce μ and log σ^2 of size 256×32." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Number of objects: no fixed slot count; data have "3 to 10 spheres" (MOVi-Spheres) and "2–6 dynamic objects" (own set); "absent objects masked". **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

Transition
- v3: "At step k, a state-to-latent attention module writes the current object states into the scene slots. A latent neural operator [43] then updates the scene representation: Z_{k+1} = Z_k + T_θ(ξ, LN(A_θ(Z_k, S_k)))." … "Object queries attend to the evolved slots and to other objects. A bounded head predicts nine dimensionless residuals (δ_p, δ_v, δ_ω) per object. With Δt = 1/60 s and training-set increment scales σ_v, σ_ω, the proposal P_free is p̃ = p + Δt v + ½Δt² g + Δt(σ_v ⊙ δ_p), ṽ = v + Δt g + σ_v ⊙ δ_v, ω̃ = ω + σ_ω ⊙ δ_ω. Each later step consumes the previous predicted state and latent. Future reference positions or occupancy codes are supervision targets, never rollout inputs." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Contacts (v3): "The free-motion proposal is followed by static-surface response, dynamic-pair response, and a positional support correction. … Learned coefficient networks adjust friction and restitution within fixed bounds; analytic impulse updates use the proxy mass and inertia. … the model does not perform mesh-aware collision detection on the appearance meshes." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v1 wrote the same step without explicit Δt/gravity (state already in per-frame units): "p̃^i = p^i + v^i + δ^i_p, ṽ^i = v^i + δ^i_v, ω̃^i = ω^i + δ^i_ω", with bounded residuals "δ = c tanh(·)". **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- One block, applied every step: "The simulator is frozen after Stage 2, advances one block per step, and is decoded at every video timestamp." (identical sentence in v1 and v3). LNO internals: "A softmax over slots aggregates the 256 slots into 128 modes, eight attention blocks with four heads act on the modes, and a softmax over modes distributes the result back to the slots, where a two-layer MLP with a zero-initialized output layer returns the latent update." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Rollout length: "We subsample the trajectories to 60 Hz and cut them into non-overlapping windows of 21 frames …: the operator receives the first frame and predicts the next K=20." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

Initial state at inference
- v3: "Given a text description T and an input image I_ref, an Astra [31]-assisted executable scene reconstruction agent estimates object identities, initial geometry, camera and physical attributes." and "Reconstruction scale, unobserved velocity components, and material values supplied by a prior are recorded as assumptions rather than image-measured quantities." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v3 Appendix B: "For input image as prompt, we reconstruct executable scenes with a scene reconstruction agent [31]. For each case, a case-specific gpt-6-astra session receives the input image and the original text. Then the agent proposes a structured plan and a Blender program. Next we export executable scene information from these programs, including visual meshes, object IDs, initial poses, camera parameters and material property. For each object, we retain the per-frame center estimates together with their actual presentation timestamps, visibility, and ambiguity flags." Reference [31] is printed as "OpenAI GPT-6 Astra. Note: https://developers.openai.com/api/docs/models/gpt-6-astra Accessed: 2026-11-17". **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v1: only "MotionCore additionally uses an initial state estimated from the permitted observation history; the baseline models use the first frame and text only. Future reference frames are used for comparison, not generation." (no estimator named). **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)

Interface to the generator
- v3: "We retain the reconstructed mesh at the initial time and bind each dynamic component to its predicted object centre. Its vertices follow x_i(t) = x_i(0) + p̂_i(t) − p̂_i(0). Static geometry remains fixed. This interface applies centre translation; it does not apply predicted mesh rotations. camera-space triangle rasterization produces positive camera-z depth, instance ownership, and no-hit maps." (then the inverse-depth and VACE mask sentences quoted in Q1). **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v1: "Our video generator is Wan 2.1-VACE [46, 12], whose control branch reads position from where a feature lies in a spatially aligned control video. The renderer decodes ẑ_k with the decoder of the latent neural operator, projects the occupied geometry with the calibrated camera, separates it into instances matched across frames, and draws each in its own label colour." plus the learned adapter (Appendix B.3): "The adapter embeds object attributes and the operator features M_{1:T}, splats them at the projected object centres on the latent video grid, and applies a zero-initialized 1×1 projection to the control channels [57]. … only θ is optimized with L_vid(θ) = ||G_v(z_s, s, c) − (ε − z)||² + λ_pos L_pos, λ_pos = 0.1. The adapter receives the ground-truth states of each paired sample, and the position head is discarded after training." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)
- No cross-attention into the generator is described in either version; cross-attention appears only inside the simulator (slots↔objects). **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)

Frozen / trained / gradients
- "The modules are trained in stage-wise pattern, each frozen before the next, and the operator is never trained through the video objective: with the physical loss active the diffusion gradient leaves it unchanged, and without it the operator drifts toward more motion and nearly doubles its short-horizon error." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- "Stage 1 pretrains the surface operator on exact gap and normal targets, and the occupancy autoencoder on space-time segments with the binary cross-entropy loss [25]. … Stage 2 freezes both and trains A_c, free-motion operator P_free, and collision operator C_col jointly on free-running rollouts of K frames from a single initial frame, with L = L_p + L_v + L_ω + 0.2 L_u + 0.1 L_z + 0.1 L_occ" … "We select the sphere checkpoint at update 13000 using the prescribed full-validation trajectory criterion and freeze it for video generation." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Generator frozen: "we choose Wan2.1-VACE-1.3B [42, 13] with frozen weights as the video generator. Sampling uses 30 steps at 832×480 with classifier-free guidance 5.0 on the text and none on the physical condition; clips have 81 frames at 16 fps on Physics-IQ and 21 frames on MOVi-Spheres." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- The co-training evidence exists only in v1 Appendix D.2: "At λ=1 the operator is pinned by the physical loss: its held-out state error is unchanged (e_12 0.56→0.56, end-of-horizon 5.55→5.57 sphere radii) even when its learning rate is raised tenfold … At λ=0 the diffusion gradient does move the operator, but in the wrong direction for physics: short-horizon error nearly doubles (0.56→0.96) while obedience is unchanged. Across seeds the frozen pipeline is ahead of the co-trained arm by 0.054 ± 0.017 in per-scene hit rate (n=32). The diffusion loss carries too little signal about physical variables to supervise a dynamics model: validation losses of all interface variants agree to three decimals." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)

Training data
- v3: "We bulid about 6,000 rigid-body videos via the data generation pipeline Kubric [9]. Our neural operator is trained on rigid-body trajectories from our own data. And we train the 3DPoint variational encoder and decoder from MOVi-Spheres [45] and ShapeNetCore [5]." Appendix B: "We train MotionCore on MOVi-Spheres [45, 9] and our synthesis dataset. MOVi-Spheres contains 1200 scenes with 3 to 10 spheres of varying radius, mass, restitution, and friction, simulated at 1200 Hz under gravity 10 m/s² and stored at 240 Hz for 2 s. Scenes are split 80/10/10" and "a synthetic dataset of rigid-body interactions, comprising 6,000 video sequences organized into 1,500 scene groups … 2–6 dynamic objects, including balls, blocks, dominoes, and scanned objects drawn from 318 Google Scanned Objects assets … tabletop rolling (2,500 sequences), ramp interactions (2,164), falling-object impacts (668), and stack interactions (668) … We generate the sequences using Kubric [9] with PyBullet simulation and Blender rendering. Each main sequence contains 81 frames at 16 fps and a resolution of 832×480 … 1,200 training, 150 validation, and 150 test groups". **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- v1: "The simulator is trained on rigid-body trajectories from MOVi-Spheres [8, 49] and Billiards [58]." **[RAW]** — [v1 HTML](https://arxiv.org/html/2611.08904v1)

Evaluation, limitations, task, code
- Evaluation sets and metrics: quoted in Q1 (Physics-IQ-Rigid 81 clips; RigidBench 100 clips; Physics-IQ score, ST-IoU, MSE; RigidBench IoU, L2, Chamfer, ATE, ATE-3D, SI-MSE). Hardware: "All experiments are conducted on 8 Nvidia H100 GPUs." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Qualitative caveat (v3): "The baselines use only the first frame and text, and the examples were selected for visualization; they illustrate the effect of the dynamics condition rather than establish benchmark-wide rankings." **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Task: first-frame + text. "The baselines receive the first frame and the text prompt; MotionCore additionally uses the reconstructed initial state and its predicted depth condition." (v3 Fig. 3 caption). **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Code: no repository or project URL in the full v1 or v3 HTML text. **[RAW]** (absence checked by reading/grepping the text) — [v3 HTML](https://arxiv.org/html/2611.08904v3). The arXiv abs page lists no code link **[SUMMARISER]** — [arXiv abs](https://arxiv.org/abs/2611.08904)

### Inferences
- The "state" that matters downstream is the explicit per-object pose/velocity; the 256×32 latent is a geometry memory that is updated recurrently but, in v3, is not what the video model sees (the condition is rendered from mesh + predicted centres, "rather than obtained by decoding the occupancy latent").
- The evaluated model is the sphere model: every object is replaced by a volume-equivalent sphere, and only centre translations reach the video (no rotations), so orientation dynamics are not conveyed to the generator at all in v3.
- v3 is internally inconsistent after the rewrite (R^14 vs R^10 state; Eq. 12 loss weights vs Appendix B.2 weights "λ_z = λ_o = 1, λ_s = 1 … λ_c = 0.2" that belong to v1's Eq. 8; "checkpoint at update 13000" vs "100 epochs, and the checkpoint with the best validation occupancy IoU is kept"; operator trained "from our own data" vs "MOVi-Spheres and our synthesis dataset"; the latent operator T is in v1's Stage-2 trainable list but missing from v3's). Treat hyper-parameter details as unreliable.
- Physics-IQ gives a 3 s conditioning clip; v1's "permitted observation history"/"switch-frame" wording and v3's "per-frame center estimates" suggest the state estimator may see more than one frame (needed for velocities), while v3's text says the agent "receives the input image and the original text". How initial velocities are obtained in v3 is therefore unclear and partly "supplied by a prior".

### Gaps
- No description of the "control-branch LoRA" (v1) beyond its name; no description of SolarRenderer (v3).
- No ablation in either version of learned simulator vs analytic simulator vs no simulator at the video level; Table 2 is a 50-update state-space pilot only.
- No code, weights or dataset release statement found.
- v1 Appendix C (C.1–C.4, rollout-bound measurements) and Appendix A proofs were not read in detail.

---

## Q3. Physical Registry fact sheet (slots, initialisation, denoising, attention, fine-tuning, data, numbers, interface ablation)

### Takeaway
The registry is 8 frame-like slots of ordinary DiT tokens (28,160 tokens in the Cosmos v2.5 2B configuration) appended on the temporal axis; they are **not noised and not denoised**: at every denoising step they are re-initialised from the same observation-only V-JEPA 2.1 forecast (so the forecast is in effect a one-shot quantity), evolve only through the layers of that forward pass via joint self-attention with the video tokens, and are supervised at one intermediate block to match JEPA features of the real future. The whole DiT is fine-tuned. The interface ablation (cross-attention +1.8/+2.8, AdaLN +3.8/+1.9, REPA +0.5/+0.5, registry +9.9/+8.7) is run with the backbone fine-tuned on 66 Physics-IQ centre-view videos and gives **no implementation details** for the cross-attention or AdaLN baselines, so it says nothing about cross-attention adapters on a frozen DiT.

### Cited Findings

Identity
- Title "World Models Need a Physical Registry: Learning Internal Predictive States for Physically Plausible World Models"; authors Shinseong Kim, Jaeseok Jeong, Jianlong Fu, Youngjung Uh; "Yonsei University · Microsoft Research Asia". **[RAW]** — [project page](https://grainsack.github.io/physical-registry/). Single version v1, 12 Oct 2026, cs.AI, "36 pages, 26 figures, 14 tables" **[SUMMARISER]** — [arXiv abs](https://arxiv.org/abs/2610.16365)

Slots: count, shape, alignment
- "We define J^cond to be the forecast, with T_r = 8: one encoder-derived feature for the observed context and seven predictor-generated features for the subsequent future temporal positions. The forecast occupies T_r positions, called registry slots, placed after the video tokens. Each slot is a spatial grid of registry tokens which are the units for attention, whereas slots correspond to frames." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- "The frozen JEPA encoder is V-JEPA 2.1 (Mur-Labadia et al., 2026) ViT-g at 384 px, loaded from the pretrained target-encoder branch. The registry uses eight slots, one context feature and seven predictor rollout steps, each with 196 spatial tokens of 5,632 channels." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- "For the Cosmos v2.5 2B configuration, the input is the forecast J^cond, a sequence of T_r=8 slots, each a 14×14 grid of 5632-dimensional features (the encoder embedding width of 1408 concatenated over four blocks). The output is R_t^(0) in the video-latent format of the backbone: 16 channels over 8 registry slots at the 88×160 latent resolution." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- "The normalized output is then concatenated along the temporal axis to give T_v+T_r = 24+8 = 32 latent frames. Registry slot i receives the video-latent RoPE coordinate 3i, the temporal alignment of Equation (5). With 2×2 spatial patchification, each registry slot contains 44×80 tokens, giving 8×44×80 = 28,160 registry tokens in this configuration." Main text: "each registry slot is assigned the RoPE coordinate of its corresponding video time … u_s = (s−1)/T_r for uniformly spaced registry slots." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Cost (Table 8): Cosmos v2.5 2B sequence 84,480 → 112,640 tokens, 6.514 → 10.909 s/step; "The registry increases per-step cost to 1.67× on Cosmos v2.5 2B and 1.55× on Cosmos 3 Nano 16B." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

Initialisation and what happens across diffusion steps
- "We use the frozen JEPA encoder E and predictor P. The encoder receives a full video and produces JEPA features for individual frames. The predictor receives the JEPA feature of the first frame and produces future representations in the shared representation space" ; "H^enc = E(x), J^cond = [H^enc; P(H^enc; n_context = 1)]". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- "A learned spatio-temporal adapter G_φ (Appendix A) maps the forecast into the video latent’s shape and coordinates. At each denoising step t, the same forecast initializes the registry, which is concatenated with the noisy video latent along the temporal dimension: R_t^(0) = G_φ(J^cond) …, Z_t^(0) = [X_t; R_t^(0)]". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- "After patchification, video and registry tokens remain distinct but are jointly processed by the same bidirectional self-attention blocks. Although the registry is initialized from the same observation-conditioned forecast at each denoising step, interaction with the evolving video tokens makes its hidden state candidate-specific as it propagates through the DiT." and "Because J^cond depends only on the observation, the registry starts each denoising step from an observation-only prediction." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Not denoised: the flow-matching loss is on video tokens only, "We denote by V_θ^X(Z_t^(0), t, c_txt) the velocity prediction from the video tokens." and "The video tokens receive the generation objective and the registry slots receive predictive supervision through the same DiT blocks". The denoising alternative is a separate baseline: "joint generation adapts ReDi (Kouzelis et al., 2025) to denoise video and future JEPA tokens in one sequence". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Interaction: "Video and registry tokens share dense self-attention, while text remains a separate cross-attention condition." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Supervision: "We apply the supervision at an intermediate DiT block …  Ẑ_{t,s} = q_ψ(H_{reg,t,s}) … L_align = −(1/T_r) Σ_s cos(Ẑ_{t,s}, Z̄_s^tgt)"; "We use λ_align = 0.5"; alignment block index / total blocks: Cosmos 3 Nano 16B 10/36, Cosmos v2.5 2B 14/28, WAN 2.2 I2V-A14B 11/40, WAN 2.2 TI2V-5B 15/30; readout "a three-layer MLP with output widths 2048, 2048, and 5632, and SiLU activations (19.9M parameters)" applied after "spatial mean-pooling within each registry slot". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

What is fine-tuned
- "Both terms optimize the shared DiT: L = L_FM + λ_align L_align." ; "The adapter is initialized randomly and trained jointly with the backbone." ; "After training, the same readout q_ψ is frozen and reused for selection". Frozen: JEPA encoder and predictor. The words "LoRA", "trainable" and "all parameters" do not occur anywhere in the HTML. **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Added modules (Table 6): Cosmos 3 Nano 16B 72.63M; Cosmos v2.5 2B 35.93M ("16.0M + 19.9M"); WAN 2.2 I2V-A14B (2×14B) 129.39M; WAN 2.2 TI2V-5B 105.02M; batch 16; 8×H100 or 8×A100 40 GB; LR 1e-5 (3e-5 for Cosmos v2.5). **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

Training data ("Enlarge dataset", Table 5) **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

| Dataset | Clips | Mean (s) | Hours |
|---|---|---|---|
| WISA | 74,370 | 7.1 | 146.7 |
| InternVid | 8,115 | 7.5 | 16.9 |
| SDG-PhysXSim | 101,422 | 5.0 | 140.9 |
| SDG-RobotSim | 28,193 | 9.0 | 70.6 |
| Total | 212,100 | 6.4 | 375.2 |

- "It includes physics-oriented video, rigid-body simulation, general web video, and embodied robot simulation (Wang et al., 2025b; Wang et al., 2023; NVIDIA, 2026a; NVIDIA, 2026b). We fine-tune Physical Registry using only its RGB videos and corresponding captions, without additional physical annotations or simulator states. The Enlarge dataset excludes Physics-IQ videos." References: "NVIDIA (2026a) NVIDIA. PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes. Hugging Face" and "NVIDIA (2026b) NVIDIA. PhysicalAI WorldModel Synthetic Embodied Robot Scenes. Hugging Face". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

Main results, Table 2 "Physics-IQ Verified" as printed **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1). Blank cells are blank ("Gray marks unavailable entries, dashes unreported"). "† Expanded prompt: Claude Opus 5 converts the image-conditioned OP description to NVIDIA’s official I2V JSON format; 50 steps, CFG 3.0, shift 4.75". "* Published Physics-IQ Verified reference; unmarked estimates are our runs." "Plain averages our candidate pool or reports the published value (*)."

| Model | I2V Plain | I2V Δ | I2V PRS | V2V Plain | V2V Δ | V2V PRS |
|---|---|---|---|---|---|---|
| Cosmos 3 Nano 16B | 30.18 ± 0.84 | – | | 38.78 ± 0.78 | – | |
| + Physical Registry | 36.01 ± 0.95 | +5.83 | 40.27 (+4.26) | 45.12 ± 0.94 | +6.34 | 46.78 (+1.66) |
| Cosmos 3 Nano 16B† | 37.3 ± 0.9* | – | | 46.45 ± 0.76 | – | |
| + Physical Registry† | 43.56 ± 0.95 | +6.26 | 45.81 (+2.25) | 49.54 ± 0.63 | +3.09 | 52.06 (+2.52) |
| Cosmos v2.5 2B | 30.65 ± 0.37 | – | | 37.40 ± 0.53 | – | |
| + Physical Registry | 33.71 ± 1.11 | +3.06 | 39.08 (+5.37) | 42.33 ± 1.90 | +4.93 | 47.67 (+5.34) |
| WAN 2.2 I2V-A14B | 32.2 ± 0.6* | – | | | | |
| + Physical Registry | 38.44 ± 1.06 | +6.24 | 40.58 (+2.14) | | | |
| WAN 2.2 TI2V-5B | 27.7 ± 0.9* | – | | | | |
| + Physical Registry | 29.24 ± 1.30 | +1.54 | 32.03 (+2.79) | | | |
| Cosmos 3 Super 64B† | 42.7 ± 0.8* | – | | 48.02 ± 0.75 | – | |
| MiniMax H3 | 39.8 ± 0.3* | – | | 37.71 ± 1.75 | – | |
| Grok Imagine Video | 34.8 ± 0.6* | – | | | | |
| HunyuanVideo 1.5 | 33.4 ± 0.8* | – | | | | |
| Cosmos 3 Edge† | 32.7 ± 1.1* | – | | 33.29 ± 0.78 | – | |
| CogVideoX-5B | 31.8 ± 1.5* | – | | | | |
| Kandinsky-WM 1.0 | 30.8 ± 0.9* | – | | | | |
| Magi-1 (op) | 30.2 ± 1.1* | – | | 48.4 ± 1.1* | – | |
| Sora 2 | 26.5 ± 0.8* | – | | | | |
| P-Video | 25.3 ± 1.8* | – | | | | |

- "Under the expanded-prompt setting (Appendix A), it raises Cosmos 3 Nano 16B from 37.3/46.45 to 43.56/49.54 on I2V/V2V, surpassing the Cosmos 3 Super 64B reference (42.7/48.02) with only 0.45% additional parameters (Table 6)." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Matched-budget control: "we track WAN TI2V-5B for 8,000 iterations with batch size 16 … Vanilla fine-tuning on the Enlarge dataset uses the same data, schedule, and optimizer as Physical Registry, differing only in the absence of registry tokens and predictive alignment." Fig. 9 caption: "The vanilla fine-tuning stays within 1.3 points of the pretrained score throughout and ends at +0.15 after 8,000 iterations. … Even our smallest gain (+1.98) exceeds vanilla’s largest (+1.25)." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Selector: "PRS improves I2V over Plain by 5.6%–15.9% across the four default backbone configurations … On Cosmos v2.5, PRS selects after 10 of 35 denoising steps and reaches 38.36/46.68 on I2V/V2V, slightly exceeding WMReward’s 37.74/46.59. Continuing only the selected trajectory requires 125 candidate-steps instead of 350"; score r^(n) = 1 − mean cosine between registry readouts and the shared forecast, pick argmax; "All methods use the same ten-candidate pool per input." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- WorldModelBench (Table 3) totals: Cosmos 3 Nano 16B 8.13 ± 0.13 → 8.83 ± 0.04 (+0.69); Cosmos v2.5 2B 8.12 ± 0.14 → 8.19 ± 0.01 (+0.07); WAN 2.2 I2V-A14B 8.28 ± 0.02 → 8.43 ± 0.05 (+0.15); WAN 2.2 TI2V-5B 8.24 ± 0.14 → 8.41 ± 0.11 (+0.17); "instruction following decreases on Cosmos v2.5 and WAN TI2V-5B". **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Leaderboard cross-check: the official README lists "MiniMax H3 (FL2VA) | i2v | 39.8 ± 0.4" (paper prints ± 0.3), "Cosmos3-Nano | i2v | 37.3 ± 0.9", "Cosmos3-Super-Image2Video | i2v | 42.7 ± 0.8", "Magi-1 24B (op) | multiframe (v2v) | 48.4 ± 1.1", and Physical Registry's own entries "Physical Registry (Cosmos 3 Nano 16B) (bpp) | multiframe (v2v) | 50.17 ± 0.72", "| i2v | 44.00 ± 0.60", "Physical Registry + PRS (BoN=8, Cosmos 3 Nano 16B) (bpp) | v2v | 51.86", "| i2v | 46.66" (added 2026-10-06). There is no H3 V2V leaderboard row, consistent with the paper's unstarred (own-run) 37.71 ± 1.75. **[RAW]** — [physics-IQ-benchmark README](https://raw.githubusercontent.com/google-deepmind/physics-IQ-benchmark/main/README.md)

Interface ablation, Table 1 as printed ("Table 1: Controlled comparison of predictive-state interfaces. Interface mechanisms and Physics-IQ Verified scores after center-view training and left/right evaluation, with std over three generation seeds and Δ relative to vanilla fine-tuning. Registry only sets λ_align = 0 in Eq. (10).") **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

| Variant | Mechanism | Registry | Alignment | Readout | I2V | Δ | V2V | Δ |
|---|---|---|---|---|---|---|---|---|
| Vanilla fine-tuning | – | × | × | × | 41.3 ± 2.1 | – | 46.4 ± 1.0 | – |
| REPA (Yu et al., 2025) | Feature alignment | × | ✓ | × | 41.8 ± 1.7 | +0.5 | 46.9 ± 0.9 | +0.5 |
| Cross-attention (Peebles & Xie, 2023) | External context | × | × | × | 43.1 ± 1.9 | +1.8 | 49.2 ± 1.2 | +2.8 |
| AdaLN (Peebles & Xie, 2023) | Feature modulation | × | × | × | 45.1 ± 0.8 | +3.8 | 48.3 ± 0.5 | +1.9 |
| Joint generation (Kouzelis et al., 2025) | Joint denoising | × | ✓ | × | 45.1 ± 1.8 | +3.8 | 48.0 ± 0.4 | +1.6 |
| Registry only | Dedicated predictive state | ✓ | × | ✓ | 45.0 ± 1.3 | +3.7 | 50.3 ± 0.9 | +3.9 |
| Physical Registry | Dedicated predictive state | ✓ | ✓ | ✓ | 51.2 ± 1.5 | +9.9 | 55.1 ± 1.1 | +8.7 |

- Protocol: "Each variant is adapted on the 66 center-view Physics-IQ videos and evaluated on the 132 held-out left and right views using Physics-IQ Verified, with the same pretrained backbone, training budget, and frozen JEPA source." Backbone: "The controlled comparisons in Table 1 and Table 4 (b) use Cosmos v2.5 2B." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- The only implementation text for the baselines (Appendix A.4): "All interfaces share the pretrained backbone, center-view training data, training budget, JEPA source, and held-out left/right-view evaluation. REPA aligns ordinary denoising hidden states to JEPA features; joint generation adapts ReDi (Kouzelis et al., 2025) to denoise video and future JEPA tokens in one sequence; Registry only keeps the forecast-initialized registry but removes its alignment loss." Cross-attention and AdaLN are not described: "cross-attention" occurs 5 times in the whole HTML (the Table 1 row, three mentions of text cross-attention, one figure caption) and "AdaLN" once (the Table 1 row). **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Table 4(b) (Cosmos v2.5 2B) adds one row to the same numbers: "ViT Needs Registers (Darcet et al., 2024) 39.0 ± 1.1 (−2.3) / 44.6 ± 0.9 (−1.8)"; "input-independent learnable registers underperform vanilla fine-tuning". Table 4(a): Cosmos 3 Nano 16B registry 36.01 ± 0.95 / 45.12 ± 0.94; "Zero mask" 16.78 ± 0.01 / 24.15 ± 0.32; "Perturbed mask (Noise σ=0.5)" 35.84 ± 0.11 / 44.35 ± 0.75; WAN 2.2 I2V-A14B 38.44 ± 1.06, zero mask 35.88 ± 0.22, perturbed 36.40 ± 0.39. **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

Limitations and code
- The paper has no limitations section; "5 Discussion and Conclusion" contains no limitation statement. **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Code is not released: project page buttons read "Code soon" and "Hugging Face soon"; an HTML comment mentions "https://github.com/GrainSack/physical-registry (placeholder repo, code release soon)". **[RAW]** — [project page](https://grainsack.github.io/physical-registry/)

### Inferences
- "Recomputed or once?": conceptually once. J^cond depends only on the first observed frame and G_φ takes no timestep or noisy-latent input, so R^(0) is the same tensor at every denoising step; the paper's wording is that the registry is *re-initialised* from it at each step and its within-pass hidden states are discarded. Nothing is carried across denoising steps and nothing is noised. The paper does not say whether the implementation caches G_φ(J^cond).
- The JEPA rollout is the only "dynamics" and it is one-shot from a single frame (7 predictor steps); there is no recurrent state updated over generated frames or over diffusion steps.
- The ablation is not a fair or informative comparison to a cross-attention adapter on a frozen DiT with position-aware state tokens: (a) every arm fine-tunes the DiT ("Each variant is adapted"), (b) the cross-attention and AdaLN arms have no stated design (token count, pooling, positional encoding, which layers), (c) training is on 66 videos of the *same scenarios* as the 132 test videos (other camera views), so the 41–55 range is in-scenario adaptation and not comparable to Table 2, (d) the full method has an extra alignment loss the cross-attention/AdaLN arms lack (their "Alignment" column is ×); the like-for-like row is "Registry only" (+3.7/+3.9) vs cross-attention (+1.8/+2.8) vs AdaLN (+3.8/+1.9), i.e. without the alignment loss the registry is not clearly better than AdaLN on I2V.
- The "Nano + registry beats Super 64B" claim compares an own-run expanded-prompt number with a published reference, and the leaderboard now lists stronger Cosmos3-Super prompt-upsampling entries (48.62 I2V, 59.11 V2V), so it is prompt-protocol dependent.
- The mapping SDG-PhysXSim → NVIDIA 2026a (Synthetic-Physical-Interaction-Scenes) and SDG-RobotSim → NVIDIA 2026b (Synthetic-Embodied-Robot-Scenes) is my inference from the names; the paper does not state it in one sentence.
- Paper vs leaderboard numbers for the registry differ (paper Nano: 36.01/45.12 plain, 43.56/49.54 expanded; leaderboard "(bpp)": 44.00/50.17), presumably different prompt settings; not explained in the text I read.

### Gaps
- How the V2V task conditions the JEPA forecast (first frame only, as Eq. 3 "n_context = 1" says, or the 3 s conditioning clip) is not stated separately for V2V.
- Appendices C–I (component scores Table 9, WorldModelBench Table 10, EWMBench, PRS analysis F.1–F.4, motion transfer G, diagnostics H, qualitative I) were only keyword-searched, not read in full.
- No implementation description of the cross-attention or AdaLN baselines exists in the paper; whether the supplementary code will clarify is unknown (code unreleased).

---

## Q4. For both papers: anything extracted from the video diffusion model's own hidden states? Recurrent vs one-shot dynamics? Different state sources?

### Takeaway
Neither paper derives its physical state from the video DiT's ordinary hidden states: MotionCore's state comes from an external reconstruction/estimation pipeline and an explicit simulator, and the Registry's state comes from an external frozen V-JEPA 2.1 encoder–predictor. Neither compares recurrent against one-shot dynamics as an experimental factor, and neither compares alternative state sources at the video level.

### Cited Findings
- MotionCore: state source is external (v3 "Astra [31]-assisted executable scene reconstruction agent"; v1 "an initial state estimated from the permitted observation history"), dynamics are recurrent by construction ("Each later step consumes the previous predicted state and latent"), and the generator is a frozen consumer ("The video backends are frozen for these evaluations"). **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3), [v1 HTML](https://arxiv.org/html/2611.08904v1)
- MotionCore's only dynamics comparison is the processor pilot (LNO vs analytic prior vs Transolver vs GNOT-CGPT, Table 2), all recurrent, in state space, with the authors' disclaimer that it does "not support conclusions about … improvements in downstream video control". **[RAW]** — [v3 HTML](https://arxiv.org/html/2611.08904v3)
- Registry: the state source is external JEPA ("We use the frozen JEPA encoder E and predictor P"); what is read from inside the DiT is the registry tokens' own hidden state at one block ("Let H_{reg,t,s} denote the hidden state of registry slot s at the supervised layer and denoising step t. A readout q_ψ maps each registry state to a slot-level vector in the JEPA feature space"), used for the alignment loss and for PRS selection. **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- Registry baselines that touch video hidden states: "REPA aligns ordinary denoising hidden states to JEPA features" (+0.5/+0.5). Content/source ablations: zero mask, Gaussian-perturbed forecast, input-independent learnable registers ("ViT Needs Registers", −2.3/−1.8), and a motion-transfer test "replacing the forecast with JEPA features from a source video shifts the generated motion toward that source while keeping the initial frame, prompt, and noise fixed." **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)
- The words "one-shot" and "autoregress" do not occur in the Registry HTML. **[RAW]** — [Registry HTML](https://arxiv.org/html/2610.16365v1)

### Inferences
- A design that (i) reads state from the video DiT's own hidden states, (ii) advances it with a recurrent latent transition, and (iii) injects it back through adapters on a frozen DiT is not covered by either paper: MotionCore is external-state + recurrent explicit simulator + rendered control video; Registry is external-state + one-shot JEPA forecast + in-sequence tokens with full fine-tuning.
- The Registry's "joint generation" row (denoising JEPA tokens together with video, +3.8/+1.6) vs "registry only" (clean forecast re-injected each step, +3.7/+3.9) is the closest either paper comes to comparing "state denoised with the video" against "state fixed/clean"; it is not a recurrent-vs-one-shot comparison.
- The Registry's zero/noise/learnable-register/source-video controls are a (limited) state-content comparison; they do not include a non-JEPA state source (e.g. simulator states, tracks, DiT features).

### Gaps
- No experiment in either paper isolates recurrence, or compares external vs internal (DiT-feature) state sources.
- MotionCore v1 Appendix C ("Which Stream Accumulates", "Structure of the Residual Defect") may contain rollout-error analysis relevant to recurrence; not read in detail.

---

## Q5. Phantom (arXiv 2604.08503) and PhysVideoGenerator (arXiv 2601.03665): quick verification

### Takeaway
Phantom adds a from-scratch physics branch (a mirror of the Wan2.2-TI2V-5B DiT operating on V-JEPA 2 latents) that is flow-matched jointly with the frozen video branch at the same timestep t and coupled by bidirectional cross-attention; it reports 29.59 on the original Physics-IQ (single-frame) vs 22.10 for its base model. PhysVideoGenerator is a course-project-style proof of concept on Latte-1 in which a small predictor regresses V-JEPA 2 tokens from the noisy latent at each step and feeds them back by gated temporal cross-attention; it reports training-loss feasibility only, with no generated-video evaluation and no Physics-IQ number.

### Cited Findings

Phantom
- Title "Phantom: Physics-Infused Video Generation via Joint Modeling of Visual and Latent Physical Dynamics"; project link printed in the paper "PLAN Lab https://plan-lab.github.io/phantom". **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3). Authors Ying Shen, Jerry Xiong, Tianjiao Yu, Ismini Lourentzou; v1 9 Apr 2026, v3 18 May 2026 **[SUMMARISER]** — [arXiv abs](https://arxiv.org/abs/2604.08503)
- Physics branch: "the latent physical state z^o is derived using V-JEPA2 [4], a self-supervised video encoder … Phantom consists of two parallel latent flow-matching branches. The video branch reuses the pretrained Wan2.2 [39] modules to process the visual latent sequence, while the physics branch mirrors the architecture and is adapted to predict physical dynamics in the latent space. Although each branch maintains its own modality-specific hidden states, they exchange information through two cross-attention layers inserted at corresponding depths in both branches. Specifically, the Vis-Attention module in the video branch attends to the hidden states of the physics branch, while the Phy-Attention module symmetrically attends to the hidden states of the video branch". Encoder variant: "VJEPA2-ViT-H-fpc64-256". **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3)
- Joint denoising at the same time: "Conditioning signals, including the textual prompt c and the flow-matching timestep t, are injected into both branches to ensure aligned conditioning throughout the generation process." and "We adopt the standard flow-matching objective [11], extending it to jointly learning the target velocity field of both video u_t(v_t^f | v_1^f) and physical dynamics u_t(z_t^f | z_1^f) at timestep t." with L(θ) = L_v + α_z L_z and "we initialize α_z = 0 and gradually increase it". Conditioning frames "are concatenated with the noised future frames along the temporal dimension, with their flow-matching timestep being fixed to t=0". **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3)
- Frozen/trained: "During training, we freeze all pretrained parameters in the video branch to preserve its strong generative prior, and update only the physics branch together with the dual cross-attention layers." ; "The physics branch is initialized from scratch". Design remark: "In practice, dual-cross attention provides finer control than joint-attention alternatives and avoids the instability and undesired feature entanglement observed when visual and physical states are mixed too aggressively." **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3)
- Physics-IQ (original benchmark, not Verified), Table 2 as printed **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3):

| Setting | Method | Spatial IoU ↑ | Spatiotemporal IoU ↑ | Weighted spatial IoU ↑ | MSE ↓ | Physics-IQ Score ↑ |
|---|---|---|---|---|---|---|
| Single Frame | VideoPoet | 0.141 | 0.126 | 0.087 | 0.012 | 20.30 |
| Single Frame | Lumiere | 0.113 | 0.173 | 0.061 | 0.016 | 19.00 |
| Single Frame | Runway Gen 3 | 0.201 | 0.115 | 0.116 | 0.015 | 22.80 |
| Single Frame | CogVideoX1.5-I2V | 0.198 | 0.189 | 0.127 | 0.015 | 27.90 |
| Single Frame | Wan2.2-TI2V-5B | 0.164 | 0.132 | 0.102 | 0.010 | 22.10 |
| Single Frame | RDPO | - | - | - | - | 25.21 |
| Single Frame | Phantom (Ours) | 0.245 (↑49.4%) | 0.146 (↑10.6%) | 0.140 (↑37.3%) | 0.009 (↑11.1%) | 29.59 (↑33.9%) |
| Multi-Frame | VideoPoet | 0.204 | 0.164 | 0.137 | 0.010 | 29.50 |
| Multi-Frame | Lumiere | 0.170 | 0.155 | 0.093 | 0.013 | 23.00 |
| Multi-Frame | Phantom (Ours) | 0.235 | 0.133 | 0.132 | 0.011 | 27.53 |

- Other headline numbers: VideoPhy SA/PC 47.5/37.9 vs Wan2.2-TI2V-5B 41.5/25.2; VideoPhy-2 SA/PC 27.75/71.74 vs 24.53/69.20; intro: "achieving a 50.4% PC improvement on VideoPhy, a 2.6% PC improvement on VideoPhy-2, and a 33.9% gain on Physics-IQ". **[RAW]** — [Phantom HTML](https://arxiv.org/html/2604.08503v3)

PhysVideoGenerator
- Title "PhysVideoGenerator: Towards Physically Aware Video Generation via Latent Physics Guidance"; v1 only, "arXiv:2601.03665v1 [cs.CV] 07 Jan 2026"; repo "https://github.com/CVFall2025-Project/PhysVideoGenerator". **[RAW]** — [PVG HTML](https://arxiv.org/html/2601.03665v1). Authors Siddarth Nilol Kundur Satish, Devesh Jaiswal, Hongyu Chen, Abhishek Bakshi **[SUMMARISER]** — [arXiv abs](https://arxiv.org/abs/2601.03665)
- Physics branch: "We introduce a lightweight predictor network, PredictorP, which regresses high-level physical features extracted from a pre-trained Video Joint Embedding Predictive Architecture (V-JEPA 2) Assran et al. (2025) directly from noisy diffusion latents. These predicted physics tokens are injected into the temporal attention layers of a DiT-based generator (Latte Ma et al. (2024)) via a dedicated cross-attention mechanism." Tokens: "physics tokens c_phys ∈ R^{2048×1408}, where 2048 corresponds to the flattened spatiotemporal patches (16×16 spatial × 8 temporal)"; PredictorP is "a 4-layer lightweight Transformer with hidden dimension d=512". **[RAW]** — [PVG HTML](https://arxiv.org/html/2601.03665v1)
- Same diffusion time, but regressed not denoised: "At each reverse diffusion step t, we compute a sinusoidal timestep embedding and run the learned predictor P on the current latent z_t, the text embeddings, and the timestep embedding to produce a sequence of “physics” tokens. These predicted tokens are injected into the generator via physics cross-attention, where a learned gate controls the strength of physics conditioning." Loss: "L_total = ||ε − ε_θ(z_t, t, c_text, p̂)||² + λ · ||p̂ − p_gt||²". **[RAW]** — [PVG HTML](https://arxiv.org/html/2601.03665v1)
- Frozen/trained: "The backbone is initialized with Latte-1 weights. We adopt a fine-tuning strategy where we freeze the VAE, Text Encoder, and the original Spatial Transformer blocks. We explicitly train the PredictorP module … and the newly introduced Temporal Cross-Attention layers." (Sec. 3.2.3 also says "We train the PredictorP and the diffusion temporal layers simultaneously.") **[RAW]** — [PVG HTML](https://arxiv.org/html/2601.03665v1)
- No results: "1. No Generative Quality Evaluation We did not conduct inference to assess whether the trained model produces physically plausible videos. … 2. Limited Training Scale 50 epochs on a data subset is insufficient … 3. No Ablation Studies We did not compare against baselines or ablated variants". "Physics-IQ" does not occur in the paper (0 matches); proposed future metrics are optical-flow consistency, T-LPIPS, VideoPhy and VideoPhy-2. **[RAW]** — [PVG HTML](https://arxiv.org/html/2601.03665v1)

### Inferences
- Phantom is the only one of the four papers in which the physics state is itself a diffusion/flow variable denoised with the video at a shared timestep; the Registry explicitly treats that design as a baseline ("Joint generation", adapting ReDi) and reports it weaker than clean registry tokens under its own protocol.
- Phantom's Physics-IQ numbers are on the original Physics-IQ metric (it cites Physics-IQ [28], and predates Physics-IQ Verified, June 2026), so they are not comparable with the Verified numbers in MotionCore or the Registry paper.
- PhysVideoGenerator's predictor reads the noisy VAE latent z_t (the model input), not intermediate DiT hidden states; it is a per-step regression, with no state carried across steps or frames.
- PhysVideoGenerator should not be cited for any quantitative physics result; only as an architectural precedent.

### Gaps
- Phantom: whether the physics latents use the same noise schedule/shift as the video latents beyond the shared t, the physics-branch parameter count, and the number of Physics-IQ seeds were not checked (Appendix A read only partially).
- Phantom's and PhysVideoGenerator's author lists and dates come from the fetch-tool summary of the arXiv abs pages, not raw text.
- PhysVideoGenerator: the planned ablation list mentions "w/o LoRA Full model with completely frozen backbone", implying LoRA may be used on the backbone, but the implementation section quoted above does not mention LoRA; unresolved.

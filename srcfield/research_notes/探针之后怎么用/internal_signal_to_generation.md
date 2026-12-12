# From internal signal to generation: what papers actually DO with physics / motion information found inside a video DiT (2025 – 8 Dec 2026)

Research date: 2026-12-08. Web search + page reads only. Extends (does not repeat) `../LPD DiT 相关工作调研/probing_video_diffusion_features.md` and `state_in_denoising_loop.md`.

## Evidence tags

- **[F]** arXiv full-text HTML (or ar5iv HTML) was fetched and queried through a summarising fetch tool. This is not a line-by-line read. Pages longer than about 100k characters were truncated, so appendices are often missing. Spot-check every number before quoting it in a paper.
- **[PP]** project page only.
- **[A]** arXiv abstract page only.
- **[S]** search-result snippet only (lowest confidence).
- **[N]** taken from the existing notes of 2026-12-02, not re-read today.
- "(my arithmetic)" marks depth fractions and similar numbers that I computed.

## Name / ID check of the papers in the brief

| Name in the brief | Status | ID / venue |
|---|---|---|
| Does Physics Live in the Activations? | exists, **[F] via ar5iv** (arxiv.org has no HTML version; the PDF was not opened) + [PP] | arXiv 2610.03154, 2 Oct 2026, v1 only; project page says under review at ICLR 2027 |
| Physics in 2-Steps / PhaseLock | exists, [F, truncated at 100k of 188k chars] | arXiv 2606.06361 (v2 17 Jun 2026), ICML 2026 |
| PILA | exists, [F, truncated at 100k of 139k chars] | arXiv 2606.04737, 3 Jun 2026. Real title: "Physics-Informed Video Generation via Mixture-of-Experts Latent Alignment" |
| The Invisible Hand of Physics | exists, [F] (v2) | arXiv 2606.05328, NeurIPS 2026 poster |
| LaMo | exists, [F] | arXiv 2605.23878 (v2 22 Nov 2026), NeurIPS 2026 poster. Name collision: an unrelated ICLR 2026 paper "LaMo: A Latent Motion World Model for Long-Horizon Prediction" |
| Self-Flow | exists, [F, both halves] | arXiv 2603.06507, ICML 2026 (PMLR 306). Real title: "Self-Supervised Flow Matching for Scalable Multi-Modal Synthesis" |
| VideoREPA | exists, [N] | arXiv 2505.23656, NeurIPS 2025 |
| PhysAlign | exists, [F] | arXiv 2603.13770, 14 Mar 2026 |
| Seeking Physics in Diffusion Noise | exists, [N] | arXiv 2603.14294 |

Second-hand descriptions that turned out to be wrong:
- PILA was described as "hidden state physics extraction". The paper does **not** read DiT hidden states; it reads the one-step clean-latent estimate x̂0 computed from the backbone's velocity output.
- PhaseLock uses **no** hidden states or attention either; everything happens on the video latent.
- LaMo uses **no** DiT hidden layer; both of its read-outs act on x̂0.
- Self-Flow reports **no** physics evaluation.

---

## 1. "Does Physics Live in the Activations? Localizing Physical Quantities in Video Diffusion Models" — arXiv 2610.03154 [F via ar5iv, PP]

Links: [abs](https://arxiv.org/abs/2610.03154), [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2610.03154), [project page](https://physics-in-activations.github.io/).

**Models.** Three frozen I2V DiTs: Wan 2.1 I2V 14B (40 blocks), CogVideoX-1.5 I2V 5B (42 blocks), Open-Sora 2.0 11B (57 blocks: 19 double-stream + 38 single-stream). 81 frames → 21 latent frames.

**How activations are obtained.** A simulator video is VAE-encoded, forward-noised to a chosen level, and passed **once** through the frozen DiT (first GT frame as I2V condition, empty prompt). The residual stream of every block is recorded. **Not** the model's own sampling trajectory; the paper lists this as a limitation.

**Noise grid.** σ = 0.990 / 0.909 / 0.715 / 0.500 / 0.285 / 0.137, reported as −40 / −20 / −8 / 0 / +8 / +16 dB. The values fit SNR = 20·log10((1−σ)/σ) (my inference; the paper gives no formula).

**Data and probe.** Genesis-simulated rolling, elastic collision and projectile scenes, 200 videos each. Ridge regression, 5-fold CV split by video, permutation-null mean R² −0.056. Read-out = mean over a small disk of on-object tokens (about 1–2 % of tokens; simulator supplies the position) versus a global mean; baseline = probe on the noised latent plus clean conditioning frame.

**Decodability (Table B.1, 0 dB, ROI read-out, average over 10 blocks; R², in brackets the gain over the input baseline).**

| Quantity | Wan 2.1 | CogVideoX-1.5 | Open-Sora 2.0 |
|---|---|---|---|
| Rolling speed | 0.98 (+0.14) | 0.98 (+0.13) | 0.91 (+0.13) |
| Rolling direction x | 0.99 (+0.07) | 0.99 (+0.25) | 0.87 (−0.01) |
| Rolling momentum | 0.93 (+0.45) | 0.90 (+0.40) | 0.85 (+0.33) |
| Collision approach angle | 0.54 (+0.59) | 0.33 (+0.31) | 0.03 (−0.02) |
| Collision total momentum | 0.74 (+0.24) | 0.76 (+0.54) | 0.58 (−0.01) |
| Projectile gravity | 0.92 (+0.65) | 0.90 (+0.69) | 0.61 (+0.31) |
| Projectile launch angle | 0.95 (+0.69) | 0.92 (+0.58) | 0.83 (+0.65) |

- Depth: readable from early blocks to the output, "peaks in early-to-mid layers"; no best-block table in the text. Localisation experiments use block 21 at 0 dB (0.52 depth for Wan, 0.50 CogVideoX, 0.37 Open-Sora; my arithmetic).
- Noise: at −40 dB the input baseline is at chance while activations "already resolve the base kinematics" for Wan and CogVideoX; the −40 dB R² values are only in a figure. Open-Sora needs a cleaner input.
- Single latent frame, gravity: clean latent R² 0.07–0.12, DiT activations 0.41–0.81.
- Temporal: pre-collision frames predict post-collision speed at 80 % (Wan) / 57 % / 51 % of the own-frame score; the reverse direction 67 % / 51 % / 10 %. Measured at 0 dB, block 21. **Reading future frames' tokens at pure noise is not tested.**
- Transfer to new background / shape / perspective / object count after re-fitting gain and offset on 10 videos: median R² 0.876 (Wan), 0.905 (CogVideoX), 0.295 (Open-Sora). Without recalibration 26 of 57 cells are negative. Perspective change is worst (0.54 / 0.45 / 0.05).

**Steering — the exact mechanics (Sec. 3.5, App. C).**
- Direction: a **full-resolution** probe fitted on unpooled activations; the weight is reshaped to one row per token (n_tok × d). So each token position has its own target direction; background rows are near zero.
- Only target that steers: **rightward rolling direction**.
- Layer: one block per model — **Wan block 21, CogVideoX block 3, Open-Sora block 16** (0.52 / 0.07 / 0.28 of depth, my arithmetic).
- Operation: per-token **SLERP** (rotation, norm-preserving) of the activation toward its row, fraction α = 0.275 (Wan), 0.25 (CogVideoX), 0.25 (Open-Sora). Not plain addition.
- Steps: 40 sampling steps, push applied **only in the first 10** (pure noise down to about −20 dB). CFG 6.0. Neutral prompt.
- Evaluation: 52 seeds that roll left without steering, per model. Mask R-CNN centroid tracking of the generated video; metric = fraction of seeds that become rightward.

| Condition | Wan 2.1 | CogVideoX-1.5 | Open-Sora 2.0 |
|---|---|---|---|
| Probe push (rightward) | 0.45 | 0.35 | 0.31 |
| Text prompt "rolls right", no steering | 0.30 | 0.017 | 0.04 |
| Reversed push (leftward), flipped to right | 0.00 | 0.00 | 0.00 |

- Negative results that matter for us: **pooled (mean-token) probe directions do not steer** (weak pushes do nothing, strong pushes break the video); a single vector added uniformly to all tokens does not steer; no other physical quantity (speed, gravity, momentum) could be steered; full-resolution probes overfit with 200 videos.
- No activation patching, no ablation, no comparison between the probe read-out and what the model generates.
- Project page [PP] shows a later state of the work (adds Cosmos-Predict 2.5 and LingBot-World, an occlusion test, and "joint / steering-only" directions with rates the page itself calls placeholders). It states that decodability does not predict steerability and that the steering-only direction barely predicts motion. Treat as unreviewed.

**Stated limitations.** Rigid bodies in uncluttered scenes only; off-trajectory activations; simulator-supplied positions; steering limited to one binary attribute; decodability is not evidence that the laws hold.

---

## 2. PhaseLock — "Physics in 2-Steps: Locking Motion Priors Before Visual Refinement Erases Them" — arXiv 2606.06361, ICML 2026 [F, truncated]

Links: [arXiv HTML](https://arxiv.org/html/2606.06361), [ICML page](https://icml.cc/virtual/2026/poster/66222).

- **Backbones.** CogVideoX-5B, Wan 2.1 14B, LTX-Video 2B, 4-step distilled Wan 2.1 (LightX2V).
- **Observation.** Same model, seed and condition: 2-step sample has Physics-IQ 34.02, 50-step sample 30.32, while LPIPS improves 0.23 → 0.19 (backbone for these two numbers not stated).
- **"Phase erosion".** 3D FFT of the **video latent**, low-frequency band (normalised radius < 0.4). Phase coherence with the GT latent drops about 18 % from step 2 to step 50; log-magnitude correlation drops 2–3 %. Corrupting phase by 50 % gives RAFT EPE 9.74, corrupting magnitude 1.14.
- **Signal that is read.** Not hidden states. Run 2 steps from the same z_T, take the inter-frame latent difference M_prior = z_few[2:F] − z_few[1:F−1].
- **How it changes generation ("Latent Delta Guidance").** In the 50-step run from the same z_T, at each step k add to the latent of frames 2..F: z ← z + λ(k)·(M_prior − Δ(z)), with Δ(z) the current inter-frame difference. λ0 = 0.05, linear decay to zero over the first half of the steps (0–24). First frame untouched. Training-free; cost 1.06× time, 1.02× memory.
- **Numbers (Physics-IQ).** CogVideoX-5B 30.8 → 36.0; LTX-2B 26.4 → 32.0; Wan 2.1 14B 20.9 → 28.7; distilled Wan 27.7 → 29.4. WMReward on CogVideoX 36.3 at about 5× time. PhyGenBench CogVideoX 0.46 → 0.57, Wan 0.42 → 0.51. Abstract says +6.2 average, the ICML listing says +5.1 (sources disagree).
- **Ablations.** Best prior is from 2 steps (worse with 4–10); λ0 best at 0.05; 100 steps without the method gains only about 1 point. Direct phase injection or substitution gives artefacts.
- **Limitations.** Inherits whatever the 2-step pass got wrong; helps 74 % (Wan) / 67 % (CogVideoX) of Physics-IQ scenarios; small gain on distilled models; needs an iterative sampler.

Relevance: the only paper found whose core claim is "the model has the right motion early and loses it during refinement", and whose fix is to carry the early estimate forward. It works at latent level only.

---

## 3. PILA — "Physics-Informed Video Generation via Mixture-of-Experts Latent Alignment" — arXiv 2606.04737 [F, truncated]

Link: [arXiv HTML](https://arxiv.org/html/2606.04737).

- **Backbone.** Wan 2.1 T2V 1.3B frozen; only the adapter is trained (on WISA-80K relabelled into 8 physics categories). The same adapter is applied to Wan 2.2 T2V A14B without retraining.
- **What is read.** x̂0 = z_t − σ·v_θ(z_t, t), i.e. the clean-latent estimate from the backbone's output, encoded by a small encoder E_phys(x̂0, σ). **No intermediate hidden state.**
- **"Physics attribute bank".** A 32-channel field (displacement, velocity, pressure, density, temperature, phase, strain, stress, impulse, wave slots). The paper calls them "operational field proxies", not recovered physical states. A 2-channel velocity head is the "kinematic anchor"; divergence, curl and strain come from its finite differences.
- **MoE.** 8 category experts (rigid, elastic, fluid, compressible flow, phase change, collision, thermal, optical), top-4 routing from learned logits plus an LLM prompt-parser prior; each expert writes a masked residual into the bank.
- **How generation changes.** A small decoder outputs Δv from [condition, corrected bank, v_θ]; the sampler uses **v' = v_θ + Δv at every denoising step**. No scale factor in the equations.
- **Training.** L = L_FM + λ·L_phys (expert residual losses). Not training-free.
- **Numbers.** PhyGenBench average: Wan 2.1-1.3B 0.467 → 0.615; Wan 2.2-14B 0.538 → 0.683. VideoPhy-2 joint 0.643 → 0.740 (1.3B). Ablation on PhyGenBench: capacity-matched plain adapter 0.546; without flow correction 0.507; without MoE 0.578; full 0.615.
- **Limitations.** Proxies are not calibrated physical quantities; residuals are not governing equations. Appendix limitations not read.

---

## 4. "The Invisible Hand of Physics" — arXiv 2606.05328 [F v2]: only what goes beyond probing

Link: [arXiv HTML v2](https://arxiv.org/html/2606.05328v2).

- **One causal experiment, no method.** For one block at a time, replace the block output h by h + 0.5·σ(h)⊙ε (ε Gaussian, σ(h) per-token std) **at every denoising step**, starting from the inverted noise of a plausible scene. Then re-invert the generated video and score it with the plausibility probe. Sweep over all 30 Wan blocks, 180 scenes. Measured quantity is only the shift of the probe score; video quality and object motion are not measured; numbers are in a figure only.
- **Result.** Most sensitive blocks: Wan-1.3B blocks 0–8 (peak around 3–5); CogVideoX-2B early blocks; LTX-2B bimodal (early and late). The paper notes that the most decodable blocks (about 0.6–0.73 depth) are **not** the most causally sensitive ones.
- **No use of the probe for generation.** Conclusion: "Future work could leverage these signals for physics-aware guidance".
- **The "know more than they show" gap is asserted, not measured**: no plausibility measurement on generated videos is compared with the internal signal.

---

## 5. Alignment / prior papers (one paragraph each)

**LaMo — arXiv 2605.23878, NeurIPS 2026 [F].** [arXiv HTML](https://arxiv.org/html/2605.23878). Nothing is aligned to a hidden layer. The "latent motion prior" is the distribution of τ-step differences of clean VAE latents (τ = 2). Two read-outs, both on the clean-latent estimate x̂0: (i) training loss "Motion Drift" matches the spatial mean of the latent difference of x̂0 to that of the data (scale-normalised, weight 0.4); (ii) at sampling, a 10M-parameter CNN predicts the latent difference from x̂0, and the gradient of ‖x̂0(i) + f(x̂0(i)) − x̂0(i+τ)‖² is subtracted from the CFG noise prediction (weight 25, active on 43 of 50 steps). Backbones CogVideoX-2B (full fine-tune) and 5B (LoRA r=128). VideoPhy SA / PC: 2B 60.5 / 25.6 → 67.2 / 31.4 (VideoREPA 64.2 / 29.7); 5B 70.0 / 32.3 → 73.0 / 41.0 (VideoREPA 72.1 / 40.1). VideoPhy2 PC 68.0 → 75.4 (2B). Ablation (5B setting; the baseline row of that table is 64.8 / 35.2, full 73.0 / 41.0): drift loss only 71.8 / 39.0, guidance only 68.9 / 38.4; **editing z_t directly instead of the noise prediction is worse than baseline (62.8 / 31.6)**; dense per-pixel motion loss also worse (64.2 / 34.6). Transfer to Wan2.2-5B is flat (PC 30.52 → 29.65). Limits: latent differences mix object motion, camera motion and lighting; spatial mean hides local or opposing motion.

**Self-Flow — arXiv 2603.06507, ICML 2026 [F].** [arXiv HTML](https://arxiv.org/html/2603.06507). Self-distillation without an external encoder: tokens get two different noise levels (mask ratio 0.1 for video), the student sees the mixed-noise input, an EMA teacher sees the input at the lower of the two noise levels; the student's features at depth 0.3·D (through an MLP head) are aligned by cosine similarity to the teacher's features at 0.7·D, loss weight 0.8. Video model 625M parameters, 6M videos: FVD 47.81 vs 50.95 vanilla, 49.59 REPA-DINOv2, **53.55 with V-JEPA 2 alignment and 51.52 with Depth Anything 3 (both worse than vanilla)**. **No physics or motion metric is reported**; temporal claims are qualitative. Any "physics gain" attributed to Self-Flow in a survey is not in the paper.

**VideoREPA — arXiv 2505.23656, NeurIPS 2025 [N].** Token Relation Distillation: pairwise token-similarity matrices (spatial and temporal) of CogVideoX hidden states at **layer 18** are matched to those of VideoMAEv2; direct REPA-style feature alignment damaged the pretrained model. Fine-tuning. VideoPhy SA / PC: CogVideoX-5B 70.0 / 32.3 → 72.1 / 40.1; 2B 60.5 / 25.6 → 64.2 / 29.7; VideoPhy2 PC 67.97 → 72.54. See the existing notes for details.

**PhysAlign — arXiv 2603.13770 [F].** [arXiv HTML](https://arxiv.org/html/2603.13770). Wan2.2-I2V-14B with LoRA (rank 32, separate high- and low-noise experts), trained on 3K Blender rigid-body videos. (i) Hidden states of **DiT block 16** (MLP projection, trilinear resize) are aligned to frozen **V-JEPA 2 ViT-L** by a margin L1 loss between token-token cosine-similarity (Gram) matrices (margin 0.1, weight 0.25). (ii) A depth head on blocks 12 / 16 / 20 / 24 is supervised with Blender depth. Physics-IQ 38.1 vs 34.5 (Wan2.2 + LoRA) and 32.3 (CogVideoX-5B). Own metric PIS (SAM 2 centroid acceleration / velocity consistency) a_x 0.632 vs 0.520 (Wan2.2); ablation a_x: LoRA only 0.531, without feature alignment 0.597, without 3D alignment 0.611. DINOv3 as teacher is worse than V-JEPA 2 on motion metrics. Limits: gains mostly on rigid bodies; PIS is 2D.

---

## 6. Follow-ups to "Seeking Physics in Diffusion Noise" (2603.14294)

- Found citing it: **2610.03154** (lists it as "probes as a ranking signal", intervention-adjacent). That is the only confirmed citation from my searches [F for 2610.03154's related work].
- Same idea, not confirmed to cite it: the Physical Registry selector (2610.16365, [N]); "Early Readability of Trajectory Quality in Diffusion Driving Planners" (2611.19684, [S], driving planners, linear probes on intermediate states used to rank candidates).
- A citation crawl was not possible with the tools available; absence of more follow-ups is weak evidence.

---

## 7. Other work that intervenes on internals of video diffusion transformers

### 7a. Causal analysis of motion (closest to an activation-patching study)

**"Why Do Video Diffusion Models Violate Physics? Unveiling the Flaws in Attention Mechanisms" — arXiv 2609.23658, 20 Sep 2026 [F, both halves].** [arXiv HTML](https://arxiv.org/html/2609.23658).
- Model: Wan2.1-T2V-1.3B (30 layers × 12 heads); 14B only qualitative.
- Causal method: **attribution patching** (first-order approximation of activation patching) and zero / mean ablation of **cross-attention heads**. Corrupted run = prompt of the same format with different or opposite meaning. Metric = over object-region positions, dot product of the post-intervention conditional velocity with the clean (conditional − unconditional) velocity difference. Applied at each of the **first 5 of 50 steps** separately; head contribution reported at step 2.
- Findings: cross-attention to the object token converges to a trajectory-shaped map around step 5. Four head types; only "type 3" heads (fast convergence and high contribution) collapse the trajectory when ablated; heads with a clear trajectory pattern but low contribution do not matter (pattern ≠ causal role). Layers 0–1 matter for initialising motion; layer 15 heads H0 / H2 / H5 are named examples. Physics-related components are mostly attention, not FFN.
- Diagnosed flaw (self-attention): RoPE makes attention decay too fast with spatial distance, so a region attends to nearby regions in all frames ("spatial anchoring"); an implausible candidate position that wins in the first steps suppresses plausible ones (example: ball frozen in mid-air).
- Fix: scale the height / width RoPE frequencies by λ < 1 for queries and keys. Training-free: only in the first 5 steps (λ about 0.70). Trained: LoRA with oversampling of the first 10 % of timesteps on WISA-80K.
- Numbers (VideoPhy, 343 prompts, human judges; SA / PC): base 53.64 / 29.45; + modified RoPE (training-free) 57.43 / 39.94; VideoREPA 56.56 / 37.90; LoRA + modified RoPE 64.72 / 41.98. Prompt refinement alone gives 80.47 / 44.31.
- Limits: head classification from **one prompt and one seed**; no simulator ground truth (the reference trajectory is the model's own final cross-attention map); no layer × step map in the text that was read; learnable λ did not help.

**"Source Motion Forcing for Trajectory-Consistent Causal Video Generation" — arXiv 2612.10325, 7 Dec 2026 [F].** [arXiv HTML](https://arxiv.org/html/2612.10325). The most relevant new paper; it appeared the day before this search.
- Setting: **block-causal autoregressive** Wan2.1-T2V-1.3B (30 blocks, KV cache), fine-tuned on billiards and parabolic-motion data. The state studied is the **clean history tokens that write the KV cache**, not noisy future tokens.
- Causal experiments on Wan (10 collision scenes, fixed noise): interpolating the incoming ball's cached **values** between a static and a moving run changes the struck ball's displacement monotonically; swapping **keys** sharply reduces it; resetting values one depth band at a time hurts most in **L11–20** (vs L1–10 and L21–30). **Zeroing the low-dimensional subspace found by a velocity probe leaves most motion intact; removing its complement collapses motion.**
- Toy model (4-layer causal transformer, 16×16 grid, 256 scenes), interchange patching at the history token: patching the L3 hidden state shifts the prediction in 224 / 256 scenes; patching one head's full key 222 / 256; **a minimum-norm edit along the linear probe direction 0 / 256**. Velocity R² at L3: history tokens 0.95, future destination tokens 0.45.
- Method: auxiliary loss on the post-block-20 clean-history hidden state; an MLP head (training only) predicts normalised 2D offsets from each source patch to where it will be in the next chunk; weight 100; full fine-tune. Inference unchanged.
- Numbers: parabolic motion success 37.99 % (flow matching) → 48.32 %, ADE 16.99 → 12.69 px (VideoREPA 38.34 %; supervising the destination tokens instead 39.39 %). Depth ablation L10 45.40, L17 46.29, **L20 48.32**, L21 48.28, L30 46.22. Billiards (GT tracks from TAPNext++): ADE 21.01 → 20.33 single-view, small gains.
- Limits: rigid bodies only; small gains on billiards; needs 2D motion targets. Does not measure a decodable-versus-generated gap.

**"Demystifying Video Reasoning" — arXiv 2603.16870 [F v2].** [arXiv HTML](https://arxiv.org/html/2603.16870v2). Wan2.2-I2V-A14B fine-tuned for reasoning tasks. Noise injected into all frames at one step drops the score from 0.685 to below 0.3, most sensitive around steps 20–30. One interchange example: swapping the hidden state of **layer 20 (caption says 21) at step 0** between two configurations flips which object the model moves. Training-free use: average hidden states of layers 20–29 over three seeds at the first step: 0.685 → 0.716 (layers 0–9: 0.688). No layer × step sweep; one example, one model.

### 7b. Steering video DiT activations (not motion-specific unless noted)

- **STAS, "Steering Video Diffusion Transformers with Massive Activations" — arXiv 2603.17825 [F].** One hidden dimension per model carries very large values at first-frame and frame-boundary tokens. Training-free: at one block (Wan block 9, CogVideoX 8, LTX-2 7), for the first 20 steps, set that dimension at those tokens to α × its maximum (α 1.2–2.5). Small gains: VBench Wan2.1 81.39 → 81.76; FVMD CogVideoX 14647 → 13291; may slightly reduce motion. [arXiv HTML](https://arxiv.org/html/2603.17825)
- **LA-LQR, "Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control" — arXiv 2606.04775 [F, truncated].** Closed-loop steering over all layers and steps in a 64-dimensional contrastive subspace, control added to **text-token embeddings**; concepts and safety only (violation rate 36.9 % → 14.6 % on Wan). No motion or physics. [arXiv HTML](https://arxiv.org/html/2606.04775)
- **TokenDial — arXiv 2603.27520 [F].** Learned additive offset on video patch tokens of a frozen DiT (on Wan 2.1: added to the self-attention residual in each block), gated by a soft mask from early cross-attention; includes **motion-magnitude sliders** trained with an optical-flow scaling loss. Controls speed / intensity, not trajectories. [arXiv HTML](https://arxiv.org/html/2603.27520v1)
- **Encoder-only neighbours (no generation):** "Interpreting Physics in Video World Models" (arXiv 2602.07050 [F]; V-JEPA 2, VideoMAE-v2; steering direction at layer 8 needs about 20 orthogonal probe directions to work, a single probe direction does little; ablating local attention in the "Physics Emergence Zone" drops direction R² 0.97 → 0.14). "Causal Physics Steering in Video World Models via Concept Activation Vectors" (arXiv 2605.24322 [F]; VideoMAE-base; effect measured with the same probe that defines the vector, so circular).
- **Human-motion diffusion, methodological warning:** "Probing Physics in Motion Diffusion Models Against Their Own Estimate" (arXiv 2611.24423 [F, truncated]). Along the model's own sampling path, the layer activations add almost nothing over a tuned read-out of the model's **own x̂0 estimate** at the same step (gain in R² ≤ about 0.01 for balance and flight; +0.08 for fall rate of jumps during the first two fifths of sampling). The usual comparison (probe on activations vs linear read-out of the estimate) overstates "hidden knowledge". [arXiv HTML](https://arxiv.org/html/2611.24423)

### 7c. Reading the forecast without rendering

- **DreamTraj — arXiv 2608.00486 [F].** Frozen Wan2.2-I2V-A14B, sampling stopped at **step 16 of 40**; reads query–key attention of block 28 head 32 plus pooled hidden states of blocks 0 / 19 / 39; a trained 7.1M flow-matching reader outputs 6-DoF object trajectories. The reader is trained partly on trajectories extracted from the fully generated videos. 6.4 cm ADE overall; 4.6× faster than generate-then-extract. Nothing is written back. [arXiv HTML](https://arxiv.org/html/2608.00486)

### 7d. Training-free motion control that manipulates internal quantities (brief)

| Work | Internal quantity | Layers / steps | Status |
|---|---|---|---|
| MotionClone (2406.05338, ICLR 2025) | sparse top-k temporal-attention weights of a reference video, used as a guidance loss | temporal-attention layers (U-Net); representation from one step (t about 200–600), guidance in early steps | [S] |
| DiTFlow (2412.07776, CVPR 2025) | Attention Motion Flow = argmax displacement of cross-frame Q–K attention | CogVideoX-5B block 20, 2B block 15; latents (or positional embeddings) optimised in the first 20 % of steps, 5 Adam steps each | [F] |
| HALO (2607.11081) | displacement maps from motion-specific heads + value injection from low-entropy "structure" heads | CogVideoX layers 14–27; latent optimised for 12 steps. No head ablation | [F, truncated] |
| QWERTY (2607.01869) | first-frame **query** features warped to target positions (after spatial RoPE, before temporal RoPE) | all blocks, first 5 steps, Wan 2.2 TI2V-5B | [F, truncated] |
| DyMoS, "Rebalancing Reference Frame Dominance" (2605.19398) | subtract γ from attention logits toward reference-frame keys | all self-attention layers, first about 20 % of steps; Dynamic Degree Wan 2.2 51.7 → 64.8 | [F, truncated] |
| "Characterizing Motion Encoding in Video Diffusion Timesteps" (2512.22175) | no layer analysis; motion fixed in t ∈ [1000, 700–950] | used to restrict a motion LoRA to those steps | [F] |
| VideoJAM Inner-Guidance, DiffTrack CAG, FlowMo, MOFT, IMAP | see existing notes | | [N] |

Common pattern: every one of these acts in the first 10–25 % of the sampling steps, and those that work on DiTs use attention (queries, keys, logits) rather than adding a vector to the residual stream.

### 7e. Checked and not relevant

2610.31983 (probing V-JEPA 2 / VideoMAE only, [A]); 2611.25626 "Physical Laws without Physics Loss?" (input-level counterfactuals with simulator GT, no hidden-state work, [F]); 2612.04959 (KV-cache retention for identity consistency, [F]); 2603.14320 "Early Failure Detection and Intervention" (uses x̂0 previews + CLIP, [F]); 2611.22314 "Inertial Video World Models" (autoregressive token model with explicit memory, not a DiT, [F]); 2609.31654 (head specialisation during Open-Sora training, [A]); D-Scope 2609.39625 (SAE steering, image DiTs only, [A]); EraseSAE 2609.03629 (SAE concept erasure in T2V, [S]); 2608.15156 and 2609.21787 (rank-4 counterfactual "carriers" in a 192-d recurrent world model, [A]); FORCE 2611.00023 (slot-based world model, [A]); Causal-JEPA 2602.11389 (object-level latent masking in a JEPA world model, [S]).

---

## 8. What the collected evidence says about the three options (my reading, not a published result)

- **Decodable is not the same as causally used — three independent results.** (i) 2610.03154: pooled probe directions do not steer; only one binary attribute steers; the steering layer of CogVideoX (block 3) is far from the well-decodable mid layers. (ii) 2612.10325: zeroing the probe subspace leaves motion intact, a minimum-norm probe edit changes 0 of 256 predictions, while patching the whole hidden state changes 224. (iii) 2606.05328: the most decodable blocks are not the most sensitive ones. So a write-back restricted to the probe direction at the 65–85 % depth layers has direct negative precedent; patching full hidden states (interchange) has positive precedent.
- **What worked when someone did steer:** per-token directions (not pooled), a norm-preserving rotation, only at high noise (first quarter of the steps), and a success rate of 31–45 % on a binary attribute.
- **Control that a reviewer can now demand:** compare the hidden-state forecast against a tuned read-out of x̂0 at the same step (2611.24423) before claiming the hidden state "knows more than it shows".
- **Baselines that do not touch hidden states** and still gain about 5 Physics-IQ points: PhaseLock (carry the 2-step latent difference forward), LaMo guidance, PILA's velocity correction.
- **Where the causal carrier of motion was found so far:** attention (cross-attention heads in the first 5 steps; cached values in blocks 11–20 of a causal Wan; RoPE phase of keys), not a low-dimensional residual direction.

---

## 9. What nobody has done (as far as these searches show)

Scope of the claim: about 28 searches and about 45 page reads on 2026-12-08, English only, US search index, no citation crawl. "Not found" means not found by these searches.

**(a) A layer × noise-level causal map (patching) for object motion in a video DiT — NO full instance found. Partial instances found:**
- 2609.23658: attribution patching of cross-attention heads, first 5 steps only, one prompt and seed, no simulator GT, no published layer × step map.
- 2612.10325: value-reset by three depth bands (L11–20 strongest) in a causal Wan, on clean history tokens, no noise axis; full interchange patching only on a 4-layer toy.
- 2606.05328: per-block noise injection at all steps, effect measured on a plausibility probe, not on object motion.
- 2603.16870: one layer-swap example at step 0.
- 2610.03154: steering at one hand-picked layer per model.
No paper sweeps block × noise level with interchange patching and scores the effect on object trajectories against simulator ground truth.

**(b) Writing an externally evolved object state back into the same layers where the model's own forecast is decodable — NOT found.** Nearest: 2610.03154 writes a static probe direction (not an evolved state) at a layer chosen for steering; Physical Registry [N] feeds an external V-JEPA forecast as extra tokens through all layers; 2612.10325 supervises block 20 during training but writes nothing at inference; Track4Gen [N] adds refined features back at the same block and same time; PILA, PhaseLock and LaMo correct the output velocity or the latent.

**(c) Measuring the gap between the internal forecast and the realised video on simulator ground truth — NOT found.** 2606.05328 asserts the gap without measuring it. 2610.03154 uses simulator GT but only on forward-noised GT videos and says so in its limitations. DreamTraj trains a reader on the realised videos' trajectories but reports no gap and has no simulator GT. Physical Registry [N] reports feature-space cosine between its forecast and the generated video (0.764 initial, 0.974 terminal), not object positions. 2611.24423 does the "activations versus own estimate" comparison properly, but for human-motion diffusion.

**(d) Training objectives that make a decodable state causally used (counterfactual / interchange consistency) — NOT found for video diffusion.** Nearest: 2612.10325 (auxiliary supervision of the source state at a layer shown to be causally relevant; no counterfactual term); Causal-JEPA (object-level latent masking, JEPA world model, [S]); 2608.15156 (recurrent world model trained on factual and edited trajectories, rank-4 patch interface, [A]). Alignment losses (VideoREPA, PhysAlign, Self-Flow) shape representations but never test or enforce causal use.

## 10. Could not verify / open items

- 2610.03154: read through ar5iv's HTML conversion, not the arXiv PDF; −40 dB R² values and best-block indices are only in figures.
- PhaseLock, PILA, HALO, QWERTY, DyMoS, STAS, LA-LQR, 2611.24423: second half of the page (appendices) not read.
- PhaseLock headline gain: 6.2 (arXiv abstract) versus 5.1 (ICML listing).
- LaMo training length: "22k steps" in one place, "2,000-step budget" in another.
- MotionClone layer indices: not retrieved.
- Whether later versions of 2610.03154 (project page content) add patching experiments: unknown.
- Papers from the last two weeks may be missing from the search index; 2612.10325 was found only by a lucky query.

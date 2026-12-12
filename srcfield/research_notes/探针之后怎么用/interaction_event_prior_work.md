# Interaction-EVENT supervision of video-DiT hidden states: how close is prior work? (2024 – 8 Dec 2026)

Research date: 2026-12-08. Web search + page reads only. No local PDF was opened.

The idea being checked: the unit is the interaction **event**, not the dense trajectory. Align / supervise video-DiT hidden states (at the layers where the forecast is decodable) to event variables — (1) which object pair contacts, (2) time-to-contact, (3) velocity change at contact, (4) which object is set in motion next (causal chain) — and show the generator causally uses them (edit an event -> the video changes).

## Evidence tags

- **[F]** arXiv HTML full text was fetched and queried through a summarising fetch tool. This is not a line-by-line read. Pages over about 100k characters were truncated, so appendices are often missing (stated per paper). Spot-check every number before quoting it.
- **[F-ar5iv]** same, via ar5iv (arxiv.org had no HTML version).
- **[PP]** project page only. **[A]** arXiv abstract page or conference poster page only. **[S]** search-result summary only (lowest confidence).
- Section references are those returned by the fetch tool.

## Verdict in five lines

1. I found **no paper** that supervises or aligns video-DiT hidden states with event-level interaction variables (contact pair, time-to-contact, velocity change at contact, next-object-in-chain).
2. Hidden-state alignment for physics exists, but its targets are dense: point tracks, token-relation matrices from V-JEPA 2 / VideoMAEv2, VLM features (VideoREPA, MiMaAlign, PhysisForcing).
3. Collision quantities are **probed** in frozen video DiTs (momentum, approach angle, pre/post-contact speed), but contact time and "which ball is hit" are explicitly not probe targets, both balls are already moving, and steering was shown only for rolling direction (2610.03154).
4. Editable **pair-level** interaction latents exist only outside video DiTs (FORCE: slot model, springs, contact explicitly excluded).
5. The "bidirectional cannot compute collision chains, autoregressive can" argument already exists with theory and a toy experiment (Seriality Gap, 2607.13031). Chain-level benchmarks exist (CausalCascade, DominoChainBench) but none splits struck-from-rest objects from already-moving ones or reports error per chain position.

---

## 1. FORCE (arXiv 2611.00023) [F]

Title: "FORCE: Factorized Object Relations for Counterfactual Editing in Video World Models" (Sood, Lee; UMKC).

| Question | Answer (section) |
|---|---|
| Interaction representation | One **8-dim relation latent per ordered object pair** m_ij, from an MLP relation encoder over pair features in a 16-frame window, symmetrised. Held **fixed for the whole rollout** (time-invariant). A linear head maps it to two coefficients (alpha_ij, beta_ij) of a central, equal-and-opposite force f_ij = (alpha*‖d_ij‖ − beta)·û — i.e. a spring-like force law, not a field and not an event (§3.3–3.4, Eq. 2). |
| Labels | **No simulator state in training** (simulator used only as evaluation reference). Slots trained self-supervised on frozen DINOv2 features; velocities from Farnebäck flow pooled under slot masks; relation stage minimises position error over a 5-step free rollout against the model's own cached positions (§3.1–3.2, §3.7, Alg. 1). |
| How it enters the video generator | It does not. It is a **slot-based predictor** (frozen DINOv2-S/14, slot attention K=5, relation encoder, fixed integrator). A slot-conditioned diffusion decoder renders frames **for figures only**; no reported number passes through it (App. I). |
| Backbone | DINOv2-S/14 + slot attention. Not a video diffusion model / DiT. |
| Data | Custom 2D simulator: four objects in a unit box, **two springs**; 400 simulations of 3000 frames plus 80 held-out (§4.1, App. A). |
| What is evaluated | Four edit types (remove / change / transfer / introduce a relation), scored in **state space** against the simulator's counterfactual by an effect-based score (coverage × cosine, Eq. 4). Held-out, 5 seeds: Remove 0.189, Change 0.372, Transfer 0.200, Introduce 0.286; same architecture on exact positions: 0.628, 0.630, 0.571, 0.848 (Table 1). Relation-graph AUC 0.826 held-out (§4.2). |
| Collision outcome / triggered objects | **Not evaluated.** The paper restricts itself to persistent relations; §5 says brief interactions such as contact need a different form. |
| Read from / aligned to DiT hidden states | No. |
| Is the variable causally used | Yes within its own model: edits are direct writes to (alpha, beta) followed by a rollout; controls include wrong-pair edit, re-derived latent (Remove drops to 0.040), edit-direction prior. Caveat stated by the fetch summary: distance-only selection matches or beats the learned selection on three of four edits (§4.3). |
| Stated bottleneck | Perception: measured centroid error 3.80 px versus a cliff near 1.725 px (§4.4). |

Relation to our idea: same *object-pair, editable* framing; different everything else (no DiT, no contact, no time-to-contact, no chain, no pixel-level evaluation, 2D springs).

---

## 2. The six named dynamics-state papers

### MotionCore (arXiv 2611.08904) [F, first 100k of 116k chars]
- **State:** 14-dim explicit object state (position, velocity, angular velocity, two proxy radii, symmetry axis) plus a latent neural-operator scene state Z ∈ R^{256×32} from a frozen occupancy encoder (§4.1, §5.1).
- **Supervision:** simulator ground truth (about 6,000 Kubric rigid-body videos, MOVi-Spheres 1200 scenes); free-running rollout losses on p, v, ω (Eq. 12). Never trained through the diffusion objective (§5.2).
- **Conditioning:** input-level only. Predicted centres move a reconstructed mesh, rasterised to an inverse-depth control video for frozen Wan2.1-VACE-1.3B; a second setup uses **MiniMax-H3** (§5.1, §6.1). No hidden-state injection or alignment.
- **Interaction:** **explicit contact module** — static-surface response, dynamic-pair response, positional support correction, with learned friction / restitution coefficients and a jointly trained collision operator. Contact label: pair or floor is positive when the minimum gap over 240 Hz frames ≤ 0.02 (App. B). **No collision-specific metric**.
- Numbers seen: Physics-IQ-Verified rigid subset, 4 seeds: Wan2.1-VACE 20.05 → 30.27; MiniMax-H3 39.36 → 44.62 (Table 1).

### PhysCtrl (arXiv 2509.20358, NeurIPS 2025) [F, first 100k of 132k chars]
- **State:** 3D point trajectories, 2048 points per object, 24 future frames (§4.1.1, App. A).
- **Supervision:** simulator teacher — MPM and a rigid-body solver, 550K object animations.
- **Conditioning:** trajectories projected to a 2D tracking video that drives Diffusion-as-Shader (§4.2).
- **Interaction:** single object + floor. Only contact term is a floor-penetration loss (Eq. 10). Multi-object is one preliminary experiment (object dragged into a cube, 93.70% vIoU); authors say multi-object is left for future work (§6, §7).

### Seeing the Unseen (arXiv 2611.00293, NeurIPS 2026) [F]
- **State:** about 3,000 particles per scene lifted from one image (MoGe-2, SAM3, SAM 3D); particle graph with radius-0.08 edges; PGDS = encode–process–decode GNN, 10 message-passing rounds, predicts per-particle velocity (§3.2, App. D.1).
- **Supervision:** simulator teacher — Physion++ (about 16K ThreeDWorld samples), MSE on particle velocity (Eq. 2).
- **Conditioning:** two 2D track videos (reference-visible tracks, future-emergent tracks), VAE-encoded and channel-concatenated to the noisy latent of Wan2.2-TI2V-5B, zero-init new channels (Eq. 3, App. D.2).
- **Interaction:** emerges from message passing; no dedicated collision module or loss. "Invisible motion" means points **hidden in frame one and revealed later** (visibility), *not* objects that start moving after being hit. Own benchmark has Domino / Collision / compositions (350 samples) but is scored only by a VLM auto-rater (SA / PC), not by event or chain metrics.

### PHANTOM (arXiv 2604.08503) [F]
- **State:** sequence of V-JEPA 2 embeddings ("latent physical dynamics") (§4.2).
- **Supervision:** self-supervised; target is V-JEPA 2 embedding of the video. No simulator, no labels.
- **Conditioning:** a second flow-matching branch mirroring frozen Wan2.2-TI2V-5B, coupled by dual cross-attention at matching depths; joint denoising of video and physics latents (Eqs. 4–9).
- **Interaction:** not treated specifically. Numbers seen: Physics-IQ single-frame 22.10 → 29.59; VideoPhy PC 25.2 → 37.9 (Tables 1–2).

### NewtonGen (arXiv 2509.21309, ICLR 2026) [F]
- **State:** 9-dim per-object state [x, y, vx, vy, θ, ω, s, l, a]; linear second-order neural ODE + residual MLP (§3.2, §4.1).
- **Supervision:** custom Python simulator, 100 "physics-clean" videos per motion type; states extracted with SAM2 (§4.2, §5.1).
- **Conditioning:** states → optical flow → Go-with-the-Flow warped noise (§4.3).
- **Interaction:** explicitly **unsupported**. Appendix F Q4: designed for continuous dynamics, collisions / rebounds would need event-based ODEs; Q5: each object predicted independently; Limitations (§7) name multi-object interaction.

### PhysOPSD (arXiv 2611.12411) [F, first 100k of 111k chars]
- **State:** none inside the model. "Privilege" is a simulation program written by a coding agent, rendered into a dense draft and an abstract draft (wireframe primitives + centroid trajectories) (§4.1–4.3.1).
- **Supervision:** on-policy self-distillation — EMA teacher sees the drafts, student sees text only; velocity matching on outputs (Eqs. 4–5). Backends MuJoCo / Genesis / Blender.
- **Conditioning:** only during training (teacher side). Controlled pairs differing in one physical parameter under **shared initial noise** to isolate physics from sampling randomness (§4.3.2).
- **Interaction:** no dedicated loss; contact topology is retained in the abstract draft. No hidden-state alignment (§4.3). Backbones UniVideo, OmniWeaving; VideoPhy-2 All 63.1 → 67.3 (Table 1). Note: the text is inconsistent between "3K" and "33K" samples.

**Common pattern of all six:** dynamics live in a separate model or a side branch and reach the video model as an input-level control signal (or a distillation target). None reads, aligns or edits video-DiT hidden states at event level; only MotionCore models contact explicitly, and it does so outside the DiT.

---

## 3. Targeted search

### (a) Supervising / aligning / probing video-diffusion hidden states with contact, collision, time-to-contact, event or interaction-graph variables

Closest things found:

| Work | What it does | What it does not do | Tag |
|---|---|---|---|
| **Does Physics Live in the Activations?** (2610.03154) | Linear (ridge) probes on frozen Wan 2.1, CogVideoX-1.5, Open-Sora 2.0, labels from simulator / analytic solutions. Collision scene: two balls, **both moving**, elastic. Targets: total momentum, approach angle, total KE, total mass, per-ball pre/post-collision speed, direction, momentum over time (§2.1, App. B.1). R² at 0 dB averaged over blocks (global / object-ROI): approach angle Wan 0.33 / 0.54, CogVideoX 0.06 / 0.33, Open-Sora −0.04 / 0.03; total momentum Wan 0.82 / 0.74 (Table B.1). **Anticipation**: pre-contact frames predict post-contact speed at 80% (Wan), 57% (CogVideoX), 51% (Open-Sora) of own-phase score (§3.3). Steering by rotating activations toward the probe direction. | **Contact time and which ball is hit are not probe targets.** No stationary-struck object. **Steering only on rolling direction**, none on collision quantities (§3.5, §4). No training-time alignment proposed. Authors: probes read states, not whether the law holds. | [F-ar5iv] + [PP] + [A] |
| **VideoREPA** (2505.23656) | Token-relation distillation: L1 between pairwise token similarity matrices of DiT layer 18 (via MLP) and VideoMAEv2 (§3.3). Also a **Physion object-contact-prediction probe**: logistic regression on CogVideoX layer-18 features predicting future contact, "roll" and "contain" subsets (App. B). | No explicit contact / event label in training. OCP accuracies only in Figure 1 (no numbers in text). | [F] |
| **MiMaAlign** (2610.16482) | Micro alignment (Neural-ODE motion features over VideoMAEv2) at layer 8; macro "event" alignment to Qwen2.5-VL hidden states prompted on interactions / causal dependencies at layer 18; both via relation matrices (§4.2). Physion OCP used to compare motion teachers (dominoes 71.7 vs 69.2). | "Event" = VLM semantic features, not physical event variables. No labels. | [F] |
| **PhysisForcing** (2606.28128) | Two losses on one mid DiT block (block 20 of Wan2.2-I2V-A14B): soft-argmax point-track prediction vs CoTracker3, and relation matrices vs V-JEPA 2, restricted to "physics-informative regions" (§3.2–3.3). | Regions are chosen by a **motion × inverse-depth heuristic**, not contact detection (§3.1). No discrete contact variable, no time-to-contact. | [F, 100k of 112k] |
| **UATU — "What if …? Interventional Resimulation"** (2612.02444) | Training-only MLP head on **intermediate tokens of the dynamics-encoder side branch** predicts future occupancy of the forced object from simulator silhouettes (§3.6, Eq. 3). Counterfactual **removal of the interacting object** and 3D force interventions, scored by ATE on affected objects and a Response Ratio (+0.307 vs −0.874 VOID) (Tables 1–2). Data: Kubric + PyBullet "tetrads". | Supervised variable is per-object occupancy, not an event. Interventions are **inputs** (force blob, mask), not hidden-state edits. No collision-timing or triggered-object metric. | [F, 100k of 213k]. A search summary said the paper suggests probing DiT representations with collision timestamps; **I did not find that sentence** in the part read. |
| **Event-Driven Video Generation (EVD)** (2603.13402) | Event head on the final DiT token features outputs a per-token activity field that **gates the CFG update** at sampling (Eqs. 7–12). | "Event" = "an interaction is happening here/now", self-supervised from latent change; no pair, timing or velocity variable; no edit-event experiment. | [F, 100k of 229k] |
| **Causal Writability** (2609.15980) | Activation edits on observed-frame tokens at a single block redirect decoded motion; "closure" depth after which edits stop working; reproduced on fine-tuned Wan 1.3B. | Scenes are spring / pendulum / free fall. **No collisions or interactions.** | [F, 100k of 108k] |
| **Invisible Hand of Physics** (2606.05328) | Probes for plausibility (IntPhys, InfLevel) and for x0, v0 of parabolic motion on WAN-1.3B / LTX-2B / CogVideoX-2B along inverted trajectories. | No contact / collision event probe; probe not used to steer. | [F] |
| **Seeking Physics in Diffusion Noise** (2603.14294) | Verifier on layer-10 features at t ∈ {600, 400} picks among 4 seeds; labels = VideoPhy PC. | Plausibility score only. | [F] |
| Event-Conditioned Diagnostics (2606.28455) | Probes event regime and contact-aligned structure; projection ablations. | Models are GRU / Transformer-lite / RSSM-lite **object-state** world models, not video diffusion. | [A] |
| PhySpark (2612.08573) | Joint video + 3D-state DiT; energy / momentum losses on decoded 3D state; collision restitution MAE (video) 0.459 → 0.236 (Table 1). | No hidden-state alignment; collisions not treated separately. | [F, 100k of 168k] |
| IMPACT (2611.01372) | Resolves first contact time inside each step; impact-time error and impact F1 metrics (TE 0.0261, F1 0.530). | Single sphere on a plane; sampling-time latent guidance; no hidden states. | [F] |
| The Latent Clock (2611.39271) | Collision failure predicted from relative displacement per latent group; fix by non-uniform frame times + rebound loss in the tokenizer (failure 28.1% → 4.8% on its own 33M model). | Not about hidden states. Useful confound: temporal VAE compression alone can destroy a contact. | [F] |

**Not found:** any work that uses time-to-contact, contact-pair identity, velocity change at contact, or next-object-in-chain as an alignment / supervision target for video-DiT hidden states; any probe of time-to-contact or "which object gets hit" in a video DiT; any interaction-graph alignment loss.

### (b) Evaluating objects set in motion by a collision; error versus causal-chain depth

| Work | What is measured | Gap | Tag |
|---|---|---|---|
| **CausalCascade** (2610.15562) | 50 Blender scenes with event graphs (267 nodes incl. motion onset, contact, tipping; 226 "leads_to" edges); 9 I2V models; counterfactual variants. Table 9 (Wan2.2-I2V-A14B, level 1): event occurrence 0.371, causal pathway 0.140, temporal ordering 0.148, outcome 0.080. Earliest failure is foundational in 84.4% of audited rollouts (§5.3). | **No stratification by chain depth or by cascade role; no still-vs-moving split** (checked in the first 200k of 367k chars). One seed per case. VQA-judged. | [F, partial] |
| **DominoChainBench** (in DominoPlanner, 2612.02403) | 84 tasks; topologies single collision / serial chain / fork / merge. Each causal edge is verified only if B moves, starts after A, within a delay window, touching A at onset (§4.2). **Depth** = consecutive verified prefix as % of chain length. Direct generation: CCS 0.09 (LTX-2.5), 0.02 (Wan2.1-VACE-1.3B); Depth 22.7 and 12.0 (Table 1). | Only aggregate Depth; **no per-link-position table** in the text read. Judges are VLMs. The method is external planning + control video, no hidden states. | [F, both halves] |
| **TourPhysics** (2609.04911) | Contact-timing error vs simulator contact onset; **Response Acc** = % of targets showing the prescribed post-contact motion (Wan2.1-I2V 33.33%, own method 16.67%) (Table 3). | Tiny support (5–14 sequences); single initiator-target pair. | [F, 100k of 159k] |
| TrajPhysBench (2612.06538) | Collision family; struck body's start of motion is an event-timing event; second body lost by the tracker in 58% of collision clips. | No generator scored yet; states that onset is not reported for two-body collisions. | [F] |
| RigidBench (2608.15555) | "Ball chain" (rolling object hits three stationary objects) and "drop into cluster" tasks vs Bullet reference. | Metrics average all actors; no per-collision or struck-object breakdown. | [F, 100k of 109k] |
| Goal Force (2601.05848) | Model must choose the initiating object so that a target moves; accuracy 54.55–100% over six scenes (Table 2). | No depth analysis. | [F] |
| PhysResponse (2611.24419) | Paired interventions; domino chain as a cascade type; causal order 1–28% for nine models, 54% MiniMax-H3 (Table 2). | Seed 0 only; no per-depth result. | [F] |
| WMEval (2610.33894) | BeamDomino full-chain preservation 3/15 for Project Genie vs 13/15 Unity (Table 3). | Interactive world models; no depth breakdown. | [F, 100k of 274k] |
| InterDyn (2412.11785) | Uncontrolled objects driven by a controlled one on CLEVRER; force propagation. | Qualitative only. | [F] |
| CRONOS (2605.23699) | Collision event (one object hits another), 3 seeds. | Worst-object score per video; struck object not separated. | [F] |

**Not found:** a benchmark or analysis that reports error separately for initially-still objects that get hit versus already-moving objects; an error-versus-chain-position curve on a pretrained video generator (the Seriality Gap paper has error versus clip length on a from-scratch toy model, see (c)).

### (c) "Bidirectional / parallel-in-time diffusion cannot compute multi-step causal chains; autoregressive does better"

- **The Seriality Gap in Video Diffusion Models** (2607.13031, UC Berkeley) [F, 100k of 102k]. This is exactly the argument.
  - Theory (§4): for a deterministic, fully observed process an exact score recovers the future in one network evaluation, so denoising steps add no serial computation (Prop. 4.1); fixed-depth transformer treated as TC⁰; elastic-collision dynamics linked to P-complete problems; conclusion conditional on P ≠ NC.
  - Experiment (§2): 5 frictionless hard-sphere balls in a box, 128×128, DiT adapted from the Wan2.1 architecture, **trained from scratch** (217M–867M parameters).
  - Numbers (Table 1, local rollout error Δx(5), 768-wide model): bidirectional 0.799 / 0.873 / 0.952 / 1.055 at f = 25 / 33 / 41 / 49 frames; autoregressive 0.664 / 0.712 / 0.695 / 0.739. Block-3 and Block-2 in between (0.762, 0.708 at f = 49).
  - More denoising steps do not close the gap (Table 3). Single-ball control: the gap mostly disappears on the local metric (Table 2).
  - Appendix E.3: fine-tuning from Wan2.1-T2V-1.3B keeps the AR > bidirectional ordering but is worse than from scratch.
  - Gaps: error is a function of clip length, **not of collision count / chain position**; no hidden-state probing; no test on frozen pretrained generators; not about set-in-motion objects.
- MAGI-1 (2505.13211) claims autoregression "promotes causal reasoning" and bidirectional denoisers lack the foundations for causality — [S] only, an authors' hypothesis.
- **Can Video World Models Track Unobserved World States?** (2608.30692) [A]: shell-game state tracking; neither bidirectional nor causal transformers length-generalise; needs a revisable carried state. Related argument, different task.
- Distilling Physical Priors into Streaming World Models (2608.07981) [F]: opposite-direction evidence in practice — causal students distilled from a bidirectional teacher stay below it on Physics-IQ (teacher 31.8 after SFT; Self Forcing student 20.9), with different step budgets, so only indicative.
- CausalCascade includes MAGI-1 and SkyReels-V2 among its nine models but makes **no** AR-vs-bidirectional comparison.

**Not found:** an AR-vs-bidirectional collision comparison on large pretrained video generators with matched backbones; any mechanistic (hidden-state) evidence for the seriality argument.

### (d) Variance of physical outcomes across noise seeds; bias / variance decomposition

- **Motion Without State** (2610.05135) [F, 100k of 105k]: ball trajectories from generated videos vs a rigid-body simulator with a 64-member tolerance ensemble; 9 models incl. MiniMax-H3; three seeds per scene; seed spread compared with simulator-derived floors; phase coherence across seeds 0.67–0.96 (§4.1). **No formal bias / variance split.** Also: naming the tray in the prompt raises arrival to 98–100% (conditioning bias); exact three-contact sequences occur in 0% of open-weight videos. Only ball–deflector contacts, no multi-body.
- CRONOS (2605.23699) [F]: sensitivity to interventions normalised by a seed-noise constant σ_m (3 seeds).
- Goal Force (2601.05848) [F]: 26 seeds, Jensen–Shannon diversity of which domino initiates (0.6577).
- Seeking Physics in Diffusion Noise (2603.14294) [F]: per-prompt spread of a *verifier score* across 4 seeds (0.125 CogVideoX-5B, 0.034 Wan 2.1-14B) — not a physical outcome.
- PhysOPSD (2611.12411) [F]: shared rollout noise for paired physical variants, to remove seed variance from the training signal.
- Physics-IQ (2501.09038) [S]: normalises by "physical variance" between two real takes — real-world, not seed, variance.
- TrajPhysBench, PhysResponse, CausalCascade: single seed.

**Not found:** any paper that measures the spread of object positions (or contact time, or post-contact velocity) across seeds for fixed conditioning against simulator ground truth, or that decomposes physical error into bias and seed variance.

### (e) Multi-hypothesis (minADE-style) future-state prediction feeding a video generator

- **Envisioning the Future, One Step at a Time** ("Myriad", 2604.09527) [F, 100k of 154k]: autoregressive sparse point-trajectory model with a flow-matching head; samples many futures; evaluated with **minADE_N / Best-of-5**; billiard planning 78% vs 8–16% for I2V diffusion baselines (Table 2). **It does not feed a video generator** — video models are baselines.
- Seeing the Unseen, MotionCore, PhysCtrl, NewtonGen: one deterministic (or single-sample) rollout feeds the generator.
- Best-of-N seed selection (2603.14294) is selection among videos, not among state hypotheses.

**Not found:** K state / event hypotheses from a stochastic dynamics model being passed to a video generator, with or without minADE evaluation of the hypotheses.

---

## 4. What I did NOT find (with the queries used)

Queries (generic terms / titles / arXiv ids only):

1. `FORCE object-pair interaction video generation counterfactual editing arXiv 2611.00023`
2. `MotionCore learned latent neural simulator video diffusion arXiv 2026`
3. `PhysCtrl generative physics controllable physics-grounded video generation arXiv 2509`
4. `"Seeing the Unseen" particle graph dynamics video generation arXiv 2026` (+ exact-title query)
5. `NewtonGen physics-consistent controllable text-to-video generation neural Newtonian dynamics ICLR 2026`
6. `video diffusion hidden states representation alignment contact collision events time-to-contact supervision intermediate features physics`
7. `probing video diffusion transformer internal representations collision contact event linear probe physical variables`
8. `benchmark video generation models collision initially stationary object set in motion domino causal chain depth error`
9. `bidirectional video diffusion cannot model causal chain collisions autoregressive diffusion forcing better physics causality temporal attention all frames denoised jointly`
10. `video generation physics seed variance object trajectory across random seeds same conditioning bias variance decomposition physical outcome`
11. `multi-hypothesis future object state prediction minADE feeding video diffusion generator multimodal trajectory physics`
12. `video diffusion transformer auxiliary supervision collision event prediction head "contact" token-level alignment object interaction graph REPA physics 2026`
13. `"event-centric" OR "interaction-centric" video generation physics collision event tokens causal intervention edit event changes generated video`
14. `video generation model evaluation passive object struck by collision "motion onset" OR "set in motion" OR "triggered motion" stationary target moving after impact benchmark image-to-video`
15. `video diffusion same prompt different noise seeds physical outcome variability collision outcome stochastic deterministic physics "seeds" analysis object position spread`
16. `stochastic trajectory proposals multiple futures object-centric dynamics model sample K hypotheses condition video diffusion best-of-K physics-grounded generation`
17. `Physion object contact prediction readout video diffusion model features frozen generative video model probe "contact"`
18. `"time-to-contact" OR "time to collision" video diffusion model internal representation probing generative video physics`
19. `autoregressive versus bidirectional video generation models physics benchmark collisions causality comparison "diffusion forcing" ...`
20. `video generative model physics "aleatoric" OR "multimodal futures" OR "ambiguous outcome" collision image-to-video distribution over outcomes ...`
21. `video generation models physics evaluation multiple seeds per prompt standard deviation trajectory "across seeds" ... Physics-IQ physical variance`
22. `video diffusion transformer supervise hidden states object states simulator "interaction" "who hits whom" OR "contact graph" OR "collision graph" OR "relational" ...`
23. `auxiliary loss on video diffusion transformer intermediate features predict simulator ground-truth object position velocity state "probe loss" OR "state head" physics fine-tuning rigid body`
24. `video generation evaluation "second collision" OR "multi-hop" OR "per-hop" OR "chain length" accuracy drops later events causal chain Newton's cradle domino`

Not found after these searches:

- Hidden-state alignment / supervision of a video DiT with **event-level** interaction variables (pair, time-to-contact, Δv at contact, next object). Closest: dense-target alignment (PhysisForcing, VideoREPA, MiMaAlign) and UATU's per-object occupancy head on a side-branch.
- A **probe** for time-to-contact, contact-pair identity or "which object is hit next" in a video DiT. Closest: momentum / approach-angle / pre-post speed probes (2610.03154) and binary Physion contact readout (VideoREPA App. B).
- A demonstration that an **interaction** variable inside a video DiT is causally used (edit -> collision outcome changes). Closest: rolling-direction steering (2610.03154), spring-frequency writes (2609.15980), pair-latent edits in a slot model (FORCE).
- Evaluation that isolates **initially-still struck objects**, or an error-versus-chain-position curve on pretrained generators.
- Bias / seed-variance decomposition of physical outcomes.
- Multi-hypothesis state prediction feeding a video generator.

Absence here means "not surfaced by these queries on 2026-12-08", not proof of non-existence. Four of the papers carry December 2026 ids (2612.02403, 2612.02444, 2612.08573, 2612.06538), so the area is moving fast.

## 5. Caveats on this note

- All [F] entries are tool-summarised reads; several were truncated (stated per row). CausalCascade was read only to 200k of 367k characters, so a depth-stratified table in its late appendices cannot be ruled out.
- 2610.03154: arxiv.org has no HTML; read via ar5iv. Steering numbers differ between sources (project page: Wan 2.1, 45% flipped vs 30% by prompt; a third-party overview: CogVideoX-1.5, 35% vs 1.7%) — check the PDF before citing.
- The FORCE fetch summary flagged that distance-only selection rivals the learned selection; I did not verify the table cell by cell.
- MAGI-1 causality claim and Physics-IQ "physical variance" are from search summaries, not re-read.

## Sources

- FORCE: https://arxiv.org/abs/2611.00023
- MotionCore: https://arxiv.org/abs/2611.08904
- PhysCtrl: https://arxiv.org/abs/2509.20358
- Seeing the Unseen: https://arxiv.org/abs/2611.00293 (poster: https://neurips.cc/virtual/2026/poster/149881)
- PHANTOM: https://arxiv.org/abs/2604.08503
- NewtonGen: https://arxiv.org/abs/2509.21309
- PhysOPSD: https://arxiv.org/abs/2611.12411
- Does Physics Live in the Activations?: https://arxiv.org/abs/2610.03154 (https://ar5iv.labs.arxiv.org/html/2610.03154, https://physics-in-activations.github.io/)
- VideoREPA: https://arxiv.org/abs/2505.23656
- MiMaAlign: https://arxiv.org/abs/2610.16482
- PhysisForcing: https://arxiv.org/abs/2606.28128
- UATU (What if …?): https://arxiv.org/abs/2612.02444
- Event-Driven Video Generation: https://arxiv.org/abs/2603.13402
- Causal Writability: https://arxiv.org/abs/2609.15980
- The Invisible Hand of Physics: https://arxiv.org/abs/2606.05328
- Seeking Physics in Diffusion Noise: https://arxiv.org/abs/2603.14294
- Event-Conditioned Diagnostics: https://arxiv.org/abs/2606.28455
- PhySpark: https://arxiv.org/abs/2612.08573
- IMPACT: https://arxiv.org/abs/2611.01372
- The Latent Clock: https://arxiv.org/abs/2611.39271
- CausalCascade: https://arxiv.org/abs/2610.15562
- DominoPlanner / DominoChainBench: https://arxiv.org/abs/2612.02403
- TourPhysics: https://arxiv.org/abs/2609.04911
- TrajPhysBench: https://arxiv.org/abs/2612.06538
- RigidBench: https://arxiv.org/abs/2608.15555
- Goal Force: https://arxiv.org/abs/2601.05848
- PhysResponse: https://arxiv.org/abs/2611.24419
- WMEval: https://arxiv.org/abs/2610.33894
- InterDyn: https://arxiv.org/abs/2412.11785
- CRONOS: https://arxiv.org/abs/2605.23699
- The Seriality Gap: https://arxiv.org/abs/2607.13031
- Can Video World Models Track Unobserved World States?: https://arxiv.org/abs/2608.30692
- Distilling Physical Priors into Streaming World Models: https://arxiv.org/abs/2608.07981
- MAGI-1: https://arxiv.org/abs/2505.13211
- Motion Without State: https://arxiv.org/abs/2610.05135
- Envisioning the Future, One Step at a Time: https://arxiv.org/abs/2604.09527
- Chain of Event-Centric Causal Thought: https://arxiv.org/abs/2603.09094
- Visual-Semantic Chain-of-Events Conditioning: https://arxiv.org/abs/2609.00656
- SlotDiT: https://arxiv.org/abs/2609.17414
- Physics-IQ: https://arxiv.org/abs/2501.09038

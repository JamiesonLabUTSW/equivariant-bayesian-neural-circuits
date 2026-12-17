# Open Questions in Equivariant Circuit Sampling and Neural Representations

**Andrew R. Jamieson · Jamieson Lab**  
*Lyda Hill Department of Bioinformatics, UT Southwestern Medical Center — December 2026*

Published and preprint work by Eryn Sale, Zimei Chen, Yi Ren, Wen-Hao Zhang, and collaborators on stochastic Bayesian sampling circuits, alongside studies by Dehong Xu, Minglu Zhao, Junfeng Zuo, Kevin Bien, Ying Nian Wu, Si Wu, Todd Roberts, Wen-Hao Zhang, and colleagues on algebraic group representations, place diffusion, working-memory permutations, and motor sequence resets, motivates a central question: **how tightly do population gain and tuning geometry couple across short intervals—and which of these group-equivariant circuit mechanisms generalize to multimodal biomedical machine learning?**

Below are two sets of open questions and candidate follow-up experiments proposed by the Jamieson Lab—first on the **systems neuroscience / BioHPC** side (extending completed BioHPC Exps 1–6B), and second where these mechanisms intersect **biomedical ML and NeuroAI** failure modes.

---

## Part I: Open Systems Neuroscience & Extended BioHPC Follow-Up Studies

| Study | Dataset or Experimental System | Open Question & Falsifiable Readout |
| :--- | :--- | :--- |
| **E1. Scale-Matched Grid Metrics & Warped Priors** | Gardner MEC Neuropixels (all 3 rats / 9 module-days); Boccara (2019) & Wen et al. (2024) reward arenas | Does module-adaptive smoothing ($\sigma_m \propto \lambda_m$) close the Module 1 composition-KL gap, and can weak-cue decoding bias distinguish 2D $s(x)^2$ vs. 1D $s(x)^1$ spatial warping from movement-policy occupancy? |
| **E2. High-Yield Multi-Probe V1 Lag Curves & VIP Poles** | Multi-probe Neuropixels 2.0 `VISp` + `LGd` ($\gtrsim 30$ spikes/split/$20\text{ ms}$) | Building on Exp 5 & 6B: at higher simultaneous spike yields, do stationary short-lag disjoint-decoder increments separate inverse-gain clock speed ($ds = dt/u$) from precision scaling ($\Sigma \propto 1/u$) and test rest$\to$running VIP/SST damping shifts? |
| **E3. Primate 4-Item Jamming & Parallel Swap Latency** | 4-item rank-permutation working-memory tasks (Tian et al., *Science* 2024) | Building on Exp 2B & Exp 4: does the Hamming-2 endpoint-swap disadvantage persist when all slots are occupied ($K = N$) vs. when one slot is left uncued ($K = N - 1$), and do disjoint swaps `(12)(34)` execute faster than overlapping `(12)(23)`? |
| **E4. Two-Pulse HVC Resets & W-Track Junctions** | Published songbird HVC optogenetics (Trusel et al., *Nature* 2026); Shin & Jadhav CA1 W-track (`DANDI:000978`) | Does double-pulse optical stimulation follow the partial-reset monoid hypothesis $K^2 = (1-\epsilon)^2 I + (2\epsilon-\epsilon^2)R$ across syllable phases, and do hippocampal W-track replays exhibit junction-localized discrete arm switches? |
| **C1–C2. Bistable Spiking Relays & $S_6$–$S_8$ Routing** | UTSW BioHPC GPU & CPU nodes (Brian2 conductance LIF + finite-state CTMC solvers) | **(C1)** Do subcritical bistable spiking rings ($J > B + 2\sqrt{C}$) preserve strict empty-hub vacancy during `Star4` 3-cue swaps? **(C2)** Pareto search for optimal $S_6$–$S_8$ swap topologies under wiring cost, parallel matching latency, and lesion survival. |

---

## Part II: Five Potential Intersections With Biomedical ML & NeuroAI

### 1. Group-Equivariant Filtering & Wreath-Product ($\mathbb{T}^n \rtimes S_n$) Jump-Diffusion in 3D Surgical Video
- **The ML question:** In multi-camera surgical and clinical skills video (e.g., bimanual suturing kinematics), two failure modes limit long-horizon tracking: (i) pose drift during camera motion or smoke/occlusion blackouts, and (ii) discrete tracker ID swaps when identical instruments or hands cross.
- **Possible bridge (Theorems 3 & 4):** Testing whether coupling $SE(3)/\mathrm{Sim}(3)$ group-equivariant kinetic filtering with local 2-slot $\mathbb{T}^n\rtimes S_n$ jump-diffusion driven by pairwise visual/kinematic log-odds $\Delta_{ij}$ improves calibrated blackout uncertainty and online ID de-swapping compared with post-hoc assignment.

### 2. Manifold-Subspace Resonance for Calibrated Abstention in Compact Vision-Language Models
- **The ML question:** Asking compact multimodal models in *tokens* whether they have sufficient visual/audio evidence often yields poorly calibrated self-reports rather than reliable out-of-distribution (OOD) abstention.
- **Possible bridge (Theorem 2 & Exp 6):** Motivated by how subspace-projected residual scores outperform scalar global activity ratios across contrasts (Exp 6A/6B), testing whether variance-stabilized subspace-resonance channels on equivariant adapter layers improve abstention calibration against held-out perceptual errors.

### 3. Gain-Modulated Clock Rescaling for Active Visual Inspection
- **The ML question:** When compact perception models inspect long clinical videos through focal attention glimpses, early ambiguous cues can cause premature mode locking, whereas fixed high-temperature exploration wastes compute once clear evidence arrives.
- **Possible bridge (Theorem 0):** Coupling latent hypothesis exploration to an endogenous evidence-gain variable $U_E(t)$ raises local diffusivity during evidentiary conflict and damps exploration when a glimpse confirms high gain—while $1/U_E(t)$ reweighting provides a principled stationary clock correction.

### 4. Partially Commuting Swap Graphs & Candidate Reset Operators for Procedural Workflows
- **The ML question:** Clinical resuscitation and surgical procedures are neither unordered checklists (which miss dangerous step inversions) nor rigid strings (which penalize benign reordering of independent steps).
- **Possible bridge (Theorem 3 & HVC Reset Motivation):** Modeling procedural rubrics on partially commuting swap graphs—where independent actions commute in parallel layers, critical inversions carry hazard $\Delta_{ij}$, and acute physiological deterioration triggers a candidate reset transition—could separate benign style variation from clinically consequential sequence errors.

### 5. Pullback Fisher Geometry, Split-Channel Ambiguity Decomposition, & Half-Time Spatial Tissue Kernels
- **Pullback Fisher embeddings (Theorem 1):** Testing conformal pullback regularization $J(x)^\top F(x) J(x) \propto s(x)^2 I_m$ in learned clinical representations so local Euclidean neighborhoods reflect uniform statistical discriminability.
- **Three-channel variance decomposition (Eq. 13):** Using one channel to measure signal quality $u$ and two conditionally independent perceptual views (e.g., separate cameras or audio vs. video streams) to separate shared case ambiguity $\mathrm{Cov}(\delta z_B,\delta z_C\mid u)$ from single-extractor noise.
- **Half-time spatial tissue kernels (Theorem 1B):** Testing closed-form half-time random-walk features $h_y(x,\tau) = p(y\mid x,\tau/2)/\sqrt{p(x\mid x,\tau)}$ as multi-scale, non-negative spatial niche embeddings that respect stromal/vascular boundaries in computational pathology and spatial omics.

---

## Guiding Empirical Question

> *Which experimental control best distinguishes inverse-gain sampling speed ($1/U_E$) from shared sensory or behavioral drive in high-yield cortical recordings?*

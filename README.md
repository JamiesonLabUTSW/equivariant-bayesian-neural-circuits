# Equivariant Probabilistic Neural Circuits

**Bridging Algebraic Group Representations and Stochastic Bayesian Dynamics in Cortical and Hippocampal Networks**

*Andrew R. Jamieson · Jamieson Lab · December 2026*  
*Lyda Hill Department of Bioinformatics, UT Southwestern Medical Center*  
*Independent research discussion note & computational benchmark building on papers and preprints by Wen-Hao Zhang and colleagues*

---

## Quick Links

- **[Living Paper v5](./docs/index.html)** · [Live site](https://jamiesonlabutsw.github.io/equivariant-bayesian-neural-circuits/) · [Wave 6](./docs/index.html#ch6-wave6) · [Slide viewer and 20 figures](./docs/index.html#ch6). The site runs locally with archived data for Exp 2B & Exp 3–18, WebMCP tools and Circuit Bench v3.2.
- **[Discussion note PDF](./Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf)** · **[Conceptual and BioHPC slide deck](./Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf)**
- **Interactive Browser Laboratories (`Circuit Bench v3.2` — Explorer, Task Lab 2.0 & 2×2 Recurrent Plasticity Lab):** [`circuit-bench/README.md`](./circuit-bench/README.md) · [`dist/index.html`](./circuit-bench/dist/index.html) · [`dist/tasks.html`](./circuit-bench/dist/tasks.html) · [`dist/learn.html`](./circuit-bench/dist/learn.html) · [`LEARNING.md`](./circuit-bench/LEARNING.md)
- **Open Questions & Candidate Follow-Up Studies:** [`OPEN_QUESTIONS.md`](./OPEN_QUESTIONS.md)
- **Executable Counterexamples & Independent Audits:** [`circuit-bench/dist/counterexamples.js`](./circuit-bench/dist/counterexamples.js) · [`scripts/verify_full_theory/run_all_checks.py`](./scripts/verify_full_theory/run_all_checks.py) · [`scripts/verify_hardened_math.py`](./scripts/verify_hardened_math.py)

---

## Overview

Normative theories of neural circuit computation have largely evolved along two tracks:
1. **Track A — Stochastic Bayesian Microcircuits:** E–PV–SOM canonical continuous attractor networks (CANs) implementing Langevin and Hamiltonian posterior sampling, Fisher natural-gradient adaptation, resting-to-evoked annealing, concurrent model evidence computation, and Gamma scale-mixture heavy-tailed sampling.
2. **Track B — Algebraic Group & Diffusion Representations:** $U(1)$ head-direction Lie-algebra path integration, conformal isometric $\mathbb{T}^2$ hexagonal grid tori, multi-scale random-walk heat-kernel place fields ($P_\tau = e^{\tau\Delta}$), Cayley-graph working-memory sequence permutation ($C(S_n,G)$), and songbird premotor reset monoids ($R^2 = R$).

This repository connects the two tracks through **$G$-equivariant stochastic dynamics and harmonic analysis**. It brings together four bridge theorems, four model extensions, pilot analyses of three open multispecies recordings and **eighteen UTSW BioHPC computational studies (Waves 1–6)**. Three browser labs let readers test circuit behavior, train readouts and explore recurrent plasticity.

The MEC chapters are an independent reanalysis of Gardner recordings. They build on the alternating sweeps reported by [Vollan, Gardner et al. (*Nature*, 2025)](https://doi.org/10.1038/s41586-024-08527-1) and the adaptation model of [Ji, Chu, Si Wu & Burgess (*Current Biology*, 2025)](https://doi.org/10.1016/j.cub.2024.08.059).

![Figure 1: The Algebraic-Bayesian Unification Architecture](./figures/fig1_unification_architecture.png)

---

## Conceptual & BioHPC Slide Previews

| Slide 1: Cover | Slide 2: Two Tracks, One Circuit |
| :---: | :---: |
| ![Slide 1](./figures/slides_preview/slide-01.png) | ![Slide 2](./figures/slides_preview/slide-02.png) |

| Slide 3: Symmetry Splits Evidence & Posterior | Slide 4: A Self-Pacing Cortical Clock |
| :---: | :---: |
| ![Slide 3](./figures/slides_preview/slide-03.png) | ![Slide 4](./figures/slides_preview/slide-04.png) |

| Slide 5: Geometry Is Statistical Precision | Slide 6: Bayesian Working Memory on Cayley Graphs |
| :---: | :---: |
| ![Slide 5](./figures/slides_preview/slide-05.png) | ![Slide 6](./figures/slides_preview/slide-06.png) |

| Slide 7: Exploratory Analyses of Three Recordings | Slide 8: BioHPC Validation Suite Overview |
| :---: | :---: |
| ![Slide 7](./figures/slides_preview/slide-07.png) | ![Slide 8](./figures/slides_preview/slide-08.png) |

| Slide 9: BioHPC Exp 1 — 4-Ring Lesion & Saddle Trap | Slide 10: BioHPC Exp 2 — MEC Torus Replay & WM Calibration |
| :---: | :---: |
| ![Slide 9](./figures/slides_preview/slide-09.png) | ![Slide 10](./figures/slides_preview/slide-10.png) |

| Slide 11: BioHPC Exp 3 — Maze Crossover & Radial Evidence | Slide 12: BioHPC Exp 4 — Workspace Hub Unjamming |
| :---: | :---: |
| ![Slide 11](./figures/slides_preview/slide-11.png) | ![Slide 12](./figures/slides_preview/slide-12.png) |

| Slide 13: BioHPC Exp 5 — 20–240 ms Lag Triad & V1 Limits | Slide 14: BioHPC Exp 6 — Optotagged V1 Subspace Resonance |
| :---: | :---: |
| ![Slide 13](./figures/slides_preview/slide-13.png) | ![Slide 14](./figures/slides_preview/slide-14.png) |

| Slide 15: Wave-3 Exp 7 — Subcritical Bistable Vacancy | Slide 16: Wave-3 Exp 8 — Calibrated V1 OOD |
| :---: | :---: |
| ![Slide 15](./figures/slides_preview/slide-15.png) | ![Slide 16](./figures/slides_preview/slide-16.png) |

| Slide 17: Wave-3 Exp 9 — MEC 60 ms Dissection | Slide 18: Wave-4 Exp 10 — Two-Axis MEC Sweeps |
| :---: | :---: |
| ![Slide 17](./figures/slides_preview/slide-17.png) | ![Slide 18](./figures/slides_preview/slide-18.png) |

| Slide 19: Wave-4 Exp 11 — 8-Area Visual Hierarchy | Slide 20: Wave-4 Exp 12 — Spiking & DoubleHub DH6 |
| :---: | :---: |
| ![Slide 19](./figures/slides_preview/slide-19.png) | ![Slide 20](./figures/slides_preview/slide-20.png) |

| Slide 21: Wave-5 Exp 13 — 15-Session Visual Timing | Slide 22: Wave-5 Exp 14 — Multi-Module MEC & 2D CAN |
| :---: | :---: |
| ![Slide 21](./figures/slides_preview/slide-21.png) | ![Slide 22](./figures/slides_preview/slide-22.png) |

| Slide 23: Wave-5 Exp 15 — Conductance LIF & BPTT Hubs | Slide 24: Emergent Primitive ("Lift, Resonate, Commit") |
| :---: | :---: |
| ![Slide 23](./figures/slides_preview/slide-23.png) | ![Slide 24](./figures/slides_preview/slide-24.png) |

---

## Summary of Core Theoretical & Empirical Results

### 1. Extensions of the Canonical Circuit Models (Section 2)
- **Asymptotic Contrast Calibration & WM Phase Boundary:** Across the plotted $1{,}000$-fold drive sweep, quadratic PV pooling ($p=2, q=2$) reduces $R_E/R_F$ $739$-fold ($R_E/U_E$ drops $695$-fold). **Linear PV pooling ($p=2, q=1$)** keeps $U_E/R_F$ within $0.38\%$, while adding a small quadratic ceiling $C>0$ with $J > B + 2\sqrt{C}$ supports persistent working-memory attractors alongside a multi-decade near-linear sensory window.
- **2D E–SOM Lyapunov Covariance & Damping Rate:** With noise entering E alone, solving $MC + CM^\top = \mathrm{diag}(\sigma_E^2/\tau_E, 0)$ yields $C_{ES} = C_{SS} = \frac{b}{a+b}C_{EE}$ and critical-damping mixing fraction $\alpha_L^* = \frac{2\sqrt{ab}}{a+b}$.
- **Theorem 0 (All-Timescale Harmonic Clock Law):** Radial multiplicative Poisson noise yields CIR gain fluctuations $U_E \sim \mathrm{Gamma}(\alpha,\beta)$ with finite mean inverse gain iff **$\alpha > 1$**. At stationarity with vanishing boundary flux, weighting samples by $1/U_E$ recovers the target distribution $\pi(z)$ for *any* gain-relaxation rate ($p_{\mathrm{wall}}(z)\,\mathbb{E}_{\mathrm{wall}}[1/U_E \mid z] \propto \pi(z)$).
- **Dimension-Dependent Stationary Conformal Densities:** Under scalar conformal frame $G(x) = s(x)^2 I_d$, uncompensated Stratonovich dynamics give stationary density $\propto L(x)s(x)^1$ (1D Jeffreys), whereas Itô dynamics give $\propto L(x)s(x)^2$ (2D volume).
- **Cayley Combinatorics & Biconnectivity Ceiling:** Closed-form serial swap means $\bar{d}(F)=n-H_n$, $\bar{d}(A)=n(n-1)/4$, and $\bar{d}(C)=n+H_n-4+2/n$; single-slot lesion reachability reaches $(n-1)!$ iff $H_G$ is **2-vertex-connected** ($5{,}040$ vs. $24$ orders on the plotted $n=8$ community tree, a $210\times$ ratio); stabilizer chains compress control from $n!$ to $\binom{n}{2}+|G|=O(n^2)$ units.

### 2. Four Algebraic–Bayesian Bridge Theorems (Section 3)
1. **Theorem 1 (Pullback = Fisher & Half-Time Place Factorization):** Under $r_i(x)=R_0 v_i(x)^2$ on $\mathbb{S}^{N-1}_+$, $I(x) = 4R_0\Delta t\,J_v(x)^\top J_v(x)$ (pointwise isotropy under $J_v^\top J_v = s(x)^2 I_m$), and symmetric even-step random walks admit a closed-form non-negative half-time embedding $h_y(x,\tau) = p(y\mid x,\tau/2)/\sqrt{p(x\mid x,\tau)}$ with short-time interior precision asymptote $I_\tau(x) = \frac{2R_0\Delta t}{\alpha\tau}g_x + O(1)$.
2. **Theorem 2 (Peter–Weyl Subspace Splitting):** For any $G$-equivariant linear operator on a compact or finite group, Schur's lemma separates the trivial mode ($\hat{\tilde{p}}(\mathbf{1}) = \int_G p(r_F,g)\,dg = Z$ for calibrated unnormalized joint activity) from non-trivial feature modes $\lambda\neq\mathbf{1}$.
3. **Theorem 3 (Bayesian Mental Programming on $\mathbb{T}^n \rtimes S_n$):** Local 2-slot logistic triggers define a reversible sampler on $C(S_n,G)$ and $\mathbb{T}^n\rtimes S_n$ whose neutral permutation-sector interchange Laplacian gap equals the $n$-node motif gap ($\lambda_2(\mathcal{L}_{\mathrm{IP}})=\lambda_2(\mathcal{L}_{H_G})$), whose neutral marginals obey $\dot{M}=-\mathcal{L}_{H_G}M$, and whose fixed-scale 2-slot equilibrium logit slopes are $1$ vs. $1/2$ for unit-temperature Sinkhorn scaling.
4. **Theorem 4 (Lie-Group Kinetic Langevin on $T^*G$):** Right-trivialized spatial dynamics evaluate the likelihood score via a single linear projection $\langle B_a v(g), r_F\rangle$, whereas left-trivialized egocentric dynamics on anisotropic $SO(3)$ and $SE(2)$ include non-abelian cross-axis velocity coupling.

### 3. Exploratory Pilot & Completed UTSW BioHPC Validation Suite (Section 4)

![BioHPC Experimental Architecture Overview](./figures/biohpc/fig_biohpc_0_setup_overview.png)

- **Exp 1 · Four-ring lesions.** In the nonlinear working-memory circuit the surviving triangle reached 6/6 orders, while a star without its hub reached 1/6. On the surviving path, endpoint-swap recall fell from 47.9% to 33.3% as cue gain increased from 2 to 6. At 2 s, condition-averaged recall differed from the Monte Carlo continuous-time Markov chain (CTMC) comparator by at most **13.02 percentage points**.
- **Exp 2A · Rat MEC.** In three Gardner rats (nine module-days, 1,330 grid cells), shared toroidal drift exceeded position- and speed-matched Poisson replay on 8/9 module-days. Drift increased with gain during foraging and tracked-zero sleep. Constant diffusion predicted held-out foraging data better than inverse-gain scaling on 8/9 module-days.
- **Exp 2B · Held-out calibration.** Across 48 held-out synthetic cohorts, blind classification of Cayley vs Sinkhorn at T=1 reached **54.2% [39.2–68.6%]** with late-delay evidence and **93.8% [82.8–98.7%]** with observable pre-selection evidence. Brackets give exact 95% intervals. Supervised pre-selection reached 97.9%. Separately, the report-angle model gained **+44.1 nats** in leave-one-session-out (LOSO) evaluation across five Alleman macaque sessions and 1,467 eligible trials. [Repaired Fig. 2](./figures/biohpc/fig_biohpc_2_real_data_discovery.png)
- **Exp 3 · Maze horizons and evidence.** On 32 held-out test mazes out of 64, half-time codes won 97–100% of fixed-horizon comparisons, and successor representations won 97–100% of full-state geometric comparisons. Under 64-landmark compression the short geometric horizon was the exception. At τ=8, half-time won 30/32. On shortcut violations, −log Z reached **0.6977 AUROC / 27.7% TPR**, close to the background likelihood ratio (`bg_lr`, **0.6944 / 26.5%**). Orientation entropy reached 6.4% TPR. Thresholds targeted 5% validation FPR.
- **Exp 4 · Working-memory jamming.** Across 64 paired seeds at low noise, jammed P3 showed a +23.4 pp cycle advantage. A central Star4 buffer raised cued `321` recall from 28.1% to **75.0%**. A P4 chain reached 6.25% on `321` and 79.7% on `213`, where the swapped leaves share the vacant center. Star4 strict vacancy recall was 0/64.
- **Exp 5 · Lag curves.** Synthetic clock, precision and sweep models separated at 33.6 spikes per split per 20 ms. Decoding blurred the distinction at Allen V1's 3.36 spikes per split. Gardner MEC excess peaked at 60 ms during foraging (240/120 ms ratio 0.767). Observed tracked-zero sleep peaked at 100 ms (1.065).
- **Exp 6A/6B · Contrast and dot motion.** Linear fits reduced PV+ held-out RMSE by **45.5% and 49.9%** (about 48% on average) in the two evaluable Pvalb sessions. Scalar E/PV reached 5.55% TPR in the linear four-class ring control. In five Allen VISp recordings, dot-motion residual AUROC was 0.926 overall, 0.959 on 779 spike-matched pairs and **0.986 on 187 pairs** matched on contrast c=1 and spike count. The same two tagged-PV sessions yielded **0.337 vs 0.980** for scalar E/PV vs residual on 68 matched pairs.
- **Exp 7 · Bistable vacancy.** With vacancy gain κ_vac = 23.31, the maximum OFF rate was 0.0131 (<0.014). The **~2,869×** rate ratio refers to the illustrated 2 s endpoint. Strict Star4 `321` recall was 64/64 at each noise level. The common-neighbor interaction against P4 was +87.5 pp.
- **Exp 8 · Calibration and detection power.** Contrast FPR spread was 12.33 pp for the raw residual, 5.67 pp for `poisson_z` and 4.06 pp for `nb_z_eb` in Exp 11. For detection, `anscombe` reached **0.971 AUROC / 70.4% TPR** over **3 supported targets** (dots, intact movie, shuffled movie), 735 matched pairs and **0.88% realized macro FPR**. Good-only QC gave 0.967 / 66.3% on 730 pairs.
- **Exp 9 · Reversing sweeps.** In the fast-foraging Gardner reanalysis, independent theta-phase replay removed 4.5% of the 60 ms peak (25.11 → 23.99 cm²). Excess rebounded to **18.55 cm² at 160 ms**. Adjacent-velocity correlations were negative by 40 ms (−0.0260) and 60 ms (−0.0401).
- **Exp 10 · Two axes.** Forward sweeps spanned 3.74 cm at 8.16 Hz, with lateral alternation near 4.1 Hz. At 120 ms lateral excess was 3.05× forward excess. A bounded oscillator fit better **in sample** (R² = 0.624 vs −2.19 for diffusion and −3.21 for ballistic drift). Damping reached the search boundary of **0.990**.
- **Exp 11 · Exploratory visual hierarchy.** In five Allen sessions, `nb_z_eb` reduced VISp contrast FPR spread **3.04×** to 4.06 pp while matched AUROC fell to 0.681. The eight-area NB-VS association (Spearman ρ = +0.786, unadjusted p = 0.0279) was one of 90 correlations. Exp 13 and 16 supersede this exploratory interpretation.
- **Exp 12 · Spiking and DoubleHub.** Each tested M ≥ 4 had **0/64 OFF ignitions**, with **1/64 OFF violations at M=4**. At M=1024 Star4 and P4 reached 98.4% and 6.25% on `321`. P4 `213` reached 57/64, one seed shy of the specified analysis criterion of 90%. DoubleHub completed a double swap in 164 ms vs 374 ms for Star and retained 23/23 nonidentity orders after Hub-0 lesion.
- **Exp 13 · Thalamocortical timing.** Across 14 paired sessions out of 15, cortex exceeded thalamus by **+0.190 full (p=0.000244)** and **+0.222 at N=30 (p=0.000366)**. LGd contributed 8 sessions in both analyses and LP contributed 13 full and 11 matched. Excluding the five pilot sessions gave **+0.217 / +0.250** in the 10 independent new sessions, each 10/10 positive (p=0.00195). After spike thinning, VISam AUROC rose from 30–80 to 80–130 ms (+0.055 at c=1 plus spikes, +0.124 overall, both p=0.000122). Timing cannot identify a causal recurrent circuit. Higher running AUROC was a descriptive trend (n=4–5 sessions per cortical area, p=0.0625–0.125).
- **Exp 14 · Module locking.** Across **7 dependent module pairs from 2 rats**, lateral PLV was 0.611 and the 120 ms lateral/forward ratio was **3.95×**. Lateral correlation rebounded 3.35× at 2T_θ (240 ms). Raw azimuth r ranged from +0.043 to −0.009 across 60–400 ms. Movement partial r was −0.055 at 200 ms. Exp 17's spiking 2D CAN supersedes the rate model's ~4 Hz floor. [Updated Fig. 14](./figures/biohpc/fig_biohpc_14_mec_multimodule_can.png)
- **Exp 15 · Filtering and BPTT.** In conductance-LIF circuits, 80 ms NMDA-like slow filtering reduced the required M **16× at the endpoint** (256 → 16) and **4× with continuous vacancy** (256 → 64). DoubleHub retained **158/160 = 98.75% across 5 selected targets** after Hub-0 lesion. In six-ring local BPTT, hub dropout lifted angular lesion recall from 17.6% to 91.8%. Supported success was **~13%** (12.6%, about 80 pp below angular). Four-ring local `321` with sil=0.1 scored **100% angular and 0.0% supported**. Exp 18A tests a bistable solution.

### 4. Wave 6 · [Interactive Chapter 9](./docs/index.html#ch6-wave6)

**[Exp 16 · Laminar depth, waveform class and movie order](./figures/biohpc/fig_biohpc_16_allen_laminar.png)**

With 15 units per group and exact c=1 and spike matching, cortical L5/6 exceeded L4 by **+0.066 AUROC** (p=6.1e-5) and fast-spiking units exceeded regular-spiking units by **+0.052** (p=0.0016). Depth thirds approximate layers. The waveform classifier had 67.5% sensitivity and 88.3% specificity against Pvalb optotagging. Linear/quadratic RMSE ratios were 0.519 for RS and 0.574 for FS. The five-stimulus comparison uses all trials. With matched spike counts, shuffled minus intact movie residuals averaged **−0.0193**, lower in 15/15 cortical sessions (p=6.1e-5). Recording block differences remain a possible explanation.

**[Exp 17 · MEC scale, wall bias and spiking CAN](./figures/biohpc/fig_biohpc_17_mec_pacing_scale_can.png)**

Across seven dependent pairs, forward and lateral amplitude ratios were **1.68× and 1.76× in cm**, close to the 1.64× grid-spacing ratio, and **1.03× and 1.08× in radians**. During parallel travel near a wall, bias was +0.74 cm toward the wall relative to the center (p=0.005). Center-arena turn partial r was −0.054. Natural theta tertiles (7.59, 8.19, 8.75 Hz) gave an inconclusive lateral peak slope of −0.30. With 6, 8 and 10 Hz drive, the 400-cell spiking conductance-LIF grid CAN tracked half-frequency at **3.03, 4.03 and 4.80 Hz**.

**[Exp 18 · Bistable BPTT, capacity and macaque PFC](./figures/biohpc/fig_biohpc_18_bistable_bptt_capacity_pfc.png)**

After the dominant hub was silenced, six-ring S₄ recall depended on the scoring rule. Angular success requires all errors ≤25°. Strict success also requires item amplitudes ≥0.15 and spare peaks <0.10. Exp 15 used a tighter angular threshold (<20°).

| Training | Local angular | Local strict | All-to-all angular | All-to-all strict |
| --- | ---: | ---: | ---: | ---: |
| Smooth | 95.1% | 0.2% | 98.0% | 1.9% |
| Bistable, no dropout | 30.2% | 21.8% | 35.2% | 30.2% |
| Bistable with dropout | 86.5% | 85.4% | 94.6% | 93.4% |

- **Four-ring rescue.** Strict `321` rose from 0.0% to 98.9% locally and 100.0% with all-to-all wiring. At K=N=3, cycles retained their advantage over `321`.
- **Capacity.** At M=64 and K=3, 4, 5, Hub-0 lesion recall was 100.0%, 99.2%, 94.2% for DoubleHub vs 0.0% for Star (24 seeds and 3, 5, 5 selected targets). DoubleHub locked 2.49× faster in the K=4 double swap.
- **Macaque PFC.** Held-out cue priority increased in 5/5 Alleman sessions for both early and late windows (exact p=0.0625 each). The matched swap − stay residual contrast was inconclusive (n=3, p=0.75).

### 5. Browser laboratories

- **Differentiable Plasticity Lab (`learn.html`) & Executable Counterexamples (`counterexamples.js`):** Decoupling memory identity and turn sign in an **Independent 2×2** steering task eliminates pre-instruction $4\tau$ drift (`+26.41°/−26.70°` $\to$ **`+0.07°/−0.51°`**; $6.04^\circ$ unseen-time MAE vs. $44.99^\circ$ frozen local kernels; `0/24` failures at scale `1200`), alongside 5 runnable boundary-condition counterexamples (`20/20` JS tests) and 5 independent Python theory audits (`5/5` pass).

![Figure 6: Exploratory Pilot Across Three Open Recordings](./figures/fig6_real_neural_data_teaser.png)

---

## Repository Structure & Quick Reproduction

```text
├── Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf   # Compiled discussion note
├── Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf           # Compiled conceptual & BioHPC deck
├── circuit-bench/                                                    # Explorer + Task Lab 2.0 + 2×2 Plasticity Lab + Counterexamples
├── main.tex / references.bib / slides.tex                            # LaTeX manuscript & Beamer sources
├── OPEN_QUESTIONS.md                                                 # Open neuroscience & NeuroAI follow-up questions
├── LICENSE                                                           # MIT License
├── docs/
│   ├── index.html / living-paper.css / living-paper.js               # Living Paper v5 (GitHub Pages)
│   ├── bench/                                                        # Embedded Explorer, Task Lab 2.0, Train Circuits & Counterexamples
│   ├── data/paper-bundle.js                                          # Verified Exp 2B & Exp 3–18 data, slide count and lab summary
│   └── assets/                                                       # 20 figures, rendered slide PNGs and downloadable PDFs
├── data/biohpc/                                                      # Complete BioHPC Exp 1–18 outputs (Waves 1–6)
├── scripts/biohpc/                                                   # BioHPC Exp 1–18, unit test, SLURM, & plotting scripts
├── scripts/verify_full_theory/                                       # 5 independent Python theory & data audit scripts
├── figures/                                                          # Vector PDFs + 300-DPI PNGs (Figs 1–6 + BioHPC 0–18)
├── data/                                                             # CSV, JSON & NPZ datasets
└── scripts/                                                          # Standalone NumPy + Matplotlib pipelines
```

### Reproduce Simulations, Audits & Browser Tests

```bash
# 1. Run all 5 browser-lab & counterexample Node suites + 5 independent Python theory audits
(cd circuit-bench && node test/engine.cjs && node test/task.cjs && node test/v3_upgrades.cjs && node test/plastic.cjs && node test/counterexamples.cjs)
python3 scripts/verify_full_theory/run_all_checks.py
python3 scripts/verify_hardened_math.py
# Rebuild the static site from the archive and check the data and assets
python3 scripts/build_living_paper_site.py
python3 scripts/build_living_paper_site.py --check
node --check docs/living-paper.js

# 2. Regenerate simulation and enumerated S_3..S_8 combinatorial datasets
python3 scripts/generate_all_data.py

# 3. Optional: Fetch the 3 public Figshare/OSF recordings (~310 MB) and re-run pilot analyses
bash scripts/download_open_neural_data.sh
python3 scripts/analyze_real_neural_data.py

# 4. Re-render all manuscript and slide figures
python3 scripts/generate_all_figures.py
python3 scripts/generate_fig6_real_teaser.py
python3 scripts/generate_clean_slide_visuals.py

# 5. Compile the discussion note and Beamer deck
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cp main.pdf Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf
pdflatex slides.tex && pdflatex slides.tex
cp slides.pdf Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf
```

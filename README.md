# Equivariant Probabilistic Neural Circuits

**Bridging Algebraic Group Representations and Stochastic Bayesian Dynamics in Cortical and Hippocampal Networks**

*Andrew R. Jamieson · Jamieson Lab · December 2026*  
*Lyda Hill Department of Bioinformatics, UT Southwestern Medical Center*  
*Independent research discussion note & computational benchmark building on published work by Wen-Hao Zhang and colleagues*

---

## Quick Links

- **Interactive Research Discussion Note (Self-Contained Web Site):** [`docs/index.html`](./docs/index.html) *(pure-light interactive site v4 with Waves 1–5 BioHPC Exp 1–15 sandboxes, live counterexamples, 24-slide theater, 17 zoomable figures, WebMCP API, and embedded 3D Circuit Bench; live at `https://jamiesonlabutsw.github.io/equivariant-bayesian-neural-circuits/`)*
- **Discussion Note (34-Page PDF with Waves 1–5 BioHPC Suite):** [`Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf`](./Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf)
- **24-Slide Conceptual & BioHPC Deck (16:9 PDF):** [`Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf`](./Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf)
- **Interactive Browser Laboratories (`Circuit Bench v3.2` — Explorer, Task Lab 2.0 & 2×2 Recurrent Plasticity Lab):** [`circuit-bench/README.md`](./circuit-bench/README.md) · [`dist/index.html`](./circuit-bench/dist/index.html) · [`dist/tasks.html`](./circuit-bench/dist/tasks.html) · [`dist/learn.html`](./circuit-bench/dist/learn.html) · [`LEARNING.md`](./circuit-bench/LEARNING.md)
- **Open Questions & Candidate Follow-Up Studies:** [`OPEN_QUESTIONS.md`](./OPEN_QUESTIONS.md)
- **Executable Counterexamples & Independent Audits:** [`circuit-bench/dist/counterexamples.js`](./circuit-bench/dist/counterexamples.js) · [`scripts/verify_full_theory/run_all_checks.py`](./scripts/verify_full_theory/run_all_checks.py) · [`scripts/verify_hardened_math.py`](./scripts/verify_hardened_math.py)

---

## Overview

Normative theories of neural circuit computation have largely evolved along two tracks:
1. **Track A — Stochastic Bayesian Microcircuits:** E–PV–SOM canonical continuous attractor networks (CANs) implementing Langevin and Hamiltonian posterior sampling, Fisher natural-gradient adaptation, resting-to-evoked annealing, concurrent model evidence computation, and Gamma scale-mixture heavy-tailed sampling.
2. **Track B — Algebraic Group & Diffusion Representations:** $U(1)$ head-direction Lie-algebra path integration, conformal isometric $\mathbb{T}^2$ hexagonal grid tori, multi-scale random-walk heat-kernel place fields ($P_\tau = e^{\tau\Delta}$), Cayley-graph working-memory sequence permutation ($C(S_n,G)$), and songbird premotor reset monoids ($R^2 = R$).

This repository explores how **Track A and Track B connect through $G$-equivariant stochastic dynamics and harmonic analysis** on compact and finite groups, pairs four bridge theorems with four extensions of the existing circuit models, reports exploratory pilot analyses across **three open multi-species electrophysiology recordings** alongside **fifteen completed UTSW BioHPC computational studies (Waves 1–5)**, provides **three browser-native interactive circuit labs** (16-ring Explorer, Task Lab 2.0, and a decoupled $2\times 2$ Differentiable Recurrent Plasticity Lab), and outlines open questions across **Systems Neuroscience and NeuroAI** ([`OPEN_QUESTIONS.md`](./OPEN_QUESTIONS.md)).

![Figure 1: The Algebraic-Bayesian Unification Architecture](./figures/fig1_unification_architecture.png)

---

## 24-Slide Conceptual & BioHPC Overview (Waves 1–5)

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

| Slide 21: Wave-5 Exp 13 — 15-Session Visual Recurrence | Slide 22: Wave-5 Exp 14 — Multi-Module MEC & 2D CAN |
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
3. **Theorem 3 (Bayesian Mental Programming on $\mathbb{T}^n \rtimes S_n$):** Local 2-slot logistic triggers define a reversible sampler on $C(S_n,G)$ and $\mathbb{T}^n\rtimes S_n$ whose neutral spectral gap equals the $n$-node motif gap ($\lambda_2(\mathcal{L}_{\mathrm{IP}})=\lambda_2(\mathcal{L}_{H_G})$), whose neutral marginals obey $\dot{M}=-\mathcal{L}_{H_G}M$, and whose fixed-scale 2-slot equilibrium logit slopes are $1$ vs. $1/2$ for unit-temperature Sinkhorn scaling.
4. **Theorem 4 (Lie-Group Kinetic Langevin on $T^*G$):** Right-trivialized spatial dynamics evaluate the likelihood score via a single linear projection $\langle B_a v(g), r_F\rangle$, whereas left-trivialized egocentric dynamics on anisotropic $SO(3)$ and $SE(2)$ include non-abelian cross-axis velocity coupling.

### 3. Exploratory Pilot & Completed UTSW BioHPC Validation Suite (Section 4)

![BioHPC Experimental Architecture Overview](./figures/biohpc/fig_biohpc_0_setup_overview.png)

- **Exp 1 (UTSW BioHPC Blackwell GPU, 7m 01s):** 4-ring nonlinear cortical WM lesion circuit ($4\times 128$ units + directional relays; $100/100$ isolated swaps). Surviving $K_3$ triangle (`DH` leaf lesion) hits **100.0%** ($6/6$) vs. Star hub collapse (**16.7%**), while surviving $P_3$ paths (`C4` $71.2\%$, `DH` hub $68.4\%$) uncover an **energetic saddle-barrier trap** on 3-swap endpoint exchanges ($47.9\% \to 33.3\%$ as $\kappa_c$ increases from $2$ to $6$).
- **Exp 2A (UTSW BioHPC 32-CPU, 38s):** All 3 Gardner rats ($9$ module-days, $1{,}330$ grid cells) using prior-free periodic torus decoding + position/speed Poisson path replay + injected $1/u$ power control ($52\text{--}98\%$ recovery, $Q_1/Q_5=1.55\text{--}3.40\times$) + zero-speed `sleep_box` replay. Shared toroidal drift exceeds Poisson replay on **$8/9$ module-days** ($+3$ to $+104\text{ cm}^2$) and **rises with gain $u$ in both foraging and zero-speed sleep**; constant diffusion predicted held-out foraging data better than inverse-gain scaling on $8/9$ module-days (the mechanism remains open).
- **Exp 2B (UTSW BioHPC 32-CPU, 17s):** All 5 Alleman macaque sessions individually improve continuous report-angle mixture likelihood (pooled $\Delta\mathrm{LL}=+43.6\text{ nats}, z=5.09$), while the 750-neuron synthetic observation pipeline shows late-delay $d_{\mathrm{sel}}$ cannot distinguish $T=1$ mechanisms ($41.7\%$ blind accuracy) whereas pre-selection cue evidence $d_{\mathrm{ev}}$ lifts blind accuracy to **79.2%** (nulling cue-selection error).
- **Exp 3 (UTSW BioHPC 16-CPU, 7s):** 64 connected $24\times 24$ 2-cell-wall mazes confirm the **fixed- vs. geometric-horizon crossover** ($97\text{--}100\%$ full-state wins, persisting under 64-landmark compression), and trivial-irrep radial evidence $-\log Z(y)$ achieves **27.7% TPR @ 5% FPR** ($4.4\times$ higher than orientation entropy, $9.3\times$ over Euclidean distance) on distance-matched shortcut violations under unknown $C_4$ rotations.
- **Exp 4 (Wave 2 — Blackwell GPU, 9 topologies $\times$ 64 seeds):** Confirms the **Working-Memory Jamming Inversion** (`+23.4 pp` on jammed $P_3$) and refines the **common-vacant-neighbor law**: one uncued degree-$\ge 3$ hub buffer (`Star4`, 3 edges) lifts `321` recall from $28.1\%$ to **$75.0\%$** ($+0.8\text{ pp}$ inversion), whereas a 1D-chain buffer (`P4`, 3 edges) drops to **$6.25\%$** on `321` while matching `Star4` (**$79.7\%$**) on `213` (where the swapped leaves share the vacant center).
- **Exp 5 (Wave 2 — 16-CPU, 47s):** Exact boxcar lag-curve math (agreeing with quadrature to $7.8\times 10^{-16}$) separates clock, precision, and sweeps at $33.6$ spikes/split/$20\text{ ms}$ but breaks down at Allen V1's $3.36$ spikes/split (`0.647` pop-vec / `0.683` Poisson dip); real open-field Gardner MEC peaks at **$60\text{ ms}$** ($240/120=0.767$) vs. strict tracked-zero sleep at **$100\text{ ms}$** ($1.065$).
- **Exp 6A/6B (Wave 2 — 100$\times$-contrast circuits + 5 optotagged Allen `VISp` NWB sessions):** Linear PV contrast fits cut optotagged PV+ RMSE by **$48\%$** vs. quadratic PV across both evaluable Pvalb sessions; naive scalar E/PV fails OOD in both circuits ($5.55\%$ TPR) and the 5-session V1 benchmark ($\mathrm{AUROC}=0.27\text{--}0.53$), whereas **manifold-subspace projection/coherence** dominates both ($73.4\text{--}75.1\%$ TPR in rings; **$\mathrm{AUROC}=0.926$** all, **$0.959$** exact spike-matched $n=779$, **$0.986$** exact $c=1$+spikes $n=187$ on V1 dot motion).
- **Exp 7 (Wave 3 — Blackwell GPU, 64 seeds $\times$ 40 cells, 198s):** Subcritical bistable `OFF/BUMP` rings ($J=0.75, B=0.125, C=0.0625$) suppress hub ghost re-ignition **$3{,}000\times$** (`0.0003` vs `0.958` peak rate; $100/100$ isolated relays continuously vacant through $2\text{ s}$) and achieve **$64/64 = 100.0\%$ strict physical-vacancy recall** on `Star4 321` at both $\eta=0.05$ and $\eta=0.15$ (vs. `0/64` supercritical), while confirming the **$+87.5\text{ pp}$ common-vacant-neighbor interaction** against `P4_center` (`90.6%` on `213` vs. `6.25%` on `321`; `+50.0 pp` even under Exp 4's fixed $\kappa=6$ control).
- **Exp 8 (Wave 3 — 5 optotagged Allen `VISp` NWBs, full QC & strict `good`-only):** Variance-stabilized `poisson_z_residual` cuts contrast-FPR tilt by $>2\times$ ($12.33\to \mathbf{5.67\text{ pp}}$ full QC; $\mathbf{5.33\text{ pp}}$ `good`-only), while square-root `anscombe_residual` reaches **$\mathrm{AUROC}=0.971$ / $70.4\%$ calibrated TPR** (`0.967` / `66.3%` `good`-only, $n=730$) and rate-conditioned $q_{95}$ Anscombe reaches **$\mathrm{AUROC}=0.956$ / $72.8\%$ TPR** (`0.955` / `71.0%` `good`-only; `+21–23 pp` TPR over raw vs. `0.26–0.74` scalar E/PV).
- **Exp 9 (Wave 3 — all 9 real Gardner MEC module-days, 3 rats):** Dissects the $60\text{ ms}$ foraging peak: population rate half-period is $61.3\text{ ms}$ with a secondary $160\text{ ms}$ rebound, yet independent theta-phase Poisson replay removes only **$4.5\%$** ($25.11\to 23.99\text{ cm}^2$ at $45.4\text{ cm/s}$), while disjoint cross-split adjacent velocity autocorrelation is already **negative at the first non-overlapping $40\text{ ms}$ step ($r=-0.0260$) and deepens at $60\text{ ms}$ ($r=-0.0401, -13.16\text{ cm}^2$)** and vanishes at rest ($240/120$ rises $0.304\to 1.063$)—ruling out both independent single-cell theta rate artifacts and unbounded ballistic drift (consistent with a **speed-gated, bounded collective reversing sweep**).
- **Exp 10 (Wave 4 — all 9 real Gardner MEC module-days, 3 rats):** Heading-aligned 2D projection splits the collective sweep into two orthogonal frequencies—**$8.16\text{ Hz}$ forward theta sweeps** (**$3.74\text{ cm}$** peak-to-trough, $25\times$ above theta-phase replay; $60\text{ ms}$ peak $24.64\text{ cm}^2$ collapsing $2.74\times$ at $120\text{ ms}$) coupled to **$\sim 4.1\text{ Hz}$ alternating left–right sweeps** (perpendicular excess **$3.05\times$ larger** than parallel at $120\text{ ms}$, $+70\%$ shared lateral variance at the forward peak, and $+40\%$ cycle-to-cycle lateral rebound from $120\to 240\text{ ms}$)—well-fit by a **2D bounded restoring oscillator** (**$R^2=+0.624$** vs. $-2.19$ pure diffusion and $-3.21$ unbounded ballistic).
- **Exp 11 (Wave 4 — 5 Allen NWB sessions $\times$ 8 visual areas, 258 fits):** Measures super-Poisson Gamma shapes **$\hat{\alpha}\in[3.93,9.83]>1$** across all eight thalamic and cortical visual areas (`LGd`, `LP`, `VISp`, `VISl`, `VISrl`, `VISal`, `VISpm`, `VISam`), reveals the quadratic-variance calibration-vs-power trade-off (`nb_z_eb` cuts `VISp` FPR tilt $3.1\times$ to **$4.06\text{ pp}$** / **$1.87\text{ pp}$** at $N=50$ while attenuating OOD to $0.681$, whereas concave `anscombe` and `rate_q95_nb_vs` preserve **$0.953$–$0.971$ AUROC** and **$70.4$–$72.7\%$ TPR**), and shows subspace OOD resonance climbs monotonically along the anatomical Siegle et al. (2021) hierarchy (**$\rho=+0.786, p_{\mathrm{exact}}=0.0279$**).
- **Exp 12 (Wave 4 — Blackwell GPU, 64 seeds, 11.3s):** Separates two Poisson spiking phase boundaries (OFF-basin shot-noise stability requires only **$M\ge 4$** neurons/bin with $0/64$ ignitions, whereas $2\text{ s}$ continuous Goldstone drift decays as $1/\sqrt{M}$ from $74.8^\circ\to 4.5^\circ$, lifting `Star4 321` to **$98.4\%$** vs. **$6.25\%$** for `P4` at $M=1024$, **$+82.8\text{ pp}$** interaction; note `P4 213` reached $57/64=89.1\%$, 1 seed shy of $90\%$) and validates 6-ring bistable routing where **`DoubleHub DH6`** executes commuting double-swap `(23)(45)` in **$164\text{ ms}$ vs. $374\text{ ms}$** for serial `Star6` (**$2.28\times$ speedup**) while surviving single-hub lesions at **$100\%$** ($23/23$ vs. **$0\%$** for `Star6`).
- **Exp 13 (Wave 5 — 15 Allen Visual Coding NWB sessions, $n=8$ `LGd`, $n=13$ `LP`, 24.9s):** Refines the visual-pathway gradient into a sharp **thalamocortical step** (**$+0.190$** full / **$+0.222$** $N=30$, $p=0.0002$ separating both `LGd` and higher-order thalamus `LP` from all 6 cortical areas), proves via exact trial-level **binomial spike thinning** ($0$ spike-count gap across equal $50\text{ ms}$ windows) that higher visual cortex sharpens significantly from $30$--$80\text{ ms}$ into $80$--$130\text{ ms}$ (**`VISam` $+0.055$ $c=1$+spikes / $+0.124$ all, $p\le 0.0001$**; `VISl`/`VISal`/`VISpm` $+0.036$--$+0.049$) while thalamus declines, and shows locomotion sharpens all $6/6$ cortical areas (up to $0.997$ in `VISam`, keeping $J<J_c$ intact).
- **Exp 14 (Wave 5 — 7 simultaneous Gardner MEC module pairs + 2D toroidal grid CAN, 51.4s):** Proves both axes phase-lock globally across zero-shared-neuron anatomical modules (**$\mathrm{PLV}_\perp=0.611$**, $8.4\times$ above replay, max $0.821$; **$3.96\times$** split at $120\text{ ms}$; **$3.35\times$** $2\theta$ rebound at $240\text{ ms}$), honestly refutes positive same-side open-field turn prediction (past-controlled movement $r=-0.055, p\le 0.05$ in $7/7$ pairs), and demonstrates a 2D E–PV–adaptation grid CAN predicting an asymmetric medial-septum pacing law ($8\to 10\text{ Hz}\Rightarrow 4.97\text{ Hz}$; $8\to 6\text{ Hz}\Rightarrow 4.03\text{ Hz}$ floor).
- **Exp 15 (Wave 5 — A100 GPU, 68.4s, 22/22 tests):** Dale's-law conductance LIF with slow $80\text{ ms}$ NMDA cuts $2\text{ s}$ phase drift **$15$--$23\times$** and slashes the neuron count for $\ge 90\%$ common-neighbor routing **$16\times$** (**$M=16$ NMDA $=96.9\%$**, matching $M=256$ AMPA; conductance-LIF `DH6` runs **$2.49\times$ faster** at $582$ vs. $1{,}452\text{ ms}$ with **$98.8\%$** Hub-0 lesion survival), while **zero-hand-coded-relay BPTT** spontaneously exhibits a **$+54$--$68\text{ pp}$ jamming inversion** at $K=N=3$, recruits a 4th free ring to hit **$100\%$ `321` recall**, and boosts 6-ring dominant-hub lesion angular survival **$+74.2\text{ pp}$** under dropout ($17.6\%\to 91.8\%$, balance $0.72\to 0.89$, while noting a $13\%$ amplitude-support gap without Part-A bistability).
- **Differentiable Plasticity Lab (`learn.html`) & Executable Counterexamples (`counterexamples.js`):** Decoupling memory identity and turn sign in an **Independent 2×2** steering task eliminates pre-instruction $4\tau$ drift (`+26.41°/−26.70°` $\to$ **`+0.07°/−0.51°`**; $6.04^\circ$ unseen-time MAE vs. $44.99^\circ$ frozen local kernels; `0/24` failures at scale `1200`), alongside 5 runnable boundary-condition counterexamples (`20/20` JS tests) and 5 independent Python theory audits (`5/5` pass).

![Figure 6: Exploratory Pilot Across Three Open Recordings](./figures/fig6_real_neural_data_teaser.png)

---

## Repository Structure & Quick Reproduction

```text
├── Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf   # Compiled 34-page note (Waves 1–5 BioHPC)
├── Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf           # Compiled 24-slide conceptual & BioHPC deck
├── circuit-bench/                                                    # Explorer + Task Lab 2.0 + 2×2 Plasticity Lab + Counterexamples
├── main.tex / references.bib / slides.tex                            # LaTeX manuscript & Beamer sources
├── OPEN_QUESTIONS.md                                                 # Open neuroscience & NeuroAI follow-up questions
├── LICENSE                                                           # MIT License
├── docs/
│   ├── index.html / living-paper.css / living-paper.js               # Pure-light Interactive Discussion Note v4 (GitHub Pages)
│   ├── bench/                                                        # Embedded Explorer, Task Lab 2.0, Train Circuits & Counterexamples
│   ├── data/paper-bundle.js                                          # Pre-bundled verified BioHPC Exp 1–15 dataset (178 KB)
│   └── assets/                                                       # Figures (Waves 1–5), 24 slide PNGs, & downloadable PDFs
├── data/biohpc/                                                      # Complete BioHPC Exp 1–15 outputs (Waves 1–5)
├── scripts/biohpc/                                                   # BioHPC Exp 1–15, unit test, SLURM, & plotting scripts
├── scripts/verify_full_theory/                                       # 5 independent Python theory & data audit scripts
├── figures/                                                          # Vector PDFs + 300-DPI PNGs (Figs 1–6 + BioHPC 0–15)
├── data/                                                             # All 18 CSV, JSON & NPZ datasets
└── scripts/                                                          # Standalone NumPy + Matplotlib pipelines
```

### Reproduce Simulations, Audits & Browser Tests

```bash
# 1. Run all 5 browser-lab & counterexample Node suites + 5 independent Python theory audits
(cd circuit-bench && node test/engine.cjs && node test/task.cjs && node test/v3_upgrades.cjs && node test/plastic.cjs && node test/counterexamples.cjs)
python3 scripts/verify_full_theory/run_all_checks.py
python3 scripts/verify_hardened_math.py
python3 scripts/build_living_paper_site.py --check

# 2. Regenerate simulation and enumerated S_3..S_8 combinatorial datasets
python3 scripts/generate_all_data.py

# 3. Optional: Fetch the 3 public Figshare/OSF recordings (~310 MB) and re-run pilot analyses
bash scripts/download_open_neural_data.sh
python3 scripts/analyze_real_neural_data.py

# 4. Re-render all manuscript and slide figures
python3 scripts/generate_all_figures.py
python3 scripts/generate_fig6_real_teaser.py
python3 scripts/generate_clean_slide_visuals.py

# 5. Compile the discussion note and 24-slide Beamer deck
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cp main.pdf Equivariant_Bayesian_Neural_Circuits_Preprint_Draft_Dec2026.pdf
pdflatex slides.tex && pdflatex slides.tex
cp slides.pdf Equivariant_Bayesian_Neural_Circuits_Slides_Dec2026.pdf
```

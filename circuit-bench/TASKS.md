# What does feedback preserve after a cue vanishes?

Open [dist/tasks.html](dist/tasks.html) locally (or serve `dist/` via `python3 -m http.server 8080 --directory dist --bind 127.0.0.1` and visit `http://127.0.0.1:8080/tasks.html`) and select **Replay**. A simulated ring receives a cue through 6 τ and then has no external input. At 12 τ, a trained readout gets a single vector of 180 firing rates. What can it recover?

The demonstration is an independent computational extension by the [Jamieson Lab](https://labs.utsouthwestern.edu/jamieson-lab) at UT Southwestern Medical Center. It was inspired by the theoretical work of [Wen-Hao Zhang and colleagues](https://doi.org/10.64898/2026.09.02.748767) on continuous attractor networks. See [Methods](METHODS.md) for the distinction between this adaptation and the source model. The memory tasks and interventions here were introduced for Circuit Bench.

## A two-minute experiment

1. **Recall direction.** Watch the gold marker disappear. During the delay, the left ring retains feedback and the right loses it. The marker returns when scoring. The colored pointer shows the readout applied at each frame. Only the sample at 12 τ is scored.
2. **Choose a gate.** Gate A covers the upper-right and lower-left quadrants. Gate B covers the other two. Opposite directions therefore require the same action. The third learned weight vector makes this decision directly from rates.
3. **Compare.** Pick a column in the trial display. Inspect the two outputs and choose **Inspect in explorer** to recover the same angle, noise, seed and gain schedule. The explorer shows the population vector and all 16 τ. Its generic whole-trial metrics have a different endpoint.
4. **Challenge.** Set the noise factor to zero, keep the seed fixed and choose **Train & test**. Try a new seed with noise restored. Export the JSON before rerunning if you want to compare fits. All weights, seed assignments, individual scores and aggregate measures are included.

## What is learned

The fixed circuit has one ring, recurrent coefficient 1.28, sensor share 0.95, no prior and no global modulation. The reference uses noise factor 0.5 and the fast integration mode. Both conditions receive the same noise draws. The intervention multiplies local recurrence by zero from 6 to 16 τ while preserving the state at cue offset. Differences in the state can change the magnitude of subsequent state-dependent noise.

For a matrix X with one row of 180 raw rates per training trial, the targets Y are cos θ, sin θ and the sign of sin(2θ). A dual ridge fit solves

    W = Xᵀ (XXᵀ + λI)⁻¹ Y

using Cholesky factorization with λ equal to 0.01 times the mean squared row norm, floored at 10⁻¹². The displayed intact and interrupted conditions use the same three sets of weights fitted on intact training trials. A second fit uses the interrupted training data. The synaptic kernel and the circuit itself stay fixed. No target, phase, elapsed time, seed or input history enters the predictor.

Eight training directions (±22.5°, ±67.5°, ±112.5°, ±157.5°) and eight test directions (±30°, ±60°, ±120°, ±150°) each have three seeds. The batch scheduler rejects overlapping random segments. Test trials never participate in fitting. Reusing the same seed repeats a batch. Changing the seed changes the noise sample while keeping the angle grid fixed. Repeated interactive comparison is exploratory. A fresh seed alone does not constitute a new task.

## What happened

The [reference batch](protocols/readout.json) uses seed 1729053. Values below summarize 24 held-out trials. All outputs were defined in this batch.

| Reader at 12 τ | Mean absolute angle error | Gate choices correct |
| --- | ---: | ---: |
| Learned, intact | 4.42° | 24/24 |
| Same weights, feedback interrupted | 30.35° | 14/24 |
| Same weights, activity-matched uniform drive (`+8`, mass 1,714) | 90.68° | 9/24 |
| Unconstrained ridge refit on interrupted trials | 56.99° | 14/24 |
| SO(2)-equivariant Fourier ridge refit on interrupted trials | 28.99° | 14/24 |
| Population vector, intact | 4.22° | 24/24 |
| Population vector, interrupted | 26.21° | 16/24 |
| Population vector, activity-matched uniform drive | 90.80° | 10/24 |
| Constant 0° and gate A | 90.00° | 12/24 |

The gate target never lands on a boundary. Angle error uses the shortest circular distance. An undefined direction costs 90° and an undefined decision earns half credit. Coverage reports the proportion defined in each case. The population-vector comparator uses the known preferred angles and applies the quadrant rule directly.

In the [noise-free control](protocols/readout-noiseless.json), both learned direction estimates were within 0.001° on average and both gate scores were perfect. After removing drive and feedback with zero noise, every synaptic state decays by a common factor of 0.99 per solver step. The normalized profile retains direction even as it fades. The three repeats per direction then carry the same observation.

The advantage under noise is specific to this task and intervention. Cutting recurrence also reduces the mean summed rate at readout from about 1,720 to 2.25, so activity and stabilization are confounded. The analytic reader does slightly better than the learned direction estimate here. This test cannot establish that learning is necessary, that the mechanism is unique or that the model implements calibrated Bayesian inference.

**Executed discriminating controls (v3.1):**
1. **Activity-matched spatially uniform drive (`+8` flat $k=0$ excitation, `6–16 τ`):** Matches mean summed rate at `12 τ` to within `0.37%` (`1,713.9` vs. `1,720.3` intact), yet **completely erases memory** (`90.68°` learned error, `90.80°` population-vector error, `9/24` gates)—worse than quiet passive decay (`30.35°` at mass `2.25`), because flat excitation injects state-dependent $\sqrt{F u_+}$ noise across all 180 channels while divisively squashing the decaying $k=1$ bump.
2. **Peter–Weyl $SO(2)$ irrep fragility:** Learned direction weights place `62.2%` of energy in $k=1$ (`<0.2%` in $k=2$), whereas antipodal gate XOR weights place `63.1%` in $k=2$ (`0.1%` in $k=1$). Cutting recurrence drops $k=1$ true-angle alignment modestly (`0.996 → 0.844`) while collapsing $k=2$ alignment `3×` harder (`0.978 → 0.318`), explaining why gate choice collapses to chance before direction recall fails.
3. **$SO(2)$-equivariant Fourier ridge:** Constraining the interrupted-trial refit to circular harmonics $k=0\dots 4$ with Sobolev smoothness penalty cuts refit error in half (`56.99° → 28.99°`, eliminating the `p=180 >> n=24` spike-memorization overfit).

## Reproduce

Use Node.js 20 or newer from the project root. No packages are needed.

```sh
node test/task.cjs
node task.cjs 1729053 0.5 --check
node task.cjs 1729053 0 > my-noiseless.json
node task.cjs 493023 0.5 > another-batch.json
```

The page opens on a saved reference fit. Replaying a trial runs the circuit locally and applies the learned weights to each saved frame. Training launches a new local fit and fresh evaluation with the chosen settings. The browser uses a background worker when permitted and a yielding loop otherwise. The reference bundle is generated directly from the reported observations.

```sh
node task.cjs > protocols/readout.json
node task.cjs 1729053 0 > protocols/readout-noiseless.json
node -e "process.stdout.write('globalThis.referenceStudy='+JSON.stringify(require('./protocols/readout.json'))+';\\n')" > dist/reference-study.js
```

# When does a remembered direction start turning?

[Train a circuit](dist/learn.html) to remember two directions. At 4 τ the circuit learns which one to report. Can it wait until then to find out which way to turn?

**Coupled steering permits a shortcut.** In `steer`, A always turns +45° and B always turns −45°. Across the six reference fits, the two memories had already moved +26.41° and −26.70° when the instruction arrived. In `steer_indep`, either cue can turn either way. Signed drift fell to +0.07° and −0.51°. The trained circuit still made larger errors at early and late readouts.

## Reproduce the measurements

Run in `circuit-bench` with Node.js 20 or newer. No package installation is required.

```sh
node test/plastic.cjs
node learn.cjs --check
node learn.cjs steer_indep 713 48
node learn.cjs steer_indep 713 48 --freeze
node learn.cjs steer_indep 713 48 --noise
node learn.cjs --study
node learn.cjs --audit > protocols/training-study.json
node learn.cjs --reference > dist/learned-examples.js
```

The positional arguments are task, seed (1–2147483646) and updates (1–160). A fit includes the split, checkpoint weights, validation curve and trial scores. `--noise` adds a matched F = 0.25 test replay for `steer_indep`. `--freeze` trains with the local kernels fixed. The flags can be combined.

- `--check` retrains all four seed-713 [browser examples](dist/learned-examples.js) and compares the complete reports with a 10⁻⁶ numeric tolerance. `--reference` regenerates those examples.
- `--study` retains the original 30-fit output for `turn`, `select` and `steer`. The public engine reproduced the original six-seed measurements within 10⁻¹⁰ on the porting run.
- `--audit` runs 402 fits. The [recorded study](protocols/training-study.json) contains 42 reference fits in `rows`, their means in `referenceMeans` and 360 additional fits in `sweep`. Each error array follows `sweep.seeds`. The audit uses up to five Node workers and writes JSON to standard output.
- [The tests](test/plastic.cjs) check central differences, balanced instructions, equivariance, causal timing, label isolation, frozen weights, worker replay, audit arithmetic and agreement with the [public engine](dist/engine.js) at 0.01 τ.

For local use, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory dist` and open [the lab](http://127.0.0.1:8000/learn.html). **Reference fit** loads seed 713. **Train circuit** starts a fresh 48-update fit. **Watch learning** changes the checkpoint and **Play trial** changes time at fixed weights. **Jump to 4 τ** shows the last state untouched by the instruction. Change the cue and turn separately on the same validation pair. The replay extends to 8 τ. Noise and interventions affect only the displayed replay. **Export fit** saves the original fit.

## Trial design

| Task | Target | Readout during fitting | Test readout | Train / validation / test trials |
| --- | --- | --- | --- | --- |
| `turn` | A + 60° | 8 τ | 8 τ | 12 / 4 / 12 |
| `select` | A or B | 8 τ | 8 τ | 32 / 8 / 32 |
| `steer` | A + 45° or B − 45° | 8 τ | 8 τ | 32 / 8 / 32 |
| `steer_indep` | A + 45°, A − 45°, B + 45° or B − 45° | 6.5 and 7.5 τ | 6, 7 and 8 τ | 128 / 32 / 192 |

All times are measured from cue onset. Each trial starts from zero. A Gaussian cue of height 5 and width σ = 40° drives each memory until 2 τ. The one-ring task has no instruction. In the five-ring tasks a fixed clock opens all six links at 4 τ, when the instruction reaches the circuit. The wiring and initial preference for separate routes are supplied. With synchronous steps of 0.1 τ, the relays first respond at 4.1 τ and the output at 4.2 τ.

The seed sets the initialization, grid rotation and minibatch order. Training, validation and test angles follow distinct 6° grids offset by 0°, 2° and 4°. Absolute separations are 48°, 84°, 120°, 156° in training, 66°, 132° in validation and 54°, 102°, 126°, 150° in testing. Both relative orientations occur equally often. Rotating an input by whole 2° cells rotates the noiseless response by construction. Unseen separations provide a stronger test than rotated copies.

Each independent sensory pair appears with a complete 2×2 set of instructions at **each** readout. The field `rule` chooses A (+1) or B (−1), and `turn` independently sets the sign. A test fit uses 16 pairs × 4 instructions × 3 times. Validation uses the training times on separate pairs. The clock never shifts with the readout. The target first enters the computation after simulation. No test or validation labels enter the gradients, minibatch order or choice of final checkpoint.

## Six reference seeds

All entries are means in degrees across seeds 713, 1301, 2101, 3101, 4101 and 5101, with 48 updates per fit and resultant scale 1200. Each seed gets equal weight. Test mean absolute error (MAE) uses the prescribed times in the table above.

| Task | Initial | Trained | Frozen fit | Reset local | Zero skew | Remove instruction | Fine step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Turn | 57.59 | 2.48 | — | 57.59 | 60.00 | — | 2.01 |
| Select | 54.03 | 2.32 | 3.14 | 3.18 | 1.78 | 54.21 | 2.34 |
| Coupled steering | 58.52 | 1.91 | 44.43 | 44.39 | 45.00 | 45.77 | 2.07 |
| Independent steering | 58.10 | 6.04 | 44.99 | 45.00 | 45.00 | 60.89 | 5.71 |

The frozen column uses a separate optimization with the same seeds. The remaining interventions replay the fully trained fit. `resetLocal` restores the initial local coefficients. `noDrift` zeros all skews, including sign-dependent skews. `control` removes the instruction or, for `turn`, zeros skew. `fine` repeats scoring at 0.01 τ without retraining.

On the independent task, removing just turn sign gave **45.00°** and removing just cue identity gave **54.12°**. With sign hidden, the two possible goals for the selected cue are 90° apart. A single response has average error at least 45° by the triangle inequality. With cue identity hidden, the analogous bound averages to 54° over test separations. The four intact errors averaged over times were 6.06° for A+, 5.78° for A−, 6.21° for B+ and 6.11° for B−.

### Drift and timing

At 4 τ we subtract each original cue angle from the corresponding memory phase and wrap to [−180°, 180°). We average over the 16 distinct test pairs once each, then over seeds. Absolute drift takes the magnitude before averaging, so opposite shifts cannot cancel.

| Trained circuit | Signed A | Signed B | Absolute A | Absolute B |
| --- | ---: | ---: | ---: | ---: |
| Coupled | +26.41° | −26.70° | 26.41° | 26.70° |
| Independent | +0.07° | −0.51° | 0.92° | 1.96° |

The independent memories retain small, measurable biases. Their local skews were free to change throughout training. All four instructions produce identical pre-instruction trajectories for the same pair and noise stream.

| Fixed weights, test MAE | 6 τ | 7 τ | 8 τ | Mean over times |
| --- | ---: | ---: | ---: | ---: |
| Coupled | 9.25° | 5.13° | 1.91° | 5.43° |
| Coupled, F = 0.25 | 9.47° | 5.62° | 3.05° | 6.05° |
| Independent | 10.38° | 1.35° | 6.39° | 6.04° |
| Independent, F = 0.25 | 10.52° | 2.76° | 6.50° | 6.59° |
| Independent, frozen fit | 44.99° | 44.99° | 44.99° | 44.99° |

Only 6 and 7 τ are new times for coupled steering. All three are held out for independent steering. In the JSON, `cleanMAE` and `noisyMAE` are indexed by time and `cellMAE` averages over this same three-time grid. The lowest independent error occurs between the two training times. The larger errors at 6 and 8 τ show that the circuit remains sensitive to when it is read.

Training is noiseless. Noisy evaluation adds `sqrt(F Δt max(uᵢ,0)) ξᵢ` per step, with standard Gaussian draws from the engine's per-ring xorshift32 and Box–Muller construction. One deterministic stream per ring, seed and sensory pair is shared across instructions, interventions and readout prefixes. This is a paired stress test with limited noise sampling.

## Optimization and resultant scale

We retrained each task at scales 600, 1200 and 1800 with **24 additional seeds (1–24)**. Every run used 48 updates. Each cell reports median test MAE, then the number and percentage of fits whose test MAE was **strictly above 15°**. The median averages the two middle values. No runs were discarded or restarted.

| Task | 600 | 1200 | 1800 |
| --- | ---: | ---: | ---: |
| Turn | 4.27° · 0/24 (0%) | 2.99° · 0/24 (0%) | 1.42° · 0/24 (0%) |
| Select | 2.79° · 4/24 (16.7%) | 3.45° · 6/24 (25%) | 30.40° · 16/24 (66.7%) |
| Coupled steering | 2.80° · 8/24 (33.3%) | 2.70° · 3/24 (12.5%) | 4.52° · 8/24 (33.3%) |
| Independent steering | 9.85° · 6/24 (25%) | 6.03° · 0/24 (0%) | 6.74° · 0/24 (0%) |

At 1200, the matched frozen medians were 4.44° for selection (3/24 failures), 45.31° for coupled steering (24/24) and 45.00° for independent steering (24/24). The six reference seeds understate the tail for selection and coupled steering. At scale 600 the independent mean reached 20.45° despite the 9.85° median. The seed sweep measures sensitivity to this fixed initialization and sampling procedure. Consecutive seeds in the linear congruential generator can be correlated.

## Circuit and optimizer

Each ring has 180 preferred angles from −180° to 178°. Rates follow `rᵢ = max(uᵢ,0)² / (1 + 0.0005 Σⱼ max(uⱼ,0)²)`. Let `v` denote the rates after the engine's `foldedBlur`. Local drive is `g vᵢ + s (vᵢ₋₁₅ − vᵢ₊₁₅) / 2` with circular indexing. Synchronous Euler steps move the state toward total drive. Each link transmits the source's filtered profile.

| Zero-based parameter indices | Role |
| --- | --- |
| 0–9 | Gain and skew in ring order. The single-ring model uses only 0–1. |
| 10–15 | R1→R3, R2→R3, R1→R4, R2→R4, R3→R5, R4→R5 |
| 16–17 | Cue identity times a learned uniform bias on R3 and R4 |
| 18–19 | Independent task only. Turn sign times a learned uniform bias on R3 and R4 |
| 20–22 | Independent task only. Turn sign times an extra learned skew on R3, R4 and R5 |

The independent model adds five zero-initialized parameters. Both instruction channels are off until 4 τ. No angle is added to the decoded output. A frozen fit holds all local gains and skews at initialization, including indices 20–22. It can still learn six links and all four relay biases. This design supplies a way for the sign to modulate downstream recurrence. The independent and coupled fits differ in model capacity, readout schedule and batch size, so the comparison cannot isolate the effect of changing cue statistics alone.

[Training](dist/plastic.js) uses full backpropagation through time and Adam with β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. An update averages two single cues, two complete instruction pairs or two complete quartets. The learning rates for gain, skew, link and bias are 0.035, 0.08, 0.08 and 0.42. They fall to 35% after 65% of the update budget. Bounds are [0.5, 1.8], ±1.5, ±2 and ±8 per coefficient.

Let `z = Σᵢ rᵢ exp(i θᵢ)` on the output ring, with angles in radians. Training loss is half the squared distance between `z / scale` and the unit target vector. It rewards direction and vector strength together. Scoring uses the phase of `z` in degrees and the shortest angular distance to the goal. If `|z| ≤ 10⁻¹⁰`, the phase is undefined, the trial costs 90° and it cannot count as a hit. `coverage` measures defined phases, `hit` measures defined answers within 15°, and `mass` sums output rates. These trial-level fractions differ from the fit-level failure rate above.

The validation curve records every second update and the last update. `batchLoss` describes the minibatch immediately before its update. It is null at initialization. The activity display uses a square-root scale capped at 50 and a gold diamond for the target. Cutting relay 1 removes R3→R5.

# Circuit Bench engine v2

The simulator preserves the v1 integration step (0.01 τ), 16 τ trial, 180 angular cells per population, 12 nonzero Fourier harmonics, separately seeded Gaussian streams per ring and 0.05 τ recording interval. A full 16-ring trial updates 2,880 units over 1,600 steps. It records 321 frames including the initial condition.

## Wiring

Use `Bench.edges(config)` for the resolved graph. Each tuple is `[source, destination, gain, delay]`. Ring indices start at zero. The interface displays the first ring as R1. Delay is measured in τ. All edges take the filtered firing rates from the source at the earlier solver step. A delay of 0.30 means 30 steps. History starts at zero.

| Pattern | Input to each population |
| --- | --- |
| Chain | The previous ring |
| Fan-out | R1 drives every other ring |
| Loop | Chain with the last ring feeding R1 |
| Parallel | Every ring receives the external sources directly, with no inter-ring edges |
| Mesh | Reciprocal horizontal and vertical neighbors in a row-major grid of width ceil(√n) |
| Fork | R1 drives all intermediate rings, which converge on the last ring. Two rings reduce to a single edge. |
| Small-world preset | A directed cycle with a forward shortcut of floor(n/2) rings from every third node starting at R1 when n ≥ 4. This is a deterministic test graph. No small-world statistic is implied. |
| Custom | Up to 240 distinct directed edges on 16 rings. Choose a signed gain from −2 to 2 and a delay from 0.01 to 2 τ in 0.01 increments. Self-edges are excluded. |

Outside parallel wiring only R1 receives sensory and prior signals directly. All rings have their own local recurrence. Presets divide the link control by destination in-degree before lesions. This keeps total nominal afferent weight fixed. The custom editor uses absolute edge weights and delays. Lesions remove transmission through the selected ring without renormalizing surviving weights. The permanent lesion option uses 0 for none and 1–16 for R1–R16, as in v1.

## Disturbances

Configurations accept up to 12 records in `events`. The following example stimulates R2 from 5.00 τ through the last solver step before 5.50 τ.

```json
{"kind":"kick","ring":1,"start":5,"duration":0.5,"strength":12,"angle":-110}
```

Event rings use zero-based indices, with −1 selecting all. Onset and duration must fall on the integration grid inside the trial. Events affect the half-open interval [start, start + duration). Sampling occurs before each integration update. A state clamp at a recorded onset is visible immediately. A drive change first affects the next update. A 0.01 τ event can fall between displayed samples.

| Event | Effect |
| --- | --- |
| kick | Add a Gaussian with signed peak −20 to 20 and width 40° to the local derivative. It bypasses global modulation. Its center ranges from −180° to 180°. |
| silence | Set synaptic state and firing rates to zero at onset. Skip updates over the interval. Delayed signals already transmitted into an outgoing buffer can still arrive. |
| cut | Suppress incoming inter-ring drive at the receiver. The delayed source history continues to advance. External sources stay active. |
| blackout | Remove only the sensory component on the selected ring. The prior, network drive and world trajectory remain. The global cue overlay still represents the world. |
| gain | Multiply local recurrent gain by 0–2. |
| noise | Multiply the noise variance factor F by 0–5. The corresponding standard deviation multiplier is its square root. |

Concurrent kicks add. Gain and variance multipliers compose by multiplication. The state clamp overrides other events on its target. Noise draws are indexed by population, time and cell so a clamp or ablation cannot shift future draws. This is a common-random-numbers design. The matched pair is the comparison unit.

## Execution and validation

- `Bench.simulate(config)` folds the Fourier convolution by reflection and half-turn symmetry. Pairing opposite sites separates odd and even frequencies. Pairing reflected sites separates sine and cosine terms. Only one quadrant needs direct evaluation, plus its boundary cells. The full set of 12 harmonics is retained.
- `Bench.simulate(config, {strict:true})` preserves the original order of floating-point summation. Use this mode to replay v1 studies or investigate sensitive perturbations. Exact historical replay uses the original valid delays on the 0.01 grid. The faster sum can change a path in a nonlinear system.
- `Bench.simulate(config, {summary:true})` omits the per-cell snapshot arrays and preserves per-frame moments for `Bench.stats`. Combining strict and summary options is supported. Add `outputRates:true` to summary mode to preserve only the final population’s rates for paired perturbation scoring. Full rates are required by `Bench.compare` and the visualizer. At 16 rings the excluded snapshots total 3,697,920 bytes before object overhead.
- Only the latest noise stream per ring is retained in each execution context. Repeating a seed reuses Gaussian draws while recomputing all circuit dynamics. The cache is capped at 36,864,000 bytes per worker for 16 active noisy rings. Use `Bench.clearCache()` to release references. Delay buffers are sized independently from the longest outgoing edge per source. A ring outside every path from an external source or a kick stays exactly silent from the zero initial state.

Run from this folder with Node.js. No dependency installation is needed.

```sh
node test.cjs
node test/engine.cjs
node benchmark.cjs 9
```

The engine tests compare all 180 basis inputs against the unfolded transform. Across the seven original worlds at seed 428 with three chained populations, the worst RMS rate discrepancy from the frozen reference was 2.78 × 10⁻⁸ or less. The largest shift in final-ring mean absolute decoding error was below 10⁻⁷°. In a feedback-sensitive example (four-ring pursuit loop, seed 14) the largest individual rate discrepancy was 0.10521, RMS was 0.0003654 and the shift in the same angular metric was 0.00180°. Strict mode reproduced every saved rate in these eight checks. These comparisons are regression tests. They do not bound the error for arbitrary networks, establish timestep convergence or validate the biology.

## Timing snapshot

Single-process Node.js 24.24.0, Linux x64, reported Xeon Platinum 8573C. Each method had a warm-up, then nine timed trials with rotating method order. The fresh-seed rows include random number generation. For reused seeds a different recurrence was run first outside the timer. All methods reintegrate from zero. MAD is the median absolute deviation from the median runtime. Rendering, worker startup and communication are excluded.

| Trial | Mode | Median ms | MAD ms | Speed vs v1 |
| --- | --- | ---: | ---: | ---: |
| Four-ring chain | v1 | 134.30 | 11.68 | 1.00× |
| Four-ring chain | Strict, fresh seed | 121.08 | 23.30 | 1.11× |
| Four-ring chain | Fast, fresh seed | 84.11 | 18.56 | 1.60× |
| Four-ring chain | Fast, reused seed | 32.89 | 1.55 | 4.08× |
| 16-ring mesh | Fast, fresh seed | 399.27 | 90.18 | — |
| 16-ring mesh | Fast, reused seed | 231.40 | 19.82 | — |
| 16-ring mesh | Fast summary, reused seed | 223.36 | 16.45 | — |

Treat these measurements as a local baseline. The original engine supports at most four rings, so there is no 16-ring v1 comparison. Confirm timings on the intended browser and hardware before setting latency targets.

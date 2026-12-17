# Does it matter when a relay goes quiet?

In this six-ring simulation, silencing one relay after a cue jump changed the output trajectory more than silencing it at the jump. The two interventions changed angular error by almost the same amount. A useful measurement bench needs both outcomes.

## The test

R1 drives four parallel relays, R2–R5, which converge on R6. The input has 90% sensor drive and 10% prior drive. At 5 τ, the cue moves from −38° to +76°, or the mirror image. For each of 16 fresh noise seeds and both cue directions we replayed the same noise in six conditions. All 192 simulations used the strict solver. The clean reference had 76.76° mean loss. Every condition had 95.94% output phase coverage.

| Perturbation | Interval in τ | R6 rate RMS over matched window | Full-trial loss change, degrees | Threshold crossings |
| --- | --- | ---: | ---: | ---: |
| R2 silenced before jump | [3, 5) | 0.274 [0.267, 0.281] | −0.096 [−0.158, −0.030] | 0/32 |
| R2 silenced at jump | [5, 7) | 0.261 [0.247, 0.274] | −0.422 [−0.471, −0.361] | 0/32 |
| R2 silenced after jump | [7, 9) | 0.340 [0.330, 0.351] | −0.420 [−0.457, −0.384] | 0/32 |
| R2 gain multiplied by one | [5, 7) | 0 | 0 | 0/32 |
| R2–R5 silenced together | [5, 7) | 1.243 [1.203, 1.290] | −1.824 [−2.025, −1.613] | 32/32 |

The at-jump condition minus the mean of the two flanking times gave −0.047 [−0.061, −0.032] rate units and −0.164° [−0.196°, −0.130°] in loss. This comparison averages two different time points. It cannot show that silencing at the jump uniquely improves tracking.

## Reading the measurements

- **Trajectory.** At each saved time, take the root mean square of the change from the matched clean run over the 180 output rates. Summarize each trajectory by RMS over 161 saved times from the start of the intervention through 8 τ later. This equal window allows 6 τ of follow-up after release. The table averages those trial RMS values. The [machine-readable report](protocols/timing-results.json) includes individual seed and angle rows and gives RMS over the entire run, which includes different amounts of time before intervention.
- **Crossing and return.** The output crosses when its instantaneous rate RMS first reaches 1. A sustained return requires remaining below 1 through the end of follow-up, with at least 0.5 τ observed below threshold after release. All four relays silenced together yielded a median crossing latency of 1.20 τ. In 29 of 32 trajectories the return remained unresolved. Only three met the return criterion, with median return 1.20 τ after release. Runs without a crossing have no measured return time.
- **Task.** Negative changes indicate lower [angular loss](METRICS.md) than the clean run. Score all 321 frames of the 16 τ trial, charging 90° when output phase is undefined. Rate deviations and task loss can move in different directions. A changing output can move closer to the target.
- **Uncertainty.** Average the two cue directions within each seed first. Brackets give 95% paired percentile bootstrap intervals across the 16 seed averages, using 4,096 draws. Crossing counts describe trajectories. The two mirrored trajectories per seed share noise. The intervals cover simulated noise on this fixed design only. This exploratory test cannot establish biological effects or identify the mechanism behind the small changes in error.

## Replay

Run from the Circuit Bench directory using Node.js 20 or later. No packages are required.

```sh
node timing.cjs --check
node timing.cjs > my-timing-results.json
```

The first command repeats the experiment and checks the archived JSON including source hashes and reported values rounded to eight decimals. The second produces a fresh report. The script uses two workers. It checks for overlap among xorshift32 streams, including six reserved streams per seed for the previous pursuit and relay examples. It also checks the null event, positive control, upstream invariance, pre-event agreement and the 0.30 τ conduction delay. Ring indices in the JSON schedule are zero-based. The sham multiplies recurrent gain by one and all other scheduled interventions clamp the listed states to zero.

A next test would hold the cue fixed or reverse it at a new time, keeping the intervention schedule unchanged. That would separate effects tied to the input change from effects tied to the age of the evolving activity pattern.

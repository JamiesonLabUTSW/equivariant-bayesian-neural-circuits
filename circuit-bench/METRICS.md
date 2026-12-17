# How to decide what to try next

A useful comparison has a target, a reader and an intervention. In pursuit the target is an object in the world and the reader is the body. In the other six tasks the reader decodes the last population. Choose the endpoint before comparing alternatives. Scores use the complete saved trial, including the initial transient. The playhead, viewing interval, selected probe and playback speed have no effect on these scores.

## A minimal decision rule

1. State a directional prediction and a practically relevant improvement in degrees. Select a maximum acceptable loss of coverage and an activity budget. Keep the simulator version and target path fixed within each pair.
2. Change one property. Replay both conditions at each seed. Count independent pairs, never adjacent frames, as repetitions.
3. Inspect lower loss alongside coverage and network activity. A silent ring can improve on a systematically wrong decoder. Record that as a failure of the decoder. Recovery of the correct signal requires an active reader.
4. Repeat the chosen manipulation on previously unused seeds and target trajectories. Report errors separately by trajectory. If a parameter sweep chose the best condition, fresh tests are needed to assess that choice.

| Observation | Next experiment | What to compare |
| --- | --- | --- |
| Steering increases error | Disable steering on the same path, then halve motor gain in a separate comparison | World bearing and sensory decoding error |
| Output almost never activates | Bypass the relay with parallel drive or repair one cut | Coverage before interpreting loss |
| A step never settles | Reduce recurrence alone, then separately shorten relay delay | Fraction of trials reaching the criterion and time to reach it |
| Two rings move in lockstep | Remove the shared rhythm, then sever the edge while retaining common input | Locking, valid overlap and task loss |
| A new route reduces error but adds rings | Match total activity or compare both objectives across architectures | Whole-network activity and loss on fresh worlds |

The suggestions in `Measures.suggest` are deterministic prompts for controls. They do not infer causality.

## Whole-trial readouts

Call `Measures.score(run)` on either a full or summary simulation. A frame is active when the last ring has a defined circular-mean direction. In a weak or nearly flat response that direction may be numerically defined but unreliable. Inspect mass and order. Missing estimates are returned as `null`.

| Field | Convention |
| --- | --- |
| `loss` | Degrees, lower is better. Pursuit uses mean absolute **egocentric bearing** across all frames. Other tasks use `decodingLoss`. |
| `coverage` | Fraction of all frames with a defined last-ring phase. |
| `error` | Mean absolute shortest angular error on active frames, in degrees, relative to the target in sensory coordinates. During a hold the reference stays at the original cue location. |
| `decodingLoss` | Every active frame contributes its absolute angular error. Each missing direction contributes 90°, the expected error of a uniform random guess on a circle. This is a scoring convention. There is no random imputation. |
| `bearingError` | Pursuit only. Absolute target bearing averaged across the entire path. A stationary observer still receives a behavioral score. |
| `order` | Average normalized length of the last ring's first circular moment, from 0 to 1. Silent frames contribute zero. A sharply localized bump can be confidently wrong. |
| `energy` | Mean summed firing rate per ring, averaging equally over saved times and rings including silent ones. This is an activity proxy. |
| `totalActivity` | Mean summed firing rate over the entire network. Compare this across different population counts. The simulation supplies neither metabolic conversion factors nor a hardware energy measurement. |
| `phaseLock`, `syncCoverage` | Length of the mean unit vector of the first-to-last phase difference where both phases exist, and the fraction of jointly active frames. Requires two or more rings. Locking requires two valid frames. Constant phase offsets and shared input can both yield high locking. |

## Task-specific diagnostics

**Step.** At 5 τ the cue jumps. `recovery` gives the latency from the jump until the first sample of a continuous interval within 15° of target lasting at least 0.5 τ, including both endpoints. A subsequent loss of tracking is possible. Without a delivered, nonzero jump the metric does not apply. If an eligible trial never meets the criterion, it is right-censored. Both situations produce null. Count unsuccessful trials separately instead of reporting only the fastest successful trials. This endpoint evaluates tracking of the new cue. The paired response map separately measures return toward a reference trajectory after an intervention. A circuit can return to the reference while both circuits still track poorly.

**Hold.** From 6 τ onward, `retention` averages the cosine of output angle minus the removed cue angle. Silence scores zero, exact agreement scores +1 and an opposite report scores −1. Only trials with the sensor initially enabled qualify. A residual prior can preserve alignment, so remove it as a control.

**Sweep.** `lag` is the delay that maximizes mean cosine agreement between current output and the earlier cue. The grid covers 0–4 τ in saved steps of 0.05 τ. Every candidate uses the same set of active output times in [4,16) τ, one complete sweep cycle. Fewer than half active, a stationary output, an effectively flat objective, a disabled sensor or a static cue produce null. Ties favor the shorter delay. A boundary value means the optimum could lie outside the range. This alignment measure need not equal the programmed conduction delay. Relative amplitude, a weak response or a short recording can bias it.

## Paired uncertainty

`Measures.paired(rows)` accepts one row per distinct simulator seed. Each row contains `seed`, `baseline` and `treatment`. The latter two hold the trial scores. The difference is treatment loss minus baseline loss. Negative values favor treatment. To summarize multiple paths using the same seeds, average the matched losses across paths within each seed first. That estimate remains conditional on the chosen path set. When the batch runner supplies the excess loss over the matching sham control as the endpoint, the paired mean compares two effects of perturbation. Report absolute task loss alongside this contrast. A poorly tracking reference can appear insensitive to further disruption.

- `n`, `mean`, `median`, `sd`, `wins` and `ties` describe whole-pair differences. SD uses the sample denominator. A tie is an absolute difference no larger than 10⁻⁹ degrees.
- `lo` and `hi` are the 2.5th and 97.5th percentiles of 4,096 bootstrap means of the **paired differences**, resampling seeds with replacement and linearly interpolating sorted values. Seed sorting and a separate fixed random stream make the result reproducible without perturbing the simulation. Fewer than two pairs give null endpoints and SD.
- `p` is an exploratory two-sided exact binomial sign-test probability under independent, equally likely directions among non-tied pairs. All ties give null. The test concerns direction, whereas the interval concerns mean magnitude. Neither accounts for selecting a winner after looking at many endpoints or configurations.
- `coverageDelta` and `activityDelta` are mean changes in coverage and total activity, respectively, when available for every pair.

Small seed sets can give narrow, misleading intervals, especially when all runs are deterministic. Seed resampling measures variation over simulated noise at the selected settings. It cannot establish robustness to new worlds, biological validity or uncertainty in the assumed circuit.

## Verification

Run `node test/metrics.cjs`. The checks use hand-constructed angular traces, missing observations, exact shifts, dwell periods, intentional ties, swapped treatment labels and the previous pursuit trajectory. They also compare full runs with the memory-saving summary path. No external dependencies are required.

## How far did the disturbance travel?

For each saved time and ring, subtract the control's 180 firing rates from the treatment's rates. Square those differences, average over the 180 cells and take the square root. The resulting nonnegative RMS is in model rate units. A spatial shift and a change in gain can both create large differences. Check the angular trace, order and mass to distinguish them.

- The first sample with RMS ≥ 1 marks onset. Peak RMS, peak time and the trapezoidal integral of RMS measure intensity and persistence. The threshold is an exploratory choice. Always retain the continuous effect.
- Return is the time from the end of the last scheduled event to the first sample after which RMS stays below 1 through the end of observation. At least 0.5 τ must remain. An already recovered trajectory can have zero delay. No crossing has no return time. A crossing with insufficient follow-up or a persistent difference is unresolved.
- Check pre-event RMS and the unchanged upstream rings before attributing changes to the schedule. In pursuit a perturbation can change future sensory inputs through the body. In a feedback loop an upstream effect may be expected.
- Repeats use 8, 16 or 32 paired seeds following the displayed seed, skipping overlapping xorshift32 segments across the batch and original trial. Rerunning the same size replays the set. Expanding it retains the prefix. The browser intervals are exploratory, conditional on this world. Use the [screening protocol](SWEEPS.md) to separate selection and testing.
- For timed events the browser also reports mean full-trial output RMS across the repeated seeds, crossing counts and unresolved returns. The [timing experiment](TIMING.md) instead uses an equal 8 τ window starting at each intervention for its primary trajectory measure. It reports both measures in the result file.

# Choosing a circuit and challenging it on fresh inputs

A simulated animal tracks a target that jumps at 5 τ. Which wiring helps when the second ring is silenced for two time constants? The [example protocol](protocols/relay.json) compares a chain with two alternatives. It also tests whether any advantage depends on the disturbance.

## Run the example

From the Circuit Bench directory, use Node.js 20 or later. No packages or network access are required.

```sh
node test/sweep.cjs
node sweep.cjs --jobs 2 < protocols/relay.json > my-relay-results.json
node -e "const r=require('./my-relay-results.json'); console.log(r.selected, r.holdout?.scores)"
```

The example schedules 88 simulations. It screens both candidates at 60° on four seeds. Only the winning candidate and the chain proceed to two new cue angles, −85° and 100°, on eight different seeds. Every condition runs twice with the same noise, once with R2 silenced and once with no disturbance. Seeds and target angles describe this experiment. Reserve new ones for the next confirmatory test.

## What the example revealed

The direct fan produced the smallest screening loss. On the held-out paths, its mean loss under disturbance was 83.54°, compared with 103.66° for the chain. The paired change was about −20.12° and all eight seed averages favored the fan. Yet the candidate added about 293 units of mean total activity, and its loss on the 100° path was still above 90°, the expected error of a uniform guess.

The sham comparison changes the interpretation. Silencing R2 left the fan output unchanged because it receives input directly from R1. Silencing R2 in the chain actually reduced its loss by about 1.07°. The fan's advantage was already present without the disturbance. A next experiment could match the number of relays, vary the time of silencing and ask whether releasing the old representation helps after a target jump.

## Define a study

- Add the top-level field `"strict":true` for the archival convolution order. The default uses the faster solver. Both retain the same display-independent scoring interval. Keep the mode fixed within a study.
- Write the prediction and specify the baseline without a seed. Each candidate has a distinct name and a shallow change to the baseline. Keep world, target angle, population count and seed fixed inside each comparison. Ring indices in event schedules start at zero.
- Supply separate screening and holdout seed lists. To test new trajectories, also provide disjoint angle lists in both stages. Omitting both lists limits the test to new noise on the same task. The aligned world ignores angle, so it accepts only new seeds.
- Set `sham` to true for a matched control that removes all scheduled events from both configurations. With this option the event schedule stays fixed across candidates. Without it, a candidate can add or change events.
- Optionally set practical limits before running. For example, `"limits":{"minCoverage":0.8,"minImprovement":5,"maxActivityIncrease":300}` requires mean coverage of at least 80%, at least 5° improvement and at most 300 additional units of mean total network activity on **each** angle. These thresholds are illustrative. The supplied example imposes none.
- Candidates passing all declared screening limits rank by mean loss. The earliest listed wins an exact tie. If none qualify, the holdout stays unused. The same limits are reported for the selected candidate on the holdout. A failed holdout ends that test. Never choose the runner-up by inspecting the same holdout.

## Read the output

`screen.rows` and `holdout.rows` contain full-trial [metrics](METRICS.md) for each seed and angle. The treatment array follows the stage's score order. Under `scores`, negative `loss.mean` favors the candidate. `paths` lists angle-specific means and constraint failures. The winner can still be worse than baseline when no improvement threshold is declared.

For sham runs, `excess.mean` is the candidate's disturbed-minus-clean loss minus the corresponding difference for the baseline. Negative values indicate a smaller disturbance penalty. Raw rows include both sets of measurements. Check coverage and activity alongside any apparent gain. A silent output incurs a 90° decoding penalty and can outperform a systematically wrong response.

The runner averages angles equally within each seed before calculating paired differences, bootstrap intervals and sign tests. The interval describes simulated noise on the selected paths. It cannot estimate uncertainty across new worlds or animals. Treat screening comparisons as exploratory. Protocol and source hashes support replay. They do not prevent reusing held-out seeds across separate invocations.

## Computational boundaries

The default uses at most two workers. Select one to four jobs, subject to available parallelism. Each worker reuses one seed's noise across its conditions, computes summary frames and returns scores only. Worker completion order does not affect the JSON. The runner checks for overlapping xorshift32 draw segments across seeds and rings, even when seed labels differ. This prevents exact draw reuse across distinct trials and does not establish statistical independence. Keep the check synchronized with any engine change to the random number generator.

Limits per study are 1–32 candidates, 2–128 seeds and up to 16 angles per stage, and 8,192 total planned simulations. A completed JSON includes the Node version, SHA-256 digests of the three source modules and a SHA-256 digest of the parsed protocol serialized with JSON.stringify. Preserve the exact protocol and source revision for replay.

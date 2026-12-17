# Circuit Bench · Network laboratory

Two recurrent circuits can agree on a direction and respond very differently when a relay goes quiet. Circuit Bench lets you build the wiring, schedule a disturbance and replay the same random draws without it. Watch the signal move through the network, then ask whether the change reached the output and whether it helped the task.

**Version 3.1 · 17 December 2026.** Exploratory simulation & interactive companion lab. The model adapts a published circuit formulation and uses no fitted animal data. [Model assumptions](METHODS.md) · [Engine and performance](ENGINE.md) · [Measurements](METRICS.md) · [Vision](VISION.md) · [Review guide](REVIEW.md).

## Train a readout

Open [dist/tasks.html](dist/tasks.html) (or serve `dist/` locally via `python3 -m http.server 8080 --directory dist --bind 127.0.0.1` and visit `http://127.0.0.1:8080/tasks.html`) to run **Task lab**: test whether a single ring can retain a direction after a cue disappears and solve an antipodal quadrant XOR gate ($k=2$ quadrupole irrep), compare intact recurrence against feedback-off and **activity-matched uniform drive**, and compare unconstrained ridge refits against **$SO(2)$-equivariant Fourier ridge**. See the [task protocol, reference scores and controls](TASKS.md).

## Start with one relay

Open [dist/index.html](dist/index.html) locally or serve it with `python3 -m http.server 8080 --directory dist --bind 127.0.0.1` and visit http://127.0.0.1:8080. A local server allows browsers with restricted file workers to use background computation. No installation, account or outside assets are required for this copy.

1. Choose **Redundant relays**. The first population feeds four relays, which all feed R6. The cue jumps at 5 τ. Predict what will happen if just one relay goes quiet.
2. Choose **Perturb** and select **Silence R2 at jump** from the relay schedule menu. Record your prediction and choose **Run schedule**. The event lasts 2 τ. The control is the same configuration with all timed events removed. A permanent lesion stays in both runs.
3. In **Response**, choose a population and a time. Look for the first change in R2, then R6. Open **View measurements** to compare task loss, output coverage, activity, threshold crossings and sustained return. Use **Run seed pairs** to measure sensitivity to new noise. Save a revision to the notebook.
4. Replace the schedule with **Silence R2–R5**, then the **R2 gain ×1** control. Ask whether the magnitude of the output change predicts the direction of the task effect. The [timing study](TIMING.md) repeats these comparisons across both cue directions and three intervention times.

## Build a harder challenge

- Select 1–16 populations, each with 180 tuned units. Use a chain, fan-out, fork, mesh, shortcut loop, ordinary loop or parallel inputs. **Edit wiring** opens a directed matrix of up to 240 links. Choose source and receiver, signed weight and delay. Custom weights are absolute. The default patterns normalize weight by the receiver's incoming link count.
- **Perturb** supports up to 12 scheduled events on any population or all of them. Add directional pulses, silence, incoming link cuts, sensory blackouts, local gain changes or noise bursts. Use **Add to schedule** for each event when combining them. The preset global rhythm separately modulates external and inter-ring drive.
- **Pin baseline** preserves an earlier trajectory in the trace. Change one setting, then choose **Paired test** to record the contrast with the same seed and population count. The active treatment becomes the visible trial. For a fresh comparison, restore the preset.
- **Pooling challenge** tests whether two splits of identical inputs are distinguishable. Try the conflicting-input world for a positive control. **Closed-loop pursuit** lets the last population steer an observer and change the next sensory input. Turn the motor off as a control.

## Read the instrument

| View | What to inspect |
| --- | --- |
| 3D circuit | Rate height and circular mean direction. Drag to orbit, scroll to zoom and tap to probe. |
| Activity map | Preferred angle against time. Brightness indicates rate. The cue is a common reference overlay. |
| Signal flow | Directed wiring and schematic propagation. The moving points are illustrative. |
| Response | Cellwise RMS rate difference between the paired traces, shown separately for each population. Colors scale to the peak of that comparison. Use numbers to compare across runs. |
| Statistics | Occupancy, empirical surprisal, fluctuations, spatial entropy, locking and displacement over the selected time window. |
| Arena | World heading, target and egocentric bearing during pursuit. |

**Signal delay** changes the simulation. Playback speed, visible window and sample stride change only the display. Full-trial scores use all 321 samples. The engine steps every 0.01 τ and saves every 0.05 τ. There is no assumed conversion to milliseconds. **Reference arithmetic** uses the original order of summation for sensitivity checks and historical replay.

## Reproduce and review

Use Node.js 20 or newer. No packages are required. The archived runs used Node.js 24.24.0.

```sh
node test.cjs
node test/task.cjs
node task.cjs 1729053 0.5 --check
node test/engine.cjs
node test/metrics.cjs
node test/responses.cjs
node test/sweep.cjs
node timing.cjs --check
node sweep.cjs --jobs 2 < protocols/relay.json > my-relay-results.json
node trial.cjs < pursuit.json > my-pursuit-results.json
node benchmark.cjs 9
```

- [Timing](TIMING.md) examines the same network before, at and after a cue change. [Results](protocols/timing-results.json) include per-seed observations. Use the strict mode for comparison.
- [Architecture screening](SWEEPS.md) tests a chain, fork and direct fan, then evaluates the selected circuit with new angles, seeds and matched controls. [Results](protocols/relay-results.json) use the fast solver.
- [Pursuit](pursuit.json) preserves the [historical v1 result](pursuit-results.json). The single-contrast runner defaults to reference arithmetic. The rows replay exactly in the tested runtime, while v2 adds configuration and mode metadata. The UI starts with steering enabled, so its default contrast reverses the sign.

## Keep an experimental record

The notebook uses browser-local storage when available. Export before moving hosts or devices. **Protocol JSON** preserves active and pinned configurations, the cursor, probe and scores. **Notebook JSON** separately includes predictions, revisions, controls and seed-level repetitions. **Trace CSV** exports every active-run rate. **Response CSV** exports per-ring RMS over time. Browser notes are editable. Treat them as exploratory records.

Agents can use the same engine via the command line. Where supported, the optional browser tools `inspect_circuit` and `test_circuit_pair` inspect state and run a predicted paired comparison. The latter writes a local notebook entry. No remote MCP service or cluster is required.

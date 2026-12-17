# Independent review brief

Use the same branch and record its commit, runtime, protocol, and seed set. Run the tests before editing. The most valuable feedback is a reproducible discrepancy, a stronger counterexample or a clearer intervention.

## Two results to challenge first

1. Replay [the relay experiment](SWEEPS.md). Compare the direct fan advantage under silence with its advantage under the matched control. Match the path lengths next. Does the interpretation survive?
2. Replay [the timing study](TIMING.md). Change the RMS threshold, follow-up and cue time independently. Preserve the original results. Can a transient drop in rate disrupt a trajectory and improve the decoded direction at once? Separate gain from changes in shape by comparing profiles normalized by mass on active frames.

## Scientific validity

- Does the discrete kernel preserve the density and angular units of equations 2–4? Compare a direct sum and a separate numerical solver, including tails and wraparound.
- Does equal pooling remain invariant with the same noise? With independent noise, compare distributions across balanced assignments instead of trajectories. Demonstrate a positive control that restores information.
- Separate oracle access from learned access. A projection known only to the simulator belongs in the evaluator. Fit any learned axes, thresholds and polarity on training cohorts. Hold out whole worlds as well as seeds.
- For pursuit, freeze one unseen family of target paths. Compare stationary, one-ring and two-ring controllers with matched input, gain and delay. Use per-world paired contrasts and report uncertainty across worlds. Can an open-loop replay account for the effect?
- Inspect low-order states, periods with undefined phase and warm-up sensitivity. Challenge any inference from phase locking to coupling, from occupancy to equilibrium, or from rate to metabolic cost.

## Fidelity and engineering

- Sweep integration step, harmonic cutoff and output stride independently. Agree on numerical tolerances before measuring discrepancies. Match noise increments across step sizes where possible.
- Check exact lag at a wired edge, the direction of feedback and whether a lesion has an unintended bypass. Confirm replay after exporting and restoring a protocol.
- Attempt to falsify a result by changing display speed alone. Summaries should stay fixed for the same analysis window. Verify that source labels are absent from any restricted observer.
- Compare runtime and memory per simulated τ with one, four, eight and sixteen populations. Test small screens, reduced motion, keyboard controls and assistive technology. Browser integration and WebMCP support require separate verification.

## Elegance and creative direction

Can a colleague identify the manipulated variable, the measured outcome and a negative control within one minute? Which graphic would you remove? Sketch a view that exposes something hidden by the current displays. Propose one new organ and one world in which it would make a testable difference.

## Return format

Supply the claim under review, smallest reproducible case, predicted result, observed result, confidence and alternative explanation. Include the exact protocol or a patch and one falsification test. Distinguish blockers for scientific interpretation from improvements to the interface.

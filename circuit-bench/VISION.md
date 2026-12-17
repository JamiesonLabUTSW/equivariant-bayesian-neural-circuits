# A living bench for circuit experiments

A useful scientific instrument lets a beautiful hypothesis fail in public, down to the seed and the time step. Imagine watching a population carry a clean, coherent bump of activity while the animal it steers gets farther from the target. The central question changes. Which feature of that bump is useful to the next population, under what conditions, and at what cost?

## The first experiment worth building around

Give two candidate circuits the same sensory history and arrange for them to end with the same decoded angle. Briefly remove input. Then present an ambiguous cue. Before running the continuation, predict whether the two circuits will choose the same direction, recover at the same speed and consume similar resources. Repeat with an intervention on gain alone and with one on position alone.

If future behavior differs, the angle was an incomplete description of state. If the difference disappears after matching gain, that narrows the possible explanation. If the difference survives, ask about the remaining shape modes, synaptic state or delayed signals between populations. This is a tractable connection between the geometry of a representation and the computation that produced it.

## A creature that can be taken apart

The current demonstrator couples one to sixteen rings, two input sources and a turning response. Signed, delayed connections and timed interventions let us compare a single relay with parallel routes. The [timing study](TIMING.md) shows why the distinction between a displaced trajectory and an impaired task matters. A more capable system could let researchers assemble named organs. Each organ would specify what it reads, what it emits, the units, the clock, the noise source and the interventions it accepts. An observer should never receive a hidden world variable through a diagnostic port.

| Component | First useful extension | Decisive control |
| --- | --- | --- |
| World | Occlusion, landmarks and two routes with identical final cues | Replay the same input sequence without action |
| Sense organ | Separate afferents with different tuning widths and correlated noise | Pool the two drives exactly, then restore one source label |
| Recurrent circuit | Independent reference implementation and explicit interneuron variant | Recover the published baseline before fitting new tasks |
| Body | Turn inertia, delayed motion and a second modality | Compare active control with a yoked observer |
| Global drive | Phase-shifted modulation of input, recurrence or inhibition | Match mean input and RMS drive, then randomize phase |
| Observer | Downstream decoder restricted to signals a circuit can access | Show a separate oracle ceiling and a shuffled-label control |

## One run, several views

The 3D scene should explain the wiring. A temporal map should reveal the order in which a response propagates. A statistical view should tell us whether the same pattern recurs across trials. A fixed cursor should address the same stored state in every view. A vivid animation can suggest a question. Only a controlled intervention can answer a causal one.

An important next visualization is the joint trajectory of angle, gain and one shape mode. Overlay drift arrows and uncertainty only where occupancy is sufficient. Estimate forward and reverse transitions under matched conditions before discussing probability currents. Keep sample mass visible wherever a landscape is sparse.

## A research loop people and agents can share

1. Freeze a world, an observable and a prediction. Specify which variables a reader is allowed to use.
2. Explore cheaply with the browser model. Save failures, parameter changes and noise seeds alongside successes.
3. Give an independent reviewer the same protocol and an alternative explanation. Invite the smallest change that separates the hypotheses.
4. Hold out whole worlds and new seeds for confirmation. Refit every learned projection inside the training split. Keep model selection separate from scoring.
5. Promote a model to a slower reference solver or a batch cluster only when the browser approximation passes a declared tolerance. Track update counts, memory, latency and measured energy separately.

## What would count as progress

**First milestone.** Reproduce one specified figure from the reference model, independently, including failure regimes. Publish a discrepancy report.

**Second milestone.** Build a source-restoration challenge. With exactly matched drives, no downstream reader should recover the hidden split above chance on new assignments. Restore a single prior-precision cue and predict when the choice should reverse. Distinguish a helpful cue from a leaked label.

**Third milestone.** Test a closed-loop creature on unfamiliar trajectories. Compare a recurrent controller, an instantaneous readout and a predictive controller with equivalent access to the world. Score tracking loss, recovery after perturbation, and cost separately. The reward is a narrow claim about which circuit property helps in which environment.

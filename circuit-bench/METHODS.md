# Model and verification

## What the circuit inherits

The starting point is [Ren, Chen, Deans, Wu and Zhang, *Concurrent model evidence computation and posterior sampling in continuous attractor network subspaces*](https://doi.org/10.64898/2026.09.02.748767), a 2026 preprint. See equations 2–4 and appendix H, especially Table 1. This is a discrete adaptation of the single excitatory population with divisive inhibition. It does not reproduce the paper's calibrated posterior or evidence results. It does not explicitly model PV or SOM cell dynamics.

For each ring in the absence of timed interventions, 180 model neurons tile the circle in 2° steps. With time measured in τ, the implementation uses

$$r_i=\frac{[u_i]_+^2}{1+0.0005\sum_j [u_j]_+^2}$$

$$u_i(t+h)=u_i(t)+h[-u_i(t)+g(Kr)_i+(1+A\sin(2\pi ft))D_i(t)]+\sqrt{h F [u_i(t)]_+}\,\epsilon_i.$$

The kernel uses shortest angular distances in degrees, width 40°, and prefactor $1/(40\sqrt{2\pi})$. Summation over cells supplies the discrete density factor. The simulator approximates the circular convolution with the constant mode and twelve Fourier harmonics. This truncation is a numerical choice. The implementation uses Euler–Maruyama with step 0.01 τ, zero initial conditions, unit normal draws from seeded per-ring streams, Fano-like noise factor 0.5 by default and 321 saved frames over 16 τ. No burn-in is discarded. There is no conversion of τ into biological milliseconds.

## Choices introduced for this bench

- **Inputs.** A sensory profile and a prior at zero each use a Gaussian of width 40° filtered by the common kernel. The shifted profile uses linear interpolation. Sensor and prior gains are 8 times the chosen share and its complement. The switches zero each separately. These amplitudes are bench parameters, without an absolute precision calibration.
- **Connections.** In a chain the first ring receives both sources. Each following ring receives the previous ring's filtered rates times the coupling coefficient, delayed by a whole number of solver steps. Fan-out connects the first ring to all others. Loop adds a return path to the first. Parallel applies the external sources to each ring independently. A lesioned ring stays at zero. A global sinusoid modulates external and delayed inter-ring drive. The sinusoid leaves local recurrence unchanged. Fork, mesh, shortcut and custom wiring are specified in [the engine notes](ENGINE.md). Up to 16 populations can interact. This extension is a modeling choice.
- **Interventions.** A timed silence clamps state and firing to zero. A cut removes incoming inter-ring drive at the receiver. A blackout removes only sensory input. Gain and noise events multiply the recurrence coefficient and variance factor, respectively. A directional pulse adds a signed, unmodulated Gaussian drive to the derivative. Events can overlap. The [schedule conventions](ENGINE.md) specify ordering and timing.
- **Feedback.** For pursuit the target is $a\cos(\pi t/10)$ degrees. The bearing is the wrapped target minus heading. Heading advances at $90m\sum_i r_i\sin\theta_i/(100+\sum_i r_i)$ degrees per τ using the last ring, with motor gain $m$. This is a deliberately simple controller. It can lag, amplify error or overshoot. Other worlds are open loop.
- **Readout.** Phase is the argument of the first circular moment of firing rates. Order is its normalized magnitude. Silent or numerically directionless frames have no phase. The UI gives silent frames zero order. For a close-to-flat population the phase may still be unstable. Review phase and order together.
- **Sampling.** Saved rates use 32-bit floats. Instantaneous summary moments use the solver's 64-bit rates. Angle traces show wrapped phase, with line breaks at the wrap. Rate heights in 3D clip above 82.15 and heatmap brightness saturates at high rates. Exported rates are unclipped.

## What the summary estimates

Framewise entropy uses normalized firing rates within one population, in nats. It is not a measured posterior entropy. Phase locking is the length of the mean unit vector of the first-to-last phase difference over active frames. Shared drive alone can produce it. MSD averages squared shortest-angle displacements over a fixed 0.5 τ lag. It mixes drift and fluctuation. Occupancy uses 24 bins. The joint map adds 14 order bins, omits empty bins and shows negative log empirical frequency, with contrast adjusted for the active sample count. It is a finite-time observation, without an equilibrium or thermodynamic interpretation. Window statistics include both endpoints.

The paired RMS compares every saved rate, over cells, populations and times. The tracking endpoint is the mean absolute **world bearing** over the full trial, including the transient. The separate output decoding error compares phase to current bearing on active frames. For non-pursuit tasks, undefined output contributes a 90° penalty to the primary loss. Repeats vary noise while fixing the world. See [measurement definitions](METRICS.md) for the paired bootstrap and response thresholds. Time frames are autocorrelated.

## Checks and limits

The dependency-free tests check input validation, convolution against direct sums for three profiles, replay at fixed seed, seed sensitivity, the deterministic limit, matched-drive invariance and its offset control, causal delay, lesion and bypass, closed-loop sensory feedback, finite rates and summary bounds. The original eight-seed pursuit means were 60.67° stationary and 81.31° moving, with 6.48° sample SD across moving trials. All eight moving trials had higher error than the stationary reference. The stationary reference is identical across seeds because its world trajectory is deterministic. This exploratory comparison followed inspection of a single seed and the settings were not preregistered. It does not imply a general disadvantage of recurrence.

A serious replication needs independent checks of kernel conventions, gain parameters and equilibrium burn-in, convergence under smaller timesteps and larger mode counts, and a reference comparison to the authors' implementation. The saved-state equality under exact pooling is a test of symmetry by construction. It supplies no empirical evidence that real neurons discard source information.

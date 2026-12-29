# Do NUTS trajectories hit the walls of the priors on the Gaussian-light likelihood, and does a logit cure it?

Question `nuts-prior-walls-imaging-mge`. `af.BlackJAXNUTS` samples the physical log posterior, which is minus
infinity outside a uniform or truncated prior. A trajectory that steps over such a wall stops there and is counted
as a divergence. The plan below was committed after pilots and before the deciding runs.

## Plan, written before the deciding runs

**Not answered before.** The one NUTS run on record for this cell (HST on an A100, 2026-08-29, quoted in
`scripts/misc/wall/rates.py`) had 400 divergences in 800 draws and did not converge. Nobody recorded why.

**The cell.** `imaging/mge`, Euclid: 8 free parameters. Walls: the lens centre is uniform in +-0.1 arcsec, and the
four ellipticities are cut at +-1. The source centre has none. HST takes about 92 ms for a value and gradient on
this machine against 16 ms for Euclid, so HST chains do not fit.

**What the pilots showed** (seed 100, not used again).

- At the best fit the nearest wall is over 130 standard deviations away. One physical chain (200 warm-up steps, 100
  draws) had 10 divergences in warm-up and none after. So the shipped cell is expected to say little about walls.
- On a small Gaussian with a wall through its peak, 99% of the physical draws diverged.

So there are two cases:

| Case | Upper limit of the lens light's first centre parameter |
|---|---|
| `shipped` | 0.1, as in the cell |
| `cut` | -0.00099342, the best fit itself, so the wall goes through the peak |

`cut` is made up. It stands for a parameter that piles up at its limit, and says nothing about how often one does.

**Arms.** `physical` steps in the parameters, as the library does. `logit` steps in `af.BijectorLogit`'s space, which
is already in PyAutoFit, with its log-Jacobian. `scaled` divides each parameter by a quarter of its box width: the
same change of scale as the logit in the middle of the box, with the walls kept. All share one log posterior.

**Cause of each divergence,** from the state the trajectory stopped at, never from counts:

- `wall`: outside the box, and the energy error would be allowed (1000 or less) if the box were taken away;
- `wall_and_unstable`: outside the box, but it would have diverged there without a box too;
- `inside`: inside the box with a finite likelihood. Kinks, sharp bends and steps that are too long all land here;
- `invalid_model`: inside the box, likelihood not finite (an ellipticity of 1 or more).

**Settings,** as the library's defaults unless said: diagonal metric from the identity, target acceptance 0.8, at most
10 doublings. One chain per seed, 200 warm-up steps and 200 draws (the library's defaults are 500 and 1000), because a
chain takes about 8 minutes here, half of it in the first 50 warm-up steps. Every
arm starts at the best fit; in `cut` the first centre starts half a standard deviation inside the wall.

**Known answer first.** Four independent Gaussians in a box, one cut at its peak, one pushed against its wall from
two standard deviations outside, two far from any wall. Seeds 0 to 4, 300 warm-up steps and 2000 draws. The lens runs
do not count unless the logit arm's means are all within 4 standard errors of the truth and its standard deviations
within 15%.

**Runs, in this order:** `cut` with `physical` and `logit`, `shipped` with `physical` and `logit`, `cut` with `scaled`,
each with seeds 0 and 1.

**Decision rule.** Percentages are of the 200 kept draws of one chain. ESS is the smallest bulk effective sample size
of the 8 parameters.

1. *Do walls matter in the shipped cell?* Yes if a physical chain has at least 1% `wall` divergences, no if neither
   has any divergence outside the box, unclear otherwise.
2. *Does adaptation shrink the step?* Yes if the adapted step size of both `cut` physical chains is less than half
   that of both `shipped` physical chains, no if neither is, unclear otherwise.
3. *Does the logit cure it?* **This decides the outcome.**
   - Yes if, in `cut`, both physical chains have at least 10% divergences outside the box, both logit chains have at
     most 1% divergences of any cause, the worse logit chain has at least twice the ESS per gradient of the better
     physical one, and both logit chains agree with the reference.
   - No if a logit chain has 5% or more divergences, disagrees with the reference, or the worse logit chain has no more
     ESS per gradient than the better physical one.
   - Unclear otherwise.

The reference for `cut` is the draws of the four `shipped` chains that lie inside the cut box, which is the same
posterior by definition. They agree if every mean is within 4 combined standard errors.

`scaled` decides nothing. If it diverges at the wall like `physical`, the gain comes from losing the wall and not from
the change of scale.

**Prediction.** 1: no. 2: no, the step shrinks by less than half. 3: yes.

**Not covered.** HST and the other instruments, GPUs, other walls or several at once, a free mass, a cold start, a
dense metric, and how often real fits pile up at a wall. Two seeds and short chains.

**Stop** when these runs are done, or at 17:20 UTC. Runs missing then make their part unclear.

## Change to the plan, 2026-12-29 16:17 UTC, before any logit result on the lens

**What had run.** The known-answer test passed (all 15 chains). One `cut` chain of the physical arm was complete (seed
0): 194 of its 200 kept draws diverged at the wall. The first `cut` chain of the logit arm was stopped in warm-up, at 5
divergences in 50 steps. It had needed 16,250 gradients for them, against 623 in the physical arm.

**Why the change.** Near a wall the logit stretches the cut parameter to a width of about 1, while the source centre
keeps its width of 0.0004. From the identity metric the first trajectories then need up to 1023 steps. Two such
chains do not fit in the shift.

**The change.** Every arm starts its warm-up from the same physical scales instead of the identity: the standard
deviations of a Gaussian at the best fit, divided by the slope of the arm's map (`--metric laplace`). The library offers
this as `inverse_mass_matrix=<array>`. The seeds are now 10 and 11. Everything else stays, **the decision rule included**.
The seed-0 chain is reported and not counted.

**What this costs.** The result no longer covers the library's default start from the identity. There the logit has
a real price in warm-up, which these runs measure only for the first 50 steps of one chain.

**Later the same day,** 16:46 UTC: the last run may start at 17:30 instead of 17:20, for every worker of the shift. The
physical `cut` chains were complete by then and no logit chain was. Chain lengths, seeds and the rule are unchanged.

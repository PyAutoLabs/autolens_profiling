# Is the evidence right when the two regularization coefficients are far apart?

Asked by the human on 2026-12-28, after the property checks of that day's shift
([group](adaptation_group_pixelized_properties.md), [several galaxies](adaptation_multi_galaxy_pixelized_properties.md),
[interferometer](adaptation_interferometer_properties.md)). Between 2% and 25% of prior draws failed numerically, most
of them where the inner and outer coefficients of `Adapt` or `AdaptSplit` were far apart. What was not known is whether
the draws that do return a value there return the right one.

## Plan, written before the deciding runs

**Question.** For models with far-apart coefficients that return an evidence, is it correct? And what is lost at the
models that fail?

**Reference.** `scripts/misc/hazards/exact_evidence.py` computes the same evidence with 32 significant digits instead
of 16. It starts from the cell's own mapping matrix, data, noise, source-pixel signals and mesh, builds the
regularization matrix with exact fractions, and finds its own non-negative reconstruction. Each determinant is computed
in two orders. The most extreme model of each cell is also computed with interval arithmetic, which bounds its own error.

**Likelihoods.** Six, all on the route designated for a CPU: Delaunay with `AdaptSplit` and rectangular with `Adapt`,
each for the group (`euclid`), several galaxies (`hst`) and interferometer data (`sma` with its new noise of 2.6).

**Models,** 35 per likelihood:

| Models | Number | What they show |
|---|---|---|
| The ordinary point, with the outer coefficient 1e-7 to 1e7 times the inner and their geometric mean at 1 | 11 | how the error grows with the ratio, at one lens |
| Prior draws that returned a value, with the largest ratios | 14 | what a search meets |
| Other prior draws that returned a value | 4 | the ordinary case |
| Prior draws that failed, spread evenly in ratio | 6 | what is lost by failing |

If fewer than six draws failed, all of them are used.

**Decision rule.** An evidence is right if it is within 0.1 of the reference in log evidence. A nested sampler's own
uncertainty is about that size or larger.

- **Yes:** every returned value of all six likelihoods is within 0.1.
- **No:** any returned value is not.
- **Unclear:** the reference could not be computed, or its two orders differ by more than 0.01, for over a tenth of the
  returned models.

The share above 0.01 is reported too, and which term of the evidence is wrong.

**Options for the human.** The runs also decide between leaving the priors as they are, narrowing them, and limiting the
ratio. For that the note reports how far below the best model the failed draws are by the reference, and
the largest ratio at which every value is right. Nothing in the library changes without the human's decision.

**Seen before this plan was committed.** Testing the script on the group Delaunay likelihood gave three of its ladder
points: errors of 7e-12 at ratio 1, -0.006 at 1e6 and -3e-9 at 1e-6. No other model has been compared.

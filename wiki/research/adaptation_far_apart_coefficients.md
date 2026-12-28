# Is the evidence right when the two regularization coefficients are far apart?

Asked by the human on 2026-12-28, after the property checks of that day's shift
([group](adaptation_group_pixelized_properties.md), [several galaxies](adaptation_multi_galaxy_pixelized_properties.md),
[interferometer](adaptation_interferometer_properties.md)). Between 2% and 25% of prior draws failed numerically, most
of them where the inner and outer coefficients of `Adapt` or `AdaptSplit` were far apart. What was not known is whether
the draws that do return a value there return the right one.

## Answer

**No, not always, but every wrong value found was far too poor a fit to matter.** Of 210 models over six likelihoods, 168
returned a log evidence, and 11 of those were wrong by more than 0.1. Each was too high, by 0.3 to 24.

| Likelihood | Returned | Wrong by over 0.1 | Largest error | Best wrong value, below the cell's best | Best failed model, below the cell's best |
|---|---:|---:|---:|---:|---:|
| Group Delaunay | 29 | 2 | 4.4 | 11,209 | 19,695 |
| Group rectangular | 29 | 7 | 23 | 11,676 | 16,730 |
| Several galaxies, Delaunay | 27 | 0 | 0.004 | | 12,951 |
| Several galaxies, rectangular | 28 | 2 | 24 | 47,381 | 22,019 |
| Interferometer Delaunay | 26 | 0 | 0.02 | | 3,789 or more |
| Interferometer rectangular | 29 | 0 | 5e-7 | | 3,498 or more |

- **When.** All 11 have an outer coefficient at least 1e7 times the inner. Up to a ratio of 1e5 the largest error is 0.004, and
  at 1e6 it is 0.006. With the inner coefficient the larger, the largest is 0.02.
- **Where.** In all 11 the whole error is in `log det H`, the determinant of the regularization matrix. Their other terms are
  right to 1e-4 or better.
- **The reference is sound.** Interval arithmetic on the most wrong value of each likelihood gives the same determinants
  to 1e-4 or better. For one returned model of 168 the two orders differ by more than 0.01 (0.09, where the error is 16).
- **A cheap guard does not work.** The error estimated from the Cholesky factor misses 3 of the 11 wrong values, which are 10
  to 15 too high. It never flags one that is right to 0.001.
- **Faint sources do not change this.** With the group's source dimmed to a total signal-to-noise of 15, every value compared near
  the top is right to 1e-6, for both meshes. Pairs with the outer coefficient at least 1e7 times the inner still fit
  at least 3,698 worse than the best.
- **Two failed models have no reference.** One Delaunay draw for several galaxies and one for the interferometer are not
  positive definite even with 32 digits. For some of the interferometer's failed draws only an upper limit was found.

### Options

| Option | Wrong values in imaging | Failed draws in imaging | Failed interferometer draws (Delaunay, rectangular) | Cost |
|---|---|---|---|---|
| Leave as it is | stay, thousands below the best | stay, and are rejected | 64, 13 of 256 | none |
| Outer at most 1e5 times inner | none found | all 64 go | 64, 13: no change | cuts 16% to 21% of the prior |
| Both within 1e-3 to 1e3 | none found (the ratio is at most 1e6) | all 64 go | 1, 0 | cuts 74% to 80% of the prior |
| Reject by the estimated rounding error | 3 of 11 stay | stay | no change | small |

**Recommendation: leave it as it is.** The wrong and failed models are thousands below the best in log evidence, so a search
discards them either way. A tighter prior would change every fit's evidence and could exclude a good model for other
data. If one is wanted anyway, the limit of 1e5 on the ratio is the better one: it removes every wrong value and every failed
imaging draw found here, and cuts far less than narrower priors.

**Not tested:** a full search, other lenses for the ladder of ratios, a faint source with interferometer data or several galaxies, and the
JAX route, which may round differently.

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

## Follow-up, planned at 17:20 UTC before its runs

Known by then, with about a third of the models compared: some returned values are wrong, by up to 24, so the answer is **no**.
The whole error is in `log det H`. The other terms are right to 1e-8 even there.

**Can the wrong values be recognised without a reference?** A Cholesky factorization loses the digits that cancel on its
diagonal. The error of `log det H` should be about `1.1e-16 * sum(H_ii / L_ii^2)`, which costs almost nothing, because the
factor `L` is computed anyway. If that works, a fourth option is to reject a model whose estimate is too large, as a model
whose factorization fails is rejected today.

Test: `exact_evidence.py --estimate` computes this for all models of the main comparison, from the library's own `H`.

- **Yes:** at a limit of 0.01 on the estimate, every returned value wrong by more than 0.1 is caught, and no value that is
  right to 0.001 is.
- **No:** a value wrong by more than 0.1 passes at that limit.
- **Unclear:** all wrong values are caught, but some right ones too.

The reference failed for a few models that had failed in the library too, because its block solver went in circles. It now
falls back to a method that cannot, and those models are run again. This changes no returned value.

## Second follow-up, planned at 17:40 UTC before its runs

Known by then: every returned value of the main comparison. All wrong ones (0.3 to 24 too high) have an outer coefficient at
least 1e7 times the inner, and all fit at least 11,000 worse than the best model of their cell. The estimate of the first
follow-up misses three of them, so that answer is **no**.

**Could a wrong value win for a faint source?** The sources here are bright, so bad coefficients cost thousands in log
evidence. The error is in `log det H`, which does not depend on the data. With a faint source the evidence is much flatter, and
an error of 10 could then make a wrong model the best one.

Test, with `scripts/misc/hazards/faint_source.py`: the group, Delaunay and rectangular, at the ordinary lens. The source is dimmed
until its total signal-to-noise is about 15, with the same noise and adapt image. Both coefficients take every power of ten in their prior
(169 pairs). The five highest values, and every value within 50 of the highest, up to 40, are compared with the reference.

- **Yes, it could:** the highest returned value is wrong by more than 0.1, or a value wrong by more than 0.1 is within 25 of the
  highest right one.
- **No:** neither happens for either mesh.
- **Unclear:** the reference fails for a value that would decide.

If yes, leaving things as they are is not safe for faint sources, and the recommendation will say so.

## Results and records

`results/misc/hazards/far_apart_coefficients/` has one file per likelihood, with the library's value, the reference, the
error of each term, the estimated error, and the interval arithmetic where it was run. `faint_source/` has the 169 pairs for each
mesh. In the faint test 20 Delaunay and 9 rectangular pairs failed. 72 rectangular and 71 Delaunay values are within 50 of
the highest, and the 40 highest of each were compared. Those include every value within 25.

By the rules above: the main question is **no**, the estimate is **no**, and the faint source is **no**, it could not.

The table of options counts the same 256 prior draws per likelihood as the property checks. All ran on one shared 4-core cloud
CPU, one thread each.

# Do the speed-ups of the Gaussian-light likelihood hold over a real search on JAX CPU?

From `pyauto-brain adaptation suggest`: `speed-imaging-mge-cpu-whole-search`. Two merged changes were measured one
model at a time, on draws from the middle of the prior: [a smaller FFT frame](adaptation_psf_image_fft.md) (35% on
`hst`) and [sub-pixels in layers](adaptation_mge_mapping_matrix.md) (11% on `hst`). Together that is about 42%. A
search sends batches of 50 models under `vmap`, from all over the prior and later from the posterior.
[For a pixelized source](adaptation_nnls_nautilus.md), 47% for single calls became 13% over a search.

## Plan, written before the deciding runs

**Likelihood.** The imaging Gaussian-light cell on `hst`: 20 Gaussians for the lens and 20 for the source. The cell
fixes the mass and the shear at the truth. Here they are free with the default priors, as in a real fit: 15 free
parameters. `jwst` is not used, because the old code needs about 3 GB for a batch of 50.

**Versions.**

- `new`: `main` on 2026-12-29, PyAutoArray `b21e1045` and PyAutoGalaxy `8f7b57e3`.
- `old`: the same, with the two changes reverted (PyAutoArray `2a36fe86`, PyAutoGalaxy `78bf0123`) and nothing else.
- `before`: the last commits before the first of the changes, PyAutoArray `d446a84b` and PyAutoGalaxy `49d9d48a`.
  Three more changes on this likelihood's path lie between `before` and `new`: PyAutoArray `3a6ada02` changes the small
  number on the diagonal of the curvature matrix, PyAutoGalaxy `95b9ad3f` evaluates the shared geometry of the
  Gaussians once (meant for gradients), and `c992ad49` no longer integrates fixed distances in every call. So `old`
  decides, and `before` is a check of the whole history.

**Search.** One PyAutoFit Nautilus fit with `new`, seed 1, with the settings of `autolens_workspace`'s
`scripts/imaging/modeling.py`: 100 live points, batches of 50, a quick update every 10,000 models. It runs to its
normal stop or to 30,000 models, in parts of about 12 minutes that resume from the checkpoint. If no part can start
after 16:35 UTC, it ends where it is. One core, one thread, 64-bit.

**Where the time goes.** Time inside the likelihood, inside each part of Nautilus (new bounds, drawing points,
checkpoints, printing) and in PyAutoFit (each batch, quick updates, start and end) is recorded in the search itself.
Compiling is reported apart. Other jobs run on the other cores, so only the shares count.

**Replay.** Two worker processes, one per version, on one core, never computing at the same time. 30 batches, one at
a random place in each thirtieth of the search. Each is timed twice with both versions, the order swapped every time.
The first four models of each are also timed one at a time, and so are 8 batches from the central 20% of the priors,
the draws of the earlier tests. The faster of the two times counts. The replay is repeated once on 30 other batches.

**The number that decides** is the saving over the search: one minus the summed time of `new` over that of `old`, for
the 30 batches of the search, with a 95% bootstrap interval over batches.

- **Yes, they hold:** at least 21% (half of 42%) in both replays, both intervals above 10%, and every log likelihood
  within 1 part in 10^9.
- **No:** under 10% in both replays, or a log likelihood outside that.
- **Unclear:** anything else.

**Prediction.** 25% for batches, 38% for single models, no difference between early and late, and 85% of the wall
time inside the likelihood.

**Pilot,** seed 90, 1,500 models, not reused: it tests the script. A batch of 50 took about 3.2 s, so a model in a
batch takes about 64 ms, more than the 25 to 40 ms of the earlier single calls. Eight new bounds took 28 of the
137 s of sampling.

**Stop** when the runs are done, or at 17:20 UTC.

Script: `scripts/misc/likelihood_breakdown/mge_nautilus_search.py`.

**Added at 15:42 UTC, before any replay: what to do about the batch.** The pilot suggests that a model in a batch of 50
costs more than a model alone. An extra run, which decides nothing about the question above, times 10 recorded batches
again with `new`, sent to JAX in groups of 1, 2, 5, 10, 25 and 50 models (`--step widths`, seed 3).

# Result: yes, they hold, but a batch gains half of what a single model does

**The two changes take 25 to 27% off the likelihood over the whole search,** the same early, in the middle and late. By
the rule the outcome is **yes**. Run on 2026-12-29 between 15:41 and 16:50 UTC, with other work on the other cores.

| Timed on | Old, ms per model | New, ms per model | Saving in total | 95% interval |
|---|---:|---:|---:|---:|
| **Search, batches of 50, replay 1** (deciding) | 87 | 64 | **27.0%** | 24.7 to 29.3% |
| **Search, batches of 50, replay 2** (deciding) | 81 | 61 | **24.6%** | 22.6 to 26.3% |
| Middle of the prior, batches of 50 | 92, 80 | 67, 59 | 27.7%, 26.3% | 24.6 to 29.6% |
| Search, one model at a time | 70, 62 | 33, 35 | 53.0%, 43.5% | 38.7 to 54.9% |
| Middle of the prior, one at a time | 70, 60 | 33, 33 | 53.4%, 44.6% | 33.7 to 58.5% |

Two numbers in a cell are the two replays; their interval covers both.

- **Where the models come from does not matter.** The savings in the first, middle and last third of the search are 28, 26
  and 28% in replay 1, and 26, 24 and 24% in replay 2. This is unlike the pixelized source, where the solver's memory
  made late models different.
- **The batch does matter.** It halves the saving of a single model. The earlier tests timed one model at a time, or four.
- **The answer is the same:** every log likelihood of the replays agrees to 7 parts in 10^13.

## The search, and where its time goes

It was ended by the declared limit of 30,000 models, in four parts, with log evidence 31,698.12, an effective sample
size of 1,698 (500 are asked for) and 4.5% of the evidence still in the live points (1% is asked for). So it was close
to its normal stop but did not reach it.

| Part of the sampling | Seconds | Share |
|---|---:|---:|
| Likelihood | 1,837 | 81.6% |
| Nautilus: new bounds, with their neural networks | 250 | 11.1% |
| Nautilus: writing the checkpoint | 129 | 5.8% |
| Nautilus: drawing points, printing, the rest | 24 | 1.0% |
| PyAutoFit: quick updates | 11 | 0.5% |
| PyAutoFit: everything else, per batch | 0.1 | 0.0% |

Outside the sampling, 135 s went on starting the four parts and on the final output, about 85 s of it at the end, and
6 s on compiling.

- **What a user gains (extrapolated).** With the old code the same search would have taken 600 to 680 s longer, so the
  two changes take 20 to 22% off its wall time.
- **Nautilus grows, the likelihood does not.** From the first 11,650 models to the 7,550 from 22,150 on, the likelihood fell
  from 88 to 75% of the sampling, new bounds rose from 8 to 14%, and the checkpoint from 2 to 10%. The whole
  checkpoint file is written again at every new bound.

## What to speed up next: the batch itself

Ten batches of the search, sent to JAX in groups. This was a look, not a test with a rule.

| Models per group | 1 | 2 | 5 | 10 | 25 | 50 |
|---|---:|---:|---:|---:|---:|---:|
| ms per model, median | 32 | 38 | 41 | 66 | 53 | 59 |
| Saving against 50, median of pairs | 48% | 35% | 26% | -2% | 6% | 0 |

**On one core a model costs almost twice as much in a batch of 50 as alone,** in all three runs that timed both. One at a
time took 48% (95% interval 43 to 54%) off the same 50 models, with the same log likelihoods to 4 parts in 10^16. That is
more than the two changes gave. If it holds in a search, it would take about 39% off the sampling time here. The likely cause
is that the images of 50 models do not fit in the processor's cache, but this was not tested. The 10 in the table is worse
than the 25, which looks like noise from the shared machine.

PyAutoFit could send a CPU batch to JAX in small groups while Nautilus keeps its batch of 50, so the samples would not
change. Before that is proposed, it must be timed with several cores, where a large batch may be shared out better.

## What this does not cover

- **More than one core.** A user's fit gives JAX every core. Nautilus's own work gains less from them, so its share would
  be larger than here.
- `jwst`, `euclid`, a lens with 40 Gaussians as in the workspace example, 32-bit, RAL and GPUs.
- One search and one seed. Times are from a busy machine: the median time of a batch in the search ranged from 52 to 84 ms per
  model between tenths of the search. The replays compare versions, the search gives only shares.

## Against the code before all the changes: same time saved, but another log likelihood

The plan's `before` did not load with today's PyAutoLens, which imports a newer PyAutoGalaxy function. So `before` is
the `main` of 2026-12-26 of all four libraries (PyAutoLens `76d73e8f1`, PyAutoFit `4a08ecce0`). On 12 other batches of
the search `new` takes 26.9% (95% interval 23.1 to 30.5%) less time, 52 against 71 ms per model. So the changes between
the two do not add to or take from the saving in a way seen here.

**The log likelihoods differ, by 2 parts in 10^4 at the median.** The two speed-ups are not the cause: `old` and `new`
agree. It is PyAutoArray `3a6ada02`, which on purpose replaced the fixed 0.001 on the diagonal of the curvature matrix by
10^-11 of its largest entry. With the fixed value put back, today's code gives the earlier numbers to 1 part in 10^14 on
13 models of the search. `new` was higher in all 13: by 0.2 to 0.3 near the best model, by 4 to 76 half way
through the search and by 25 to 278 in poor early models. A log evidence of a fit with Gaussian light from before 2026-12-28
should therefore not be compared with a later one to better than this. This check was added at 17:10 UTC.

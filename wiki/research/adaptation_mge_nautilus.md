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

**Added at 15:45 UTC, before any replay: what to do about the batch.** The pilot suggests that a model in a batch of 50
costs more than a model alone. An extra run, which decides nothing about the question above, times 10 recorded batches
again with `new`, sent to JAX in groups of 1, 2, 5, 10, 25 and 50 models (`--step widths`, seed 3).

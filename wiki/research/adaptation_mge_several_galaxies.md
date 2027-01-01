# Where does the time go in the group and several-galaxy Gaussian-light likelihoods on JAX CPU?

Two suggestions from `pyauto-brain adaptation suggest`: `speed-group-mge-cpu-data-vector-d-mapping-psf` and
`speed-multi-galaxy-mge-cpu-data-vector-d-mapping-psf`. Both were held back, because the steps of the committed
breakdowns overlap: they add up to 2.1 and 1.7 calls. The same work for one lens is in
[adaptation_psf_image_fft.md](adaptation_psf_image_fft.md) and
[adaptation_mge_mapping_matrix.md](adaptation_mge_mapping_matrix.md).

## Plan, written before the deciding runs

**The cells.** `group`: one lens of 20 Gaussians, two extra galaxies of 10 and a source of 20, on 17,692 pixels.
`multi_galaxy`: two lenses and a source of 20 each, on 11,304 pixels. Both have 60 linear Gaussians.

**Question 1. What are the parts of one call?** The likelihood is compiled once, called as a search calls it (one
parameter vector, the Gaussians of a galaxy sharing their inputs), and profiled. Every operation of the program
counts once, in one part. Time which the profiler gives to no operation is a part of its own, so the parts add up
to the call. Today's `main`, 40 draws a cell, seed 9300. This part has no yes or no. It is **usable** if at most 5%
of a call is in "Everything else", and the profiler makes the call at most 15% slower.

**What the pilots show** (seeds 1 to 32, not reused). The blur is the largest part, about half of the group call
and two fifths of the several-galaxy call. Only about half of the blur is Fourier transforms. The rest is
copying: pixels are put in `slim` order, joined with the blurring region, and then copied into the FFT frame.

**Question 2. Can the blur be made cheaper without changing the answer?**

**Change,** JAX only, double precision only:

1. Two images share one complex Fourier transform. The kernel is real, so the real part of the result is one
   blurred image and the imaginary part is the other. (PyAutoArray, `Convolver.convolved_image_list_from`)
2. An image goes into the FFT frame in the order it was evaluated in, without being put in `slim` order first.
   (PyAutoGalaxy, `LightProfileLinearObjFuncList`)
3. XLA is told to finish evaluating a Gaussian before it fills the frame. Without this it evaluates the Gaussian
   inside the copy, one pixel at a time. This also reaches the blurring region, which `main` evaluates that way.

**A risk that was tested in the pilots.** An image now has the rounding error of the brighter image of its pair.
Dividing each image by its largest value first removes that, and costs about 5% of the call. Without it, 300 draws
from the whole of every prior in `group`, `multi_galaxy`, `hst` and `euclid` agreed with the old code to 5 parts in
10^14. So the images are not scaled.

**Control.** The old code is kept in the timing script. Its compiled program is compared with the program of
`origin/main` through a fingerprint of the text.

**Experiment.** The whole likelihood, old and new on every draw, the order swapped every draw, both compiled first.
Draws are from the central 20% of each prior. One core, 64-bit, the XLA flags of the RAL CPU rows.

- **Deciding:** `group` and `multi_galaxy`, 40 draws each, seed 9000, called as a search calls it (`vector`).
- **Checks,** 20 draws each, seed 9100, in this order: one-lens imaging, `jwst`, `hst` and `euclid`, as `vector`;
  four models at once (`batch`) for both cells and `jwst`; value and gradient (`gradient`) for the same three.
- **Answers only,** 200 draws each from the whole of every prior, seed 9200, `group`, `multi_galaxy` and `euclid`:
  these reach narrow Gaussians whose images are almost empty.

**Decision rule,** for each cell, on the median over draws of the whole-call saving:

- **Yes:** at least 10% faster, the 95% interval of the median above 3%, every log likelihood in every row within
  1 part in 10^9, and no check row more than 3% slower.
- **No:** under 3% faster, slower, or a log likelihood outside that.
- **Unclear:** anything else.

Each cell is judged by itself. The change is proposed for the library only if at least one cell is a yes and
neither is a no. A check row more than 3% slower is repeated once with 40 new draws (seed 9400), and the repeat
decides.

**Prediction.** Pilots of the change without the scaling saved 17 to 20% for `group`, 29% for `multi_galaxy` and 11 to
17% for `hst` and `euclid`. With the scaling, `group` was between 8 and 15%, so the machine's state matters. Earlier
trial code gave 10% for `jwst`, 11 to 16% for batches and 6 to 15% for gradients. The prediction is a yes for both
cells, with the smallest gain in the gradients.

**Noise.** Five other workers use the other cores, so no run is dropped for noise. A reference factorisation is
timed before every call and its spread is recorded. The interval above takes the place of a noise limit.

**Limits and stop.** One AVX-512 cloud core. No GPU, no RAL. Stop when the rows are done, after 30 minutes of
running, or at 17:30 UTC. If a check row is not reached by then, that is said here and no library change is
proposed. The positive-only solver, its tolerance and its defaults are not touched.

## Answer 1: about half of a call is the blur and the copying that feeds it

Run on 2026-12-29 between 16:59 and 17:01 UTC, 40 draws a cell. The parts do not overlap and add up to the call.
Both cells are usable: "Everything else" is 0.2% and the profiler made the call 4 to 7% slower.

| Part of today's `main` | `group` | | `multi_galaxy` | |
|---|---:|---:|---:|---:|
| Blur: Fourier transforms | 16.1 ms | 27% | 9.0 ms | 23% |
| Blur: fill the frame, read the pixels | 6.6 ms | 11% | 4.3 ms | 11% |
| Blur: kernel product | 1.9 ms | 3% | 1.0 ms | 2% |
| Gaussians: put the pixels in order | 4.9 ms | 8% | 4.3 ms | 11% |
| Gaussians: evaluate and average | 7.8 ms | 13% | 5.7 ms | 14% |
| Gaussians: shared radii | 4.4 ms | 7% | 2.6 ms | 6% |
| Curvature matrix | 6.3 ms | 11% | 4.1 ms | 10% |
| Ray tracing | 3.8 ms | 6% | 3.1 ms | 8% |
| Collect the images in one matrix | 2.7 ms | 5% | 1.5 ms | 4% |
| Positive-only solver | 1.0 ms | 2% | 1.0 ms | 2% |
| Everything not listed, and the gaps between operations | 3.8 ms | 6% | 3.1 ms | 8% |
| **The call, with the profiler** | **59.3 ms** | | **39.6 ms** | |

- The suggested step, "Data vector D (mapping + PSF)", is the blur and the Gaussians together. The data vector itself
  takes under 0.5 ms, and the solver 2%.
- The merged speed-ups reach both cells. The program has one gather into the FFT frame (PyAutoArray#796), works out
  the radii once per galaxy (PyAutoGalaxy#929) and stores no over-sampled image of a Gaussian (PyAutoGalaxy#933).
- XLA joins neighbouring steps, and a joined operation counts under its last step. So "fill the frame" also holds the
  evaluation of the Gaussians in the blurring region.

## Answer 2: yes, for both cells

Run between 16:50 and 16:59 UTC, once each, with other work on the other cores. No row was repeated.

| Call | Draws | Old | New | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|
| `group` (deciding) | 40 | 54.7 ms | 47.2 ms | **13.8%** | 12.4 to 14.9% |
| `multi_galaxy` (deciding) | 40 | 45.6 ms | 32.1 ms | **28.8%** | 26.6 to 29.8% |
| `jwst`, one lens | 20 | 95.6 ms | 84.6 ms | 10.1% | 8.2 to 13.7% |
| `hst`, one lens | 20 | 27.2 ms | 24.5 ms | 9.7% | 7.6 to 11.0% |
| `euclid`, one lens | 20 | 7.7 ms | 6.7 ms | 14.4% | 10.7 to 16.6% |
| `group`, four models at once | 20 | 305 ms | 268 ms | 10.6% | 8.4 to 11.8% |
| `multi_galaxy`, four models at once | 20 | 238 ms | 208 ms | 7.2% | 4.3 to 12.3% |
| `jwst`, four models at once | 20 | 606 ms | 520 ms | 13.9% | 8.7 to 17.1% |
| `group`, value and gradient | 20 | 243 ms | 210 ms | 11.3% | 9.2 to 12.7% |
| `multi_galaxy`, value and gradient | 20 | 156 ms | 147 ms | 5.5% | 3.5 to 10.4% |
| `jwst`, value and gradient | 20 | 329 ms | 293 ms | 10.4% | 8.6 to 12.8% |

Both deciding rows pass 10%, both intervals are above 3%, and no check row is slower. Every log likelihood agrees to
4 parts in 10^14, also in the 600 draws from the whole of every prior, and every gradient to 3 parts in 10^13 of its
largest component. By the rule the outcome is **yes** for both cells.

The old code in the timing script compiles to the same program as `origin/main` in both cells: the fingerprints match.

**Where the saving comes from.** In the profile of the changed library, "put the pixels in order" is gone. In `group`
the frame takes 1.3 ms less and the transforms 1.7 ms less. The profiles are separate runs on a noisy machine, so
these are rough. (The profiles of the changed library were run again at 17:12 UTC to correct a label in them.)

**Library change.** Branch `shift/mge` of PyAutoArray and of PyAutoGalaxy, with tests, saved here as
`results/misc/likelihood_breakdown/mge_several_galaxies/mge_image_pairs_autoarray.patch` and
`mge_image_pairs_autogalaxy.patch`. The second needs the first. NumPy, mixed precision, over-sampled PSFs and a
single linear light profile keep the old path. PyAutoArray#809 is open and changes the same file, `convolver.py`,
so the patches wait for it. Git merges the two without a conflict, but the new method calls `jax.numpy.fft` directly,
not the GPU-safe transforms of #809.

**What this does not cover.**

- GPUs. The new path is not limited to CPUs, and nothing was timed there. Time it on a GPU before it is merged, or
  limit it to CPUs.
- RAL's CPUs, 32-bit runs, and the batches of 100 models which Nautilus sends.
- An image far fainter than its partner has fewer correct digits in the matrix itself. Only log likelihoods and
  gradients were compared here, not the solved intensities of such an image.
- The saving depends on the state of the machine. `group` pilots ranged from 17 to 20%, against 14% here.

**What is left.** After the change the largest parts apart from the transforms are evaluating the Gaussians (16 to
19%) and the curvature matrix (13 to 14%), which is worked out in full although it is symmetric.

**Found on the way.** The gradient of a Gaussian is NaN if its centre is exactly at the centre of a pixel which has no
sub-pixels. `main` does this too.

Scripts: `scripts/misc/likelihood_breakdown/mge_call_parts.py` and `mge_image_pairs.py`. Results:
`results/misc/likelihood_breakdown/mge_several_galaxies/`.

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

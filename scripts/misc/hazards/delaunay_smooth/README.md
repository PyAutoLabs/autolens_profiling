# How smooth is the likelihood on a Delaunay mesh?

The tests of 2026-12-28 behind PyAutoLabs/PyAutoArray#805, kept for its follow-up (PyAutoMind
`make_delaunay_smooth.md`). They are working scripts: short, and not to the standard of this
repository.

One simulated Euclid-like lens (`common.py`), `AdaptSplit` with smooth ray counts, 400 Hilbert points and 30 zeroed edge
points, 8 free parameters. They need #805 for `MESH_OPTIONS`, and about 3.5 GB each with a gradient. Run them in this folder:

    export MESH_OPTIONS='{"split_areas":"voronoi","outside_hull":"edge"}'   # leave out for the default
    python dcheck.py results/opt_NN_voronoi+edge_0.json results/opt_NN_voronoi+edge_1.json   # the stored best score
    python dscan.py results/opt_DelaunayNN_smooth.json 0   # jumps along line 0, 1 or 2 through the best model of a file
    python dopt.py DelaunayNN smooth                       # L-BFGS from 12 starts, 1-2 hours
    python dhmc.py DelaunayNN smooth                       # trajectories from the best model of dopt.py, 1-2 hours

`results/`: `opt_DelaunayNN_smooth` is the default, `_count` is without smooth ray counts, `opt_NN_*` have the options
(`power4` is now called `distance`), `hmc_NNfix` is the trajectories of `power4+edge` and `nm_bary` is Nelder-Mead on the
default. All were made before the fade of #805.

## The follow-up: PyAutoLabs/PyAutoArray#806

The rules and the results are in PyAutoMind `make_delaunay_smooth.md`. Three more choices, as environment variables:

- `VARIANT`, e.g. `{"ring":1.1,"reg":"stiff"}` or `{"signal":"image"}`: trial code of `variants.py`, which replaces functions of the library while a script runs. A ring of zeroed points around the source, a penalty on the gradient of the source, or a Matern kernel.
- `WORKSPACE`: the folder of `autolens_workspace`, which has the real lens (`LENS=4`). By default it is beside this repository.
- `LENS`, 1 to 3: the lens above, one with another mass, source and noise, and one at HST resolution.
- `MODELS`: the file with the two models to scan, `models.json` by default.

| Script | What it does |
|---|---|
| `crosses.py` | Median size of the split crosses for each `split_areas` |
| `scan2.py <tag> DelaunayNN <0 or 1>` | Jumps along three lines through one of the two models; `show.py` lists them |
| `fold.py` | How far a model moves before a triangle which is held fixed folds over |
| `metric.py` | The one curvature (`metric.npz`) which sets the steps of all trajectories of `dhmc.py` |
| `chain.py <mesh or RTU> smooth <0, 1, ...>` | A short HMC chain which tunes its own step and metric, 50 + 50 draws. The search test to use: `dhmc.py` depends too much on the curvature it is given |
| `chains.py` | Scores the chains: the step at an acceptance of 0.8 in units of the tuned metric, and whether chains agree |
| `quality.py <mesh or RTU>` | Error of the reconstructed source against the simulated one |
| `time1.py`, `timing.sh <lens>` | Time of a value and of a gradient, for an idle machine |
| `fdcheck.py <mesh>` | The gradient against central differences of several steps |
| `runq.sh <minutes>` | Runs the lines of `jobs.txt` as memory allows: at most three gradient jobs on lens 1 or 2, two on lens 3 |

`dopt.py` and `dhmc.py` take the starts (`0,1,2`) and draws (`0:32`) to run as a last argument. The stored `hmc_*` results of 2026-12-28 are from before `metric.npz`: each used its own curvature.

The mesh of the first argument can also be `KNearestNeighbor`, with `MESH_OPTIONS='{"radius_scale":1.0}'` and `VARIANT='{"reg":"matern","scale":0.1}'`. That needs no trial code for the mesh, and has no triangles.

## Result at the settings of the pipelines, 2026-12-31

`{"signal":"image"}` below is in PyAutoArray since PyAutoLabs/PyAutoArray#811, as `"pixel_signals":"image"` in `MESH_OPTIONS`; `libcheck.py` shows that the two agree. The ring and the gradient penalty are still trial code.

The results of 2026-12-29 used `Hilbert`, 400 points and 2 x 2 rays, which is not what the pipelines use. These use `IMAGE_MESH=snr POINTS=1250 RAYS=adapt` (RTU: `POINTS=784`): `HilbertSNR`, 1250 points and 30 edge points, 4 x 4 rays where the source has S/N > 3. `DENSE=1` leaves out the sparse operator: the same likelihood, faster on a CPU.

Mean sampling score of `chain.py` as a share of RTU's; 70% was set as the pass mark before the runs. Two to four chains each. Lens 4 is the COSMOS-Web ring, a real lens.

| | Lens 1 | Lens 2 | Lens 3 | Lens 4 |
|---|---:|---:|---:|---:|
| Default | 44% | | | 49% |
| Matern + `edge` | 50% | 36% | | 49% |
| `distance` + `edge` | 60% | 79% | 60% | 52% |
| `distance` + `edge` + `{"signal":"image"}` | 75% | 71% | 70% | 87% |
| `distance` + `edge` + `{"ring":1.1,"signal":"image"}` | 94% | 71% | | 92% |

- `signal: image` is trial code in `variants.py`. The brightness which `AdaptSplit` adapts to is the adapt image at the mesh point's own place in the image, not the mean of the rays which land near it, so it does not change with the lens model. It does not help on the default (26% on lens 1).
- Jumps on lens 1: none above 2e-5 with the ring and `signal: image`; one of 0.3 to 0.7 is left on two of three lines without the ring.
- Random starts of L-BFGS: RTU 11 of 12 on lens 2 and 3 of 4 on lens 4, the last arm of the table 5 of 12 and 1 of 4. From RTU's best model that arm reaches its own best on lenses 1, 2 and 4 in 49 to 68 calls (`climb.py`).
- Source error: 0.067 with `signal: image`, 0.068 for the default and 0.065 for RTU on lens 1; 0.038 with `signal: image` and 0.040 for RTU on lens 3. A gradient takes about 1.3 times the default's on a CPU, and 2.4 to 3.1 times RTU's (`times_1250.log`).

- From an MGE fit, as after `source_lp[1]` (`mge.py`, `mgeclimb.py`): the MGE source reaches its best from 12 of 12 random starts on lenses 1 and 2, and L-BFGS from its mass takes the fourth arm and the default to their best on lenses 1, 2 and 4, in 61 to 177 calls. The search has to start at the MGE's best model.

So: an MGE source or RTU to find the solution, then, for a Delaunay source, the fourth arm to refine and sample.

## Result at the old settings, 2026-12-29

RTU stays the mesh for gradient searches. Without jumps, a Delaunay source still samples at under half of RTU's step. The best Delaunay choice with `AdaptSplit` is in the library: `DelaunayNN(split_areas="distance", outside_hull="edge")`. `KNearestNeighbor` with Matern samples at 0.7 to 0.8 of RTU, but its lens model depends on the number of neighbours. All on simulated lenses. The table is in PyAutoMind `make_delaunay_smooth.md`.

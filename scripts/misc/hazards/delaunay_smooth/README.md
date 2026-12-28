# How smooth is the likelihood on a Delaunay mesh?

The tests of 2026-12-28 behind PyAutoLabs/PyAutoArray#805, kept for its follow-up (PyAutoMind
`draft/research/autoarray/make_delaunay_smooth.md`). They are working scripts: short, and not to the standard of this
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

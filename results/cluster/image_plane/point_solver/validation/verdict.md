**The frozen Adaptive setting did not survive.** Pooled over the 13 unseen sets it lost 395 of 4,129 in-field images
at offset (0,0) and 212 at offset (0.31,0.73) (miss rates 9.6e-2 and 5.1e-2), against a target below 1e-3. Every one of
those 607 losses is a real root: a dense local search confirmed each. Certified lost none of the 4,026 images in the 12
sets it accepted (95% upper bound 7.4e-4, correlated images). The Adaptive losses come from two
design holes, not from members. (1) **A profile with scale s > 10 h gets no rings.** The smooth cluster host
(dPIE b0 20.3" at h = 2", so s > 20") is "left to the lattice". What remains is rule (i) on a 2" lattice, which loses the
host's central image (|mu| 0.44-0.58, within 1.5" of the centre: 108 of the 204 open_fold_cluster losses at (0,0), all
35 Adaptive member_sweep losses at (0,0), 51 of 54 member_size losses, and most smooth_control and field_edge losses).
It also loses high-magnification fold, cusp and radial-pair images (cause "selection rule excluded the seed" or "Newton
did not converge in 10 iterations"). The b0 = 20.3" host is only just over the threshold; a host with b0 < 20" was not
tested. (2) **Cores are not used to place rings.** The galaxy host's scale is taken from b0 (1.8"), so its innermost
ring is at 0.45", outside the radial critical curve (0.42"). One image of the inner radial pair is lost for 39 of
the 40 sources inside the radial caustic with d <= 0.1" (40 of the 63 open_fold_galaxy losses at (0,0) have cause "no seed within the basin").
High-magnification tangential fold images were lost at both scales as well: pairs 0.09-0.32" apart on the galaxy, plus cusp images, and up to 2.3" apart on the
cluster at offset (0.31,0.73). Two things held. Members never caused a loss: no image near a member was lost for
theta_m from 0.02" to 1.0", zero-core or cored, anywhere in the 7 x 7 sweep, at either offset. And on the sets resembling
the tuning sets (galaxy_fresh, galaxy_subhalo_fresh, simple_fresh, viz_cluster_fresh, high_mag_viz, high_mag_pandora,
two_plane) Adaptive lost 0 of 1,194 at both offsets (upper bound 2.5e-3). No solver returned a false pair or any non-root
image on any outside-caustic source. Nothing overflowed K. Fast lost 164 of 1,384 galaxy-scale images (12%), including
94 of 454 on galaxy_subhalo_fresh, so it is not safe outside smooth single lenses. Even on open_fold_galaxy, a smooth
single lens, it lost 65 of 520. Given these results, "cannot lose images in reasonable setups" cannot be claimed for the
frozen Adaptive setting, unless the reasonable setup excludes every lens whose dominant profile has s > 10 h and every
image inside a core. That would exclude ordinary cluster haloes and cored galaxies.

# Is the Gaussian-light gradient wrong only at a perfect circle? Cloud run, 2026-12-25

Card: PyAutoPulse `tasks/mge_gradient_wrong_only_at_circle.md` (campaign `laptop-checks`).
Gradient witness version 3, run once per instrument, one at a time.

| Instrument | At the perfect circle | At the ordinary point | Time | Peak memory |
|---|---|---|---:|---:|
| Hubble imaging (`hst.json`) | fail, 3 of 3 directions | pass, 3 of 3 directions | 83 s | 3.6 GB |
| JWST imaging (`jwst.json`) | fail, 3 of 3 directions | pass, 3 of 3 directions | 149 s | 6.8 GB |
| SMA interferometry (`sma.json`) | fail, 3 of 3 directions | pass, 3 of 3 directions | 77 s | 3.2 GB |

These are the statuses in `fd_sweep` and `ordinary_point.fd_sweep`. The time and memory cover the whole
script, and JWST and SMA include simulating the dataset. They are not timings of the likelihood.

## What differed from the card

- **Machine.** The card names the laptop with 8 cores. This was a cloud machine with 4 cores
  (Intel Xeon 2.30 GHz, 15 GB) and `NPROC=4`. The records say `host_class: local_cloud`.
- **Location.** The card puts the records in each cell's `local_laptop` folder. `local_cloud` is not one of the
  catalogue's machines, so they are here and **neither the catalogue nor Pulse shows them**.
- **Limits.** The card's 20 minutes and 12 GB were enforced by a script around the runs. Neither was reached.

JAX 0.12.2, with the PyAuto libraries at the `main` commits recorded in each file.

## What this does not show

- The gradient was checked in three directions at one ordinary point per instrument.
- The witness does not settle the cause at the circle. It names `rough_function` in one of three directions
  for Hubble and JWST and in all three for SMA, and `insufficient_evidence` in the others.
- The files also hold gradient and forward times from this machine. Do not use them as reference speeds.

The card's frozen protocol turns these statuses into a proposed verdict after the merge; this page records none.

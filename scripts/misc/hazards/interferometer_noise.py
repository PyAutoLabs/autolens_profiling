"""
Property checks of an interferometer cell with another noise level, or smaller batches
======================================================================================

Until 2026-12-28 the ``sma`` dataset had a noise of 1000 per visibility, which hid the lensed source completely, so its
log likelihood hardly depended on the model. It is 2.6 now. This simulates the same visibilities with another noise
level, in a folder of its own, and runs a cell's ``--properties`` on them. Nothing else changes: same baselines, noise
draws and model.

    python scripts/misc/hazards/interferometer_noise.py --noise-sigma 50 --root <folder> \
        scripts/interferometer/mge/likelihood_runtime.py --instrument sma --properties

``--batch`` sets how many models a JAX cell evaluates together (the checks use 32, which takes 6 GB for the MGE).
A cell without ``--noise-sigma`` runs on its own dataset.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

_MISC = Path(__file__).resolve().parents[1]
if str(_MISC) not in sys.path:
    sys.path.insert(0, str(_MISC))


def signal_to_noise(folder: Path) -> float:
    """The total signal-to-noise of simulated visibilities: chi-squared of no model, less what noise alone gives."""
    import numpy as np
    from astropy.io import fits

    data, noise = (fits.getdata(folder / f"{name}.fits") for name in ("data", "noise_map"))
    return float(np.sqrt(max(np.sum((data / noise) ** 2) - data.size, 0.0)))


def simulate(root: Path, instrument: str, noise_sigma: float) -> Path:
    """The preset's dataset with another noise level, under ``root``."""
    from simulators import interferometer

    folder = root / "dataset" / "interferometer" / instrument
    if not (folder / "data.fits").exists():
        interferometer.INSTRUMENTS[instrument]["noise_sigma"] = noise_sigma
        interferometer.simulate(instrument, output_root=root)
    print(f"  noise {noise_sigma:g}: total signal-to-noise {signal_to_noise(folder):.1f}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--noise-sigma", type=float)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("cell", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cell = str(Path(args.cell[0]).resolve())
    if args.batch:
        from hazards import properties

        properties.BATCH = args.batch
    if args.noise_sigma:
        root = args.root.resolve()
        instrument = args.cell[args.cell.index("--instrument") + 1]
        simulate(root, instrument, args.noise_sigma)
        # The cells read ``dataset/`` below the folder they run in.
        os.chdir(root)
    sys.argv = [cell, *args.cell[1:]]
    runpy.run_path(cell, run_name="__main__")


if __name__ == "__main__":
    main()

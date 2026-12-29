"""
Apply the decision rule of ``wiki/research/adaptation_nuts_prior_walls.md`` to the chains of
``nuts_prior_walls.py``, and pack them into three small files.

    python scripts/imaging/mge/nuts_prior_walls_verdict.py --pack <directory of chain JSON> --work <directory of npz>
    python scripts/imaging/mge/nuts_prior_walls_verdict.py      # the verdict again, from the packed files

``chains.json`` holds the numbers of every chain, ``lens_divergences.csv`` every divergent trajectory of the
lens chains with its cause, and ``lens_draws.npz`` the kept draws of the lens chains in physical parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

OUTSIDE = ("wall", "wall_and_unstable")
SEEDS = (10, 11)


def _results() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "ruff.toml").exists():
            return parent / "results" / "misc" / "gradient" / "nuts_prior_walls"
    raise RuntimeError("autolens_profiling root (ruff.toml) not found")


def physical_from(arm: str, z, lower, upper):
    """The physical parameters of an arm's draws, written out again rather than taken from the sampler."""
    walled = np.isfinite(upper - lower)
    width = np.where(walled, upper - lower, 1.0)
    if arm == "logit":
        return np.where(walled, np.where(walled, lower, 0.0) + width / (1.0 + np.exp(-z)), z)
    if arm == "scaled":
        return z * np.where(walled, width / 4.0, 1.0)
    return z


def pack(source: Path, work: Path, results: Path):
    chains, rows, draws = [], [], {}
    for path in sorted(source.glob("*_seed*.json")):
        chain = json.loads(path.read_text())
        divergences = chain.pop("divergences")
        chains.append(chain)
        if chain["case"] == "toy":
            continue
        label = f"{chain['case']}_{chain['arm']}_seed{chain['seed']}"
        record = np.load(work / f"{label}.npz")
        inf = np.inf
        upper = 0.1 if chain["upper_limit"] is None else chain["upper_limit"]
        lower = np.array([-0.1, -0.1, -1, -1, -inf, -inf, -1, -1])
        upper = np.array([upper, 0.1, 1, 1, inf, inf, 1, 1])
        draws[label] = physical_from(
            chain["arm"], record["position"][~record["is_warmup"]], lower, upper
        )
        np.testing.assert_allclose(draws[label].mean(axis=0), chain["mean"], rtol=1e-6, atol=1e-9)
        for row in divergences:
            row["parameters_outside"] = " ".join(map(str, row["parameters_outside"]))
            row["theta"] = " ".join(f"{value:.6g}" for value in row["theta"])
            for name in ("energy_error", "energy_error_without_walls", "step_size"):
                row[name] = f"{row[name]:.6g}"
            rows.append({"case": chain["case"], "arm": chain["arm"], "seed": chain["seed"], **row})
    (results / "chains.json").write_text(json.dumps(chains, indent=1) + "\n")
    np.savez_compressed(results / "lens_draws.npz", **draws)
    with open(results / "lens_divergences.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fraction(chain: dict, causes) -> float:
    return sum(chain["divergent_samples"][cause] for cause in causes) / chain["num_samples"]


def verdict_from(chains: dict, draws: dict, upper_limit: float) -> dict:
    """The three answers, by the rule. ``chains`` and ``draws`` are keyed by (case, arm, seed)."""

    def pair(case, arm):
        found = [chains.get((case, arm, seed)) for seed in SEEDS]
        return None if None in found else found

    answers = {"walls_matter_when_shipped": "unclear", "step_shrinks": "unclear", "cure": "unclear"}
    shipped, cut, logit = (
        pair(*k) for k in (("shipped", "physical"), ("cut", "physical"), ("cut", "logit"))
    )
    if shipped:
        if any(fraction(chain, ("wall",)) >= 0.01 for chain in shipped):
            answers["walls_matter_when_shipped"] = "yes"
        elif not any(fraction(chain, OUTSIDE) for chain in shipped):
            answers["walls_matter_when_shipped"] = "no"
    if shipped and cut:
        half = 0.5 * min(chain["step_size"] for chain in shipped)
        below = [chain["step_size"] < half for chain in cut]
        answers["step_shrinks"] = "yes" if all(below) else "unclear" if any(below) else "no"

    reference_chains = [key for key in chains if key[0] == "shipped" and key[1] != "scaled"]
    agreement, reference = {}, {}
    if len(reference_chains) == 4:
        pooled = np.concatenate([draws[key] for key in reference_chains])
        kept = pooled[pooled[:, 0] <= upper_limit]
        ess = sum(np.array(chains[key]["ess_bulk"]) for key in reference_chains)
        variance = kept.var(axis=0) / (ess * len(kept) / len(pooled))
        reference = {
            "draws": len(kept),
            "mean": kept.mean(axis=0).tolist(),
            "sd": kept.std(axis=0).tolist(),
        }
        for key, chain in chains.items():
            if key[0] == "cut":
                own = np.square(chain["sd"]) / np.array(chain["ess_bulk"])
                z = (np.array(chain["mean"]) - kept.mean(axis=0)) / np.sqrt(own + variance)
                agreement["_".join(map(str, key))] = {
                    "standard_errors": z.tolist(),
                    "sd_ratio": (np.array(chain["sd"]) / kept.std(axis=0)).tolist(),
                }

    if cut and logit:
        every = tuple(cut[0]["divergent_samples"])
        name = "ess_min_per_1000_gradients"
        gain = min(chain[name] for chain in logit) / max(chain[name] for chain in cut)
        answers["ess_per_gradient_gain_worst_over_best"] = gain
        worst = [
            max(map(abs, agreement[f"cut_logit_{seed}"]["standard_errors"]))
            for seed in SEEDS
            if agreement
        ]
        if (
            any(fraction(chain, every) >= 0.05 for chain in logit)
            or any(z > 4 for z in worst)
            or gain <= 1
        ):
            answers["cure"] = "no"
        elif (
            all(fraction(chain, OUTSIDE) >= 0.1 for chain in cut)
            and all(fraction(chain, every) <= 0.01 for chain in logit)
            and gain >= 2
            and worst
        ):
            answers["cure"] = "yes"
    return {**answers, "reference": reference, "agreement": agreement}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    results = _results()
    if args.pack:
        pack(args.pack, args.work, results)
    chains, draws = {}, {}
    with np.load(results / "lens_draws.npz") as stored:
        for chain in json.loads((results / "chains.json").read_text()):
            if chain["case"] == "toy":
                continue
            key = (chain["case"].split("_")[1], chain["arm"], chain["seed"])
            chains[key] = chain
            draws[key] = stored[f"{chain['case']}_{chain['arm']}_seed{chain['seed']}"]
    upper_limit = json.loads((results / "start_cut.json").read_text())["upper_limit"]
    verdict = verdict_from(chains, draws, upper_limit)
    (results / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()

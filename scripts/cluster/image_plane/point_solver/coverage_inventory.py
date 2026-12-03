"""Inventory (read-only) of the mass profiles exported by autogalaxy.mp at the current checkout: how each evaluates its
deflection, whether the certified solver covers it, what a bound would need, and which workspace scripts use it.
Writes results/coverage_inventory.md. 2026-12-02.

    python coverage_inventory.py
"""

from __future__ import annotations

import _paths  # noqa: E402,F401  (autolens_profiling: harness, prototype/ and _oracle on sys.path)

import inspect
import re
import subprocess
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = __import__("_paths").RESULTS / "coverage_inventory.md"
WS = Path.home() / "Code/PyAutoLabs/lens/autolens_workspace/scripts"
AG = Path.home() / "Code/PyAutoLabs/galaxy/PyAutoGalaxy"

# exact family in the JAX solver today (solver_certified_jax.FAMILY_OF + EDPIE_CLASSES, read below), and families after
# this work (nfw_elliptical*.py, not wired yet)
NEW_AFTER_THIS_WORK = {
    "NFW": "nfwe (this work: stable kernel + tables; wiring pending)",
    "NFWMCRLudlow": "nfwe via an adapter (kappa_s, scale_radius are set by the class)",
    "NFWMCRScatterLudlow": "nfwe via an adapter (as NFWMCRLudlow)",
}

# what a bound would need (hand-written; one line each); keys are class names, '*' prefixes match families
NEEDS = {
    "NFW": "this work: stable kernel (nfw_elliptical.py) + (q, r/r_s) tables (nfw_elliptical_bounds.py); wiring pending",
    "NFWMCRLudlow": "as NFW (adapter: the class sets kappa_s, scale_radius)",
    "NFWMCRScatterLudlow": "as NFW (adapter)",
    "NFWSph": "adapter only (it is the spherical NFW family; the JAX solver lists the class already)",
    "NFWMCRDuffySph": "adapter only: spherical NFW (kappa_s, scale_radius computed by the class)",
    "NFWVirialMassConcSph": "adapter only: spherical NFW",
    "NFWMCRScatterLudlowSph": "adapter only: spherical NFW",
    "IsothermalCore": "= PIE piece (cored isothermal ellipsoid; check the core / amplitude convention): reuse the pie tables",
    "IsothermalCoreSph": "= cored isothermal sphere: the spherical PIE closed form (dPIE radial table with rs -> inf, or the pie tables)",
    "PIEMass": "one PIE piece (K&K core ra, b0): the rs -> inf limit of the elliptical dPIE, i.e. b0 PIE(ra): adapter to pie (check numerically)",
    "dPIEPotential": "pseudo-elliptical POTENTIAL (Golse & Kneib): deflection is a closed-form gradient; new 2-D table in (ellipticity, r/core) like the pie tables",
    "dPIEPotentialSph": "spherical dPIE: adapter to the spherical dPIE family (check parameter convention)",
    "PowerLaw": "new family: alpha is homogeneous of degree 2 - slope, so M = C_M(q, slope) / r^slope exactly in r; only a 2-D (q, slope) angular table, as the SIE q-table; the centre needs the SIE-type cut test for slope >= 2 (C0 suffices below 2: alpha -> 0)",
    "PowerLawSph": "new family, spherical power law: closed-form radial bound (homogeneous); centre as SIS-like for slope 2",
    "PowerLawIntermediate": "as PowerLaw (different normalisation convention)",
    "PowerLawCore": "new family: cored power law (numerical integral / hypergeometric in the library); 3-D table (q, slope, r/core)",
    "PowerLawCoreSph": "new family: spherical cored power law: 2-D radial table (slope, r/core)",
    "PowerLawBroken": "new family: broken power law (series, max_terms=20, in the library): needs its own kernel accuracy proof + 3-D table; low priority",
    "PowerLawBrokenSph": "as PowerLawBroken, spherical",
    "PowerLawMultipole": "multipole perturbation (closed form, singular at the centre like the SIE): angular table in (m, slope); feasible",
    "ExternalShear": "covered (linear: exact)",
    "MassSheet": "trivial: linear deflection (kappa r): interpolation error exactly 0, like the shear",
    "ExternalPotential": "closed form: cubic potential (Powell et al. 2022), so D^2 alpha is CONSTANT (from tau, delta): C2 exact with a closed-form M; trivial family",
    "PointMass": "closed form b^2/r: M = 2 b^2/r^3 exactly (SIS-like analytic family); centre needs a cut test (alpha diverges)",
    "SMBH": "as PointMass (mass -> Einstein radius adapter)",
    "SMBHBinary": "two PointMass pieces (adapter)",
    "Gaussian": "elliptical Gaussian (closed form via wofz): 2-D table in (q, r/sigma), regular everywhere; the building block for every MGE class",
    "GaussianGradient": "MGE-style sum of Gaussians: bound = sum of Gaussian bounds once Gaussian is a family",
    "Sersic": "CSE decomposition in the library: bound = sum over CSE pieces (each a cored-steep ellipsoid: 2-D table in (q, r/s)); "
    "the decomposition is itself an approximation to the Sersic, so certify the CSE model, not the Sersic",
    "SersicSph": "as Sersic",
    "Exponential": "as Sersic",
    "ExponentialSph": "as Sersic",
    "DevVaucouleurs": "as Sersic",
    "DevVaucouleursSph": "as Sersic",
    "SersicGradient": "as Sersic (CSE)",
    "SersicGradientSph": "as Sersic (CSE)",
    "SersicCore": "MGE decomposition: bound = sum of Gaussian pieces (needs the Gaussian family)",
    "SersicCoreSph": "as SersicCore",
    "Chameleon": "difference of two cored isothermal ellipsoids = two PIE pieces with the Chameleon convention: adapter + pie tables",
    "ChameleonSph": "as Chameleon",
    "gNFW": "MGE decomposition in the library: Gaussian family needed; or a (q, inner slope, r/r_s) table on a stable kernel",
    "gNFWSph": "as gNFW",
    "gNFWMCRLudlow": "as gNFW",
    "gNFWVirialMassConcSph": "as gNFW",
    "gNFWVirialMassgNFWConcSph": "as gNFW",
    "cNFW": "MGE in the library (cored NFW): Gaussian family, or a stable kernel + 3-D table (q, r_c/r_s, r/r_s)",
    "cNFWMCRLudlow": "as cNFW",
    "cNFWMCRScatterLudlow": "as cNFW",
    "cNFWSph": "spherical cored NFW, closed form: a 1-D radial table per r_c/r_s (as the dPIE)",
    "cNFWMCRLudlowSph": "as cNFWSph",
    "cNFWMCRScatterLudlowSph": "as cNFWSph",
    "NFWTruncatedSph": "spherical truncated NFW (Baltz et al. closed form): 1-D radial table per tau, as the dPIE; feasible",
    "NFWTruncatedMCRDuffySph": "as NFWTruncatedSph",
    "NFWTruncatedMCRLudlowSph": "as NFWTruncatedSph",
    "NFWTruncatedMCRScatterLudlowSph": "as NFWTruncatedSph",
    "KaplinghatCoredNFWSph": "spherical, numerical: 1-D radial table on a stable kernel; low priority",
    "KaplinghatCoredNFWMCRLudlowSph": "as KaplinghatCoredNFWSph",
    "YangSIDMSph": "spherical SIDM profile (numerical): 1-D radial table; low priority",
    "YangSIDMMCRLudlowSph": "as YangSIDMSph",
    "InputDeflections": "NOT FEASIBLE as a certificate: interpolated tabulated deflections have no derivative bound beyond the data's own",
    "InputPotential": "NOT FEASIBLE in general (interpolated input); only with an explicit smoothness bound on the input",
    "GaussianRandomField": "NOT FEASIBLE (random input potential)",
    "MassProfile": "(abstract base class)",
}


METHOD = {  # checked by reading the library source at this checkout (the automatic detection is a fallback)
    "Gaussian": "closed form (Faddeeva wofz)",
    "GaussianGradient": "sum of Gaussians (wofz)",
    "PowerLaw": "series (Tessore & Metcalf omega series)",
    "PowerLawSph": "closed form",
    "PowerLawIntermediate": "series (Tessore & Metcalf omega series)",
    "PowerLawMultipole": "closed form",
    "PowerLawCore": "numerical integral (fixed Gauss-Legendre)",
    "IsothermalCore": "numerical integral (fixed Gauss-Legendre)",
    "KaplinghatCoredNFWSph": "interpolated Lane-Emden ODE table (kinks at the nodes)",
    "KaplinghatCoredNFWMCRLudlowSph": "interpolated Lane-Emden ODE table (kinks at the nodes)",
    "YangSIDMSph": "numerical integral (fixed Gauss-Legendre)",
    "YangSIDMMCRLudlowSph": "numerical integral (fixed Gauss-Legendre)",
    "NFW": "closed form (HK24; 0 / NaN at its foci)",
    "NFWMCRLudlow": "closed form (HK24; 0 / NaN at its foci)",
    "NFWMCRScatterLudlow": "closed form (HK24; 0 / NaN at its foci)",
    "dPIEMass": "closed form (K&K; NaN at a removable point)",
    "dPIEMassB0": "closed form (K&K; NaN at a removable point)",
}


def method_of(cls):
    if cls.__name__ in METHOD:
        return METHOD[cls.__name__]
    try:
        src = inspect.getsource(cls.deflections_yx_2d_from)
    except (OSError, TypeError):
        return "?"
    if "via_cse" in src:
        return "CSE decomposition (Oguri 2021 fit)"
    if "via_mge" in src:
        return "MGE decomposition"
    if "via_analytic" in src:
        return "closed form"
    if "via_integral" in src or "quad(" in src or "integrate" in src:
        return "numerical integral"
    if "max_terms" in src:
        return "series (max_terms)"
    if "input_potential" in src or "interpolat" in src.lower():
        return "interpolated input"
    try:
        whole = inspect.getsource(cls)
    except (OSError, TypeError):
        whole = ""
    if "quad(" in whole and "deflection_func" in whole:
        return "numerical integral"
    return "closed form"


def workspace_usage():
    """class -> {"cluster": files, "galaxy": files}: `al.mp.X` / `ag.mp.X` in workspace scripts."""
    use = defaultdict(lambda: {"cluster": set(), "galaxy": set()})
    pat = re.compile(r"\b(?:al|ag)\.mp\.([A-Za-z0-9_]+)")
    for f in WS.rglob("*.py"):
        rel = f.relative_to(WS)
        try:
            txt = f.read_text(errors="ignore")
        except OSError:
            continue
        for m in set(pat.findall(txt)):
            use[m]["cluster" if rel.parts[0] == "cluster" else "galaxy"].add(str(rel))
    return use


def main():
    import autogalaxy as ag
    import solver_certified_jax as SJ

    rev = subprocess.run(
        ["git", "-C", str(AG), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    covered = dict(SJ.FAMILY_OF)
    use = workspace_usage()
    rows = []
    for name in sorted(n for n in dir(ag.mp) if not n.startswith("_")):
        cls = getattr(ag.mp, name)
        if not (inspect.isclass(cls) and issubclass(cls, ag.mp.MassProfile)):
            continue
        fam = covered.get(name)
        if fam == "edpie":
            cov = "yes: elliptical dPIE pieces (sie / pie)"
        elif fam:
            cov = f"yes: {fam}"
        elif name in NEW_AFTER_THIS_WORK:
            cov = "no (refused); " + NEW_AFTER_THIS_WORK[name]
        else:
            cov = "no (refused)"
        u = use.get(name, {"cluster": set(), "galaxy": set()})
        rows.append(
            (
                name,
                cls.__module__.replace("autogalaxy.profiles.mass.", ""),
                method_of(cls),
                cov,
                NEEDS.get(name, "" if fam else "?"),
                len(u["cluster"]),
                len(u["galaxy"]),
                ", ".join(sorted(u["cluster"]))[:200],
            )
        )
    n_cov = sum(1 for r in rows if r[3].startswith("yes"))
    lines = [
        f"# Coverage inventory: autogalaxy.mp at PyAutoGalaxy {rev} (2026-12-02)",
        "",
        f"{len(rows)} mass-profile classes exported; {n_cov} covered by the certified JAX solver today "
        f"(`solver_certified_jax.FAMILY_OF`). Usage = number of workspace scripts naming the class (`al.mp.X` / "
        f"`ag.mp.X`) under `autolens_workspace/scripts/cluster/` and elsewhere in `autolens_workspace/scripts/` "
        f"(galaxy-scale, group, point source, guides). Generated by `scripts/coverage_inventory.py`.",
        "",
        "| class | module | deflection evaluated by | certified solver today | what a bound needs | cluster scripts | other scripts | cluster files |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""simple-dftd3 (Grimme group), Fortran library with a Python API, CPU. The PyPI wheel (dftd3 1.7.0) is built without OpenMP and runs on one core whatever OMP_NUM_THREADS says; the "simple-dftd3-openmp" entry is the same source built with -DSDFTD3_WITH_OpenMP=ON (external/build_simple_dftd3_openmp.sh), found through its config block's PYTHONPATH. Its defaults are 60 Bohr (pairs) and 40 Bohr (coordination numbers). The "ewald" option sums the two-body term over the reciprocal lattice, which removes the pair cutoff: the cutoff-free value a truncated sum converges to."""
from ..settings import BOHR

INFO = {
    "name": "simple-dftd3",
    "url": "https://github.com/dftd3/simple-dftd3",
    "license": "LGPL-3.0",
    "language": "Fortran (Python API)",
    "device": "cpu",
    "dampings": ("zero", "bj"),
    "three_body": True,
    "shipped_pair_cutoff": 60.0 * BOHR,
    "shipped_cn_cutoff": 40.0 * BOHR,
    "c6_references": "up to 7 per element (extended tables)",
}

DAMPING_NAMES = {
    "zero": "d3zero",
    "bj": "d3bj",
}


def version():
    import dftd3
    return dftd3.__version__


def calculator(settings, options):
    from dftd3.ase import DFTD3
    params_tweaks = {
        "method": settings.functional,
        "atm": settings.three_body,
    }
    keywords = {
        "method": settings.functional,
        "damping": DAMPING_NAMES[settings.damping],
        "params_tweaks": params_tweaks,
    }
    departures = []
    if settings.pair_cutoff is not None or settings.cn_cutoff is not None:
        pair = settings.pair_cutoff if settings.pair_cutoff is not None else INFO["shipped_pair_cutoff"]
        cn = settings.cn_cutoff if settings.cn_cutoff is not None else INFO["shipped_cn_cutoff"]
        realspace_cutoff = {
            "disp2": pair,
            "disp3": 40.0 * BOHR,
            "cn": cn,
        }
        keywords["realspace_cutoff"] = realspace_cutoff
    if options.get("ewald"):
        ewald = {
            "tolerance": float(options.get("ewald_tolerance", 1e-10)),
        }
        keywords["ewald"] = ewald
        departures.append("two-body sum over the reciprocal lattice: no pair cutoff")
    return DFTD3(**keywords), departures

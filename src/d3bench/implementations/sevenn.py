"""SevenNet's CUDA port of the original Fortran D3 (D3Calculator), GPU only, mixed single precision. Cutoffs are squared Bohr; its defaults are 9000 Bohr^2 (94.9 Bohr, pairs) and 1600 Bohr^2 (40 Bohr, coordination numbers). SevenNet needs e3nn >= 0.5, so it usually lives in its own environment: give it a PYTHONPATH in the config's "environment"."""
from ..settings import BOHR

INFO = {
    "name": "SevenNet D3",
    "url": "https://github.com/MDIL-SNU/SevenNet",
    "license": "GPL-3.0",
    "language": "CUDA (Python ctypes API)",
    "device": "gpu",
    "dampings": ("zero", "bj"),
    "three_body": False,
    "shipped_pair_cutoff": 9000.0 ** 0.5 * BOHR,
    "shipped_cn_cutoff": 40.0 * BOHR,
    "c6_references": "5 per element (original D3 tables)",
}

DAMPING_NAMES = {
    "zero": "damp_zero",
    "bj": "damp_bj",
}


def version():
    from importlib.metadata import version as package_version
    return package_version("sevenn")


def calculator(settings, options):
    from sevenn.calculator import D3Calculator
    keywords = {
        "damping_type": DAMPING_NAMES[settings.damping],
        "functional_name": settings.functional,
    }
    if settings.pair_cutoff is not None:
        keywords["vdw_cutoff"] = (settings.pair_cutoff / BOHR) ** 2
    if settings.cn_cutoff is not None:
        keywords["cn_cutoff"] = (settings.cn_cutoff / BOHR) ** 2
    return D3Calculator(**keywords), []

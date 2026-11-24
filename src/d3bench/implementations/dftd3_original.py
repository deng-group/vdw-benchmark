"""Grimme's original dftd3 program (Fortran, CPU, serial), driven through ASE's file-based DFTD3 calculator. Its defaults are 95 Bohr (pairs) and 40 Bohr (coordination numbers). Needs "command" (the dftd3 executable) in the config."""
from ..config import required
from ..settings import BOHR

INFO = {
    "name": "dftd3 (original)",
    "url": "https://github.com/loriab/dftd3 (mirror of the Bonn reference code)",
    "license": "GPL-1.0",
    "language": "Fortran (program, file input and output)",
    "device": "cpu",
    "dampings": ("zero", "bj"),
    "three_body": True,
    "shipped_pair_cutoff": 95.0 * BOHR,
    "shipped_cn_cutoff": 40.0 * BOHR,
    "c6_references": "5 per element (original D3 tables)",
}


def version():
    return "3.1 (loriab/dftd3 mirror)"


def calculator(settings, options):
    from ase.calculators.dftd3 import DFTD3
    command = required(options, "command", "dftd3-original")
    keywords = {
        "command": command,
        "xc": settings.functional,
        "damping": settings.damping,
        "abc": settings.three_body,
        "grad": True,
    }
    if settings.pair_cutoff is not None:
        keywords["cutoff"] = settings.pair_cutoff
    if settings.cn_cutoff is not None:
        keywords["cnthr"] = settings.cn_cutoff
    return DFTD3(**keywords), []

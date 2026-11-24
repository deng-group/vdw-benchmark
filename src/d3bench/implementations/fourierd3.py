"""FourierD3 (Valeeva et al., arXiv 2607.15103, 2026), PyTorch reference implementation (FourierD3-torch), BJ damping only. The two-body sum is evaluated on a particle mesh, so there is no pair cutoff: compare it with simple-dftd3-ewald. The coordination-number cutoff is its r_cut (default 6 Angstrom)."""
from ase.calculators.calculator import all_changes

INFO = {
    "name": "FourierD3 (torch)",
    "url": "https://github.com/vicvaleeva/FourierD3",
    "license": "MIT",
    "language": "Python (PyTorch, torch-pme)",
    "device": "gpu",
    "dampings": ("bj",),
    "three_body": False,
    "shipped_pair_cutoff": "none (particle mesh)",
    "shipped_cn_cutoff": 6.0,
    "c6_references": "low-rank fit of the 5-reference tables",
}


def version():
    from importlib.metadata import version as package_version
    return package_version("fourierd3")


def calculator(settings, options):
    import torch
    from fourierd3 import FourierD3ASECalculator

    class FourierD3(FourierD3ASECalculator):
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            if getattr(self, "_d3bench_built_for", None) != len(atoms):
                self._build_model(atoms)
                self._d3bench_built_for = len(atoms)
            super().calculate(atoms, properties, system_changes)

    cn_cutoff = settings.cn_cutoff if settings.cn_cutoff is not None else INFO["shipped_cn_cutoff"]
    keywords = {
        "r_cut": cn_cutoff,
        "method": "spme",
        "xcfunc": settings.functional,
        "device": torch.device(options.get("device", "cuda")),
    }
    departures = ["two-body sum on a particle mesh: no pair cutoff"]
    return FourierD3(**keywords), departures

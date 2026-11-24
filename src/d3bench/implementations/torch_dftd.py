"""torch-dftd (Preferred Networks), PyTorch, CPU or GPU. Cutoffs are passed in Angstrom; its defaults are 95 Bohr (pairs) and 40 Bohr (coordination numbers)."""
from ..settings import BOHR

INFO = {
    "name": "torch-dftd",
    "url": "https://github.com/pfnet-research/torch-dftd",
    "license": "MIT",
    "language": "Python (PyTorch)",
    "device": "gpu",
    "dampings": ("zero", "bj"),
    "three_body": True,
    "shipped_pair_cutoff": 95.0 * BOHR,
    "shipped_cn_cutoff": 40.0 * BOHR,
    "c6_references": "5 per element (original D3 tables)",
}


def version():
    from importlib.metadata import version as package_version
    return package_version("torch-dftd")


def calculator(settings, options):
    import torch
    from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
    dtype = torch.float64
    if options.get("dtype") == "float32":
        dtype = torch.float32
    keywords = {
        "damping": settings.damping,
        "xc": settings.functional,
        "device": options.get("device", "cuda"),
        "dtype": dtype,
        "abc": settings.three_body,
    }
    if settings.pair_cutoff is not None:
        keywords["cutoff"] = settings.pair_cutoff
    if settings.cn_cutoff is not None:
        keywords["cnthr"] = settings.cn_cutoff
    return TorchDFTD3Calculator(**keywords), []

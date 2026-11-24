"""NVIDIA ALCHEMI Toolkit-Ops (nvalchemiops), Warp kernels with a PyTorch API, GPU, BJ damping only. It ships no D3 reference tables, so this adapter fills them from torch-dftd's tables (the original 5-reference data: C6, reference coordination numbers, covalent radii, <r4>/<r2> factors), and works in Bohr and Hartree as nvalchemiops expects. One neighbour list serves both the pair sum and the coordination numbers, so the coordination-number cutoff cannot be set apart from the pair cutoff."""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from ..settings import BJ_PBE, BOHR

HARTREE = 27.211386245988

INFO = {
    "name": "nvalchemiops",
    "url": "https://github.com/NVIDIA/nvalchemi-toolkit-ops",
    "license": "Apache-2.0",
    "language": "Warp kernels (PyTorch API)",
    "device": "gpu",
    "dampings": ("bj",),
    "three_body": False,
    "shipped_pair_cutoff": "required",
    "shipped_cn_cutoff": "same as pair",
    "c6_references": "supplied by the caller (here torch-dftd's 5-reference tables)",
}


def version():
    from importlib.metadata import version as package_version
    return package_version("nvalchemi-toolkit-ops")


class NvalchemiD3(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, pair_cutoff, dtype):
        super().__init__()
        import torch
        from importlib.resources import files
        tables = np.load(files("torch_dftd") / "nn" / "params" / "dftd3_params.npz")
        self.torch = torch
        self.dtype = torch.float64 if dtype == "float64" else torch.float32
        self.cutoff = pair_cutoff / BOHR
        c6ab = tables["c6ab"]
        parameters = {
            "rcov": torch.tensor(tables["rcov"], dtype=self.dtype, device="cuda"),
            "r4r2": torch.tensor(tables["r2r4"], dtype=self.dtype, device="cuda"),
            "c6ab": torch.tensor(c6ab[..., 0], dtype=self.dtype, device="cuda"),
            "cn_ref": torch.tensor(c6ab[..., 1], dtype=self.dtype, device="cuda"),
        }
        self.parameters = parameters

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        torch = self.torch
        from nvalchemiops.torch.interactions.dispersion import dftd3
        from nvalchemiops.torch.neighbors import neighbor_list
        positions = torch.tensor(self.atoms.positions / BOHR, dtype=self.dtype, device="cuda")
        cell = torch.tensor(self.atoms.cell.array / BOHR, dtype=self.dtype, device="cuda").unsqueeze(0)
        numbers = torch.tensor(self.atoms.numbers, dtype=torch.int32, device="cuda")
        pbc = torch.tensor(self.atoms.pbc, device="cuda").unsqueeze(0)
        neighbor_matrix, num_neighbors, shifts = neighbor_list(positions, self.cutoff, cell=cell, pbc=pbc)
        energy, forces, coordination, virial = dftd3(positions, numbers, BJ_PBE["a1"], BJ_PBE["a2"], BJ_PBE["s8"], s6=BJ_PBE["s6"], d3_params=self.parameters, cell=cell, neighbor_matrix=neighbor_matrix, neighbor_matrix_shifts=shifts, compute_virial=True)
        tensor = -virial.reshape(3, 3).double().cpu().numpy() * HARTREE / (self.atoms.get_volume())
        self.results["energy"] = float(energy.sum()) * HARTREE
        self.results["free_energy"] = self.results["energy"]
        self.results["forces"] = forces.double().cpu().numpy() * HARTREE / BOHR
        self.results["stress"] = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[1, 2], tensor[0, 2], tensor[0, 1]])
        del coordination, num_neighbors


def calculator(settings, options):
    return NvalchemiD3(settings.pair_cutoff, options.get("dtype", "float64")), ["coordination numbers use the pair cutoff (one neighbour list)"]

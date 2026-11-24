"""LASP-D3 (Luo, Shang and Liu, JCTC 2026), CUDA, single precision, called through its C API (libd3.so) with cffi. Cutoffs are in Bohr and have no default. The "original" build uses the 5-reference C6 tables of the original D3; the "extended" build (-DUSE_EXTENDED_PARAMETERS=ON) uses simple-dftd3's 7-reference tables. Needs "library_original" and "library_extended" (paths of libd3.so) in the config."""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from ..config import required
from ..settings import BOHR

INFO = {
    "name": "LASP-D3",
    "url": "https://github.com/LipidL/LASP-D3",
    "license": "none stated",
    "language": "CUDA (C API)",
    "device": "gpu",
    "dampings": ("zero", "bj"),
    "three_body": False,
    "shipped_pair_cutoff": "required",
    "shipped_cn_cutoff": "required",
    "c6_references": "5 per element (original build) or 7 (extended build)",
}

C_DECLARATIONS = """
typedef void d3_handle_t;
d3_handle_t *init_d3_handle(uint16_t *elements, uint64_t num_elements, uint64_t max_length, float cutoff_radius, float coordination_number_cutoff, int damping_type, int functional_type);
void set_atoms(d3_handle_t *handle, float *coords, uint16_t *elements, uint64_t length);
void set_cell(d3_handle_t *handle, float cell[3][3]);
void free_d3_handle(d3_handle_t *handle);
uint16_t compute_dispersion_energy_from_handle_status(d3_handle_t *handle, float *energy, float *force, float *stress);
"""
DAMPING_CODES = {
    "zero": 0,
    "bj": 1,
}
FUNCTIONAL_CODES = {
    "pbe": 0,
    "pbe0": 1,
    "b3lyp": 2,
    "blyp": 3,
    "bp86": 4,
    "revpbe": 5,
}


def version():
    return "0.5 (git main)"


class LaspD3(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, library, pair_cutoff, cn_cutoff, damping, functional):
        super().__init__()
        import cffi
        self.ffi = cffi.FFI()
        self.ffi.cdef(C_DECLARATIONS)
        self.lib = self.ffi.dlopen(library)
        self.pair_cutoff_bohr = pair_cutoff / BOHR
        self.cn_cutoff_bohr = cn_cutoff / BOHR
        self.damping = DAMPING_CODES[damping]
        self.functional = FUNCTIONAL_CODES[functional]
        self.handle = None
        self.length = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        numbers = np.ascontiguousarray(self.atoms.numbers, dtype=np.uint16)
        if self.handle is None or len(numbers) != self.length:
            if self.handle is not None:
                self.lib.free_d3_handle(self.handle)
            species = np.ascontiguousarray(np.unique(numbers), dtype=np.uint16)
            self.handle = self.lib.init_d3_handle(self.ffi.cast("uint16_t *", species.ctypes.data), len(species), len(numbers), self.pair_cutoff_bohr, self.cn_cutoff_bohr, self.damping, self.functional)
            self.length = len(numbers)
        coordinates = np.ascontiguousarray(self.atoms.positions, dtype=np.float32)
        cell = np.ascontiguousarray(self.atoms.cell.array, dtype=np.float32)
        self.lib.set_atoms(self.handle, self.ffi.cast("float *", coordinates.ctypes.data), self.ffi.cast("uint16_t *", numbers.ctypes.data), len(numbers))
        self.lib.set_cell(self.handle, self.ffi.cast("float (*)[3]", cell.ctypes.data))
        energy = self.ffi.new("float *")
        forces = np.zeros((len(numbers), 3), dtype=np.float32)
        stress = np.zeros(9, dtype=np.float32)
        status = self.lib.compute_dispersion_energy_from_handle_status(self.handle, energy, self.ffi.cast("float *", forces.ctypes.data), self.ffi.cast("float *", stress.ctypes.data))
        if status != 0:
            raise RuntimeError(f"LASP-D3 returned status {status} (1 = neighbour list overflow)")
        tensor = stress.reshape(3, 3).astype(float)
        self.results["energy"] = float(energy[0])
        self.results["free_energy"] = float(energy[0])
        self.results["forces"] = forces.astype(float)
        self.results["stress"] = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[1, 2], tensor[0, 2], tensor[0, 1]])


def calculator(settings, options):
    library = required(options, f"library_{options['variant']}", "lasp-d3")
    return LaspD3(library, settings.pair_cutoff, settings.cn_cutoff, settings.damping, settings.functional), []

"""The test structures. Accuracy runs on aluminium formate, ALF (Al(HCOO)3, cubic Im-3, a = 11.4477 A, 104 atoms in the conventional cell), empty and with six CO2 (one per small cavity, 122 atoms), each as given and with every atom displaced at random by up to 0.1 A (fixed seed), plus the empty cell under a small strain so that every stress component is non-zero. Scaling runs repeat the empty cell n x n x n. The VASP set is 50 VASP 6.3.0 PBE-D3 (IVDW 11) single points: the empty ALF cell, seven guests (CO2, H2O, CO, N2, CH4, ethanol, formic acid) placed rigidly in its large and small cavity in three orientations each, and each guest alone in a 20 A box, with VASP's own D3 energy as the reference. All variants are generated here from the two CIF files in d3bench/data/alf/, so the set is reproducible from the repository alone."""
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path(__file__).resolve().parent / "data"
RATTLE = 0.1
SEED = 0
STRAIN = np.array([[1.02, 0.01, 0.0], [0.0, 0.99, 0.015], [0.0, 0.0, 1.01]])


def base(name):
    return read(ROOT / "alf" / f"{name}.cif")


def rattled(atoms, amplitude=RATTLE, seed=SEED):
    copy = atoms.copy()
    rng = np.random.default_rng(seed)
    copy.positions += rng.uniform(-amplitude, amplitude, copy.positions.shape)
    return copy


def strained(atoms):
    copy = atoms.copy()
    copy.set_cell(copy.cell.array @ STRAIN, scale_atoms=True)
    return copy


def accuracy_set():
    empty = base("alf")
    loaded = base("alf-co2-6")
    structures = {
        "alf": empty,
        "alf-rattled": rattled(empty),
        "alf-strained": rattled(strained(empty), seed=1),
        "alf-co2-6": loaded,
        "alf-co2-6-rattled": rattled(loaded, seed=2),
    }
    return structures


def scaling_set(largest=10):
    empty = base("alf")
    structures = {}
    for n in range(1, largest + 1):
        structures[f"alf-{n}x{n}x{n}"] = empty.repeat((n, n, n))
    return structures


VASP_REFERENCE_FILES = {
    "zero": "alf-guests-ivdw11.extxyz",
    "bj": "alf-guests-ivdw12.extxyz",
}


def vasp_set(damping="zero"):
    """The VASP set with VASP's Edisp for one damping: IVDW 11 (zero, VASP 6.3.0) or IVDW 12 (BJ, VASP 6.5.1, whose IVDW 11 values match 6.3.0's to every printed digit). The geometries of the two files are the same."""
    structures = {}
    for atoms in read(ROOT / "alf-vasp" / VASP_REFERENCE_FILES[damping], index=":"):
        structures[f"vasp-{atoms.info['name']}"] = atoms
    return structures

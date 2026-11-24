import numpy as np

from d3bench import implementations, structures
from d3bench.compare import deviations
from d3bench.settings import PRESETS


def test_identical_results_have_no_deviation():
    result = {
        "energy": -1.5,
        "forces": np.ones((4, 3)),
        "stress": np.arange(6.0),
    }
    for value in deviations(result, result, 4).values():
        assert value == 0.0


def test_energy_difference_is_per_cell_and_per_atom():
    reference = {
        "energy": -1.0,
        "forces": np.zeros((2, 3)),
        "stress": np.zeros(6),
    }
    candidate = {
        "energy": -0.998,
        "forces": np.zeros((2, 3)),
        "stress": np.zeros(6),
    }
    result = deviations(reference, candidate, 2)
    assert abs(result["energy_difference_meV"] - 2.0) < 1e-9
    assert abs(result["energy_difference_meV_per_atom"] - 1.0) < 1e-9


def test_bj_only_codes_refuse_zero_damping():
    assert implementations.refusal("gpumd", PRESETS["zero-vasp"])
    assert implementations.refusal("nvalchemiops", PRESETS["zero-vasp"])
    assert not implementations.refusal("gpumd", PRESETS["bj-vasp"])


def test_codes_without_default_cutoffs_refuse_shipped_presets():
    assert implementations.refusal("lammps", PRESETS["zero-shipped"])
    assert implementations.refusal("lasp-d3", PRESETS["bj-shipped"])


def test_structure_set_is_reproducible():
    first = structures.accuracy_set()
    second = structures.accuracy_set()
    assert len(first["alf"]) == 104
    assert len(first["alf-co2-6"]) == 122
    for name in first:
        assert np.array_equal(first[name].positions, second[name].positions)

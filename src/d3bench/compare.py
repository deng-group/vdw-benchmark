"""Agreement between two D3 results of one structure: energy difference per cell and per atom, largest and root-mean-square force difference, largest stress-component difference. Values in, values out."""
import numpy as np

EV_PER_A3_TO_GPA = 160.21766208


def deviations(reference, candidate, atom_count):
    energy = candidate["energy"] - reference["energy"]
    force_difference = np.asarray(candidate["forces"]) - np.asarray(reference["forces"])
    stress_difference = np.asarray(candidate["stress"]) - np.asarray(reference["stress"])
    result = {
        "energy_difference_meV": 1000.0 * energy,
        "energy_difference_meV_per_atom": 1000.0 * energy / atom_count,
        "force_max_difference_meV_per_A": 1000.0 * float(np.abs(force_difference).max()),
        "force_rms_difference_meV_per_A": 1000.0 * float(np.sqrt(np.mean(force_difference ** 2))),
        "stress_max_difference_MPa": 1000.0 * EV_PER_A3_TO_GPA * float(np.abs(stress_difference).max()),
    }
    return result

"""Are an implementation's forces and stress the derivatives of its own energy? python -m d3bench.derivatives JOB.json evaluates the energy at +-h along twelve randomly chosen atomic coordinates (h = 1e-3 A) and at +-e for the six strain components (e = 1e-4), takes central differences, and compares them with the analytical forces and stress the code returns. A code whose forces are not the gradient of its energy does not conserve energy in molecular dynamics. Single-precision codes carry an energy round-off of order 1e-7 of the total, which sets the floor of this check."""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from . import implementations, scratch
from .compare import EV_PER_A3_TO_GPA
from .settings import Settings

STEP = 1e-3
STRAIN = 1e-4
COORDINATES = 12
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def energy_at(atoms, calculator):
    trial = atoms.copy()
    trial.calc = calculator
    return trial.get_potential_energy()


def strained(atoms, index, amount):
    copy = atoms.copy()
    deformation = np.eye(3)
    i, j = VOIGT[index]
    deformation[i, j] += amount / (1.0 if i == j else 2.0)
    deformation[j, i] += 0.0 if i == j else amount / 2.0
    copy.set_cell(copy.cell.array @ deformation, scale_atoms=True)
    return copy


def main(job_path):
    job_path = Path(job_path)
    try:
        return check(job_path)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        record = {
            "ok": False,
            "error": message[:4000],
            "out_of_memory": "out of memory" in message.lower(),
        }
        job_path.with_name(job_path.stem + ".derivatives.json").write_text(json.dumps(record, indent=1))
        return 3


def check(job_path):
    job = json.loads(job_path.read_text())
    settings = Settings.from_dict(job["settings"])
    atoms = read(job["structure"])
    calculator, departures = implementations.module(job["implementation"]).calculator(settings, job["options"])
    reference = atoms.copy()
    reference.calc = calculator
    forces = reference.get_forces()
    stress = reference.get_stress(voigt=True)
    rng = np.random.default_rng(0)
    force_errors = []
    for flat in rng.choice(3 * len(atoms), COORDINATES, replace=False):
        atom, axis = divmod(int(flat), 3)
        plus = atoms.copy()
        plus.positions[atom, axis] += STEP
        minus = atoms.copy()
        minus.positions[atom, axis] -= STEP
        numerical = -(energy_at(plus, calculator) - energy_at(minus, calculator)) / (2 * STEP)
        force_errors.append(abs(numerical - forces[atom, axis]))
    stress_errors = []
    volume = atoms.get_volume()
    for index in range(6):
        numerical = (energy_at(strained(atoms, index, STRAIN), calculator) - energy_at(strained(atoms, index, -STRAIN), calculator)) / (2 * STRAIN * volume)
        stress_errors.append(abs(numerical - stress[index]))
    record = {
        "ok": True,
        "departures": departures,
        "force_max_error_meV_per_A": 1000.0 * float(max(force_errors)),
        "stress_max_error_MPa": 1000.0 * EV_PER_A3_TO_GPA * float(max(stress_errors)),
        "largest_force_eV_per_A": float(np.abs(forces).max()),
        "largest_stress_MPa": 1000.0 * EV_PER_A3_TO_GPA * float(np.abs(stress).max()),
    }
    job_path.with_name(job_path.stem + ".derivatives.json").write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    folder = scratch.enter(job)
    code = main(job)
    scratch.leave(folder)
    sys.exit(code)

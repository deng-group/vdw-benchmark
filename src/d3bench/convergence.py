"""How large is the error of truncating the D3 pair sum? With simple-dftd3 (double precision) the energy of a structure is evaluated at pair cutoffs from 10 to 80 A, coordination-number cutoff fixed at 40 Bohr, and compared with its reciprocal-lattice (Ewald) sum, which has no pair cutoff. The tail of a 1/r^6 potential integrated over a sphere decays as 1/r^3, so this curve says what each code's default cutoff costs in accuracy on the structure at hand."""
import numpy as np

from .implementations import simple_dftd3
from .settings import BOHR, Settings

CUTOFFS = (10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.27183501365, 60.0, 80.0)


def curve(atoms, damping):
    rows = []
    ewald_settings = Settings("ewald", damping, "pbe", None, 40.0 * BOHR)
    ewald_options = {
        "ewald": True,
    }
    calculator, departures = simple_dftd3.calculator(ewald_settings, ewald_options)
    trial = atoms.copy()
    trial.calc = calculator
    converged = trial.get_potential_energy()
    for cutoff in CUTOFFS:
        settings = Settings(f"cutoff-{cutoff}", damping, "pbe", cutoff, 40.0 * BOHR)
        calculator, departures = simple_dftd3.calculator(settings, {})
        trial = atoms.copy()
        trial.calc = calculator
        energy = trial.get_potential_energy()
        row = {
            "damping": damping,
            "pair_cutoff_A": cutoff,
            "energy_eV": energy,
            "ewald_energy_eV": converged,
            "truncation_error_meV": 1000.0 * (energy - converged),
            "truncation_error_meV_per_atom": 1000.0 * (energy - converged) / len(atoms),
        }
        rows.append(row)
    del departures
    return rows


def table(atoms):
    rows = []
    for damping in ("zero", "bj"):
        rows += curve(atoms, damping)
    return rows


def error_at(rows, damping, cutoff):
    for row in rows:
        if row["damping"] == damping and np.isclose(row["pair_cutoff_A"], cutoff):
            return row["truncation_error_meV"]
    return None

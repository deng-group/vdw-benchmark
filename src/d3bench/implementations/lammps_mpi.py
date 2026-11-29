"""LAMMPS pair_style dispersion/d3 (EXTRA-PAIR) as an MPI program on every rank the node gives it, the way LAMMPS is run in production; the "lammps" entry is the same style in one serial process. Each call writes the structure as a LAMMPS data file and runs `mpirun -n RANKS lmp -in in.d3` for one step at zero time step with the neighbour list rebuilt, so the step is one full evaluation of energy, forces and virial. The call's time is LAMMPS's own loop time of that step ("Loop time of ... for 1 steps"), which excludes MPI start-up, file reading and the set-up evaluation, and is reported as the calculator's timed_seconds. Needs "executable" (an MPI build of lmp), "ranks", and "environment_script" (sourced before mpirun, e.g. oneAPI's setvars.sh) in the config's "lammps-mpi" block. Cutoffs are in Angstrom and must be given."""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.lammps import Prism
from ase.io.lammpsdata import write_lammps_data

from ..config import required

EV_PER_A3_IN_BAR = 1.602176634e6
LOOP_TIME = re.compile(r"Loop time of (\S+) on (\d+) procs for 1 steps")

INFO = {
    "name": "LAMMPS dispersion/d3, MPI",
    "url": "https://docs.lammps.org/pair_dispersion_d3.html",
    "license": "GPL-2.0",
    "language": "C++ (program, MPI)",
    "device": "cpu",
    "dampings": ("zero", "bj"),
    "three_body": False,
    "shipped_pair_cutoff": "required",
    "shipped_cn_cutoff": "required",
    "c6_references": "5 per element (original D3 tables)",
}

DAMPING_NAMES = {
    "zero": "original",
    "bj": "bj",
}


def version():
    return "LAMMPS (MPI build of the same source as the lammps entry)"


class LammpsMpiD3(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, executable, ranks, environment_script, symbols, settings):
        super().__init__()
        self.executable = executable
        self.ranks = int(ranks)
        self.environment_script = environment_script
        self.symbols = list(symbols)
        self.settings = settings
        self.timed_seconds = None

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        prism = Prism(self.atoms.get_cell())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = self.atoms.copy()
            model.calc = None
            with open(folder / "data.lmp", "w") as handle:
                write_lammps_data(handle, model, specorder=self.symbols, prismobj=prism, masses=True, units="metal", atom_style="atomic")
            lines = [
                "units metal",
                "atom_style atomic",
                "boundary p p p",
                "atom_modify map array",
                "read_data data.lmp",
                "neighbor 0.0 bin",
                "neigh_modify every 1 delay 0 check no one 200000 page 20000000",
                f"pair_style dispersion/d3 {DAMPING_NAMES[self.settings.damping]} {self.settings.functional} {self.settings.pair_cutoff} {self.settings.cn_cutoff}",
                "pair_coeff * * " + " ".join(self.symbols),
                "thermo_style custom step pe pxx pyy pzz pyz pxz pxy",
                "thermo_modify format float %22.15g norm no",
                "thermo 1",
                "timestep 0.0",
                "fix still all nve",
                "dump forces all custom 1 forces.dump id fx fy fz",
                "dump_modify forces sort id format float %22.15g",
                "run 1",
            ]
            (folder / "in.d3").write_text("\n".join(lines) + "\n")
            command = f"source {self.environment_script} > /dev/null; export OMP_NUM_THREADS=1; mpirun -n {self.ranks} {self.executable} -in in.d3 -log none"
            completed = subprocess.run(["bash", "-c", command], cwd=folder, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            if completed.returncode != 0:
                raise RuntimeError(f"lmp failed: {completed.stdout[-2000:]} {completed.stderr[-2000:]}")
            output = completed.stdout
            header = output.index("Step")
            thermo = output[header:].splitlines()[2].split()
            dump = (folder / "forces.dump").read_text().splitlines()
        start = len(dump) - len(self.atoms)
        forces = np.loadtxt(dump[start:], usecols=(1, 2, 3))
        pressure = np.array([float(value) for value in thermo[2:8]])
        tensor = -np.array([
            [pressure[0], pressure[5], pressure[4]],
            [pressure[5], pressure[1], pressure[3]],
            [pressure[4], pressure[3], pressure[2]],
        ]) / EV_PER_A3_IN_BAR
        tensor = prism.tensor2_to_ase(tensor)
        energy = float(thermo[1])
        self.timed_seconds = float(LOOP_TIME.findall(output)[-1][0])
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = prism.vector_to_ase(forces)
        self.results["stress"] = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[1, 2], tensor[0, 2], tensor[0, 1]])


def calculator(settings, options):
    executable = required(options, "executable", "lammps-mpi")
    ranks = required(options, "ranks", "lammps-mpi")
    environment_script = required(options, "environment_script", "lammps-mpi")
    return LammpsMpiD3(executable, ranks, environment_script, options["symbols"], settings), []

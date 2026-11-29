"""GPUMD's dftd3 keyword (Ying and Fan, 2023), CUDA, single precision, BJ damping only. GPUMD applies D3 only on top of a NEP potential, so each evaluation runs the gpumd program twice on the structure, with and without dftd3, under a NEP model covering the elements (the NEP89 foundation model shipped with GPUMD), and D3 is the difference. Each call includes two program start-ups, so its time is taken from GPUMD's own timer ("Time used for this run", which excludes start-up and file reading) of a run of TIMED_STEPS steps at zero time step with one dump at the last step: the run with dftd3 minus the run without, divided by TIMED_STEPS, reported as the calculator's timed_seconds. Averaging over the steps keeps the dump's file-writing noise, which a one-step run carries whole, below the D3 time. Cutoffs are in Angstrom and must be given. Needs "executable" and "nep" in the config."""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.io import read, write

from ..config import required

MAX_NEIGHBOURS = 10000
TIMED_STEPS = 10
RUN_TIME = re.compile(r"Time used for this run = (\S+) second")

INFO = {
    "name": "GPUMD dftd3",
    "url": "https://github.com/brucefan1983/GPUMD",
    "license": "GPL-3.0",
    "language": "CUDA (program, file input and output)",
    "device": "gpu",
    "dampings": ("bj",),
    "three_body": False,
    "shipped_pair_cutoff": "required",
    "shipped_cn_cutoff": "required",
    "c6_references": "5 per element (original D3 tables)",
}


def version():
    return "git master"


class GpumdD3(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, executable, nep, settings):
        super().__init__()
        self.executable = executable
        self.nep = nep
        self.settings = settings

    def run_gpumd(self, atoms, with_d3):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = atoms.copy()
            model.calc = None
            write(folder / "model.xyz", model, format="extxyz")
            lines = [f"potential {self.nep}"]
            if with_d3:
                lines.append(f"dftd3 {self.settings.functional} {self.settings.pair_cutoff} {self.settings.cn_cutoff}")
            lines += ["velocity 1", "ensemble nve", "time_step 0", f"dump_xyz {TIMED_STEPS} dump.xyz precision double potential force virial", f"run {TIMED_STEPS}"]
            (folder / "run.in").write_text("\n".join(lines) + "\n")
            completed = subprocess.run([self.executable], cwd=folder, capture_output=True, text=True)
            if completed.returncode != 0:
                raise RuntimeError(f"gpumd failed: {completed.stdout[-2000:]} {completed.stderr[-2000:]}")
            frame = read(folder / "dump.xyz", index=0, format="extxyz")
        energy = float(frame.get_potential_energy())
        forces = np.array(frame.get_forces())
        virial = np.array(frame.arrays["virial"]).sum(axis=0).reshape(3, 3)
        seconds = float(RUN_TIME.findall(completed.stdout)[-1])
        return energy, forces, virial, seconds

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        neighbours = len(self.atoms) / self.atoms.get_volume() * 4.0 / 3.0 * np.pi * self.settings.pair_cutoff ** 3
        if neighbours > MAX_NEIGHBOURS:
            raise RuntimeError(f"GPUMD's D3 holds at most {MAX_NEIGHBOURS} neighbours per atom (MN in src/force/dftd3/dftd3.cu); a {self.settings.pair_cutoff} A cutoff here gives about {neighbours:.0f}, which overruns its arrays (CUDA illegal memory access)")
        with_d3 = self.run_gpumd(self.atoms, True)
        without_d3 = self.run_gpumd(self.atoms, False)
        energy = with_d3[0] - without_d3[0]
        forces = with_d3[1] - without_d3[1]
        tensor = -(with_d3[2] - without_d3[2]) / self.atoms.get_volume()
        self.timed_seconds = max(with_d3[3] - without_d3[3], 0.0) / TIMED_STEPS
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        self.results["forces"] = forces
        self.results["stress"] = np.array([tensor[0, 0], tensor[1, 1], tensor[2, 2], tensor[1, 2], tensor[0, 2], tensor[0, 1]])


def calculator(settings, options):
    executable = required(options, "executable", "gpumd")
    nep = required(options, "nep", "gpumd")
    return GpumdD3(executable, nep, settings), ["each call runs gpumd twice (NEP with and without dftd3); the time is GPUMD's run time with dftd3 minus without, per step of a 10-step run"]

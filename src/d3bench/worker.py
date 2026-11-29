"""One benchmark case in its own process: python -m d3bench.worker JOB.json. The job names an implementation, its options, a setting, a structure file and the timing protocol. The worker builds the calculator (timed as set-up), evaluates energy, forces and stress once (timed as the first call, which includes any compilation or table loading), saves those values, then times repeated calls on copies displaced at random by a small amount so that no implementation can return a cached answer. A calculator that runs a separate program measures the D3 part itself and sets timed_seconds during the call; that time is reported as the call's time and the wall time is kept beside it. It writes RESULT.json beside the job and exits 0, or writes the error and exits 3. Memory and CPU use are measured from outside by the parent (monitor.py)."""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from ase.io import read

from . import implementations, scratch
from .settings import Settings


def evaluate(atoms):
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress(voigt=True)
    return energy, forces, stress


def main(job_path):
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    result_path = job_path.with_name(job_path.stem + ".result.json")
    record = {
        "ok": False,
    }
    try:
        settings = Settings.from_dict(job["settings"])
        atoms = read(job["structure"])
        module = implementations.module(job["implementation"])
        started = time.perf_counter()
        calculator, departures = module.calculator(settings, job["options"])
        record["setup_seconds"] = time.perf_counter() - started
        record["departures"] = departures
        record["version"] = module.version()
        atoms.calc = calculator
        started = time.perf_counter()
        energy, forces, stress = evaluate(atoms)
        record["first_call_seconds"] = time.perf_counter() - started
        np.savez(job_path.with_name(job_path.stem + ".values.npz"), energy=energy, forces=forces, stress=stress)
        rng = np.random.default_rng(job.get("seed", 0))
        seconds = []
        wall_seconds = []
        for repeat in range(job.get("repeats", 3)):
            trial = atoms.copy()
            trial.positions += rng.uniform(-job.get("displacement", 0.01), job.get("displacement", 0.01), trial.positions.shape)
            trial.calc = calculator
            calculator.timed_seconds = None
            started = time.perf_counter()
            evaluate(trial)
            wall = time.perf_counter() - started
            wall_seconds.append(wall)
            seconds.append(wall if calculator.timed_seconds is None else calculator.timed_seconds)
        record["call_seconds"] = seconds
        record["wall_call_seconds"] = wall_seconds
        record["ok"] = True
        result_path.write_text(json.dumps(record, indent=1))
        return 0
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        record["error"] = message[:4000]
        record["traceback"] = traceback.format_exc()[-6000:]
        record["out_of_memory"] = "out of memory" in message.lower() or "outofmemory" in type(error).__name__.lower()
        result_path.write_text(json.dumps(record, indent=1))
        return 3


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    folder = scratch.enter(job)
    code = main(job)
    scratch.leave(folder)
    sys.exit(code)

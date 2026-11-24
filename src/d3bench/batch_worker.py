"""Many structures in one worker process: python -m d3bench.batch_worker JOB.json. Used where only the values matter (the VASP set), so the start-up of a Python process with its GPU libraries is paid once per implementation and setting rather than once per structure. Writes <name>.values.npz per structure and RESULT.json with each structure's call time, or the first error."""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from ase.io import read

from . import implementations, scratch
from .settings import Settings


def main(job_path):
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    result_path = job_path.with_name(job_path.stem + ".result.json")
    record = {
        "ok": False,
        "structures": {},
    }
    try:
        settings = Settings.from_dict(job["settings"])
        module = implementations.module(job["implementation"])
        calculator, departures = module.calculator(settings, job["options"])
        record["departures"] = departures
        record["version"] = module.version()
        for name, path in job["structures"].items():
            atoms = read(path)
            atoms.calc = calculator
            started = time.perf_counter()
            energy = atoms.get_potential_energy()
            forces = atoms.get_forces()
            stress = atoms.get_stress(voigt=True)
            record["structures"][name] = time.perf_counter() - started
            np.savez(job_path.with_name(f"{name}.values.npz"), energy=energy, forces=forces, stress=stress)
        record["ok"] = True
        result_path.write_text(json.dumps(record, indent=1))
        return 0
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        record["error"] = message[:4000]
        record["traceback"] = traceback.format_exc()[-6000:]
        record["out_of_memory"] = "out of memory" in message.lower()
        result_path.write_text(json.dumps(record, indent=1))
        return 3


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    folder = scratch.enter(job)
    code = main(job)
    scratch.leave(folder)
    sys.exit(code)

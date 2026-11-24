"""Every worker process runs in a private scratch directory beside its job file. Some codes are driven through files in the current directory (ASE's dftd3 calculator writes ase_dftd3.POSCAR, ase_dftd3.out and dftd3_gradient there), so two workers sharing a directory would read each other's results."""
import os
import shutil
import tempfile
from pathlib import Path


def enter(job_path):
    folder = tempfile.mkdtemp(prefix=Path(job_path).stem + ".scratch.", dir=Path(job_path).resolve().parent)
    os.chdir(folder)
    return folder


def leave(folder):
    os.chdir(Path(folder).parent)
    shutil.rmtree(folder, ignore_errors=True)

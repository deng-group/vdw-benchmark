"""Writes the VASP D3 reference set: the first ionic step of each given VASP single point (OUTCAR), with VASP's own D3 energy (the "Edisp (eV)" line) and its D3 settings, as one extended-XYZ file. VASP does not print the D3 forces or stress apart from the total, so the reference is the energy only.

    python scripts/extract_vasp_reference.py OUT.extxyz RUN_DIR [RUN_DIR ...]
"""
import re
import sys
from pathlib import Path

from ase.io import read, write

out = Path(sys.argv[1])
frames = []
for folder in sys.argv[2:]:
    folder = Path(folder)
    text = (folder / "OUTCAR").read_text(errors="ignore")
    atoms = read(folder / "OUTCAR", index=0, format="vasp-out")
    atoms.calc = None
    atoms.info["name"] = folder.name
    atoms.info["vasp_edisp_eV"] = float(re.search(r"Edisp \(eV\)\s+(-?\d+\.\d+)", text).group(1))
    atoms.info["vasp_ivdw"] = int(re.search(r"IVDW\s*=\s*(\d+)", text).group(1))
    atoms.info["vasp_vdw_radius_A"] = float(re.search(r"VDW_RADIUS\s*=\s*([\d.]+)", text).group(1))
    atoms.info["vasp_vdw_cnradius_A"] = float(re.search(r"VDW_CNRADIUS\s*=\s*([\d.]+)", text).group(1))
    atoms.info["vasp_version"] = re.search(r"(vasp\.\S+)", text).group(1)
    frames.append(atoms)
write(out, frames, format="extxyz")
print(f"{len(frames)} frames -> {out}")

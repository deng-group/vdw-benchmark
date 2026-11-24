"""LAMMPS pair_style dispersion/d3 (EXTRA-PAIR package, since 4Feb2025), C++, CPU, serial (the style has no OpenMP or KOKKOS variant), driven through ASE's LAMMPSlib. Cutoffs are in Angstrom and must be given. Its default neighbour pages (2000 neighbours per atom) overflow at D3 cutoffs, so the adapter raises them (neigh_modify one 200000 page 20000000). Needs the LAMMPS Python module on the worker's PYTHONPATH (the config's "environment")."""
INFO = {
    "name": "LAMMPS dispersion/d3",
    "url": "https://docs.lammps.org/pair_dispersion_d3.html",
    "license": "GPL-2.0",
    "language": "C++ (library, Python API)",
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
    import lammps
    instance = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"])
    text = str(instance.version())
    instance.close()
    return text


def calculator(settings, options):
    from ase.calculators.lammpslib import LAMMPSlib
    symbols = options["symbols"]
    atom_types = {}
    for index, symbol in enumerate(symbols):
        atom_types[symbol] = index + 1
    commands = [
        "neigh_modify one 200000 page 20000000",
        f"pair_style dispersion/d3 {DAMPING_NAMES[settings.damping]} {settings.functional} {settings.pair_cutoff} {settings.cn_cutoff}",
        "pair_coeff * * " + " ".join(symbols),
    ]
    keywords = {
        "lmpcmds": commands,
        "atom_types": atom_types,
        "keep_alive": True,
        "log_file": None,
    }
    return LAMMPSlib(**keywords), []

"""The registry of benchmarked implementations. Each entry names an adapter module and fixed options (a precision or a parameter variant). An adapter module exposes INFO (what the code is and which settings it can honour) and calculator(settings, options), which returns an ASE calculator and the list of ways the run departs from the requested setting (for example a coordination-number cutoff the code does not let one set). refusal() says, before any import, why a setting cannot be run at all."""
from importlib import import_module

REGISTRY = {
    "torch-dftd": ("torch_dftd", {"dtype": "float64"}),
    "torch-dftd-float32": ("torch_dftd", {"dtype": "float32"}),
    "simple-dftd3": ("simple_dftd3", {}),
    "simple-dftd3-ewald": ("simple_dftd3", {"ewald": True}),
    "simple-dftd3-openmp": ("simple_dftd3", {}, "simple-dftd3-openmp"),
    "dftd3-original": ("dftd3_original", {}),
    "sevenn": ("sevenn", {}),
    "lasp-d3": ("lasp_d3", {"variant": "original"}),
    "lasp-d3-extended": ("lasp_d3", {"variant": "extended"}),
    "lammps": ("lammps", {}),
    "lammps-mpi": ("lammps_mpi", {}, "lammps-mpi"),
    "gpumd": ("gpumd", {}),
    "nvalchemiops": ("nvalchemiops", {}),
    "fourierd3": ("fourierd3", {}),
}


def module(name):
    return import_module(f"d3bench.implementations.{REGISTRY[name][0]}")


def fixed_options(name):
    return dict(REGISTRY[name][1])


def config_key(name):
    """The config block an entry reads: variants of one code share their code's block unless the entry names its own (a separate build of the same code)."""
    entry = REGISTRY[name]
    if len(entry) > 2:
        return entry[2]
    return entry[0].replace("_", "-")


def refusal(name, settings):
    info = module(name).INFO
    if settings.damping not in info["dampings"]:
        return f"{name} implements {', '.join(info['dampings'])} damping only"
    if settings.three_body and not info["three_body"]:
        return f"{name} has no three-body term"
    if settings.pair_cutoff is None and info["shipped_pair_cutoff"] == "required":
        return f"{name} has no default pair cutoff; it must be given"
    return ""

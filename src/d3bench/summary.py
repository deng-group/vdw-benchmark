"""One row per implementation for one preset, from a results folder's scaling and accuracy tables (pandas DataFrames): the force difference from the reference code, the time per call at a reference size with its spread and first call, the slope of log time against log atoms over the larger sizes, the largest system computed with its throughput and memory there, and what stopped it. Also the Pareto front of speed against force difference. Nothing here reads or writes files."""
import math

import numpy as np

REFERENCE_ATOMS = 6656
EXPONENT_FROM_ATOMS = 2808
FORCE_COLUMN = "force_max_difference_meV_per_A_vs_dftd3-original"


def number(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


def exponent(runs, from_atoms):
    large = runs[runs.atoms >= from_atoms]
    if len(large) < 2:
        return None
    return float(np.polyfit(np.log(large.atoms), np.log(large.median_call_seconds), 1)[0])


def method_row(name, series, forces, device, reference_atoms, exponent_from):
    runs = series[series.status == "ok"].sort_values("atoms")
    stops = series[series.status != "ok"].sort_values("atoms")
    row = {
        "method": name,
        "device": device,
        "force_difference_meV_per_A": number(forces.max()) if len(forces) else None,
        "seconds_at_reference": None,
        "min_seconds_at_reference": None,
        "max_seconds_at_reference": None,
        "first_call_seconds_at_reference": None,
        "calls_at_reference": None,
        "exponent": exponent(runs, exponent_from),
        "largest_atoms": None,
        "atoms_per_second_at_largest": None,
        "gpu_memory_GiB_at_largest": None,
        "host_memory_GiB_at_largest": None,
        "busy_cores_at_largest": None,
        "stopped_by": "",
        "stopped_at_atoms": None,
    }
    if len(stops):
        row["stopped_by"] = str(stops.status.iloc[0])
        row["stopped_at_atoms"] = int(stops.atoms.iloc[0])
    at_reference = runs[runs.atoms == reference_atoms]
    if len(at_reference):
        case = at_reference.iloc[0]
        row["seconds_at_reference"] = number(case.median_call_seconds)
        row["min_seconds_at_reference"] = number(case.get("min_call_seconds"))
        row["max_seconds_at_reference"] = number(case.get("max_call_seconds"))
        row["first_call_seconds_at_reference"] = number(case.first_call_seconds)
        row["calls_at_reference"] = None if number(case.get("calls")) is None else int(case.calls)
    if len(runs):
        largest = runs.iloc[-1]
        row["largest_atoms"] = int(largest.atoms)
        row["atoms_per_second_at_largest"] = float(largest.atoms) / float(largest.median_call_seconds)
        row["gpu_memory_GiB_at_largest"] = number(largest.peak_gpu_memory_attributed_GiB)
        row["host_memory_GiB_at_largest"] = number(largest.peak_host_memory_GiB)
        row["busy_cores_at_largest"] = number(largest.mean_busy_cores)
    return row


def methods(scaling, accuracy, preset, devices, reference_atoms=REFERENCE_ATOMS, exponent_from=EXPONENT_FROM_ATOMS):
    """devices maps an implementation to "GPU" or "CPU". Rows are sorted by time per call at the reference size, methods without one last."""
    everything = scaling[scaling.preset == preset]
    accurate = accuracy[(accuracy.preset == preset) & (accuracy.status == "ok")]
    rows = []
    for name in sorted(everything.implementation.unique()):
        series = everything[everything.implementation == name]
        forces = accurate[accurate.implementation == name][FORCE_COLUMN].dropna()
        rows.append(method_row(name, series, forces, devices.get(name, ""), reference_atoms, exponent_from))
    rows.sort(key=lambda row: math.inf if row["seconds_at_reference"] is None else row["seconds_at_reference"])
    return rows


def pareto_front(points):
    """points: (x, y) pairs, both lower-is-better. Returns the indices of the points no other point beats on both, ordered by x."""
    order = sorted(range(len(points)), key=lambda index: points[index])
    front = []
    best = math.inf
    for index in order:
        x, y = points[index]
        if front and x == points[front[-1]][0]:
            continue
        if y < best:
            front.append(index)
            best = y
    return front

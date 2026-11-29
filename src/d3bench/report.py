"""Tables and figures from a results folder. vasp.csv: each implementation's D3 energy minus VASP's on the VASP set. accuracy.csv: each implementation's energy, force and stress difference from a reference implementation (default dftd3-original, Grimme's reference code, and torch-dftd) for every preset and structure. scaling.csv: median time per call (energy, forces and stress), set-up and first-call time, peak GPU memory (attributed by NVML to the worker, and device-wide above the idle level), peak host memory, mean busy CPU cores and status for every size. Figures: time and memory against atom count, 450 dpi."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .compare import deviations

REFERENCES = ("dftd3-original", "torch-dftd")


def folders(out):
    """A results folder, or a folder of results folders (one per run), each with its own cases/."""
    out = Path(out)
    if (out / "cases").is_dir():
        return [out]
    found = []
    for child in sorted(out.iterdir()):
        if (child / "cases").is_dir():
            found.append(child)
    return found


def load_cases(out):
    rows = []
    for folder in folders(out):
        rows += load_folder(folder)
    return rows


def load_folder(out):
    rows = []
    for path in sorted((Path(out) / "cases").glob("*__*__*.json")):
        if path.name.endswith(".job.json") or path.name.endswith(".result.json") or path.name.endswith(".derivatives.json"):
            continue
        case = json.loads(path.read_text())
        case["folder"] = str(out)
        rows.append(case)
    return rows


def values(out, case):
    stem = f"{case['implementation']}__{case['preset']}__{case['structure']}"
    path = Path(case["folder"]) / "cases" / f"{stem}.job.values.npz"
    data = np.load(path)
    return {
        "energy": float(data["energy"]),
        "forces": data["forces"],
        "stress": data["stress"],
    }


def accuracy_table(out):
    cases = []
    for case in load_cases(out):
        if case["suite"] == "accuracy":
            cases.append(case)
    index = {}
    for case in cases:
        index[(case["implementation"], case["preset"], case["structure"])] = case
    rows = []
    for case in cases:
        row = {
            "implementation": case["implementation"],
            "preset": case["preset"],
            "structure": case["structure"],
            "atoms": case["atoms"],
            "status": case["status"],
        }
        if case["status"] == "ok":
            row["energy_eV"] = values(out, case)["energy"]
            for reference in REFERENCES:
                other = index.get((reference, case["preset"], case["structure"]))
                if other is None or other["status"] != "ok":
                    continue
                for key, value in deviations(values(out, other), values(out, case), case["atoms"]).items():
                    row[f"{key}_vs_{reference}"] = value
        else:
            row["reason"] = case.get("reason", case.get("error", ""))[:300]
        rows.append(row)
    return pd.DataFrame(rows)


def vasp_table(out):
    rows = []
    for case in load_cases(out):
        if case["suite"] != "vasp":
            continue
        row = {
            "implementation": case["implementation"],
            "preset": case["preset"],
            "structure": case["structure"],
            "atoms": case["atoms"],
            "status": case["status"],
            "vasp_edisp_eV": case.get("vasp_edisp_eV"),
            "vasp_ivdw": case.get("vasp_ivdw", 11),
        }
        if case["status"] == "ok":
            energy = values(out, case)["energy"]
            row["energy_eV"] = energy
            row["minus_vasp_meV"] = 1000.0 * (energy - case["vasp_edisp_eV"])
            row["minus_vasp_meV_per_atom"] = row["minus_vasp_meV"] / case["atoms"]
        rows.append(row)
    return pd.DataFrame(rows)


def derivatives_table(out):
    rows = []
    for case in load_cases(out):
        if case["suite"] != "derivatives":
            continue
        row = {
            "implementation": case["implementation"],
            "preset": case["preset"],
            "structure": case["structure"],
            "status": case["status"],
        }
        for key in ("force_max_error_meV_per_A", "stress_max_error_MPa", "largest_force_eV_per_A", "largest_stress_MPa"):
            row[key] = case.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def scaling_table(out, suite="scaling"):
    rows = []
    for case in load_cases(out):
        if case["suite"] != suite:
            continue
        row = {
            "implementation": case["implementation"],
            "preset": case["preset"],
            "atoms": case["atoms"],
            "status": case["status"],
            "threads": case.get("threads"),
        }
        if case["status"] == "ok":
            row["median_call_seconds"] = float(np.median(case["call_seconds"]))
            row["min_call_seconds"] = float(np.min(case["call_seconds"]))
            row["max_call_seconds"] = float(np.max(case["call_seconds"]))
            row["calls"] = len(case["call_seconds"])
            row["median_wall_call_seconds"] = float(np.median(case.get("wall_call_seconds", case["call_seconds"])))
            row["setup_seconds"] = case["setup_seconds"]
            row["first_call_seconds"] = case["first_call_seconds"]
        for key in ("peak_gpu_memory_attributed_GiB", "peak_gpu_memory_device_GiB", "peak_host_memory_GiB", "mean_busy_cores", "mean_gpu_utilisation_percent", "wall_seconds"):
            row[key] = case.get(key)
        rows.append(row)
    return pd.DataFrame(rows)


STYLE_COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#7b4173")
STYLE_MARKERS = ("o", "s", "^", "v", "D", "P", "X", "<", ">", "h", "*", "p", "d", "8")


def styles(names):
    """One colour and one marker per implementation, fixed by its sorted position so every figure agrees; solid lines for GPU codes, dashed for CPU codes."""
    from . import implementations
    result = {}
    for index, name in enumerate(sorted(names)):
        device = implementations.module(name).INFO["device"] if name in implementations.REGISTRY else "gpu"
        result[name] = {
            "color": STYLE_COLOURS[index % len(STYLE_COLOURS)],
            "marker": STYLE_MARKERS[index % len(STYLE_MARKERS)],
            "linestyle": "-" if device == "gpu" else "--",
        }
    return result


def figures(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [
        ("median_call_seconds", r"time per call (s)"),
        ("peak_gpu_memory_attributed_GiB", r"peak GPU memory (GiB)"),
        ("peak_host_memory_GiB", r"peak host memory (GiB)"),
    ]
    style = styles(table["implementation"].unique())
    for preset in sorted(table["preset"].unique()):
        subset = table[(table["preset"] == preset) & (table["status"] == "ok")]
        figure, axes = plt.subplots(1, len(panels), figsize=(12, 3.6))
        for axis, (column, label) in zip(axes, panels):
            for implementation in sorted(subset["implementation"].unique()):
                rows = subset[subset["implementation"] == implementation].sort_values("atoms")
                rows = rows[rows[column] > 0]
                if len(rows) == 0:
                    continue
                axis.plot(rows["atoms"], rows[column], markersize=4, linewidth=1.2, label=implementation, **style[implementation])
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel(r"atoms $N$")
            axis.set_ylabel(label)
        handles = []
        labels = []
        for axis in axes:
            for handle, text in zip(*axis.get_legend_handles_labels()):
                if text not in labels:
                    handles.append(handle)
                    labels.append(text)
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5, frameon=False)
        figure.tight_layout()
        figure.savefig(Path(out) / f"scaling_{preset}.png", dpi=450, bbox_inches="tight")
        plt.close(figure)


def write(out):
    out = Path(out)
    accuracy = accuracy_table(out)
    scaling = scaling_table(out)
    vasp = vasp_table(out)
    derivatives = derivatives_table(out)
    if len(derivatives):
        derivatives.to_csv(out / "derivatives.csv", index=False)
    if len(accuracy):
        accuracy.to_csv(out / "accuracy.csv", index=False)
    if len(vasp):
        vasp.to_csv(out / "vasp.csv", index=False)
    threads = scaling_table(out, "threads")
    if len(threads):
        threads.to_csv(out / "threads.csv", index=False)
    if len(scaling):
        scaling.to_csv(out / "scaling.csv", index=False)
        figures(scaling, out)
    return accuracy, scaling

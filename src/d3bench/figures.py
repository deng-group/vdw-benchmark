"""d3bench figures RESULTS: one dot per method, from a results folder's scaling.csv and accuracy.csv. For each preset four SVGs go to RESULTS/figures/: speed (largest force difference from Grimme's dftd3 against time per call at 6,656 atoms, with the Pareto front dashed), reach (largest system computed against atoms per second at that size), GPU memory and host memory at that size (GPU codes and CPU codes respectively). Beside them, methods_<preset>.csv holds one row per method and summary.json the values the README quotes. A hollow marker is a method that stopped before the largest size; a method refused by a preset is left out; a force difference of exactly zero is drawn at 1e-5."""
import json
from pathlib import Path

import pandas as pd

from . import dotplot, implementations, summary

FORCE_FLOOR = 1e-5
KINDS = ("speed", "reach", "memory-gpu", "memory-cpu")
AXES = {
    "speed": ("largest force difference from Grimme's dftd3 (meV per angstrom)", "time per call at 6,656 atoms (s)"),
    "reach": ("largest system computed (atoms)", "atoms per second at that size"),
    "memory-gpu": ("largest system computed (atoms)", "GPU memory of the process (GiB)"),
    "memory-cpu": ("largest system computed (atoms)", "peak host memory (GiB)"),
}
PNG_FORMAT_DPI = 96
TITLES = {
    "speed": "Speed against accuracy at 6,656 atoms",
    "reach": "Largest system computed and throughput there",
    "memory-gpu": "GPU memory at the largest system computed",
    "memory-cpu": "Host memory at the largest system computed",
}
PRESET_NAMES = {
    "zero-vasp": "zero damping, VASP's cutoffs",
    "bj-vasp": "BJ damping, VASP's cutoffs",
    "zero-short": "zero damping, 12 angstrom cutoff",
    "bj-short": "BJ damping, 12 angstrom cutoff",
    "zero-shipped": "zero damping, each code's default cutoffs",
    "bj-shipped": "BJ damping, each code's default cutoffs",
}


def devices():
    found = {}
    for name in implementations.REGISTRY:
        found[name] = implementations.module(name).INFO["device"].upper()
    return found


def legend(kind, drawn, emphasis):
    devices = []
    for point in drawn:
        devices.append(point["device"])
    entries = []
    if "GPU" in devices:
        entry = {
            "shape": "circle",
            "label": "GPU code",
        }
        entries.append(entry)
    if "CPU" in devices:
        entry = {
            "shape": "square",
            "label": "CPU code",
        }
        entries.append(entry)
    shown = []
    for point in drawn:
        if point["emphasised"] and point["method"] not in shown:
            shown.append(point["method"])
    if shown:
        entry = {
            "shape": "circle" if "GPU" in devices else "square",
            "colour": dotplot.BRICK,
            "label": ", ".join(shown),
        }
        entries.append(entry)
    if kind == "speed":
        entry = {
            "shape": "front",
            "colour": dotplot.DENG_BLUE,
            "label": "Pareto front: best trade-off (no code both faster and closer)",
        }
        entries.append(entry)
    else:
        entry = {
            "shape": "square" if "CPU" in devices and "GPU" not in devices else "circle",
            "hollow": True,
            "label": "stopped before the largest size",
        }
        entries.append(entry)
    return entries


def png(svg, path, dpi):
    try:
        import cairosvg
        from PIL import Image
    except ImportError as missing:
        raise SystemExit(f"d3bench figures --png needs cairosvg and Pillow ({missing.name} is missing): pip install cairosvg pillow")
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(path), scale=dpi / PNG_FORMAT_DPI)
    image = Image.open(path)
    image.load()
    image.save(path, dpi=(dpi, dpi))


def stop_text(row):
    if not row["stopped_by"]:
        return ""
    return f'{row["stopped_by"]} at {row["stopped_at_atoms"]:,}'


def points(rows, kind, emphasis):
    drawn = []
    missing = []
    for row in rows:
        if row["stopped_by"] == "refused":
            continue
        if kind == "memory-gpu" and row["device"] != "GPU":
            continue
        if kind == "memory-cpu" and row["device"] != "CPU":
            continue
        point = {
            "method": row["method"],
            "device": row["device"],
            "label": row["method"],
            "emphasised": row["method"] in emphasis,
            "hollow": kind != "speed" and bool(row["stopped_by"]),
        }
        if kind == "speed":
            if row["seconds_at_reference"] is None or row["force_difference_meV_per_A"] is None:
                missing.append(f'{row["method"]} ({stop_text(row) or "no accuracy case"})')
                continue
            point["x"] = max(row["force_difference_meV_per_A"], FORCE_FLOOR)
            point["y"] = row["seconds_at_reference"]
        else:
            if row["largest_atoms"] is None:
                missing.append(f'{row["method"]} ({stop_text(row)})')
                continue
            point["x"] = row["largest_atoms"]
            point["y"] = {
                "reach": row["atoms_per_second_at_largest"],
                "memory-gpu": row["gpu_memory_GiB_at_largest"],
                "memory-cpu": row["host_memory_GiB_at_largest"],
            }[kind]
            if stop_text(row):
                point["label"] = f'{row["method"]}, {stop_text(row)}'
        drawn.append(point)
    return drawn, missing


def quoted(kind, drawn, front):
    values = {
        "drawn": len(drawn),
    }
    if kind == "speed":
        names = []
        for index in front:
            names.append(drawn[index]["method"])
        fastest = min(drawn, key=lambda point: point["y"])
        values["front"] = names
        values["fastest"] = fastest["method"]
        values["fastest_s"] = fastest["y"]
    elif kind == "reach":
        complete = []
        for point in drawn:
            if not point["hollow"]:
                complete.append(point["method"])
        top = max(drawn, key=lambda point: point["y"])
        values["complete"] = complete
        values["top"] = top["method"]
        values["top_atoms_per_s"] = top["y"]
        values["top_atoms"] = top["x"]
    else:
        lightest = min(drawn, key=lambda point: point["y"] / point["x"])
        values["lightest"] = lightest["method"]
        values["lightest_GiB"] = lightest["y"]
        values["lightest_atoms"] = lightest["x"]
    return values


def write(results, presets=("zero-vasp", "bj-short"), emphasis=(), png_dpi=None):
    """png_dpi: also write each figure as PNG at this resolution, the SVG's 96 px per inch scaled up, with the dpi recorded in the file."""
    results = Path(results)
    scaling = pd.read_csv(results / "scaling.csv")
    accuracy = pd.read_csv(results / "accuracy.csv")
    out = results / "figures"
    out.mkdir(exist_ok=True)
    known = devices()
    report = {}
    for preset in presets:
        rows = summary.methods(scaling, accuracy, preset, known)
        pd.DataFrame(rows).to_csv(out / f"methods_{preset}.csv", index=False)
        report[preset] = {}
        for kind in KINDS:
            drawn, missing = points(rows, kind, emphasis)
            front = []
            if kind == "speed":
                pairs = []
                for point in drawn:
                    pairs.append((point["x"], point["y"]))
                front = summary.pareto_front(pairs)
                for index in front:
                    drawn[index]["colour"] = dotplot.DENG_BLUE
            x_name, y_name = AXES[kind]
            title = f"{TITLES[kind]}: {PRESET_NAMES.get(preset, preset)}"
            svg = dotplot.draw(drawn, x_name, y_name, legend(kind, drawn, emphasis), front, title=title)
            (out / f"{kind}_{preset}.svg").write_text(svg)
            if png_dpi:
                png(svg, out / f"{kind}_{preset}.png", png_dpi)
            values = quoted(kind, drawn, front)
            values["not_drawn"] = missing
            report[preset][kind] = values
    (out / "summary.json").write_text(json.dumps(report, indent=1))
    return report

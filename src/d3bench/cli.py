"""d3bench command line.

    d3bench list                         every implementation, what it supports, and whether this machine can run it
    d3bench run SUITE --out DIR          run the accuracy, vasp or scaling suite (resumes: finished cases are kept)
    d3bench convergence --out DIR        truncation error of the pair sum against the Ewald sum (simple-dftd3) on the empty ALF cell
    d3bench report DIR                   accuracy.csv, scaling.csv and figures from a results folder
    d3bench figures DIR                  one dot per method: speed, reach, GPU and host memory as SVG, a table per preset and summary.json
"""
import argparse
import json

from . import config as configuration
from . import figures, implementations, report, suite
from .settings import PRESETS


def command_list(arguments):
    config = configuration.load()
    rows = []
    for name in implementations.REGISTRY:
        info = implementations.module(name).INFO
        block = configuration.options(config, implementations.config_key(name))
        row = {
            "implementation": name,
            "device": info["device"],
            "dampings": "/".join(info["dampings"]),
            "language": info["language"],
            "license": info["license"],
            "config_block": implementations.config_key(name),
            "config_keys_set": sorted(block),
        }
        rows.append(row)
    print(json.dumps(rows, indent=1))
    print(f"config: {configuration.config_path()}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="d3bench", description="Independent benchmark of DFT-D3 implementations.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    runner = commands.add_parser("run")
    runner.add_argument("suite", choices=("accuracy", "vasp", "derivatives", "scaling", "threads"))
    runner.add_argument("--out", required=True)
    runner.add_argument("--implementations", default=",".join(implementations.REGISTRY))
    runner.add_argument("--presets", default=",".join(PRESETS))
    runner.add_argument("--repeats", type=int, default=3)
    runner.add_argument("--timeout", type=float, default=900.0)
    runner.add_argument("--largest", type=int, default=10)
    runner.add_argument("--threads", type=int, default=None)
    converger = commands.add_parser("convergence")
    converger.add_argument("--out", required=True)
    reporter = commands.add_parser("report")
    reporter.add_argument("out")
    drawer = commands.add_parser("figures")
    drawer.add_argument("results")
    drawer.add_argument("--presets", default="zero-vasp,bj-short")
    drawer.add_argument("--emphasis", default="", help="comma-separated implementations drawn in brick red")
    drawer.add_argument("--png", type=int, default=None, metavar="DPI", help="also write PNGs at this resolution (needs cairosvg and Pillow)")
    arguments = parser.parse_args(argv)
    if arguments.command == "list":
        command_list(arguments)
    elif arguments.command == "run":
        suite.run(arguments.out, arguments.suite, arguments.implementations.split(","), arguments.presets.split(","), arguments.repeats, arguments.timeout, arguments.largest, arguments.threads)
    elif arguments.command == "convergence":
        import pandas as pd
        from pathlib import Path
        from . import convergence, structures
        Path(arguments.out).mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame(convergence.table(structures.base("alf")))
        table.to_csv(Path(arguments.out) / "convergence.csv", index=False)
        print(table.to_string())
    elif arguments.command == "figures":
        emphasis = []
        if arguments.emphasis:
            emphasis = arguments.emphasis.split(",")
        drawn = figures.write(arguments.results, arguments.presets.split(","), emphasis, arguments.png)
        print(json.dumps(drawn, indent=1))
    else:
        accuracy, scaling = report.write(arguments.out)
        print(f"accuracy rows {len(accuracy)}, scaling rows {len(scaling)}")


if __name__ == "__main__":
    main()

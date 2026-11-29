"""Builds the cases of a suite and runs each one in its own worker process under the monitor. Suites: "accuracy" (every implementation, every preset it can honour, the five ALF structures), "vasp" (the zero-damping presets on the 50 VASP single points, against VASP's own D3 energy), "derivatives" (finite-difference check of forces and stress on the rattled and strained ALF cells) and "scaling" (the matched presets, ALF supercells growing until an implementation fails, runs out of memory or exceeds the time limit). Every case leaves <out>/cases/<implementation>__<preset>__<structure>.json (timings, resources, status) and, when it ran, a .values.npz with energy, forces and stress. A case already on disk is not run again, so an interrupted suite resumes."""
import json
import os
from pathlib import Path

from ase.io import write

from . import config as configuration
from . import implementations, monitor, structures
from .settings import PRESETS

SCALING_PRESETS = ("zero-vasp", "bj-vasp", "zero-short", "bj-short")
VASP_PRESETS = ("zero-vasp", "zero-shipped", "bj-vasp", "bj-shipped", "bj-short")
DERIVATIVE_PRESETS = ("zero-vasp", "bj-vasp", "bj-short")
DERIVATIVE_STRUCTURES = ("alf-rattled", "alf-strained")
THREAD_STRUCTURE = 4


def case_name(implementation, preset, structure):
    return f"{implementation}__{preset}__{structure}"


def default_threads():
    return len(os.sched_getaffinity(0))


def run(out, suite, names, presets, repeats=3, timeout=900.0, largest=10, threads=None, log=print):
    out = Path(out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    (out / "structures").mkdir(exist_ok=True)
    config = configuration.load()
    threads = threads or default_threads()
    (out / "hardware.json").write_text(json.dumps(monitor.hardware(), indent=1))
    if suite == "accuracy":
        structure_set = structures.accuracy_set()
    elif suite == "derivatives":
        structure_set = {}
        for name, atoms in structures.accuracy_set().items():
            if name in DERIVATIVE_STRUCTURES:
                structure_set[name] = atoms
        presets = [preset for preset in presets if preset in DERIVATIVE_PRESETS]
    elif suite == "threads":
        run_threads(out, names, presets, config, threads, timeout, log)
        return
    elif suite == "vasp":
        structure_set = structures.vasp_set()
        presets = [preset for preset in presets if preset in VASP_PRESETS]
    else:
        structure_set = structures.scaling_set(largest)
        presets = [preset for preset in presets if preset in SCALING_PRESETS]
    for name, atoms in structure_set.items():
        path = out / "structures" / f"{name}.extxyz"
        if not path.exists():
            write(path, atoms, format="extxyz")
    if suite == "vasp":
        run_batched(out, structure_set, names, presets, config, threads, timeout, log)
        return
    for implementation in names:
        block = configuration.options(config, implementations.config_key(implementation))
        environment = dict(block.pop("environment", {}))
        environment["OMP_NUM_THREADS"] = str(threads)
        for preset in presets:
            settings = PRESETS[preset]
            reason = implementations.refusal(implementation, settings)
            for structure, atoms in structure_set.items():
                stem = case_name(implementation, preset, structure)
                if suite == "derivatives":
                    stem = "derivatives-" + stem
                case_path = out / "cases" / f"{stem}.json"
                if case_path.exists():
                    previous = json.loads(case_path.read_text())
                    if suite == "scaling" and previous["status"] != "ok":
                        break
                    continue
                record = {
                    "implementation": implementation,
                    "preset": preset,
                    "settings": settings.as_dict(),
                    "structure": structure,
                    "atoms": len(atoms),
                    "suite": suite,
                    "threads": threads,
                    "vasp_edisp_eV": atoms.info.get("vasp_edisp_eV"),
                }
                if reason:
                    record["status"] = "refused"
                    record["reason"] = reason
                    case_path.write_text(json.dumps(record, indent=1))
                    break
                options = implementations.fixed_options(implementation)
                options.update(block)
                options["symbols"] = sorted(set(atoms.get_chemical_symbols()))
                job = {
                    "implementation": implementation,
                    "options": options,
                    "settings": settings.as_dict(),
                    "structure": str(out / "structures" / f"{structure}.extxyz"),
                    "repeats": repeats,
                    "displacement": 0.01,
                    "seed": 0,
                }
                job_path = out / "cases" / f"{stem}.job.json"
                job_path.write_text(json.dumps(job, indent=1))
                module = "d3bench.derivatives" if suite == "derivatives" else "d3bench.worker"
                resources = monitor.run(job_path, environment, timeout, module=module)
                result_path = out / "cases" / f"{stem}.job.{'derivatives' if suite == 'derivatives' else 'result'}.json"
                worker = json.loads(result_path.read_text()) if result_path.exists() else {}
                record.update(resources)
                record.update(worker)
                if resources["timed_out"]:
                    record["status"] = "timed out"
                elif worker.get("ok"):
                    record["status"] = "ok"
                elif worker.get("out_of_memory") or "out of memory" in resources["output_tail"].lower():
                    record["status"] = "out of memory"
                else:
                    record["status"] = "failed"
                case_path.write_text(json.dumps(record, indent=1))
                log(f"{stem}: {record['status']} {record.get('call_seconds', '')}")
                if suite == "scaling" and record["status"] != "ok":
                    break


def run_batched(out, structure_set, names, presets, config, threads, timeout, log):
    """The VASP set: one worker per implementation and preset evaluates every structure; each structure still gets its own case record."""
    for implementation in names:
        block = configuration.options(config, implementations.config_key(implementation))
        environment = dict(block.pop("environment", {}))
        environment["OMP_NUM_THREADS"] = str(threads)
        for preset in presets:
            settings = PRESETS[preset]
            reference = structures.vasp_set(settings.damping)
            reason = implementations.refusal(implementation, settings)
            group = f"{implementation}__{preset}__vasp-set"
            pending = {}
            for structure, atoms in structure_set.items():
                stem = case_name(implementation, preset, structure)
                if not (out / "cases" / f"{stem}.json").exists():
                    pending[structure] = atoms
            if not pending:
                continue
            records = {}
            for structure, atoms in pending.items():
                record = {
                    "implementation": implementation,
                    "preset": preset,
                    "settings": settings.as_dict(),
                    "structure": structure,
                    "atoms": len(atoms),
                    "suite": "vasp",
                    "threads": threads,
                    "vasp_edisp_eV": reference[structure].info.get("vasp_edisp_eV"),
                    "vasp_ivdw": int(reference[structure].info.get("vasp_ivdw")),
                }
                records[structure] = record
            if reason:
                for structure, record in records.items():
                    record["status"] = "refused"
                    record["reason"] = reason
                    (out / "cases" / f"{case_name(implementation, preset, structure)}.json").write_text(json.dumps(record, indent=1))
                continue
            options = implementations.fixed_options(implementation)
            options.update(block)
            symbols = set()
            for atoms in pending.values():
                symbols |= set(atoms.get_chemical_symbols())
            options["symbols"] = sorted(symbols)
            paths = {}
            for structure in pending:
                paths[case_name(implementation, preset, structure) + ".job"] = str(out / "structures" / f"{structure}.extxyz")
            job = {
                "implementation": implementation,
                "options": options,
                "settings": settings.as_dict(),
                "structures": paths,
            }
            job_path = out / "cases" / f"{group}.job.json"
            job_path.write_text(json.dumps(job, indent=1))
            resources = monitor.run(job_path, environment, timeout, module="d3bench.batch_worker")
            result_path = out / "cases" / f"{group}.job.result.json"
            worker = json.loads(result_path.read_text()) if result_path.exists() else {}
            for structure, record in records.items():
                key = case_name(implementation, preset, structure) + ".job"
                record["batch"] = group
                if key in worker.get("structures", {}):
                    record["status"] = "ok"
                    record["call_seconds"] = [worker["structures"][key]]
                elif resources["timed_out"]:
                    record["status"] = "timed out"
                else:
                    record["status"] = "failed"
                    record["error"] = worker.get("error", resources["output_tail"][-500:])
                (out / "cases" / f"{case_name(implementation, preset, structure)}.json").write_text(json.dumps(record, indent=1))
            log(f"{group}: {sum(1 for r in records.values() if r['status'] == 'ok')} of {len(records)} ok")


def thread_counts(largest):
    counts = []
    count = 1
    while count < largest:
        counts.append(count)
        count *= 2
    counts.append(largest)
    return counts


def run_threads(out, names, presets, config, threads, timeout, log):
    """OpenMP strong scaling: one ALF supercell (4 x 4 x 4, 6,656 atoms), the same case at 1, 2, 4, ... threads up to every core the job holds."""
    n = THREAD_STRUCTURE
    structure = f"alf-{n}x{n}x{n}"
    atoms = structures.base("alf").repeat((n, n, n))
    path = out / "structures" / f"{structure}.extxyz"
    if not path.exists():
        write(path, atoms, format="extxyz")
    for implementation in names:
        block = configuration.options(config, implementations.config_key(implementation))
        environment = dict(block.pop("environment", {}))
        for preset in presets:
            settings = PRESETS[preset]
            if implementations.refusal(implementation, settings):
                continue
            for count in thread_counts(threads):
                stem = f"threads-{case_name(implementation, preset, structure)}-t{count}"
                case_path = out / "cases" / f"{stem}.json"
                if case_path.exists():
                    continue
                options = implementations.fixed_options(implementation)
                options.update(block)
                options["symbols"] = sorted(set(atoms.get_chemical_symbols()))
                job = {
                    "implementation": implementation,
                    "options": options,
                    "settings": settings.as_dict(),
                    "structure": str(path),
                    "repeats": 3,
                    "displacement": 0.01,
                    "seed": 0,
                }
                job_path = out / "cases" / f"{stem}.job.json"
                job_path.write_text(json.dumps(job, indent=1))
                environment["OMP_NUM_THREADS"] = str(count)
                resources = monitor.run(job_path, environment, timeout)
                result_path = out / "cases" / f"{stem}.job.result.json"
                worker = json.loads(result_path.read_text()) if result_path.exists() else {}
                record = {
                    "implementation": implementation,
                    "preset": preset,
                    "settings": settings.as_dict(),
                    "structure": f"{structure}-t{count}",
                    "atoms": len(atoms),
                    "suite": "threads",
                    "threads": count,
                }
                record.update(resources)
                record.update(worker)
                record["status"] = "ok" if worker.get("ok") else ("timed out" if resources["timed_out"] else "failed")
                case_path.write_text(json.dumps(record, indent=1))
                log(f"{stem}: {record['status']} {record.get('call_seconds', '')}")

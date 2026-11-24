"""Where the compiled implementations and their environments live on this machine. The package ships none of these locations: they are read at run time from $D3BENCH_CONFIG, else ./d3bench.json, else ~/.config/d3bench/config.json. The file maps an implementation name to its options (paths of executables, libraries, model files) and to an optional "environment" of variables set only in that implementation's worker process, e.g. a PYTHONPATH for a package that needs a different e3nn than the rest. d3bench.example.json in the repository shows every key.
"""
import json
import os
from pathlib import Path


class ConfigMissing(Exception):
    pass


def config_path():
    candidates = []
    if os.environ.get("D3BENCH_CONFIG"):
        candidates.append(Path(os.environ["D3BENCH_CONFIG"]))
    candidates.append(Path.cwd() / "d3bench.json")
    candidates.append(Path.home() / ".config" / "d3bench" / "config.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load():
    path = config_path()
    if path is None:
        return {}
    return json.loads(path.read_text())


def options(config, implementation):
    return dict(config.get(implementation, {}))


def required(options_, key, implementation):
    value = options_.get(key)
    if not value:
        raise ConfigMissing(f'{implementation} needs "{key}" in its block of the d3bench config ({config_path() or "no config file found"}); see d3bench.example.json and external/build_*.sh')
    return value

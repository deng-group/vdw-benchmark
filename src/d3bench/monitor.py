"""Runs one worker process and samples, every 20 ms, what it uses: resident host memory of the worker and its child processes, CPU time (user + system, summed over the process tree), the GPU memory NVML attributes to those processes, the device's used memory above its level before launch, and GPU utilisation. A worker that outlives the time limit is killed and the case recorded as timed out."""
import os
import socket
import subprocess
import sys
import time

import psutil
from pathlib import Path

SAMPLE_SECONDS = 0.02


def hardware(gpu_index=0):
    model = ""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            model = line.split(":", 1)[1].strip()
            break
    record = {
        "host": socket.gethostname(),
        "cpu_model": model,
        "cpus_available": len(os.sched_getaffinity(0)),
        "gpu": "",
    }
    pynvml, handle = nvml_handle(gpu_index)
    if handle is not None:
        name = pynvml.nvmlDeviceGetName(handle)
        record["gpu"] = name.decode() if isinstance(name, bytes) else name
        record["gpu_driver"] = pynvml.nvmlSystemGetDriverVersion()
    return record


def nvml_handle(index):
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)
    except Exception:
        return None, None


def gpu_sample(pynvml, handle, pids):
    if handle is None:
        return 0, 0, 0
    used = pynvml.nvmlDeviceGetMemoryInfo(handle).used
    utilisation = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
    attributed = 0
    try:
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if process.pid in pids and process.usedGpuMemory:
                attributed += process.usedGpuMemory
    except Exception:
        attributed = 0
    return used, utilisation, attributed


def run(job_path, environment, timeout, gpu_index=0, module="d3bench.worker"):
    pynvml, handle = nvml_handle(gpu_index)
    baseline = gpu_sample(pynvml, handle, set())[0]
    env = dict(os.environ)
    env.update(environment)
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([package_root] + [part for part in env.get("PYTHONPATH", "").split(os.pathsep) if part])
    started = time.perf_counter()
    process = subprocess.Popen([sys.executable, "-m", module, str(job_path)], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    root = psutil.Process(process.pid)
    cpu_seconds = {}
    peak_rss = 0
    peak_device = 0
    peak_attributed = 0
    utilisation = []
    timed_out = False
    while process.poll() is None:
        try:
            tree = [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            break
        rss = 0
        pids = set()
        for member in tree:
            try:
                rss += member.memory_info().rss
                times = member.cpu_times()
                cpu_seconds[member.pid] = times.user + times.system
                pids.add(member.pid)
            except psutil.NoSuchProcess:
                pass
        used, busy, attributed = gpu_sample(pynvml, handle, pids)
        peak_rss = max(peak_rss, rss)
        peak_device = max(peak_device, used - baseline)
        peak_attributed = max(peak_attributed, attributed)
        utilisation.append(busy)
        if time.perf_counter() - started > timeout:
            timed_out = True
            for member in tree:
                try:
                    member.kill()
                except psutil.NoSuchProcess:
                    pass
            break
        time.sleep(SAMPLE_SECONDS)
    output = process.communicate()[0].decode(errors="ignore")
    wall = time.perf_counter() - started
    record = {
        "wall_seconds": wall,
        "returncode": process.returncode,
        "timed_out": timed_out,
        "peak_host_memory_GiB": peak_rss / 2 ** 30,
        "peak_gpu_memory_attributed_GiB": peak_attributed / 2 ** 30,
        "peak_gpu_memory_device_GiB": peak_device / 2 ** 30,
        "mean_gpu_utilisation_percent": sum(utilisation) / len(utilisation) if utilisation else 0.0,
        "cpu_seconds": sum(cpu_seconds.values()),
        "mean_busy_cores": sum(cpu_seconds.values()) / wall if wall > 0 else 0.0,
        "output_tail": output[-3000:],
    }
    return record

import pandas as pd

from d3bench import summary


def test_pareto_front_keeps_points_no_other_beats():
    points = [(1.0, 5.0), (2.0, 1.0), (3.0, 2.0), (0.5, 9.0)]
    front = summary.pareto_front(points)
    assert front == [3, 0, 1]


def test_methods_reports_reach_and_first_stop():
    rows = []
    for atoms, status, seconds in ((104, "ok", 0.01), (6656, "ok", 0.4), (22464, "ok", 2.0), (35672, "out of memory", None)):
        row = {
            "implementation": "code",
            "preset": "zero-vasp",
            "atoms": atoms,
            "status": status,
            "median_call_seconds": seconds,
            "first_call_seconds": seconds,
            "peak_gpu_memory_attributed_GiB": 1.0,
            "peak_host_memory_GiB": 0.5,
            "mean_busy_cores": 1.0,
        }
        rows.append(row)
    accuracy_row = {
        "implementation": "code",
        "preset": "zero-vasp",
        "status": "ok",
        summary.FORCE_COLUMN: 0.002,
    }
    result = summary.methods(pd.DataFrame(rows), pd.DataFrame([accuracy_row]), "zero-vasp", {"code": "GPU"})
    assert len(result) == 1
    assert result[0]["largest_atoms"] == 22464
    assert result[0]["seconds_at_reference"] == 0.4
    assert result[0]["stopped_by"] == "out of memory"
    assert result[0]["stopped_at_atoms"] == 35672
    assert result[0]["force_difference_meV_per_A"] == 0.002

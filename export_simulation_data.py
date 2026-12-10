"""Export the in-memory draws used by the two archived Python generators as CSV.

Run after extracting this package: python export_simulation_data.py
The archived input and result files are kept in section5/ and section6/.
"""

import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "simulation_data"


def write_draws(filename, columns, values, formats):
    # Seventeen significant digits round-trip IEEE binary64 values.
    path = OUT / filename
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=5, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="ascii", newline="") as output:
                np.savetxt(output, values, fmt=formats, delimiter=",",
                           header=",".join(columns), comments="")
    print(f"{path.name}: {len(values):,} rows")


def inventory_draws():
    results = json.loads((ROOT / "section5/results/results.json").read_text())
    spec = results["inventory"]
    # The first stream made the illustrative series already included in section5/data.
    # The second made the 2,000 independent histories used in manuscript Table 4.
    stream = np.random.SeedSequence(spec["seed"]).spawn(2)[1]
    rng = np.random.default_rng(stream)
    with (ROOT / "section5/data/demand_series.csv").open(newline="") as source:
        mean = np.array([float(row["generating_mean"]) for row in csv.DictReader(source)])
    n = spec["replications"]
    noise = rng.normal(0, spec["demand_model"]["noise_sd"], (n, len(mean)))
    demand = mean[None, :] + noise
    columns = ["history_id"] + [f"day_{day:03}" for day in range(1, len(mean) + 1)]
    write_draws("inventory_histories.csv.gz", columns,
                np.column_stack((np.arange(1, n + 1), demand)), ["%d"] + ["%.17g"] * len(mean))


def prediction_draws(rng, n):
    # Same four calls, in the same order, as section6/reproduce_cases.py, case2().
    x0, x1 = rng.normal(-0.5, 1, n), rng.normal(0.5, 1, n)
    l0, l1 = rng.normal(0, 0.25, n), rng.normal(1, 0.25, n)
    rows = np.column_stack((np.arange(1, 2 * n + 1), np.repeat([0, 1], n),
                            np.r_[x0, x1], np.r_[l0, l1]))
    write_draws("prediction_subjects.csv.gz", ["subject_id", "outcome", "X", "L"],
                rows, ["%d", "%d", "%.17g", "%.17g"])


def search_draws(rng, n, m, effect):
    # The positive control is a separate sample for one prespecified nonzero
    # candidate. It was drawn after the global-null and confirmation statistics.
    z = rng.standard_normal((n, m))
    confirmation = rng.standard_normal(n)
    positive = rng.normal(effect, 1, n)
    columns = (["replication"] + [f"z_{j:03}" for j in range(1, m + 1)]
               + ["confirmation_z", "positive_control_z"])
    rows = np.column_stack((np.arange(1, n + 1), z, confirmation, positive))
    write_draws("search_statistics.csv.gz", columns, rows, ["%d"] + ["%.17g"] * (m + 2))


def main():
    OUT.mkdir(exist_ok=True)
    inventory_draws()
    results = json.loads((ROOT / "section6/results/results.json").read_text())
    pred_stream, search_stream = np.random.SeedSequence(results["seed"]).spawn(2)
    prediction_draws(np.random.default_rng(pred_stream), results["case2"][0]["subjects_per_class"])
    search = results["case3"][0]
    search_draws(np.random.default_rng(search_stream), search["replications"], search["m"],
                 results["case3_positive_control"]["effect_in_standard_error_units"])


if __name__ == "__main__":
    main()

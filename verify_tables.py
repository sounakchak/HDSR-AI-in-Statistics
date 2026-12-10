"""Recompute the six worked-example tables from the distributed data files."""

import csv
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm

from section6.reproduce_cases import auc_and_se


ROOT = Path(__file__).resolve().parent
S5, S6, RAW = ROOT / "section5", ROOT / "section6", ROOT / "simulation_data"


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def office_and_reminders(saved):
    rows = csv_rows(S5 / "data/service_counts.csv")
    grid = np.loadtxt(S5 / "results/service_standardization.csv", delimiter=",", skiprows=1)
    weights = grid[:, 0]
    for col, office in enumerate(["A", "B"], start=1):
        cells = {r["case_type"]: (int(r["completed"]), int(r["eligible"]))
                 for r in rows if r["office"] == office}
        completed, eligible = np.array([cells["standard"], cells["complex"]]).T
        standard, complex_rate = completed / eligible
        observed = completed.sum() / eligible.sum()
        equal_mix = (standard + complex_rate) / 2
        expected = saved["service"][office]
        assert_allclose([observed, equal_mix], [expected["observed_rate"], expected["equal_mix_rate"]])
        assert_allclose(weights * standard + (1 - weights) * complex_rate, grid[:, col])
        print(f"Table 2 | Office {office}: observed {observed:.0%}, equal mix {equal_mix:.0%}")
    assert_allclose(grid[:, 2] - grid[:, 1], grid[:, 3])

    arms = {r["assigned_group"]: r for r in csv_rows(S5 / "data/reminder_counts.csv")}
    n = np.array([int(arms[k]["assigned"]) for k in ["reminder", "usual_practice"]])
    p = np.array([int(arms[k]["attended"]) for k in ["reminder", "usual_practice"]]) / n
    diff = p[0] - p[1]
    se = np.sqrt(np.sum(p * (1 - p) / n))
    interval = diff + np.array([-1, 1]) * norm.ppf(0.975) * se
    assert_allclose(diff, saved["reminder"]["risk_difference"])
    assert_allclose(interval, saved["reminder"]["normal_95_ci"])
    print(f"Table 3 | Reminder effect {diff:.4f}, 95% interval [{interval[0]:.4f}, {interval[1]:.4f}]")


def inventory(spec):
    values = np.loadtxt(RAW / "inventory_histories.csv.gz", delimiter=",", skiprows=1)
    y = values[:, 1:]
    n_train = spec["train_days"]
    day = np.arange(1, y.shape[1] + 1)
    weekday = (day - 1) % 7
    design = np.column_stack([np.ones(len(day)), (day - 56.5) / 100, np.eye(7)[weekday, 1:]])
    x, future = design[:n_train], design[n_train:]
    train, test = y[:, :n_train], y[:, n_train:]
    beta = np.linalg.lstsq(x, train.T, rcond=None)[0]
    fit = (future @ beta).T
    residuals = train - (x @ beta).T
    sigma = np.sqrt((residuals**2).sum(axis=1) / (n_train - x.shape[1]))
    orders = [train.mean(axis=1, keepdims=True), fit,
              fit + norm.ppf(spec["target_quantile"]) * sigma[:, None]]
    replication_file = np.loadtxt(S5 / "results/inventory_replications.csv", delimiter=",", skiprows=1)
    assert_allclose(values[:, 0], replication_file[:, 0])
    losses = []
    for col, (order, expected) in enumerate(zip(orders, spec["loss_table"], strict=True), start=1):
        delta = order - test
        loss = (spec["overage_cost"] * np.maximum(delta, 0)
                + spec["underage_cost"] * np.maximum(-delta, 0)).mean(axis=1)
        se = loss.std(ddof=1) / np.sqrt(len(loss))
        assert_allclose(loss, replication_file[:, col], rtol=1e-11, atol=1e-11)
        assert_allclose([loss.mean(), se], [expected["mean_daily_loss"], expected["monte_carlo_se"]])
        print(f"Table 4 | {expected['policy']}: {loss.mean():.3f} (MC SE {se:.3f})")
        losses.append(loss)
    paired = losses[1] - losses[2]
    assert_allclose([paired.mean(), paired.std(ddof=1) / np.sqrt(len(paired))],
                    [spec["paired_loss_reduction_mean"], spec["paired_loss_reduction_mcse"]])


def composition():
    rows = csv_rows(S6 / "results/case1_compositions.csv")
    absolute = np.array([[float(row[k]) for k in ["A", "B", "C"]] for row in rows])
    totals = absolute.sum(axis=1)
    p = absolute / totals[:, None]
    assert_allclose(totals, [float(row["total"]) for row in rows])
    assert_allclose(p, [[float(row[k]) for k in ["pA", "pB", "pC"]] for row in rows])
    fold = absolute[:, 0] / absolute[0, 0]
    assert_allclose(fold, [float(row["A_fold_change"]) for row in rows])
    assert_allclose(np.log(p[:, 0]) - np.log(p).mean(axis=1), [float(row["clr_A"]) for row in rows])
    print(f"Table 5 | Absolute A fold changes in the comparison worlds: {fold[1:].tolist()}")


def prediction():
    values = np.loadtxt(RAW / "prediction_subjects.csv.gz", delimiter=",", skiprows=1)
    _, y, x, late = values.T
    rows = csv_rows(S6 / "results/case2_prediction.csv")
    for score, row in zip((x, late, x + 16 * (late - 0.5)), rows, strict=True):
        auc, se = auc_and_se(score[y == 0], score[y == 1])
        assert_allclose([auc, se], [float(row["simulated_auc"]), float(row["monte_carlo_se"])],
                        rtol=1e-12, atol=1e-14)
        print(f"Table 6 | {row['score']}: simulated AUC {auc:.5f} (SE {se:.5f})")


def search(saved):
    values = np.loadtxt(RAW / "search_statistics.csv.gz", delimiter=",", skiprows=1)
    z = values[:, 1:-2]
    confirmation, positive = values[:, -2:].T
    n, m = z.shape
    alpha = 0.05
    critical = norm.isf(alpha / 2)
    adjusted = norm.isf(alpha / (2 * m))
    maximum = np.abs(z).max(axis=1)
    flags = (np.abs(z[:, 0]) > critical, maximum > critical, maximum > adjusted,
             np.abs(confirmation) > critical)
    exact = (alpha, 1 - (1 - alpha)**m, 1 - (1 - alpha / m)**m, alpha)
    for rejected, prob, row in zip(flags, exact, saved["case3"], strict=True):
        se = np.sqrt(prob * (1 - prob) / n)
        assert_allclose([prob, rejected.mean(), se], [row["exact_null_false_claim_probability"],
                        row["simulated_probability"], row["monte_carlo_se"]])
        print(f"Table 7 | {row['method']}: simulated {rejected.mean():.5f} (MC SE {se:.5f})")
    power = np.mean(np.abs(positive) > adjusted)
    assert_allclose(power, saved["case3_positive_control"]["simulated_bonferroni_power"])
    print(f"Section 6.3 | Positive-control power: {power:.5f}")


if __name__ == "__main__":
    five = json.loads((S5 / "results/results.json").read_text())
    six = json.loads((S6 / "results/results.json").read_text())
    office_and_reminders(five)
    inventory(five["inventory"])
    composition()
    prediction()
    search(six)
    print("All six tables verified from the distributed data.")

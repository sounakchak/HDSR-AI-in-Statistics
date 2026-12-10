# HDSR Sections 5 and 6 — code and data for the six worked examples

The two original Python scripts reproduce manuscript Tables 2–7. The bundled data include the constructed counts, microbial profiles, inventory demand histories, synthetic prediction records, and test statistics. The three larger datasets are distributed as compressed CSVs and can be read directly in Python or R.

## Run

Extract the ZIP and open a terminal in the folder containing this README. Both original scripts use the same dependencies.

```bash
python -m pip install -r section5/requirements.txt
python verify_tables.py
```

The verification command **reads the supplied data** and compares its calculations with the original numerical outputs. To **rerun the original simulations** and write the tables again, use:

```bash
python section5/reproduce_cases.py
python section6/reproduce_cases.py --out section6/results
```

The three compressed CSVs are ready to use. To generate fresh copies of those same files with the original seeds, run `python export_simulation_data.py`.

## Where to find each example

| Manuscript example | Data files | Reported result reproduced |
| --- | --- | --- |
| §5.2, Table 2. Office completion | `section5/data/service_counts.csv` contains completed and eligible applications by office and intake case type. `section5/results/service_standardization.csv` gives 101 common workloads. | Observed rates of 74% and 36% become 50% and 60% at an equal case mix. |
| §5.3, Table 3. Randomized reminders | `section5/data/reminder_counts.csv` gives assignment and attendance counts for both arms. | 260/400 versus 220/400. The estimated assignment effect is 0.10, with a 95% interval of [0.0325, 0.1675]. |
| §5.4, Table 4. Inventory | `section5/data/demand_series.csv` is one illustrative history. Its training data, future calendar and held-out observations are separate files in the same folder. `simulation_data/inventory_histories.csv.gz` contains the 2,000 histories used for the table. | Mean daily losses of 32.822, 12.601 and 8.914. `section5/results/inventory_replications.csv` contains all three policy losses for each history. |
| §6.1, Table 5. Microbial abundance | `section6/results/case1_compositions.csv` contains the four constructed absolute profiles, their totals, proportions and log-ratios. | A's share halves in each comparison. Its absolute fold changes are 0.5, 1 and 2. |
| §6.2, Table 6. Prediction timing | `simulation_data/prediction_subjects.csv.gz` contains the 100,000 synthetic subjects. `section6/results/case2_prediction.csv` contains the population and simulated AUCs with standard errors. | The simulated AUCs for the baseline, post-outcome and combined scores are 0.75876, 0.99761 and 0.99818. |
| §6.3, Table 7. Selection and confirmation | `simulation_data/search_statistics.csv.gz` contains all 50,000 simulated experiments. `section6/results/case3_search.csv` summarizes the four null procedures. | Simulated false-claim rates of 0.04852, 0.99476, 0.04790 and 0.05030. The separate positive-control power is 0.93468. |

## Reading the compressed CSVs

- **Inventory.** Each row is one history. Columns `day_001` through `day_168` contain demand in kilograms. Days 1–112 are training data and days 113–168 are held out. All three policies face the same demand within a history. The single illustrative series in the original archive comes from a separate random stream.
- **Prediction.** Each row contains a synthetic subject identifier, binary `outcome`, baseline measurement `X`, and post-outcome measurement `L`. There are 50,000 subjects per outcome class. Only `X` was available at the index time. The retrospective combined score is `X + 16 * (L - 0.5)`.
- **Search.** Each row contains one replication identifier and 100 independent global-null statistics (`z_001` through `z_100`). The prespecified test uses `z_001`. The additional column `confirmation_z` is the independent confirmation statistic for the single candidate selected in that replication. The separate draw in `positive_control_z` measures power for one prespecified effect of five standard errors. The simulated inputs here are Gaussian test statistics.

## Provenance and verification

The scripts, dependency files, and archived CSV and JSON files in `section5/` and `section6/` are byte-for-byte copies from the two original reproducibility archives. The originals recorded Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. Section 5 used seed **20261014** and Section 6 used seed **20260930**. Each script created separate random-number streams for its simulations.

The scripts originally retained some draws only in memory. `export_simulation_data.py`, `verify_tables.py` and the three compressed CSVs are additions for this distribution. Every exported observation and test statistic was checked against the arrays from a run of the original scripts. The office and reminder sources are the original aggregate counts.

Both scripts were rerun with Python 3.12.16 and the original NumPy and SciPy versions. Every original output CSV was reproduced byte for byte. The numerical values in both result JSONs matched exactly, and the six tables agreed with the manuscript at its printed precision.

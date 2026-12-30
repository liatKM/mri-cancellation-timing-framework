# Cancellation timing and MRI scheduling: a predictive and prescriptive analytics framework

Code of the paper *A Predictive and Prescriptive Analytics Framework for Cancellation Timing and
Magnetic Resonance Imaging Scheduling*.

The predictive part estimates whether and when an MRI booking will be cancelled. The prescriptive
part is a discrete-event simulation in which scheduling policies use these probabilities to decide
which patients to move to earlier appointments.

## Contents

| Path | Contents |
|---|---|
| `src/01`, `02` | Data preparation, feature engineering, feature selection |
| `src/03` | Stage 1, the probability of a cancellation: algorithm search, calibration |
| `src/04` | Timing models: two-stage models M1 to M3, Cox model M4, Cox model with a final-week effect M4b |
| `src/05` to `07` | Model comparison, calibration, confidence intervals, robustness, feature importance, descriptive figures |
| `src/08`, `09` | Simulation population, policy probabilities, outcome generator, simulation engine |
| `src/10` | All the simulation runs: main results, threshold analysis, sensitivity analyses |
| `src/11`, `12` | Tables and figures of the simulation |
| `cutoff_validation.py` | Models retrained only on the information available at the cut-off date (12 June 2022) |
| `cutoff_simulation.py` | The simulation with those models |
| `framework.py`, `run.py` | Loader and command line |
| `make_synthetic_data.py`, `data/synthetic` | Synthetic dataset and the script that creates it |
| `docs/DATA_DICTIONARY.md` | Fields of the data |
| `docs/PARAMETERS.md` | Configurations, parameters and random seeds |

## Installation

Python 3.8 with the package versions of the paper:

```
python -m venv env
env/bin/pip install -r requirements.txt        (Windows: env\Scripts\pip install -r requirements.txt)
```

## Running

A short check of the whole pipeline on the synthetic data (two runs of every simulation plan):

```
python run.py --data data/synthetic --labels config/labels_synthetic.json --out results_check --steps models,simulation,validation,strict --limit-runs 2
```

The whole analysis:

```
python run.py --data data/synthetic --labels config/labels_synthetic.json --out results
```

With the original records, put `bookings.xlsx` and its labels file in a folder and give their paths
in `--data` and `--labels`. On the original data the whole analysis takes about 40 hours on a
desktop computer, nearly all of it for the simulation runs. Finished simulation runs are saved one
by one, so a run that stopped continues when the same command is given again.

Outputs are written to the folder given in `--out`: the figures and tables, the printed results
(`printed_results.txt`), the simulation runs (`*_runs.csv`) and the tables of the paper
(`Paper_Simulation_Tables.xlsx`).

## Data

The booking records belong to a healthcare provider and cannot be shared publicly. The conditions
for access are given in the Data Availability statement of the paper.

The synthetic dataset has the same fields, types and coding as the original table. It contains no
patient records. The number of bookings, the mix of procedures and all the rates were set
arbitrarily, so it allows the code to be run and checked but does not reproduce the results of
the paper.

## Relation to the paper

This is the code of the final experiments. For publication, the names of facilities, scanners,
health funds and procedures were moved to a labels file, exploratory steps that the paper does not
use were removed, and the notebook was divided into files. The computations did not change.

## License

The code is licensed under the MIT License (`LICENSE`). The synthetic dataset is licensed under
CC BY 4.0 (`data/synthetic/LICENSE.md`).

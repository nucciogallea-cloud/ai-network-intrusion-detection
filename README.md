# AI Network Intrusion Detection

A reproducible machine-learning baseline for binary network intrusion detection using the **UNSW-NB15** dataset.

**Author:** Nunzio Gallea · **GitHub:** [@nucciogallea-cloud](https://github.com/nucciogallea-cloud)

> Status: Initial development. No performance results are claimed until experiments have been run.

## Project goals

- Distinguish normal from attack-associated network flows.
- Evaluate a reproducible Random Forest baseline with a held-out official test set.
- Report precision, recall, F1, confusion matrix, and false-positive rate.
- Extend later to multiclass attack detection and more robust validation.

## Dataset

[UNSW-NB15 — University of New South Wales](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Download the official files `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv` and place them in `data/raw/`. The dataset is **not** included in this repository.

Source citation: Moustafa, N. & Slay, J. (2015), *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m pytest -q
```

The training command writes `reports/metrics.json` and `models/random_forest.joblib`. These generated artifacts are ignored by Git.

## Methodology

- Use the dataset's official train/test partition; **never** fit preprocessing on the test set.
- Drop `id` and `attack_cat` from model inputs: the latter directly identifies the attack type and would leak information about the binary target `label`.
- Impute missing values and one-hot encode categorical predictors *inside* the scikit-learn pipeline.
- Train a Random Forest baseline (not a deep-learning model yet).
- Report class-wise metrics and the false-positive rate, not accuracy alone.

## Limitations

UNSW-NB15 contains historical laboratory-generated network flows. Results on this benchmark do not establish production readiness or generalization to other networks. Further work should include temporal/domain-shift evaluation, rare-class analysis, cost-sensitive thresholds, and comparison with other datasets.

## Roadmap

- [x] Repository structure and baseline training script
- [ ] Download and inspect the official dataset
- [ ] Execute baseline and record metrics
- [ ] Add exploratory data analysis and plots
- [ ] Compare models and tune on a validation set
- [ ] Multiclass attack classification
- [ ] Package a minimal inference API and Docker image
- [ ] Add automated CI checks

## Repository layout

```text
ai-network-intrusion-detection/
├── src/
│   ├── __init__.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── data/raw/          # dataset files (not committed)
├── models/            # generated models (not committed)
├── reports/           # generated metrics (not committed)
├── requirements.txt
├── .gitignore
└── README.md
```

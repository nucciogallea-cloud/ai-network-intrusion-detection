# AI Network Intrusion Detection

**Machine learning and deep learning for binary network intrusion detection — with reproducible experiments, GPU training, and error analysis.**

**Author:** [Nunzio Gallea](https://github.com/nucciogallea-cloud) · **Status:** Research prototype · **Dataset:** [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

[![Python CI](https://github.com/nucciogallea-cloud/ai-network-intrusion-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/nucciogallea-cloud/ai-network-intrusion-detection/actions/workflows/ci.yml)

## Overview

This project compares a **Random Forest** baseline with a **PyTorch multilayer perceptron (MLP)** for classifying network flow records as **normal** or **attack**. It goes beyond headline accuracy to investigate false alarms, decision thresholds, and potential differences between training and test distributions.

The MLP was trained using CUDA on an **NVIDIA GeForce GTX 1650 (4 GB VRAM)**; the scikit-learn Random Forest runs on CPU.

> **Scope:** This is a benchmark-based research project, **not** a production intrusion detection system. All numbers below are from the official UNSW-NB15 test split unless otherwise specified.

## Experimental results

| Test-set metric | Random Forest (CPU) | MLP / PyTorch (GPU) |
|---|---:|---:|
| Accuracy | **89.29%** | 84.70% |
| Attack precision | **85.14%** | 78.86% |
| Attack recall | 97.58% | **98.66%** |
| Attack F1-score | **90.94%** | 87.66% |
| False positive rate | **20.86%** | 32.41% |
| ROC-AUC | **0.9811** | 0.9768 |
| Average precision | **0.9845** | 0.9830 |
| False positives | **7,719** | 11,990 |
| False negatives | 1,098 | **607** |

**Interpretation:** The MLP misses fewer attacks, but generates substantially more false alarms at its validation-selected threshold (`0.45`). Neither model is universally better; operational preferences depend on the relative costs of missed attacks and false alerts.

### Evaluation plots

![ROC curves](reports/figures/roc_test.png)
![Precision–recall curves](reports/figures/precision_recall_test.png)
![Test confusion matrices](reports/figures/confusion_matrices_test.png)
![MLP validation threshold analysis](reports/figures/mlp_threshold_validation.png)

### Validation-only threshold experiment

The original MLP decision threshold (`0.45`) maximized validation attack F1. A separate experiment minimized **validation false positive rate** subject to **validation attack recall ≥ 95%**.

| Validation metric | Threshold 0.450 | Threshold 0.595 |
|---|---:|---:|
| Attack recall | 98.14% | 95.09% |
| False positive rate | 12.49% | **7.12%** |
| Attack precision | 94.36% | **96.61%** |
| Attack F1-score | **96.22%** | 95.84% |
| False positives | 1,399 | **797** |
| False negatives | **443** | 1,172 |

**Important:** The improvement above was observed **on validation only**. It must not be represented as a test-set or real-world performance gain. Because the official test set has already been inspected during development, any further analyses of it are exploratory, not an independent final evaluation.

## Error analysis and dataset shift

The official training split contains **175,341** records (68.06% attack), whereas the test split contains **82,332** records (55.06% attack). Distribution audits identified differences in normal-traffic features including `dttl`, `ct_state_ttl`, `ackdat`, `dload`, and `sttl`.

For the MLP at threshold `0.45`, exploratory analysis of normal test traffic found **11,990 false positives** versus **25,010 true negatives**. The largest standardized mean differences between these groups included `sttl` (**+1.96**) and `dttl` (**+1.31**). The categorical feature `state` also differed (TVD **0.331**).

These findings are **associations, not causal explanations** of model failures. Population Stability Index (PSI), Total Variation Distance (TVD), and standardized mean differences are different measures and should not be compared as interchangeable numbers.

## Dataset

Download the official UNSW-NB15 training and testing CSV files from the [UNSW research page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) and place them at:

```text
data/raw/UNSW_NB15_training-set.csv
data/raw/UNSW_NB15_testing-set.csv
```

The raw data and saved model weights are not committed to this repository. The official train/test split is retained. The binary target is `label`; identifier and attack-category columns are excluded from model features to avoid label leakage.

Reference: Moustafa, N. & Slay, J. (2015), *UNSW-NB15: a comprehensive data set for network intrusion detection systems*, MilCIS.

## Quick start

**Requirements:** Python 3.11 (tested), Git, and the packages in `requirements.txt`. CUDA-compatible NVIDIA hardware is optional: PyTorch may also run on CPU. For GPU-enabled PyTorch installation, follow the [official PyTorch selector](https://pytorch.org/get-started/locally/) for your platform/driver.

Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -v
```

> The default `torch` package installation may be CPU-only on some systems. To reproduce GPU training, install the appropriate CUDA-enabled PyTorch wheel according to the official selector, then verify `torch.cuda.is_available()`.

Run the baseline and MLP experiments **from the repository root**:

```cmd
python -m src.train --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m src.train_nn --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
```

Run post-training analysis (requires saved model files in `models/`):

```cmd
python -m src.evaluate_models --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m src.optimize_threshold --train data/raw/UNSW_NB15_training-set.csv --min-recall 0.95
python -m src.analyze_dataset_shift --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
python -m src.analyze_false_positives --test data/raw/UNSW_NB15_testing-set.csv
```

Reports are written under `reports/`; serialized models and preprocessing artifacts under `models/`. Large files and virtual environments are excluded by `.gitignore`.

## Repository structure

```text
ai-network-intrusion-detection/
├── src/
│   ├── train.py                    # Random Forest baseline
│   ├── train_nn.py                 # PyTorch MLP training
│   ├── evaluate_models.py         # ROC / PR / confusion matrices
│   ├── optimize_threshold.py      # Validation-only threshold selection
│   ├── analyze_dataset_shift.py   # Train/test distribution diagnostics
│   └── analyze_false_positives.py # FP vs TN exploratory diagnostics
├── tests/
│   └── test_pipeline.py
├── data/raw/                     # Local CSVs; not committed
├── models/                       # Local model artifacts; not committed
├── reports/                      # Metrics and visualizations
├── requirements.txt
├── .gitignore
└── README.md
```

## Methodology and limitations

- The Random Forest uses the entire official training split; the MLP uses an **80/20 stratified training/validation split**, with random seed `42`. This is a **preliminary comparison**, not a fully matched experimental protocol.
- Feature preprocessing is learned from training data rather than from the held-out test data.
- Decision-threshold selection is performed on validation data; the original MLP checkpoint selected threshold `0.45` by attack F1.
- A large **validation-to-test false positive gap** remains (MLP FPR: 12.49% vs 32.41% at threshold 0.45). Dataset-shift diagnostics suggest hypotheses for investigation, but do not establish causality.
- Repeated inspection of the benchmark test set limits the strength of later claims. A future rigorous comparison should use a fixed common train/validation protocol and an additional untouched evaluation domain or dataset.
- UNSW-NB15 is a historical, laboratory-generated dataset. Benchmark results should not be interpreted as reliable detection rates on current production traffic.

## Next steps

- [x] Train and evaluate a Random Forest baseline
- [x] Train a PyTorch MLP with optional GPU acceleration
- [x] Add ROC, precision–recall and confusion-matrix visualizations
- [x] Investigate decision thresholds on validation data
- [x] Analyze distribution shift and false positives
- [ ] Use a matched experiment protocol for both models
- [ ] Add feature-attribution analysis with appropriate safeguards
- [ ] Expand automated tests and GitHub Actions CI
- [ ] Evaluate generalization on a distinct, untouched dataset

## Author

**Nunzio Gallea** — MSc student in Artificial Intelligence and Cybersecurity Engineering.

GitHub: [@nucciogallea-cloud](https://github.com/nucciogallea-cloud)

## Interactive Demo

A Streamlit application is available for offline network-flow classification.

### Run the demo

First, install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate the Random Forest model using the unified comparison experiment:

```bash
python -m src.compare_models \
  --train data/raw/UNSW_NB15_training-set.csv \
  --epochs 20 \
  --min-recall 0.95
```

Then launch the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 and upload a CSV containing UNSW-NB15-compatible network-flow features.

The application displays predicted labels, attack scores, and a downloadable prediction report.

**Limitations:** This is an offline research prototype. It does not inspect live network traffic or raw PCAP files. Attack scores are not calibrated real-world attack probabilities. The trained model is not included in the repository and must be generated locally.

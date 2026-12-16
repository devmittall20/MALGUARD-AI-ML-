# MalGuard-XAI 2.0 — Methodology
## Current maintained engineering workflow

## 1. Project objective

MalGuard-XAI is an academic prototype for static triage of Windows Portable Executable (PE) files. The maintained implementation extracts metadata from files without executing them, trains a machine-learning classifier from labeled examples, and reports a model score for a file under review.

This document describes the current `malguard/` package. Earlier research modules in the repository may contain experimental designs that are not part of this maintained workflow.

## 2. Processing pipeline

1. **Input validation:** confirm that the input path exists, is a file, is non-empty, and does not exceed the 100 MiB analysis limit.
2. **Static extraction:** read file bytes, calculate SHA-256 and whole-file entropy, and attempt PE metadata parsing with `pefile`.
3. **Feature construction:** populate the fixed 24-feature schema used by both training and inference.
4. **Dataset labeling:** read files from `data/raw/benign/` and `data/raw/malicious/`; folder names define labels 0 and 1.
5. **Training validation:** require both classes, at least 10 valid rows overall, and at least 5 rows per class.
6. **Model training:** use a stratified 80/20 train/test split, median imputation, standardization, and a class-balanced Random Forest.
7. **Evaluation:** report accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and test-set size on the held-out split.
8. **Model persistence:** save the estimator, feature schema, threshold, metrics, and format version together.
9. **Inference:** extract the same features from a new file, verify the model feature contract, and produce a malicious-like score and model verdict.

## 3. Feature groups

The 24 numerical features cover:
- File size, whole-file entropy, and MZ signature validity
- PE machine, section count, timestamp, and characteristics
- Optional-header entry point, image base, subsystem, DLL characteristics, and image size
- Import DLL count, imported function count, and export count
- Section entropy statistics, raw-size total, executable-section count, and writable-section count
- Debug, TLS, and certificate/signature directory indicators

The schema is defined centrally in `malguard/core.py`. Training and inference use the same ordered feature list to prevent incompatible columns from silently entering the model.

## 4. Model and evaluation

The current classifier is a scikit-learn Pipeline containing:
- Median imputation
- Standard scaling
- A Random Forest classifier with class-balanced subsampling

A deterministic random state is used for the hold-out split and estimator. The 0.5 decision threshold is a baseline setting, not a validated operational threshold.

Metrics from a hold-out split describe performance only on that test subset. They do not establish generalization to new organizations, time periods, malware families, or independently collected datasets. Duplicate samples, mislabeled records, source bias, and data leakage can inflate evaluation results. Independent validation and cross-validation are future work.

No real-world benchmark result is claimed in this methodology.

## 5. Explainability

The application reports global Random Forest feature-importance scores. These summarize feature usage across the fitted model. They are not local SHAP explanations and do not establish a causal reason for an individual file's prediction.

## 6. Safety and limitations

- The analyzer reads file bytes and metadata; it does not execute the target.
- Static inspection does not provide dynamic behavior, network activity, or runtime observations.
- PE parser errors or unavailable metadata can reduce feature quality.
- Static metadata may not reliably distinguish packed, obfuscated, novel, or benign-but-unusual files.
- Model scores are not calibrated probabilities of infection.
- False positives and false negatives are expected.
- The project is an academic triage baseline, not endpoint protection.

Use only authorized files and properly licensed datasets. Store samples in isolated, non-executing locations and never execute an unknown file based on a “Benign-like” result.

## 7. Reproducibility

Install the project and optional tooling:

```bash
python -m pip install -e ".[test,ui]"
```

Train:

```bash
python -m malguard.cli train --data-dir data --model models/malguard.joblib
```

Test:

```bash
pytest -q --import-mode=importlib
```

The repository's GitHub Actions workflow runs installation, compilation, CLI smoke checks, Streamlit availability, and pytest.

## 8. Future improvements

- Cross-validation and independent external test sets
- Dataset provenance tracking, duplicate detection, and leakage prevention
- Calibrated scores and threshold selection
- More robust per-file explanation methods
- Better PE parser diagnostics and structured logging
- Reproducible, harmless demonstration fixtures

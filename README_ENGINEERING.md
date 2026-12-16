# MalGuard 2.0 — Engineering Upgrade

This upgrade adds a clean, self-contained workflow under `malguard/` without deleting the original research files. It deliberately avoids the old machine-specific EMBER paths and the mismatched 2,381-vs-custom-feature model assumptions.

## What is included
- Static-only file inspection: SHA-256, file entropy, PE headers, section statistics, import/export counts, and selected directory indicators.
- A single versioned feature contract shared by training and inference.
- Folder-based labeled data ingestion; labels are derived from `data/raw/benign` and `data/raw/malicious`.
- Reproducible stratified train/test split, preprocessing pipeline, class-balanced Random Forest, and held-out metrics.
- A saved model bundle containing the estimator, feature schema, threshold, and evaluation metadata.
- CLI and optional Streamlit UI with temporary-file cleanup.
- Automated tests for extraction, empty/oversized-file handling, training-data validation, and inference.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[test,ui]"
```

## Prepare real labeled data
Place authorized, known samples in:
```
data/raw/benign/
data/raw/malicious/
```
Use a reputable, properly licensed dataset and follow its terms. Keep samples in an isolated, non-executing storage location. The analyzer reads bytes and metadata only; it never runs the file.

## Train and evaluate
```bash
python -m malguard.cli train --data-dir data --model models/malguard.joblib
```
The command prints held-out accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and test-set size. Do not report metrics from synthetic/demo data as real-world performance.

## Analyze a file
```bash
python -m malguard.cli scan ./sample.exe --model models/malguard.joblib
```

## Launch UI
```bash
streamlit run malguard/webapp.py
```

## Engineering notes and limitations
- The feature contract is fixed and checked at inference; incompatible bundles fail loudly instead of silently feeding the wrong columns to a model.
- If `pefile` is unavailable or PE parsing fails, basic file features are still available, but a model trained on PE features may produce low-quality results. Install dependencies and inspect parser warnings.
- Global feature-importance scores describe the fitted model overall; they are not per-file causal explanations. The probability is a model score, not a calibrated probability of infection. The default 0.5 threshold is a baseline, not a universal security threshold.
- Static features cannot reliably identify every packed, obfuscated, novel, or benign-but-unusual executable. False positives and false negatives are expected.
- This is an academic engineering baseline, not an endpoint protection product. Never execute unknown files based on its verdict.
- The original legacy modules remain for reference; use the new `malguard` workflow for the consistent end-to-end path.

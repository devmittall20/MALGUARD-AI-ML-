# MalGuard-XAI 2.0
### Explainable static analysis and machine-learning triage for Windows PE files

MalGuard-XAI is an academic cybersecurity engineering project that extracts **static metadata** from Windows Portable Executable (PE) files and uses a trained Random Forest model to produce a risk-oriented triage score.

> **Safety first:** MalGuard reads file bytes and metadata; it does not execute uploaded or scanned files. A “Benign-like” result is not proof that a file is safe. Use only files and datasets you are authorized to inspect.

---

## Table of contents
1. [Project overview](#project-overview)
2. [Key features](#key-features)
3. [How it works](#how-it-works)
4. [Architecture](#architecture)
5. [Technology stack](#technology-stack)
6. [Getting started](#getting-started)
7. [Preparing a dataset](#preparing-a-dataset)
8. [Training the model](#training-the-model)
9. [Scanning a file](#scanning-a-file)
10. [Launching the web dashboard](#launching-the-web-dashboard)
11. [Feature reference](#feature-reference)
12. [Testing and code quality](#testing-and-code-quality)
13. [Screenshots](#screenshots)
14. [Project structure](#project-structure)
15. [Limitations and responsible use](#limitations-and-responsible-use)
16. [Roadmap](#roadmap)

---

## Project overview

Traditional file triage can require manually reviewing executable metadata. MalGuard-XAI provides a reproducible workflow that extracts a consistent set of numerical features, trains a machine-learning classifier, and presents a model score with global feature-importance information.

The maintained implementation lives in the `malguard/` Python package. The engineering workflow is designed to be easier to install, test, reproduce, and extend than the original research scripts.

### Project goals
- Build a clear end-to-end static PE analysis pipeline.
- Keep the same feature schema during model training and inference.
- Provide repeatable evaluation on a held-out test split.
- Offer both command-line and browser-based interfaces.
- Make model limitations and safe handling practices explicit.

## Key features

- **Static PE inspection:** extracts file metadata without running the target.
- **File integrity:** calculates a SHA-256 digest for each analyzed file.
- **Entropy analysis:** calculates whole-file and PE-section entropy statistics.
- **PE metadata:** inspects selected headers, sections, imports, exports, and directory indicators.
- **Machine-learning pipeline:** uses preprocessing and a class-balanced Random Forest classifier.
- **Consistent feature contract:** checks the saved model's feature schema before inference.
- **Evaluation metrics:** reports accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- **CLI workflow:** supports model training and file scanning.
- **Streamlit dashboard:** provides a simple browser interface for analysis.
- **Input guardrail:** rejects empty files and files larger than 100 MiB.
- **Automated tests and CI:** validates core behavior and basic application commands.

## How it works

```text
             Labeled PE dataset
             /                \
       benign samples      malicious samples
             \                /
              Static feature extraction
                       |
                Feature validation
                       |
             Train / test separation
                       |
          Preprocessing + Random Forest
                       |
              Evaluation metrics
                       |
                 Model bundle
                       |
             Static file inspection
                       |
             Prediction and score
                       |
          CLI output / Streamlit UI
```

The training labels come from the dataset folder names. The model is evaluated on a stratified hold-out split; evaluation scores are meaningful only to the extent that the dataset is representative, correctly labeled, and free from leakage.

## Architecture

| Component | Responsibility |
|---|---|
| `malguard/core.py` | Feature extraction, dataset loading, model training, evaluation, and inference |
| `malguard/cli.py` | Command-line interface for training and scanning |
| `malguard/webapp.py` | Optional Streamlit dashboard |
| `tests/` | Automated tests for core behavior and validation |
| `.github/workflows/tests.yml` | GitHub Actions workflow for automated checks |
| `pyproject.toml` | Package metadata, dependencies, extras, and CLI entry point |

## Technology stack

| Technology | Use |
|---|---|
| Python 3.10+ | Main programming language |
| NumPy | Numerical operations and entropy calculation |
| pandas | Feature tables and dataset handling |
| scikit-learn | Preprocessing, Random Forest, and evaluation metrics |
| pefile | Parsing Windows PE metadata |
| joblib | Saving and loading the model bundle |
| Streamlit | Optional interactive dashboard |
| pytest | Automated testing |
| GitHub Actions | Continuous integration |

## Getting started

### Requirements
- Python 3.10 or newer
- pip
- Git (recommended)
- An authorized, labeled dataset for model training

### 1. Clone the repository

```bash
git clone https://github.com/devmittall20/MALGUARD-AI-ML-.git
cd MALGUARD-AI-ML-
```

The engineering workflow is maintained on the default `main` branch. A separate feature-branch checkout is not required.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the project

Install the package with test and dashboard dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test,ui]"
```

The `test` and `ui` extras install pytest and Streamlit. Core dependencies, including NumPy, pandas, scikit-learn, joblib, and pefile, are declared in `pyproject.toml`.

## Preparing a dataset

Create this directory structure at the repository root:

```text
data/
└── raw/
    ├── benign/
    │   ├── authorized_sample_01.exe
    │   └── authorized_sample_02.exe
    └── malicious/
        ├── authorized_sample_03.exe
        └── authorized_sample_04.exe
```

- Put known benign files only in `benign/`.
- Put confirmed malicious files only in `malicious/`.
- Use a reputable dataset whose license and terms permit your intended research.
- Keep samples in isolated, non-executing storage.
- Do not use files from unknown sources or collect samples without authorization.
- The current training implementation requires at least **5 usable samples in each class** and at least **10 usable labeled samples overall**.

The folder names supply the labels: benign = `0`, malicious = `1`. Incorrect labels can make the resulting model and metrics misleading.

## Training the model

From the repository root, run:

```bash
python -m malguard.cli train --data-dir data --model models/malguard.joblib
```

The command:
1. Reads files from `data/raw/benign/` and `data/raw/malicious/`.
2. Extracts the shared feature set.
3. Separates training and test data using a stratified split.
4. Fits the preprocessing and Random Forest pipeline.
5. Evaluates predictions on the held-out test set.
6. Saves a versioned model bundle to `models/malguard.joblib`.

The output includes:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Number of test samples

**Important:** Do not present results from synthetic, tiny, duplicated, or unrepresentative samples as real-world malware-detection performance. A single random split is not a substitute for independent validation.

## Scanning a file

After training, scan an authorized file:

```bash
python -m malguard.cli scan ./path/to/file.exe --model models/malguard.joblib
```

The CLI returns structured JSON containing the filename, SHA-256 digest, model verdict, malicious-like score, threshold, global feature-importance values, and limitations.

The model's output labels are:
- **Malicious-like:** the model score is at or above the configured threshold.
- **Benign-like:** the model score is below the configured threshold.

These labels describe the model's classification, not a confirmed security verdict.

## Launching the web dashboard

Start Streamlit from the repository root:

```bash
streamlit run malguard/webapp.py
```

The dashboard allows an authorized user to:
1. Enter the path to a trained model bundle.
2. Select a supported file for static inspection.
3. Run the analysis.
4. Review the model verdict, score, SHA-256 digest, and global feature-importance table.

The dashboard uses a temporary file for the uploaded content and removes that temporary file after the analysis attempt. The current upload analysis limit is 100 MiB.

## Feature reference

The current model uses a fixed feature contract. Feature groups include:

| Feature group | Examples |
|---|---|
| File properties | File size, whole-file entropy, MZ signature indicator |
| PE headers | Machine type, section count, timestamp, characteristics |
| Optional header | Entry point, image base, subsystem, DLL characteristics, image size |
| Imports and exports | Imported DLL count, imported function count, export count |
| Section statistics | Mean, maximum, and standard deviation of section entropy; raw size total |
| Section permissions | Executable-section count and writable-section count |
| Data directories | Debug, TLS, and certificate/signature directory indicators |

Missing or unavailable PE metadata may be represented by default feature values. If parsing fails, the result should be treated cautiously; parser failure does not mean a file is benign.

### Understanding feature importance

The dashboard displays **global Random Forest feature-importance scores**. These describe how the fitted model uses features across the model as a whole. They are not per-file causal explanations and do not prove why a particular file received its score.

## Testing and code quality

Run the test suite locally:

```bash
pytest -q --import-mode=importlib
```

Run basic package checks:

```bash
python -m compileall -q malguard
python -m malguard.cli --help
streamlit --version
```

GitHub Actions runs the installation, compilation, CLI, Streamlit-version, and pytest checks for configured pushes and pull requests.

## Screenshots

Add genuine screenshots of the running application to `docs/images/` and update the paths below when those captures are committed. Do not use mock screenshots as evidence of a working application.

| Dashboard | Analysis result |
|---|---|
| `docs/images/dashboard.png` | `docs/images/analysis-result.png` |

## Project structure

```text
MALGUARD-AI-ML-/
├── .github/
│   └── workflows/
│       └── tests.yml
├── malguard/
│   ├── __init__.py
│   ├── core.py
│   ├── cli.py
│   └── webapp.py
├── tests/
│   └── test_malguard_core.py
├── data/
│   └── raw/
│       ├── benign/
│       └── malicious/
├── models/
├── pyproject.toml
├── README_ENGINEERING.md
└── README.md
```

The `data/` and `models/` directories are runtime locations created or populated by the user; they may not be present in a fresh clone.

## Limitations and responsible use

- **Static analysis only:** this project does not execute, sandbox, or dynamically monitor files.
- **Not an antivirus product:** it is an academic engineering baseline, not endpoint protection.
- **Scores are not certainty:** the output is not a calibrated probability of infection.
- **Threshold is a baseline:** the default 0.5 threshold is not universal and should be validated for the intended dataset and use case.
- **Dataset quality matters:** class imbalance, mislabeled files, duplicates, data leakage, and distribution shifts can distort metrics.
- **Packing and obfuscation:** static metadata may be insufficient to identify packed, obfuscated, novel, or unusual files.
- **Parser limitations:** unavailable or failed PE parsing can leave important features at defaults.
- **Global explanations only:** feature importance is not a per-file causal explanation.
- **File-size guardrail:** files larger than 100 MiB are rejected by the current extraction function.

Never execute an unknown file because MalGuard labels it “Benign-like.” Follow your institution's safety procedures and applicable laws when handling security datasets.

## Roadmap

Potential future engineering work:
- Add cross-validation and independent test-set evaluation.
- Add dataset deduplication and leakage checks.
- Add model calibration and threshold-selection reports.
- Add per-file explanation methods with clear limitations.
- Add structured logging and richer parser diagnostics.
- Add dashboard screenshots and a reproducible demo dataset that contains no live malware.
- Add dependency and security scanning to CI.

---

## Maintainer notes

This document describes the maintained `malguard/` workflow. The repository may contain legacy research scripts; use the package workflow and commands documented above for the engineering implementation.

**Repository:** https://github.com/devmittall20/MALGUARD-AI-ML-

# MalGuard-XAI 2.0
### Static Windows PE triage with a machine-learning baseline

MalGuard-XAI is an academic cybersecurity project that inspects Windows Portable Executable (PE) files using static metadata and a Random Forest classifier. It provides a reproducible training workflow, a command-line interface, and an optional Streamlit dashboard.

> **Safety notice:** MalGuard reads file bytes and metadata only; it does not execute analyzed files. A “Benign-like” result is not proof that a file is safe. Use only files and datasets you are authorized to inspect.

## Current implementation

The maintained, end-to-end implementation is in the `malguard/` package.

- Static file inspection and SHA-256 hashing
- Whole-file and PE-section entropy statistics
- Selected PE header, import, export, section, and directory metadata
- One fixed feature schema shared by training and inference
- Stratified train/test split and class-balanced Random Forest pipeline
- Held-out accuracy, precision, recall, F1, ROC-AUC, and confusion matrix
- Versioned model bundle with feature schema and threshold
- CLI commands for training and scanning
- Optional Streamlit upload dashboard
- Automated tests and GitHub Actions CI

The repository also retains earlier research-stage modules and documents. Their proposed capabilities should not be confused with the current maintained package workflow.

## Architecture

```text
Labeled files (benign / malicious)
              |
      Static feature extraction
              |
       Feature schema check
              |
      Stratified train/test split
              |
   Preprocessing + Random Forest
              |
       Held-out evaluation
              |
        Saved model bundle
              |
   Static analysis of a new file
              |
       Score + model verdict
          /         \
        CLI       Streamlit
```

## Requirements

- Python 3.10 or newer
- pip
- Git (recommended)

## Installation

```bash
git clone https://github.com/devmittall20/MALGUARD-AI-ML-.git
cd MALGUARD-AI-ML-
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the package, dashboard, and test dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[test,ui]"
```

## Prepare labeled data

Create this structure in the repository root:

```text
data/
└── raw/
    ├── benign/
    └── malicious/
```

Place authorized, correctly labeled samples in the matching folders. The folder name supplies the label: benign = `0`, malicious = `1`.

The current trainer requires at least 5 usable files in each class and at least 10 usable samples overall. Use a reputable, properly licensed dataset. Keep samples in isolated, non-executing storage; never run unknown files.

## Train and evaluate

```bash
python -m malguard.cli train --data-dir data --model models/malguard.joblib
```

Training uses a stratified hold-out split and prints accuracy, precision, recall, F1, ROC-AUC, a confusion matrix, and test-set size. The saved model bundle includes the estimator, feature contract, threshold, and evaluation metadata.

Do not report results from synthetic, tiny, duplicated, or unrepresentative samples as real-world detection performance. The repository does not claim independently validated real-world malware-detection accuracy.

## Scan a file

```bash
python -m malguard.cli scan ./path/to/file.exe --model models/malguard.joblib
```

The CLI prints JSON with the model verdict, malicious-like score, SHA-256 digest, and global feature-importance information. A score is a model output, not a calibrated probability of infection.

## Launch the dashboard

```bash
streamlit run malguard/webapp.py
```

Choose a trained model bundle, upload an authorized PE file, and run static analysis. The application removes its temporary upload file after the analysis attempt. The current extraction limit is 100 MiB.

## Tests and CI

Run locally:

```bash
python -m compileall -q malguard
python -m malguard.cli --help
streamlit --version
pytest -q --import-mode=importlib
```

GitHub Actions runs the package installation, compile, CLI, Streamlit, and test checks. See the [Actions page](https://github.com/devmittall20/MALGUARD-AI-ML-/actions).

## Project layout

```text
MALGUARD-AI-ML-/
├── .github/workflows/tests.yml
├── malguard/
│   ├── core.py
│   ├── cli.py
│   └── webapp.py
├── tests/
│   └── test_malguard_core.py
├── README.md
├── README_ENGINEERING.md
├── METHODOLOGY.md
├── PRESENTATION_SCRIPT.md
└── pyproject.toml
```

See [README_ENGINEERING.md](README_ENGINEERING.md) for the expanded setup, architecture, feature reference, and engineering notes.

## Limitations and responsible use

- Static analysis cannot observe runtime behavior.
- Packed, obfuscated, novel, or unusual files may be misclassified.
- Failed PE parsing can leave metadata features unavailable.
- False positives and false negatives are expected.
- Global Random Forest feature importance describes the fitted model overall; it is not a per-file causal explanation.
- The default 0.5 threshold is a baseline, not a universal security threshold.
- This is an academic triage baseline, not antivirus or endpoint protection software.

Never execute an unknown file because the model labels it “Benign-like.”

## Roadmap

- Add cross-validation and independent external evaluation.
- Add dataset deduplication and leakage checks.
- Add model calibration and threshold analysis.
- Add robust per-file explanation methods with clear caveats.
- Improve parser diagnostics, structured logging, and dashboard reporting.

## References and attribution

See [REFERENCES.md](REFERENCES.md) for official documentation links, dependency acknowledgements, dataset-provenance notes, and attribution guidance.

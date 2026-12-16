# MalGuard-XAI 2.0 — Presentation Script
## Static PE analysis and machine-learning triage

### 1. Introduction

“Hello everyone. Today I am presenting MalGuard-XAI, an academic cybersecurity project for static analysis and machine-learning triage of Windows executable files.

Traditional signature-based detection can struggle when files are modified, packed, or unfamiliar. MalGuard explores a complementary approach: it extracts static file and PE metadata, applies a trained machine-learning model, and provides a score that can help prioritize further review.

An important design choice is that the current analyzer reads file bytes and metadata only. It does not execute the file.”

### 2. Problem statement and objective

“The objective is to build a reproducible workflow that:
- Extracts a consistent set of PE-related features.
- Trains a classifier from labeled benign and malicious examples.
- Evaluates the model on a held-out split.
- Allows a user to scan a file through a command-line interface or a Streamlit dashboard.
- Presents the result with clear limitations rather than treating a model score as certainty.”

### 3. Architecture

“The current maintained workflow has these stages:

1. **Input validation:** checks that the file exists, is not empty, and is within the configured size limit.
2. **Static feature extraction:** calculates SHA-256 and entropy and attempts to read PE headers, sections, imports, exports, and selected directory metadata.
3. **Training:** reads labeled samples from separate benign and malicious folders.
4. **Machine learning:** applies preprocessing and a class-balanced Random Forest classifier.
5. **Evaluation:** reports accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix on a stratified hold-out set.
6. **Inference:** checks the saved feature contract and returns a model score and verdict.
7. **Interface:** makes the workflow available through the CLI and optional Streamlit dashboard.”

### 4. Demonstration

“First, I prepare an authorized labeled dataset in the documented folder structure. I train the model using the command shown in the README. After training, I launch the Streamlit dashboard and select the saved model bundle.

I then choose a file that I am authorized to inspect and run the static analysis. The dashboard displays the model verdict, malicious-like score, SHA-256 digest, and global feature-importance information.

These results are model outputs, not proof that a file is safe or infected. The global feature-importance values describe the model overall; they are not a causal explanation for this individual file.”

### 5. Testing and engineering

“The project includes automated tests for feature extraction, hashing and entropy, empty and oversized file handling, model training and inference, and invalid training datasets.

GitHub Actions runs the package installation, compilation, CLI smoke check, Streamlit check, and pytest suite. This helps catch regressions whenever code is pushed or a pull request is updated.”

### 6. Limitations and future work

“The current version is a static analysis baseline, not a complete antivirus product. Static features cannot observe runtime behavior and may not reliably identify packed, obfuscated, or previously unseen files. The model can produce false positives and false negatives, and its scores are not calibrated infection probabilities.

Future work includes cross-validation, independent external evaluation, dataset deduplication, score calibration, improved per-file explanations, and richer diagnostics.”

### 7. Conclusion

“MalGuard-XAI demonstrates an end-to-end engineering workflow for static PE feature extraction, machine-learning training, evaluation, and user-facing triage. Its focus is reproducibility, a consistent feature contract, automated testing, and transparent communication of limitations.

Thank you.”

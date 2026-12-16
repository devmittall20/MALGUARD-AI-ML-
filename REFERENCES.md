# References and Attribution

This file lists the official documentation for the languages, libraries, and platform features used by the maintained MalGuard-XAI 2.0 implementation. These links are technical references; listing a dependency does not imply that its authors created or endorsed this project.

## Language and standard library

1. Python Software Foundation. *Python Documentation*. https://docs.python.org/3/

## Data processing and machine learning

2. NumPy Developers. *NumPy Documentation*. https://numpy.org/doc/
3. pandas Development Team. *pandas Documentation*. https://pandas.pydata.org/docs/
4. scikit-learn Developers. *scikit-learn User Guide and API Reference*. https://scikit-learn.org/stable/user_guide.html
5. Joblib Developers. *Joblib Documentation*. https://joblib.readthedocs.io/en/latest/

## Portable Executable parsing

6. pefile Contributors. *pefile Documentation and Project Repository*. https://github.com/erocarquivo/pefile

## User interface and project automation

7. Streamlit, Inc. *Streamlit Documentation*. https://docs.streamlit.io/
8. GitHub. *GitHub Actions Documentation*. https://docs.github.com/en/actions
9. pytest Developers. *pytest Documentation*. https://docs.pytest.org/

## Dataset provenance

The repository documentation describes the expected local dataset layout (`data/raw/benign/` and `data/raw/malicious/`), but it does not identify a specific dataset provider or dataset release. Therefore, no dataset source is claimed here.

When a dataset is selected for an experiment, record its exact title, provider, version/release, URL, access date, license, and any required citation here. Do not describe a dataset as used by the project unless it was actually used in the reported experiment.

## Code provenance and attribution

- The maintained implementation is located in the `malguard/` package.
- The dependencies above are credited to their respective projects and are not represented as original work by this repository's author.
- This references list is not a code-plagiarism audit and does not certify that every implementation detail is original.
- Any externally sourced code snippet, algorithm implementation, dataset, figure, or other material added later should be attributed next to its use and, where appropriate, include its license and copyright notice.

## Project repository

MalGuard-XAI: https://github.com/devmittall20/MALGUARD-AI-ML-

"""Core static-analysis and ML workflow. Uploaded binaries are never executed."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MiB safety limit for uploads and static parsing

FEATURES = [
    "file_size", "file_entropy", "header_machine", "header_sections",
    "header_timestamp", "header_characteristics", "entry_point",
    "image_base", "subsystem", "dll_characteristics", "size_of_image",
    "imports_dll_count", "imports_function_count", "exports_count",
    "section_entropy_mean", "section_entropy_max", "section_entropy_std",
    "section_raw_size_sum", "section_executable_count", "section_writable_count",
    "has_debug_directory", "has_tls_directory", "has_signature_directory", "mz_header_valid",
]

def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-(p * np.log2(p)).sum())

def extract_features(file_path: str | Path) -> dict[str, Any]:
    """Extract static metadata only; this function never executes the target."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    size = path.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MiB analysis limit.")
    if size == 0:
        raise ValueError("The uploaded file is empty.")
    digest = hashlib.sha256()
    chunks = []
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            chunks.append(chunk)
    raw = b"".join(chunks)
    result = {name: 0.0 for name in FEATURES}
    result.update(file_size=float(size), file_entropy=_entropy(raw),
                  mz_header_valid=float(raw[:2] == b"MZ"),
                  sha256=digest.hexdigest(), filename=path.name)
    try:
        import pefile
        pe = pefile.PE(data=raw, fast_load=True)
        # Explicitly parse only metadata directories needed for the feature contract.
        pe.parse_data_directories()
        fh, oh = pe.FILE_HEADER, pe.OPTIONAL_HEADER
        result.update({
            "header_machine": float(fh.Machine), "header_sections": float(fh.NumberOfSections),
            "header_timestamp": float(fh.TimeDateStamp), "header_characteristics": float(fh.Characteristics),
            "entry_point": float(oh.AddressOfEntryPoint), "image_base": float(oh.ImageBase),
            "subsystem": float(oh.Subsystem), "dll_characteristics": float(oh.DllCharacteristics),
            "size_of_image": float(oh.SizeOfImage),
            "has_debug_directory": float(bool(getattr(pe, "DIRECTORY_ENTRY_DEBUG", []))),
            "has_tls_directory": float(hasattr(pe, "DIRECTORY_ENTRY_TLS")),
            "has_signature_directory": float(bool(oh.DATA_DIRECTORY[4].VirtualAddress)),
        })
        imports = getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])
        result["imports_dll_count"] = float(len(imports))
        result["imports_function_count"] = float(sum(len(entry.imports) for entry in imports))
        exports = getattr(pe, "DIRECTORY_ENTRY_EXPORT", None)
        if exports is not None:
            result["exports_count"] = float(len(exports.symbols))
        sections = list(pe.sections)
        entropies = [float(section.get_entropy()) for section in sections]
        if entropies:
            result.update({
                "section_entropy_mean": float(np.mean(entropies)),
                "section_entropy_max": float(np.max(entropies)),
                "section_entropy_std": float(np.std(entropies)),
                "section_raw_size_sum": float(sum(s.SizeOfRawData for s in sections)),
                "section_executable_count": float(sum(bool(s.Characteristics & 0x20000000) for s in sections)),
                "section_writable_count": float(sum(bool(s.Characteristics & 0x80000000) for s in sections)),
            })
        pe.close()
    except ImportError:
        result["pe_parser_available"] = 0.0
    except Exception as exc:
        result["pe_parse_error"] = type(exc).__name__
    return result

def _feature_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records).reindex(columns=FEATURES).replace([np.inf, -np.inf], np.nan)

def collect_labeled_files(data_dir: str | Path) -> pd.DataFrame:
    """Labels are derived from folder names, not guessed from file contents."""
    root = Path(data_dir) / "raw"
    rows = []
    for folder, label in (("benign", 0), ("malicious", 1)):
        directory = root / folder
        if not directory.exists():
            continue
        for item in sorted(directory.iterdir()):
            if item.is_file():
                try:
                    row = extract_features(item)
                    row["label"] = label
                    rows.append(row)
                except (OSError, ValueError) as exc:
                    print(f"Skipping {item.name}: {exc}")
    if not rows:
        raise ValueError(f"No readable files found under {root}/benign and {root}/malicious.")
    frame = pd.DataFrame(rows)
    if frame["label"].nunique() != 2:
        raise ValueError("Training requires samples in BOTH benign and malicious folders.")
    return frame

def train_model(data: pd.DataFrame, model_path: str | Path, random_state: int = 42) -> dict[str, Any]:
    if "label" not in data.columns:
        raise ValueError("Dataset must contain a 'label' column.")
    labels = pd.to_numeric(data["label"], errors="coerce")
    valid = labels.isin([0, 1])
    X = _feature_frame(data.loc[valid].to_dict("records"))
    y = labels.loc[valid].astype(int)
    if y.nunique() != 2 or len(y) < 10:
        raise ValueError("Need at least 10 labeled samples and both classes (0=benign, 1=malicious).")
    class_counts = y.value_counts()
    if int(class_counts.min()) < 5:
        raise ValueError("Each class needs at least 5 samples so the stratified holdout can evaluate both classes reliably.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y)
    estimator = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=300, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=random_state, n_jobs=-1)),
    ])
    estimator.fit(X_train, y_train)
    probabilities = estimator.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_samples": int(len(y_test)),
    }
    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": estimator, "features": FEATURES, "threshold": 0.5,
                 "metrics": metrics, "format_version": 1}, destination)
    return metrics

def predict_file(file_path: str | Path, model_path: str | Path) -> dict[str, Any]:
    bundle = joblib.load(model_path)
    if bundle.get("format_version") != 1 or bundle.get("features") != FEATURES:
        raise ValueError("Incompatible model feature contract; retrain using this version.")
    features = extract_features(file_path)
    X = pd.DataFrame([{name: features.get(name, 0.0) for name in FEATURES}], columns=FEATURES)
    probability = float(bundle["model"].predict_proba(X)[0, 1])
    classifier = bundle["model"].named_steps["classifier"]
    importances = classifier.feature_importances_
    top = sorted(zip(FEATURES, importances, X.iloc[0].values),
                 key=lambda item: item[1], reverse=True)[:8]
    return {
        "filename": features["filename"], "sha256": features["sha256"],
        "malicious_probability": probability,
        "verdict": "Malicious-like" if probability >= bundle["threshold"] else "Benign-like",
        "threshold": bundle["threshold"],
        "global_feature_importance": [{"feature": name, "importance": float(importance), "value": float(value)}
                                      for name, importance, value in top],
        # Backward-compatible key used by existing tests and integrations.
        "top_model_features": [{"feature": name, "importance": float(importance), "value": float(value)}
                               for name, importance, value in top],
        "limitations": "Static ML triage only; not proof of safety or infection. Never execute unknown files.",
    }

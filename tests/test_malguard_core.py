import numpy as np
import pandas as pd
import pytest
from malguard.core import MAX_FILE_SIZE_BYTES, FEATURES, extract_features, train_model, predict_file

def test_extract_features_hash_entropy(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"MZ" + bytes(range(256)) * 4)
    result = extract_features(sample)
    assert result["mz_header_valid"] == 1.0
    assert len(result["sha256"]) == 64
    assert 0 <= result["file_entropy"] <= 8
    assert all(name in result for name in FEATURES)

def test_empty_file_rejected(tmp_path):
    sample = tmp_path / "empty.exe"
    sample.write_bytes(b"")
    with pytest.raises(ValueError):
        extract_features(sample)

def test_train_and_predict_contract(tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    for label in (0, 1):
        for _ in range(30):
            row = {name: float(rng.normal()) for name in FEATURES}
            row["file_entropy"] = float(rng.normal(5.0 if label == 0 else 7.2, .2))
            row["label"] = label
            rows.append(row)
    model_path = tmp_path / "model.joblib"
    metrics = train_model(pd.DataFrame(rows), model_path)
    assert model_path.exists()
    assert 0 <= metrics["accuracy"] <= 1
    target = tmp_path / "target.bin"
    target.write_bytes(b"MZ" + b"A" * 200)
    result = predict_file(target, model_path)
    assert result["verdict"] in ("Benign-like", "Malicious-like")
    assert 0 <= result["malicious_probability"] <= 1
    assert len(result["top_model_features"]) > 0


def test_oversized_file_rejected_without_reading(tmp_path):
    sample = tmp_path / "oversized.bin"
    with sample.open("wb") as stream:
        stream.seek(MAX_FILE_SIZE_BYTES)
        stream.write(b"x")
    with pytest.raises(ValueError, match="analysis limit"):
        extract_features(sample)


def test_training_rejects_missing_label_column():
    with pytest.raises(ValueError, match="label"):
        train_model(pd.DataFrame({"file_size": [1, 2]}), "unused.joblib")


def test_training_rejects_single_class():
    rows = [{**{name: 1.0 for name in FEATURES}, "label": 0} for _ in range(10)]
    with pytest.raises(ValueError, match="both classes"):
        train_model(pd.DataFrame(rows), "unused.joblib")


def test_training_rejects_too_few_samples_per_class():
    rows = []
    for label, count in ((0, 8), (1, 2)):
        rows.extend({**{name: 1.0 for name in FEATURES}, "label": label} for _ in range(count))
    with pytest.raises(ValueError, match="at least 5 samples"):
        train_model(pd.DataFrame(rows), "unused.joblib")


def test_extract_features_missing_path_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_features(tmp_path / "missing.exe")


def test_sha256_matches_standard_library(tmp_path):
    import hashlib

    payload = b"MZ" + bytes(range(128))
    sample = tmp_path / "hash-check.bin"
    sample.write_bytes(payload)
    result = extract_features(sample)
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()


def test_prediction_rejects_incompatible_model_bundle(tmp_path):
    import joblib

    sample = tmp_path / "target.exe"
    sample.write_bytes(b"MZ" + b"A" * 200)
    model_path = tmp_path / "incompatible.joblib"
    joblib.dump({"format_version": 999, "features": FEATURES}, model_path)

    with pytest.raises(ValueError, match="Incompatible model feature contract"):
        predict_file(sample, model_path)


def test_training_ignores_invalid_labels(tmp_path):
    rows = []
    for label in (0, 1):
        for _ in range(6):
            rows.append({**{name: 1.0 for name in FEATURES}, "label": label})
    rows.append({**{name: 1.0 for name in FEATURES}, "label": "unknown"})

    metrics = train_model(pd.DataFrame(rows), tmp_path / "model.joblib")
    assert metrics["test_samples"] > 0

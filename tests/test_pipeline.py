"""Torch-free tests using SYNTHETIC data. They verify the code works; they say nothing about model accuracy."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_utils import (compute_class_weights, load_label_table, make_splits, require_path,  # noqa: E402
                            validate_images)
from src.metrics import compute_metrics, save_evaluation  # noqa: E402
from src.preprocessing import load_fundus  # noqa: E402


def _fake_fundus(path, size=(300, 260), seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size[1], size[0], 3), np.uint8)
    cv2.circle(img, (size[0] // 2, size[1] // 2), min(size) // 2 - 10, (40, 90, 160), -1)
    img += rng.integers(0, 20, img.shape, dtype=np.uint8)
    cv2.imwrite(str(path), img)


@pytest.fixture()
def fake_root(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i in range(60):
        _fake_fundus(tmp_path / "images" / f"img{i:03d}.png", seed=i)
        rows.append({"id_code": f"img{i:03d}", "diagnosis": i % 5})
    rows.append({"id_code": "ghost", "diagnosis": 1})  # image missing on disk
    rows.append({"id_code": "img000", "diagnosis": 3})  # duplicate id (valid label)
    rows.append({"id_code": "img001", "diagnosis": 9})  # out-of-range label
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)
    return tmp_path


def _cfg(fake_root):
    return load_config(ROOT / "config.yaml", [
        f"data.aptos.root={fake_root}",
        "data.aptos.sources=[{labels_csv: labels.csv, image_dir: images}]",
    ])


def test_unset_paths_raise_clear_error():
    cfg = load_config(ROOT / "config.yaml")
    with pytest.raises(FileNotFoundError, match="not configured"):
        load_label_table(cfg, "aptos")
    with pytest.raises(FileNotFoundError):
        require_path("/definitely/not/here", "X")


def test_label_table_and_validation(fake_root):
    df, rep = load_label_table(_cfg(fake_root), "aptos")
    assert rep["missing_image"] == 1 and rep["duplicate_ids_dropped"] == 1 and rep["bad_label"] == 1
    assert len(df) == 60 and set(df["label"]) == {0, 1, 2, 3, 4}
    # corrupt + tiny images get rejected
    (fake_root / "images" / "img001.png").write_bytes(b"not an image")
    cv2.imwrite(str(fake_root / "images" / "img002.png"), np.zeros((20, 20, 3), np.uint8))
    clean, bad = validate_images(df, min_side=128)
    assert len(bad) == 2 and len(clean) == 58


def test_preprocessing_shape_and_dtype(fake_root):
    img = load_fundus(fake_root / "images" / "img003.png", 128)
    assert img.shape == (128, 128, 3) and img.dtype == np.uint8


def test_split_is_stratified_disjoint_and_deterministic(fake_root):
    df, _ = load_label_table(_cfg(fake_root), "aptos")
    a = [d for d in make_splits(df, 0.2, 0.2, 7)]
    b = [d for d in make_splits(df, 0.2, 0.2, 7)]
    assert all(x["image_id"].tolist() == y["image_id"].tolist() for x, y in zip(a, b))
    ids = [set(d["image_id"]) for d in a]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert sum(len(d) for d in a) == len(df)
    for d in a:
        assert set(d["label"]) == {0, 1, 2, 3, 4}


def test_class_weights_favour_rare_classes():
    w = compute_class_weights([0] * 90 + [1] * 10, num_classes=3, power=1.0)
    assert w[1] > w[0] and w[2] == 0


def test_metrics_perfect_and_absent_classes():
    y = np.array([0, 0, 1, 2, 2, 2])
    m = compute_metrics(y, y.copy())
    assert m["accuracy"] == 1.0 and m["quadratic_weighted_kappa"] == 1.0
    assert m["per_class"]["3"]["support"] == 0 and m["per_class"]["3"]["recall"] is None
    assert m["classes_present"] == [0, 1, 2]


def test_metrics_known_values():
    y_true = np.array([0, 1, 2, 3, 4, 4])
    y_pred = np.array([0, 1, 2, 3, 3, 4])
    m = compute_metrics(y_true, y_pred)
    assert abs(m["accuracy"] - 5 / 6) < 1e-9
    assert m["per_class"]["4"]["recall"] == 0.5 and m["per_class"]["3"]["precision"] == 0.5
    assert np.trace(np.array(m["confusion_matrix"])) == 5


def test_save_evaluation_writes_all_artifacts(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 200)
    pred = np.where(rng.random(200) < 0.6, y, rng.integers(0, 5, 200))
    probs = rng.dirichlet(np.ones(5), 200)
    save_evaluation(tmp_path, "synthetic", y, pred, probs, [f"i{i}" for i in range(200)])
    for f in ("metrics.json", "per_class_metrics.csv", "classification_report.txt", "confusion_matrix.png",
              "predictions.csv"):
        assert (tmp_path / f).exists(), f


def test_compare_end_to_end_on_synthetic_metrics(tmp_path, monkeypatch):
    from src import compare

    rng = np.random.default_rng(1)
    for folder, acc, classes in (("aptos_internal_test", 0.8, 5), ("external_idrid", 0.6, 5),
                                 ("external_messidor2", 0.7, 4)):
        y = rng.integers(0, classes, 150)
        pred = np.where(rng.random(150) < acc, y, rng.integers(0, 5, 150))
        save_evaluation(tmp_path / folder, folder, y, pred, rng.dirichlet(np.ones(5), 150), range(150))
    cfg = load_config(ROOT / "config.yaml", [f"project.output_dir={tmp_path}"])
    monkeypatch.setattr(compare, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(sys, "argv", ["compare"])
    compare.main()
    out = tmp_path / "comparison"
    for f in ("overall_comparison.csv", "per_class_comparison.csv", "comparison.md", "overall_metrics.png",
              "per_class_f1.png", "per_class_recall.png", "per_class_precision.png", "confusion_matrices.png",
              "class_distribution.png", "performance_difference_vs_internal.csv"):
        assert (out / f).exists(), f


def test_report_builds():
    from src.report import build_report

    probs = np.array([0.1, 0.2, 0.45, 0.2, 0.05])
    img = np.zeros((64, 64, 3), np.uint8)
    md, page = build_report("x.png", 2, probs, ["a", "b", "c", "d", "e"], img, img)
    assert "Moderate" in md and "<html" in page and "not a medical device" in page.lower()

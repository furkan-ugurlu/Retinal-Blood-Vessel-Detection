import json
import sys

import numpy as np
import pytest

import evaluate
from tests.synthetic import make_dataset
from vessel.data import load_training_folder
from vessel.features import feature_matrix, gabor_response, line_channels
from vessel.metrics import scores


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("drive")
    make_dataset(str(root))
    return str(root)


def test_filter_responds_to_dark_vessels(data_dir):
    sample = load_training_folder(data_dir)[0]
    response = gabor_response(line_channels(sample.rgb, sample.fov)[0], 10)
    vessel = response[sample.truth & sample.fov].mean()
    background = response[~sample.truth & sample.fov].mean()
    assert vessel > background


def test_features_cover_every_fov_pixel(data_dir):
    sample = load_training_folder(data_dir)[0]
    matrix = feature_matrix(sample)
    assert matrix.shape == (sample.fov.sum(), 12)
    assert np.isfinite(matrix).all()


def test_metrics_on_a_known_case():
    truth = np.array([[1, 1, 0, 0]], bool)
    predicted = np.array([[1, 0, 1, 0]], bool)
    result = scores(truth, predicted, predicted.astype(float), np.ones_like(truth))
    assert result["Dice"] == result["Sensitivity"] == result["Specificity"] == 0.5


def test_predicting_nothing_looks_accurate_but_has_zero_dice():
    truth = np.zeros((10, 10), bool)
    truth[0] = True
    empty = np.zeros_like(truth)
    result = scores(truth, empty, empty.astype(float), np.ones_like(truth))
    assert result["Accuracy"] == 0.9
    assert result["Dice"] == 0.0


def test_full_evaluation_runs(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--data", data_dir, "--out", str(tmp_path),
                                      "--iterations", "20", "--test-count", "2", "--val-count", "2"])
    evaluate.main()
    report = json.loads((tmp_path / "results.json").read_text())
    assert len(report["methods"]) == 5
    assert (tmp_path / "comparison.png").stat().st_size > 0

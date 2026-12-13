import csv
import json

import numpy as np
import pytest
from PIL import Image

from scripts.analyze_nlp import paired_delta, read_run


def test_paired_delta():
    before = np.array([True, True, False, False, False])
    after = np.array([True, False, True, True, False])
    fixed, broken, interval = paired_delta(before, after)
    assert (fixed, broken) == (2, 1)
    assert interval[0] <= 20 <= interval[1]
    np.testing.assert_array_equal(paired_delta(before, before)[2], [0, 0])


def test_predictions_match_by_id_and_detect_corruption(tmp_path):
    folder = tmp_path / "scratch"
    folder.mkdir()
    config = dict(fast=False, epochs=10, batch_size=64, max_len=64, seed=42, model="scratch",
                  pooling="mean", freeze_backbone=False, lr=0.001, run_name="scratch",
                  dataset="mteb/amazon_massive_scenario/ru", tokenizer="cointegrated/rubert-tiny2")
    metrics = dict(config=config, train_loss=[1.] * 10, val_loss=[1.] * 10, val_acc=[0.5] * 10,
                   test_acc=0.5, test_loss=1., training_time_sec=1, num_trainable_params=2, total_params=2)
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    for name in ("confusion_matrix.png", "loss_curve.png"):
        Image.new("RGB", (2, 2)).save(folder / name)
    reference = {"001": "alarm", "002": "music"}

    def write_rows(rows):
        with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "label", "pred"])
            writer.writerows(rows)

    rows = [("002", "music", "play"), ("001", "alarm", "alarm")]
    write_rows(rows)
    assert read_run(folder, reference)[1].tolist() == ["alarm", "play"]
    write_rows(rows + rows[:1])
    with pytest.raises(ValueError, match="invalid test ids"):
        read_run(folder, reference)
    write_rows([("002", "music", "music"), rows[1]])
    with pytest.raises(ValueError, match="CSV accuracy"):
        read_run(folder, reference)

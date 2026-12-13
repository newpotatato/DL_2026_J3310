"""Проверка артефактов 4N и парный анализ на одних и тех же запросах.

Запуск из корня проекта после обучения: python -m scripts.analyze_nlp
"""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from PIL import Image
from sklearn.metrics import f1_score

from scripts.train_text import DATASET_CONFIG, DATASET_NAME, DEFAULT_LR, RESULTS_DIR, SCENARIOS


THRESHOLDS = {"scratch": 0.70, "frozen": 0.60, "finetune": 0.85}


def read_run(folder: Path, reference: dict[str, str]) -> tuple[dict, np.ndarray]:
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    config = metrics["config"]
    kind = folder.name.removesuffix("_cls")
    expected = dict(
        fast=False, epochs=10, batch_size=64, max_len=64, seed=42,
        model="scratch" if kind == "scratch" else "pretrained",
        pooling="cls" if folder.name.endswith("_cls") else "mean",
        freeze_backbone=kind == "frozen", lr=DEFAULT_LR[kind], run_name=folder.name,
        dataset=f"{DATASET_NAME}/{DATASET_CONFIG}", tokenizer="cointegrated/rubert-tiny2",
    )
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"{folder}: {key}={config[key]}, expected {value}")
    for key in ("train_loss", "val_loss", "val_acc"):
        if len(metrics[key]) != config["epochs"] or not all(map(math.isfinite, metrics[key])):
            raise ValueError(f"{folder}: invalid {key}")
    if not (math.isfinite(metrics["test_loss"]) and metrics["training_time_sec"] > 0
            and 0 < metrics["num_trainable_params"] <= metrics["total_params"]):
        raise ValueError(f"{folder}: invalid training metrics")
    for filename in ("confusion_matrix.png", "loss_curve.png"):
        with Image.open(folder / filename) as image:
            image.verify()
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "label", "pred"]:
            raise ValueError(f"{folder}: wrong header")
        rows = list(reader)
    if (len(rows) != len(reference)
            or {r["id"]: r["label"] for r in rows} != reference
            or any(r["pred"] not in SCENARIOS for r in rows)):
        raise ValueError(f"{folder}: invalid test ids, labels or predictions")
    # Сравниваю ответы на одну и ту же фразу, даже если строки CSV переставили.
    by_id = {r["id"]: r["pred"] for r in rows}
    pred = np.array([by_id[i] for i in reference])
    accuracy = np.mean(pred == np.array(list(reference.values())))
    if not math.isclose(accuracy, metrics["test_acc"], rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"{folder}: CSV accuracy {accuracy} differs from metrics.json")
    return metrics, pred


def paired_delta(before: np.ndarray, after: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Бутстрэп по фразам. Оба ответа на одну фразу попадают в выборку вместе."""
    fixed = int((~before & after).sum())
    broken = int((before & ~after).sum())
    n = len(before)
    # Для разницы accuracy есть три исхода. Выиграли фразу (+1), проиграли (-1) или ничья (0).
    probabilities = np.array([fixed, broken, n - fixed - broken]) / n
    counts = np.random.default_rng(42).multinomial(n, probabilities, size=10_000)
    delta_pp = 100 * (counts[:, 0] - counts[:, 1]) / n
    return fixed, broken, np.quantile(delta_pp, [0.025, 0.975])


def main():
    data = load_dataset(DATASET_NAME, DATASET_CONFIG)
    test = data["test"]
    reference = dict(zip(map(str, test["id"]), test["label"], strict=True))
    if len(reference) != len(test) or len(test) != 2974:
        raise ValueError("Expected 2974 unique test ids")
    texts = np.array(test["text"])
    labels = np.array(list(reference.values()))
    # Одну и ту же фразу могли разметить по-разному. Сохраняю все её метки.
    train_labels = defaultdict(set)
    for text, label in zip(data["train"]["text"], data["train"]["label"], strict=True):
        train_labels[text].add(label)
    seen = np.array([text in train_labels for text in texts])
    print(f"Точное совпадение с train: {seen.sum()} из {len(test)}")
    print(f"Всегда calendar: {np.mean(labels == 'calendar'):.4f}")
    predictions, correct = {}, {}
    below = []
    runs = list(THRESHOLDS)
    if (RESULTS_DIR / "frozen_cls").is_dir():
        runs.append("frozen_cls")
    for run in runs:
        m, pred = read_run(RESULTS_DIR / run, reference)
        predictions[run] = pred
        hit = correct[run] = pred == labels
        if hit.mean() < THRESHOLDS.get(run, 0):
            below.append(run)
        f1 = f1_score(labels, pred, average="macro")
        print(f"{run}: {hit.sum()}/{len(hit)} = {hit.mean():.5f}, macro-F1 {f1:.5f}, "
              f"без повторов из train {hit[~seen].mean():.5f}, "
              f"{m['training_time_sec']} с, {m['num_trainable_params']:,} параметров")

    ids = np.array(list(reference))
    print("Текст встречался в train, но с другой меткой")
    for i in np.flatnonzero(seen):
        known = train_labels[texts[i]]
        if labels[i] not in known:
            votes = ", ".join(f"{run}={pred[i]}" for run, pred in predictions.items())
            print(f"  {ids[i]} «{texts[i]}», train={sorted(known)}, test={labels[i]}, {votes}")

    comparisons = [
        ("frozen", "scratch"), ("scratch", "finetune"),
        ("frozen", "finetune"), ("frozen", "frozen_cls"),
    ]
    for a, b in comparisons:
        if b not in correct:
            continue
        fixed, broken, (lo, hi) = paired_delta(correct[a], correct[b])
        print(f"{a} → {b}: исправлено {fixed}, испорчено {broken}, "
              f"Δ {100 * (fixed - broken) / len(test):+.2f} п.п., 95% [{lo:+.2f}, {hi:+.2f}]")
        for mask in (seen, ~seen):
            print(f"  {'повторы' if mask is seen else 'новые'}: "
                  f"{correct[a][mask].sum()} → {correct[b][mask].sum()} из {mask.sum()}")
    best = max(THRESHOLDS, key=lambda r: correct[r].sum())
    pred = predictions[best]
    pairs = Counter(zip(labels[~correct[best]], pred[~correct[best]]))
    print(f"Ошибки {best}, по направлениям")
    for (true, guessed), n in pairs.most_common(5):
        idx = np.flatnonzero((labels == true) & (pred == guessed))
        print(f"{true} → {guessed}: {n} из {(labels == true).sum()}")
        for i in idx[:4]:
            print(f"  {ids[i]}  {texts[i]}")
    if below:
        raise ValueError(f"Ниже предварительного порога: {below}")


if __name__ == "__main__":
    main()

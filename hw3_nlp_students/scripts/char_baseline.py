"""Быстрый ориентир для коротких фраз MASSIVE. Запуск: python -m scripts.char_baseline"""

from pathlib import Path
from time import perf_counter

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC


def main():
    data = load_dataset("mteb/amazon_massive_scenario", "ru")
    # У «будильник» и «будильники» много общих кусочков. Попробовал обойтись без лемматизации.
    # LinearSVC работает с разреженным TF-IDF напрямую. Сжатие через SVD проверил отдельно.
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LinearSVC(C=1.0, random_state=42),
    )
    train = data["train"]
    texts, labels = list(train["text"]), list(train["label"])
    start = perf_counter()
    # И словарь, и веса IDF считаю только по train.
    model.fit(texts, labels)
    print(f"Fit: {perf_counter() - start:.2f} s, {len(model[0].vocabulary_)} features")
    for split in ["validation", "test"]:
        y = list(data[split]["label"])
        pred = model.predict(list(data[split]["text"]))
        print(f"{split}: {sum(pred == y)}/{len(y)}, accuracy={accuracy_score(y, pred):.5f}, "
              f"macro-F1={f1_score(y, pred, average='macro'):.5f}")

        folder = Path("results/nlp/finetune")
        if split == "test" and (folder / "metrics.json").exists():
            from scripts.analyze_nlp import paired_delta, read_run

            reference = dict(zip(map(str, data[split]["id"]), y, strict=True))
            _, bert = read_run(folder, reference)
            # Считаю и те случаи, где RuBERT ошибся, а простая модель угадала.
            fixed, broken, (lo, hi) = paired_delta(pred == y, bert == y)
            print(f"TF-IDF → finetune: +{fixed} / -{broken}, "
                  f"Δ {100 * (fixed - broken) / len(y):+.2f} п.п., 95% [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()

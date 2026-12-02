"""Evaluate the frozen model, with an explicit choice of dataset and split."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

from stationery_model import Classifier, WORDS, image_paths, open_image


def evaluate(model_path, roots, split, output, allow_missing_classes=False):
    classifier = Classifier(model_path)
    rows = [(path, label) for root in roots for path, label in image_paths(root, split)]
    if not rows:
        raise ValueError(f"Tập {split} không có ảnh")
    missing = WORDS.keys() - {label for _, label in rows}
    if missing and not allow_missing_classes:
        raise ValueError(f"Tập {split} thiếu ảnh cho lớp {', '.join(sorted(missing))}")
    if split == "test":
        for path, _ in rows:
            if sha256(path.read_bytes()).hexdigest() in classifier.used_hashes:
                raise ValueError(f"Ảnh test trùng với ảnh đã dùng ở train hoặc val: {path}")

    outcomes = Counter()
    predictions = []
    for path, expected in rows:
        predicted, score = classifier.predict(open_image(path))
        shown = predicted if score >= classifier.threshold else "unrecognized"
        outcomes[expected, shown] += 1
        predictions.append((path.as_posix(), expected, predicted, shown, f"{score:.6f}"))

    errors = [row for row in predictions if row[1] != row[3]]
    size = len(rows)
    correct = size - len(errors)
    rejected = sum(outcomes[label, "unrecognized"] for label in WORDS)
    accepted = size - rejected
    lines = [
        f"Kết quả {split}: Accuracy = {correct / size:.6f}",
        f"Ảnh: {size}. Đúng: {correct}. Từ chối: {rejected}. Ngưỡng: {classifier.threshold:.2f}.",
        f"Tỷ lệ trả kết quả: {accepted / size:.6f}.",
        "Accuracy tính ảnh từ chối là ảnh chưa trả đúng cặp từ.",
    ]
    if missing:
        lines.append(f"Lớp không có ảnh trong phép đo này: {', '.join(sorted(missing))}.")
    lines.extend(("Hàng là nhãn thật, cột là nhãn app trả về.",
                  "\t".join(("actual", *WORDS, "unrecognized"))))
    for label in WORDS:
        if label not in missing:
            lines.append("\t".join((label, *(str(outcomes[label, result]) for result in (*WORDS, "unrecognized")))))
    output.mkdir(parents=True, exist_ok=True)
    log = "\n".join(lines) + "\n"
    (output / f"{split}-metrics.txt").write_text(log, encoding="utf-8")
    for name, results in (("predictions", predictions), ("errors", errors)):
        with (output / f"{split}-{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("file", "expected", "prediction", "shown", "score"))
            writer.writerows(results)
    print(log, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, nargs="+")
    parser.add_argument("--split", required=True, choices=("val", "test"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allow-missing-classes", action="store_true", help="Cho phép tập đánh giá thiếu một số lớp")
    args = parser.parse_args()
    try:
        evaluate(args.model, args.data, args.split, args.output, args.allow_missing_classes)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

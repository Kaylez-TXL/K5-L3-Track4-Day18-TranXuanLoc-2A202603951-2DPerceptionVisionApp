"""Train on train folders and select a confidence threshold on validation."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stationery_model import OWN_ROOT, PILOT_MODEL, PUBLIC_ROOTS, WORDS, features, image_paths, open_image, probabilities


def examples(rows, augment=False):
    vectors, labels = [], []
    for path, label in rows:
        image = open_image(path)
        variants = [image]
        if augment:
            variants.extend((ImageOps.mirror(image), image.rotate(90, expand=True)))
        for variant in variants:
            vectors.append(features(variant))
            labels.append(label)
    return np.stack(vectors), np.array(labels)


def validation_scores(model, x_val, y_val):
    scores = model.predict_proba(x_val)
    correct = model.classes_[scores.argmax(axis=1)] == y_val
    confidence = scores.max(axis=1)
    thresholds = []
    for threshold in (0.45, 0.55, 0.65, 0.75):
        accepted = confidence >= threshold
        accuracy = float(correct[accepted].mean()) if accepted.any() else None
        # Incorrect answers cost one point, skipped answers cost 0.35 points.
        cost = float((np.count_nonzero(accepted & ~correct) + 0.35 * np.count_nonzero(~accepted)) / len(y_val))
        thresholds.append({"threshold": threshold, "coverage": float(accepted.mean()), "accepted_accuracy": accuracy,
                           "app_accuracy": float((accepted & correct).mean()), "cost": cost})
    return float(correct.mean()), thresholds


def train(output, own_root):
    started = perf_counter()
    roots = (*PUBLIC_ROOTS, own_root)
    for root in PUBLIC_ROOTS:
        if not root.is_dir():
            raise ValueError(f"Thiếu thư mục dữ liệu {root}")
    train_rows = [row for root in roots for row in image_paths(root, "train")]
    val_rows = [row for root in roots for row in image_paths(root, "val")]
    for split, rows in (("train", train_rows), ("val", val_rows)):
        missing = WORDS.keys() - {label for _, label in rows}
        if missing:
            raise ValueError(f"Tập {split} thiếu lớp {', '.join(sorted(missing))}")

    train_hashes = {sha256(path.read_bytes()).hexdigest() for path, _ in train_rows}
    val_hashes = set()
    for path, _ in val_rows:
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in train_hashes:
            raise ValueError(f"Ảnh val trùng ảnh train: {path}")
        val_hashes.add(digest)

    x_train, y_train = examples(train_rows, augment=True)
    x_val, y_val = examples(val_rows)
    scaler = StandardScaler().fit(x_train)
    x_train = scaler.transform(x_train)
    x_val = scaler.transform(x_val)
    models = []
    comparison = []
    for c in (0.003, 0.1):
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=1000).fit(x_train, y_train)
        top1, thresholds = validation_scores(model, x_val, y_val)
        models.append(model)
        comparison.append({"C": c, "top1_accuracy": top1, "thresholds": thresholds,
                           "best": min(thresholds, key=lambda row: row["cost"])})
    index = min(range(len(comparison)), key=lambda candidate: comparison[candidate]["best"]["cost"])
    model = models[index]
    selected = comparison[index]
    chosen = selected["best"]

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "model.npz", labels=model.classes_.astype(str), threshold=chosen["threshold"],
                        coefficients=model.coef_, intercept=model.intercept_, mean=scaler.mean_, scale=scaler.scale_,
                        used_hashes=sorted(train_hashes | val_hashes))
    log = {
        "train": dict(Counter(label for _, label in train_rows)),
        "own_train_images": len(image_paths(own_root, "train")),
        "augmented_train_examples": len(y_train),
        "val": dict(Counter(label for _, label in val_rows)),
        "val_top1_accuracy": selected["top1_accuracy"],
        "chosen_C": selected["C"],
        "chosen_threshold": chosen["threshold"],
        "val_app_accuracy": chosen["app_accuracy"],
        "comparison": comparison,
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (output / "train-log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PILOT_MODEL.parent)
    parser.add_argument("--own-root", type=Path, default=OWN_ROOT)
    args = parser.parse_args()
    try:
        train(args.output, args.own_root)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

"""Compare one training augmentation on the same public validation images."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from stationery_model import OWN_ROOT, PUBLIC_ROOTS, WORDS, features, image_paths, open_image
from train_stationery import examples


def contexts(root, source, split):
    """Read more real background around each box, clipped to the source image."""
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Split"] != split:
                continue
            with Image.open(source / row["Source"]) as image:
                left, top, right, bottom = map(int, row["BoxXYXY"].split())
                margin_x = (right - left + 1) // 2
                margin_y = (bottom - top + 1) // 2
                box = (max(0, left - margin_x), max(0, top - margin_y),
                       min(image.width, right + margin_x), min(image.height, bottom + margin_y))
                yield root / row["File"], image.crop(box).convert("RGB")


def metrics(model, scaler, images, expected, threshold):
    scores = model.predict_proba(scaler.transform(images))
    predicted = model.classes_[scores.argmax(axis=1)]
    accepted = scores.max(axis=1) >= threshold
    correct = predicted == expected
    return {
        "images": len(expected),
        "top1_correct": int(correct.sum()),
        "correct_answers": int((accepted & correct).sum()),
        "wrong_answers": int((accepted & ~correct).sum()),
        "rejected": int((~accepted).sum()),
        "correct_by_class": {label: int((accepted & correct & (expected == label)).sum()) for label in WORDS},
    }


def run(sources, output):
    train_rows = [row for root in (*PUBLIC_ROOTS, OWN_ROOT) for row in image_paths(root, "train")]
    val_rows = [row for root in PUBLIC_ROOTS for row in image_paths(root, "val")]
    train_context = {path: features(img.rotate(90, expand=True))
                     for root, source in zip(PUBLIC_ROOTS, sources) for path, img in contexts(root, source, "train")}
    val_context = {path: features(img)
                   for root, source in zip(PUBLIC_ROOTS, sources) for path, img in contexts(root, source, "val")}
    public_train_paths = {path for path, _ in train_rows if path.is_relative_to(Path("dataset/public"))}
    if train_context.keys() != public_train_paths or val_context.keys() != {path for path, _ in val_rows}:
        raise ValueError("Manifest không khớp các ảnh train hoặc val công khai.")

    baseline, y_train = examples(train_rows, augment=True)
    with_context = baseline.copy()
    # The existing row order interleaves original, horizontal flip and 90-degree rotation.
    for index, (path, _) in enumerate(train_rows):
        if path in train_context:
            with_context[index * 3 + 2] = train_context[path]
    tight_val, y_val = examples(val_rows)
    wide_val = np.stack([val_context[path] for path, _ in val_rows])

    settings = {"C": 0.003, "class_weight": "balanced", "max_iter": 1000}
    threshold = 0.55
    result = {
        "model": {**settings, "threshold": threshold},
        "training_images": len(train_rows),
        "training_examples_per_variant": len(y_train),
        "training_views_replaced_with_context": len(train_context),
        "validation_images": len(val_rows),
        "validation_classes": {label: int((y_val == label).sum()) for label in WORDS},
        "runs": {},
    }
    for name, vectors in (("baseline", baseline), ("context", with_context)):
        scaler = StandardScaler().fit(vectors)
        model = LogisticRegression(**settings).fit(scaler.transform(vectors), y_train)
        result["runs"][name] = {
            "tight_validation": metrics(model, scaler, tight_val, y_val, threshold),
            "context_validation": metrics(model, scaler, wide_val, y_val, threshold),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--office-source", type=Path, required=True)
    parser.add_argument("--backpack-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("docs/bonus-validation.json"))
    args = parser.parse_args()
    try:
        run((args.office_source, args.backpack_source), args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()

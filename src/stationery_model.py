"""Image features, dataset layout and inference shared by training and the app."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


WORDS = {
    "backpack": ("Ba lô", "Backpack", "双肩包", "shuāngjiānbāo"),
    "ballpen": ("Bút bi", "Ballpoint pen", "圆珠笔", "yuánzhūbǐ"),
    "eraser": ("Tẩy", "Eraser", "橡皮", "xiàngpí"),
    "pencil": ("Bút chì", "Pencil", "铅笔", "qiānbǐ"),
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CELLS = np.arange(64).reshape(8, 8).repeat(8, axis=0).repeat(8, axis=1)
PUBLIC_ROOTS = (Path("dataset/public/office-items"), Path("dataset/public/ssd-backpacks"))
OWN_ROOT = Path("dataset/self-captured")
PILOT_MODEL = Path("runs/stationery-public/model.npz")
FINAL_MODEL = Path("models/stationery-final/model.npz")


def image_paths(root, split):
    return [
        (path, label)
        for label in WORDS
        for path in sorted((root / split / label).glob("*"))
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]


def open_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def features(image):
    """Describe local edge directions, coarse color and aspect ratio."""
    width, height = image.size
    pixels = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    gray = pixels.mean(axis=2)
    dy, dx = np.gradient(gray)
    strength = np.hypot(dx, dy)
    direction = (np.arctan2(dy, dx) % np.pi) * (9 / np.pi)
    # Accumulate edge strength into adjacent direction bins, in 8x8 cells.
    lower = np.floor(direction).astype(int)
    blend = direction - lower
    hist = np.bincount((CELLS * 9 + lower % 9).ravel(), (strength * (1 - blend)).ravel(), minlength=576)
    hist += np.bincount((CELLS * 9 + (lower + 1) % 9).ravel(), (strength * blend).ravel(), minlength=576)
    hist = hist.reshape(64, 9)
    hist /= np.sqrt((hist ** 2).sum(axis=1, keepdims=True) + 0.01)
    color = pixels.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3))
    aspect_ratio = np.clip(np.log(width / height), -3, 3)
    return np.concatenate((hist.ravel(), color.ravel(), [aspect_ratio])).astype(np.float32)


def probabilities(vectors, coefficients, intercept, mean, scale):
    scores = ((vectors - mean) / scale) @ coefficients.T + intercept
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class Classifier:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.labels = model["labels"]
            self.threshold = float(model["threshold"].item())
            self.parameters = tuple(model[name] for name in ("coefficients", "intercept", "mean", "scale"))
            self.used_hashes = set(model["used_hashes"].tolist())

    def predict(self, image):
        scores = probabilities(features(image), *self.parameters)
        index = int(scores.argmax())
        return str(self.labels[index]), float(scores[index])

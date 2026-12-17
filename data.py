import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    IMAGE_SIZE, INPUT_SCALE, RAW_DIR, ZIP_PATH, LABELS_PATH, CLASS_TO_ID
)


def extract_dataset():
    if not RAW_DIR.exists() or not any(RAW_DIR.rglob("*.csv")):
        if not ZIP_PATH.exists():
            raise FileNotFoundError(
                f"Не знайдено {ZIP_PATH}. Покладіть R0_S64_only.zip у папку data."
            )
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            archive.extractall(RAW_DIR)


def read_matrix(path):
    matrix = pd.read_csv(path, header=None, sep=";", engine="python").values
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"{path}: очікується 64x64, отримано {matrix.shape}")
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    # Не обрізаємо значення до 1 після ділення на 30.
    matrix = np.clip(matrix / INPUT_SCALE, 0.0, 1.0)
    return matrix


def load_dataset():
    extract_dataset()
    labels = pd.read_csv(LABELS_PATH)

    required = {"relative_path", "class_name", "annotated"}
    if not required.issubset(labels.columns):
        raise ValueError(f"У image_labels.csv бракує колонок: {required - set(labels.columns)}")

    labels = labels[
        labels["annotated"].astype(str).str.lower().isin(["true", "1"])
    ].copy()

    images, targets, paths = [], [], []
    for row in labels.itertuples(index=False):
        if row.class_name not in CLASS_TO_ID:
            continue

        # Відносний шлях у CSV починається після каталогу R0_S64.
        relative = str(row.relative_path).replace("\\", "/")
        matrix_path = RAW_DIR / "R0_S64" / relative
        if not matrix_path.exists():
            # Додатковий пошук за повним суфіксом, без неоднозначного пошуку лише filename.
            matches = [
                p for p in RAW_DIR.rglob(Path(relative).name)
                if p.as_posix().endswith(relative)
            ]
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Не вдалося однозначно знайти {relative}; знайдено: {len(matches)}"
                )
            matrix_path = matches[0]

        images.append(read_matrix(matrix_path))
        targets.append(CLASS_TO_ID[row.class_name])
        paths.append(relative)

    x = np.asarray(images, dtype=np.float32)[..., None]
    y = np.asarray(targets, dtype=np.float32)

    if len(x) == 0:
        raise RuntimeError("Не завантажено жодної матриці.")
    return x, y, paths


def rotate_augment(x, y):
    """
    Розширює лише тренувальну вибірку всіма 8 симетріями квадратної матриці:
    0/90/180/270 градусів та віддзеркалення.
    Пікселі не інтерполюються, тому форма матриці зберігається точно.
    """
    xs, ys = [], []
    for image, label in zip(x, y):
        base = image[:, :, 0]
        for k in range(4):
            rotated = np.rot90(base, k)
            xs.append(rotated[..., None])
            ys.append(label)

            flipped = np.fliplr(rotated)
            xs.append(flipped[..., None])
            ys.append(label)

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

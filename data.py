import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    IMAGE_SIZE,
    INPUT_SCALE,
    RAW_DIR,
    ZIP_PATH,
    LABELS_PATH,
    CENTERS_PATH,
    CLASS_TO_ID,
    HEATMAP_SIGMA,
)


def extract_dataset():
    if not RAW_DIR.exists() or not any(RAW_DIR.rglob("*.csv")):
        if not ZIP_PATH.exists():
            raise FileNotFoundError(f"Не знайдено архів: {ZIP_PATH}")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            archive.extractall(RAW_DIR)


def read_matrix(path):
    a = pd.read_csv(path, header=None, sep=";", engine="python").values
    a = np.asarray(a, dtype=np.float32)
    if a.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"{path}: очікується 64x64, отримано {a.shape}")
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(a / INPUT_SCALE, 0.0, 1.0)


def make_heatmap(points, sigma=HEATMAP_SIGMA):
    yy, xx = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    heat = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for x, y in points:
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
        heat = np.maximum(heat, g)
    return heat


def load_dataset():
    extract_dataset()
    labels = pd.read_csv(LABELS_PATH)
    centers = pd.read_csv(CENTERS_PATH)

    required_l = {"filename", "relative_path", "class_name", "object_count", "annotated"}
    required_c = {"relative_path", "center_x", "center_y"}
    if not required_l.issubset(labels.columns):
        raise ValueError(f"У image_labels.csv бракує колонок: {required_l - set(labels.columns)}")
    if not required_c.issubset(centers.columns):
        raise ValueError(f"У centers.csv бракує колонок: {required_c - set(centers.columns)}")

    labels = labels[labels["annotated"].astype(str).str.lower().isin(["true", "1"])].copy()
    center_groups = {str(k).replace("\\\\", "/"): g for k, g in centers.groupby("relative_path")}

    xs, classes, counts, heatmaps, paths, points_all = [], [], [], [], [], []
    for row in labels.itertuples(index=False):
        if row.class_name not in CLASS_TO_ID:
            continue
        rel = str(row.relative_path).replace("\\\\", "/")
        matrix_path = RAW_DIR / "R0_S64" / rel
        if not matrix_path.exists():
            matches = [p for p in RAW_DIR.rglob(Path(rel).name) if p.as_posix().endswith(rel)]
            if len(matches) != 1:
                raise FileNotFoundError(f"Неоднозначний/відсутній файл {rel}: {len(matches)} збігів")
            matrix_path = matches[0]

        group = center_groups.get(rel)
        if group is None:
            raise ValueError(f"Для {rel} немає рядків у centers.csv")
        pts = group[["center_x", "center_y"]].to_numpy(dtype=np.float32)
        n = int(row.object_count)
        if len(pts) != n:
            raise ValueError(f"{rel}: object_count={n}, але центрів у CSV={len(pts)}")
        if not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts >= IMAGE_SIZE):
            raise ValueError(f"{rel}: координати центрів поза межами матриці")

        xs.append(read_matrix(matrix_path))
        classes.append(CLASS_TO_ID[row.class_name])
        counts.append(n - 1)
        heatmaps.append(make_heatmap(pts))
        paths.append(rel)
        points_all.append(pts)

    if not xs:
        raise RuntimeError("Не завантажено жодної матриці")

    # Store in NCHW format (N, 1, H, W) for PyTorch Conv2d.
    return (
        np.asarray(xs, dtype=np.float32)[:, None, :, :],
        np.asarray(classes, dtype=np.int64),
        np.asarray(counts, dtype=np.int64),
        np.asarray(heatmaps, dtype=np.float32)[:, None, :, :],
        paths,
        points_all,
    )


def transform_points(points, k, flip):
    p = np.asarray(points, dtype=np.float32).copy()
    x, y = p[:, 0].copy(), p[:, 1].copy()
    if k == 1:
        x, y = y, IMAGE_SIZE - 1 - x
    elif k == 2:
        x, y = IMAGE_SIZE - 1 - x, IMAGE_SIZE - 1 - y
    elif k == 3:
        x, y = IMAGE_SIZE - 1 - y, x
    if flip:
        x = IMAGE_SIZE - 1 - x
    return np.stack([x, y], axis=1)


def augment_training(x, classes, counts, points_all):
    ax, ac, an, ah = [], [], [], []
    for image, cls, count, points in zip(x, classes, counts, points_all):
        plane = image[0]
        for k in range(4):
            rotated = np.rot90(plane, k)
            for flip in (False, True):
                transformed = np.fliplr(rotated) if flip else rotated
                pts = transform_points(points, k, flip)
                ax.append(transformed[None, :, :])
                ac.append(cls)
                an.append(count)
                ah.append(make_heatmap(pts)[None, :, :])
    return (
        np.asarray(ax, dtype=np.float32),
        np.asarray(ac, dtype=np.int64),
        np.asarray(an, dtype=np.int64),
        np.asarray(ah, dtype=np.float32),
    )


class MultitaskDataset(Dataset):
    def __init__(self, x, cls, count, heat):
        self.x = torch.from_numpy(x)
        self.cls = torch.from_numpy(cls).float()
        self.count = torch.from_numpy(count).long()
        self.heat = torch.from_numpy(heat)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.cls[idx], self.count[idx], self.heat[idx]
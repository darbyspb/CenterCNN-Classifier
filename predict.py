import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import IMAGE_SIZE, INPUT_SCALE, MODEL_PATH, ID_TO_CLASS


def read_raw_matrix(path):
    """Зчитує початкову матрицю висот без нормалізації для візуалізації."""
    matrix = pd.read_csv(path, header=None, sep=";", engine="python").values
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Очікується матриця {IMAGE_SIZE}x{IMAGE_SIZE}, отримано {matrix.shape}"
        )
    return np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)


def prepare_model_input(raw_matrix):
    """Готує матрицю у форматі, який очікує CNN."""
    normalized = np.clip(raw_matrix / INPUT_SCALE, 0.0, 1.0)
    return normalized[None, ..., None]


def find_peaks(heatmap, n, min_distance=4):
    """Greedy non-maximum suppression на карті центрів 64x64."""
    work = heatmap.copy()
    found = []
    for _ in range(n):
        flat = int(np.argmax(work))
        y, x = np.unravel_index(flat, work.shape)
        score = float(work[y, x])
        if score <= 0:
            break
        found.append((x, y, score))
        y0, y1 = max(0, y - min_distance), min(work.shape[0], y + min_distance + 1)
        x0, x1 = max(0, x - min_distance), min(work.shape[1], x + min_distance + 1)
        work[y0:y1, x0:x1] = 0
    return found


def save_visualization(raw_matrix, peaks, predicted_class, p_united, count,
                       count_probs, csv_path, output_dir):
    """Зберігає 2D-карту та 3D-поверхню висот з передбаченими центрами."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = Path(csv_path)
    output_path = output_dir / f"{source_path.stem}_prediction.png"

    y_grid, x_grid = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE]
    fig = plt.figure(figsize=(15, 6), constrained_layout=True)
    fig.suptitle(
        f"{source_path.name}\nКлас: {predicted_class} | Об'єктів: {count} | "
        f"P(United): {p_united:.3f}",
        fontsize=13,
    )

    ax2d = fig.add_subplot(1, 2, 1)
    image = ax2d.imshow(raw_matrix, cmap="viridis", origin="upper",
                        interpolation="nearest")
    fig.colorbar(image, ax=ax2d, label="Висота")
    ax2d.set_title("2D карта висот із predicted центрами")
    ax2d.set_xlabel("X — стовпець")
    ax2d.set_ylabel("Y — рядок")
    ax2d.set_xlim(-0.5, IMAGE_SIZE - 0.5)
    ax2d.set_ylim(IMAGE_SIZE - 0.5, -0.5)
    ax2d.set_aspect("equal")

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    surface = ax3d.plot_surface(x_grid, y_grid, raw_matrix, cmap="viridis",
                                linewidth=0, antialiased=True, alpha=0.9)
    fig.colorbar(surface, ax=ax3d, shrink=0.65, pad=0.1, label="Висота")
    ax3d.set_title("3D поверхня висот із predicted центрами")
    ax3d.set_xlabel("X — стовпець")
    ax3d.set_ylabel("Y — рядок")
    ax3d.set_zlabel("Висота")
    ax3d.set_xlim(0, IMAGE_SIZE - 1)
    ax3d.set_ylim(IMAGE_SIZE - 1, 0)

    for index, (x, y, score) in enumerate(peaks, start=1):
        z = float(raw_matrix[y, x])
        ax2d.scatter(x, y, marker="x", s=150, linewidths=3, color="red",
                     label="Predicted center" if index == 1 else None)
        ax2d.annotate(
            f"{index}: ({x}, {y})", (x, y), xytext=(6, 7),
            textcoords="offset points", color="white", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6),
        )
        ax3d.scatter(x, y, z, marker="X", s=100, color="red",
                     edgecolors="black", depthshade=False)
        ax3d.text(x, y, z, f"  {index}: ({x}, {y})", color="black", fontsize=8)

    if peaks:
        ax2d.legend(loc="upper right")

    probability_text = " | ".join(
        f"{i}: {float(prob):.2f}" for i, prob in enumerate(count_probs, start=1)
    )
    fig.text(0.5, 0.005, f"Ймовірності кількості (1–4): {probability_text}",
             ha="center", fontsize=9)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Single/United + кількість + центри + візуалізація"
    )
    parser.add_argument("csv_path", help="Шлях до CSV матриці 64x64")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--output-dir", default="predictions",
        help="Папка для збереження зображень (за замовчуванням: predictions)",
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Модель не знайдена. Спочатку запустіть python train.py"
        )

    raw_matrix = read_raw_matrix(args.csv_path)
    model = tf.keras.models.load_model(MODEL_PATH)
    result = model.predict(prepare_model_input(raw_matrix), verbose=0)

    p_united = float(result["class_output"][0, 0])
    cls_id = 1 if p_united >= args.threshold else 0
    predicted_class = ID_TO_CLASS[cls_id]
    count_probs = result["count_output"][0]
    count = int(np.argmax(count_probs)) + 1
    heat = result["heatmap_output"][0, :, :, 0]
    peaks = find_peaks(heat, count)

    print(f"Клас: {predicted_class}")
    print(f"P(United): {p_united:.4f} | поріг: {args.threshold:.2f}")
    print(f"Прогнозована кількість об'єктів: {count}")
    print("Ймовірності кількості:")
    for i, prob in enumerate(count_probs, start=1):
        print(f"  {i}: {float(prob):.4f}")
    print("Прогнозовані центри (X=стовпець, Y=рядок):")
    for i, (x, y, score) in enumerate(peaks, start=1):
        print(f"  Центр {i}: X={x}, Y={y}, heatmap={score:.3f}")
    if len(peaks) != count:
        print("УВАГА: не вдалося виділити очікувану кількість піків карти центрів.")

    image_path = save_visualization(
        raw_matrix, peaks, predicted_class, p_united, count, count_probs,
        args.csv_path, args.output_dir,
    )
    print(f"\nВізуалізацію збережено: {image_path.resolve()}")


if __name__ == "__main__":
    main()

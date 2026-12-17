import argparse
import numpy as np
import pandas as pd
import tensorflow as tf

from config import IMAGE_SIZE, INPUT_SCALE, MODEL_PATH, ID_TO_CLASS, DEFAULT_THRESHOLD


def read_matrix(path):
    matrix = pd.read_csv(path, header=None, sep=";", engine="python").values
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Очікується 64x64, отримано {matrix.shape}")
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = np.clip(matrix / INPUT_SCALE, 0.0, 1.0)
    return matrix[None, ..., None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Шлях до CSV матриці 64x64")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Модель не знайдена. Спочатку запустіть python train.py")

    model = tf.keras.models.load_model(MODEL_PATH)
    x = read_matrix(args.csv_path)
    probability = float(model.predict(x, verbose=0)[0, 0])

    class_id = 1 if probability >= args.threshold else 0
    print(f"Клас: {ID_TO_CLASS[class_id]}")
    print(f"Ймовірність United: {probability:.4f}")
    print(f"Поріг United: {args.threshold:.2f}")

    if 0.40 <= probability <= 0.60:
        print("УВАГА: прогноз невпевнений, результат близький до порога.")
    elif probability < 0.20 or probability > 0.80:
        print("Впевненість моделі за її оцінкою висока, але це не гарантія правильності.")


if __name__ == "__main__":
    main()

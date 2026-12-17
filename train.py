import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from config import (
    RANDOM_SEED, TEST_SIZE, EPOCHS, BATCH_SIZE, MODEL_DIR, MODEL_PATH,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE
)
from data import load_dataset, rotate_augment
from model import build_model


def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x, y, paths = load_dataset()
    indices = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        indices, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    x_train_original, y_train_original = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]

    # Важливо: спочатку ділимо оригінали, а потім обертаємо тільки train.
    # Так обернуті копії одного зображення не потрапляють одночасно у train і validation.
    x_train, y_train = rotate_augment(x_train_original, y_train_original)

    counts = np.bincount(y_train.astype(int), minlength=2)
    total = counts.sum()
    class_weight = {
        0: total / (2.0 * max(counts[0], 1)),
        1: total / (2.0 * max(counts[1], 1)),
    }

    print(f"Усього оригіналів: {len(x)}")
    print(f"Train до augmentation: {len(train_idx)}")
    print(f"Train після augmentation: {len(x_train)}")
    print(f"Validation: {len(val_idx)}")
    print(f"Train Single/United після augmentation: {counts.tolist()}")
    print(f"Class weights: {class_weight}")
    print(f"Validation Single/United: {np.bincount(y_val.astype(int), minlength=2).tolist()}")

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc", mode="max",
            factor=0.5, patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_auc", mode="max",
            save_best_only=True, verbose=1
        ),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        class_weight=class_weight,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    model.save(MODEL_PATH)

    probabilities = model.predict(x_val, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(int)

    print("\n=== VALIDATION REPORT (threshold=0.50) ===")
    print(classification_report(
        y_val.astype(int), predictions,
        labels=[0, 1], target_names=["Single", "United"],
        zero_division=0
    ))
    print("Confusion matrix [Single, United]:")
    print(confusion_matrix(y_val.astype(int), predictions, labels=[0, 1]))

    try:
        auc = float(roc_auc_score(y_val, probabilities))
    except ValueError:
        auc = None
    print("Validation AUC:", auc)

    report = {
        "validation_paths": [paths[i] for i in val_idx],
        "y_true": y_val.astype(int).tolist(),
        "probability_united": probabilities.astype(float).tolist(),
        "prediction_threshold_0_5": predictions.tolist(),
        "auc": auc,
    }
    with open(MODEL_DIR / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\nМодель збережено: {MODEL_PATH}")


if __name__ == "__main__":
    main()

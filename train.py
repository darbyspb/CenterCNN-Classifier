import json
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import (RANDOM_SEED, TEST_SIZE, EPOCHS, BATCH_SIZE, MODEL_DIR,
                    MODEL_PATH, EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE)
from data import load_dataset, augment_training
from model import build_model

def main():
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x, cls, count, heat, paths, points = load_dataset()
    idx = np.arange(len(cls))
    tr, va = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_SEED,
                              stratify=cls)
    xtr, ctr, ntr, htr = augment_training(x[tr], cls[tr], count[tr],
                                          [points[i] for i in tr])
    xva = x[va]
    ytr = {"class_output": ctr.astype(np.float32),
           "count_output": ntr,
           "heatmap_output": htr}
    yva = {"class_output": cls[va].astype(np.float32),
           "count_output": count[va],
           "heatmap_output": heat[va]}

    print(f"Оригінальних матриць: {len(x)}")
    print(f"Train originals: {len(tr)}; після augmentation: {len(xtr)}")
    print(f"Validation originals: {len(va)}")
    print("Розподіл object_count (усі дані):",
          {i+1: int(np.sum(count == i)) for i in range(4)})
    print("Перевірка: координати центрів трансформуються разом із матрицями.")

    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ]
    model.fit(xtr, ytr, validation_data=(xva, yva), epochs=EPOCHS,
              batch_size=BATCH_SIZE, callbacks=callbacks, shuffle=True, verbose=1)
    model.save(MODEL_PATH)

    pred = model.predict(xva, verbose=0)
    pclass = pred["class_output"].reshape(-1)
    yclass = cls[va]
    class_pred = (pclass >= 0.5).astype(int)
    count_pred = np.argmax(pred["count_output"], axis=1) + 1
    count_true = count[va] + 1

    print("\\n=== CLASS VALIDATION (threshold=0.50) ===")
    print(classification_report(yclass, class_pred, labels=[0,1],
                                target_names=["Single","United"], zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(yclass, class_pred, labels=[0,1]))
    print(f"Class accuracy: {accuracy_score(yclass, class_pred):.4f}")
    print(f"Count exact accuracy: {accuracy_score(count_true, count_pred):.4f}")
    print("Count true/predicted:")
    for t, p in zip(count_true, count_pred):
        print(f"  {t} -> {p}")

    report = {
        "validation_paths": [paths[i] for i in va],
        "class_true": yclass.astype(int).tolist(),
        "class_probability_united": pclass.astype(float).tolist(),
        "class_prediction_threshold_0_5": class_pred.tolist(),
        "count_true": count_true.astype(int).tolist(),
        "count_predicted": count_pred.astype(int).tolist(),
    }
    with open(MODEL_DIR / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Модель збережено: {MODEL_PATH}")

if __name__ == "__main__":
    main()

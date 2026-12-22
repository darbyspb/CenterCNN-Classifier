import json
import time
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import (RANDOM_SEED, TEST_SIZE, EPOCHS, BATCH_SIZE, MODEL_DIR,
                    MODEL_PATH, EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE)
from data import load_dataset, augment_training
from model import build_model


class StageTimer:
    def __init__(self) -> None:
        self.durations: dict[str, float] = {}
        self.start_total = time.perf_counter()

    def measure(self, name: str):
        durations = self.durations

        class _TimerContext:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, exc_type, exc_val, exc_tb):
                elapsed = time.perf_counter() - self.t0
                durations[name] = durations.get(name, 0.0) + elapsed
                print(f"[TIMER] {name}: {elapsed:.3f}s")

        return _TimerContext()

    def total_elapsed(self) -> float:
        return time.perf_counter() - self.start_total


class EpochTimingCallback(tf.keras.callbacks.Callback):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, float | int | None]] = []
        self._epoch_start: float = 0.0

    def on_epoch_begin(self, epoch: int, logs=None) -> None:
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        elapsed = time.perf_counter() - self._epoch_start
        logs = logs or {}
        record = {
            "epoch": epoch + 1,
            "duration_sec": round(elapsed, 4),
            "loss": float(logs["loss"]) if "loss" in logs else None,
            "val_loss": float(logs["val_loss"]) if "val_loss" in logs else None,
        }
        self.records.append(record)
        loss_str = f"{record['loss']:.4f}" if record["loss"] is not None else "n/a"
        val_str = f"{record['val_loss']:.4f}" if record["val_loss"] is not None else "n/a"
        print(f"\n[EPOCH TIMER] epoch {epoch + 1}: {elapsed:.3f}s | loss={loss_str} | val_loss={val_str}")

def main():
    timer = StageTimer()
    epoch_timer = EpochTimingCallback()

    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with timer.measure("load_dataset"):
        x, cls, count, heat, paths, points = load_dataset()

    with timer.measure("train_val_split_and_prepare"):
        idx = np.arange(len(cls))
        tr, va = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_SEED,
                                  stratify=cls)

    with timer.measure("augment_training"):
        xtr, ctr, ntr, htr = augment_training(x[tr], cls[tr], count[tr],
                                              [points[i] for i in tr])

    with timer.measure("build_targets"):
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

    with timer.measure("build_model"):
        model = build_model()
    model.summary()

    callbacks = [
        epoch_timer,
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ]

    with timer.measure("model_fit"):
        model.fit(xtr, ytr, validation_data=(xva, yva), epochs=EPOCHS,
                  batch_size=BATCH_SIZE, callbacks=callbacks, shuffle=True, verbose=1)

    with timer.measure("model_save"):
        model.save(MODEL_PATH)

    with timer.measure("validation_predict_and_metrics"):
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

    with timer.measure("write_validation_report"):
        report = {
            "validation_paths": [paths[i] for i in va],
            "class_true": yclass.astype(int).tolist(),
            "class_probability_united": pclass.astype(float).tolist(),
            "class_prediction_threshold_0_5": class_pred.tolist(),
            "count_true": count_true.astype(int).tolist(),
            "count_predicted": count_pred.astype(int).tolist(),
            "timing_seconds": timer.durations,
            "epoch_timings": epoch_timer.records,
        }
        with open(MODEL_DIR / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== EPOCH TIMINGS ===")
    for rec in epoch_timer.records:
        loss_str = f"{rec['loss']:.4f}" if rec["loss"] is not None else "n/a"
        val_str = f"{rec['val_loss']:.4f}" if rec["val_loss"] is not None else "n/a"
        print(f"  epoch {rec['epoch']:>3}: {rec['duration_sec']:8.3f}s | loss={loss_str} | val_loss={val_str}")

    if epoch_timer.records:
        durations = [float(r["duration_sec"]) for r in epoch_timer.records]
        print(f"  avg_epoch: {np.mean(durations):.3f}s | min={np.min(durations):.3f}s | max={np.max(durations):.3f}s")

    total_s = timer.total_elapsed()
    print("\n=== TIMING SUMMARY ===")
    for stage, sec in timer.durations.items():
        pct = (sec / total_s * 100.0) if total_s > 0 else 0.0
        print(f"  {stage:<32} {sec:8.3f}s ({pct:5.1f}%)")
    print(f"  {'total_elapsed':<32} {total_s:8.3f}s (100.0%)")
    print(f"Модель збережено: {MODEL_PATH}")


if __name__ == "__main__":
    main()
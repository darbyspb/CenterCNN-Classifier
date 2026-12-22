import copy
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from config import (
    RANDOM_SEED,
    TEST_SIZE,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    L2_REG,
    MODEL_DIR,
    MODEL_PATH,
    EARLY_STOPPING_PATIENCE,
    REDUCE_LR_PATIENCE,
)
from data import load_dataset, augment_training, MultitaskDataset
from model import build_model


class StageTimer:
    def __init__(self):
        self.durations = {}
        self.start_total = time.perf_counter()

    def measure(self, name):
        durations = self.durations

        class _TimerContext:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, exc_type, exc_val, exc_tb):
                elapsed = time.perf_counter() - self.t0
                durations[name] = durations.get(name, 0.0) + elapsed
                print(f"[TIMER] {name}: {elapsed:.3f}s")

        return _TimerContext()

    def total_elapsed(self):
        return time.perf_counter() - self.start_total


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, bce_fn, ce_fn, mse_fn, device, use_amp, scaler):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0

    for x_b, cls_b, count_b, heat_b in loader:
        x_b = x_b.to(device, non_blocking=True)
        cls_b = cls_b.to(device, non_blocking=True)
        count_b = count_b.to(device, non_blocking=True)
        heat_b = heat_b.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x_b)
                loss_cls = bce_fn(out["class_logits"], cls_b)
                loss_cnt = ce_fn(out["count_logits"], count_b)
                loss_heat = mse_fn(out["heatmap_output"], heat_b)
                loss = 1.0 * loss_cls + 0.7 * loss_cnt + 8.0 * loss_heat

            if is_train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        bs = x_b.size(0)
        total_loss += float(loss.detach().item()) * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


def main():
    timer = StageTimer()
    set_seed(RANDOM_SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Using device: {device} (AMP={use_amp})")

    with timer.measure("load_dataset"):
        x, cls, count, heat, paths, points = load_dataset()

    with timer.measure("train_val_split_and_prepare"):
        idx = np.arange(len(cls))
        tr, va = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=cls)

    with timer.measure("augment_training"):
        xtr, ctr, ntr, htr = augment_training(x[tr], cls[tr], count[tr], [points[i] for i in tr])

    xva = x[va]
    train_ds = MultitaskDataset(xtr, ctr, ntr, htr)
    val_ds = MultitaskDataset(xva, cls[va], count[va], heat[va])

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, pin_memory=pin)

    with timer.measure("build_model"):
        model = build_model(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_REG)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=REDUCE_LR_PATIENCE, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    bce_fn = nn.BCEWithLogitsLoss()
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_weights = None
    epochs_no_improve = 0
    epoch_records = []

    with timer.measure("model_fit"):
        for epoch in range(EPOCHS):
            t0 = time.perf_counter()
            train_loss = run_epoch(
                model, train_loader, optimizer, bce_fn, ce_fn, mse_fn, device, use_amp, scaler
            )
            val_loss = run_epoch(
                model, val_loader, None, bce_fn, ce_fn, mse_fn, device, use_amp, scaler
            )
            elapsed = time.perf_counter() - t0
            scheduler.step(val_loss)

            record = {
                "epoch": epoch + 1,
                "duration_sec": round(elapsed, 4),
                "loss": float(train_loss),
                "val_loss": float(val_loss),
            }
            epoch_records.append(record)
            print(f"[EPOCH TIMER] epoch {epoch + 1}: {elapsed:.3f}s | loss={train_loss:.4f} | val_loss={val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())
                torch.save(best_weights, MODEL_PATH)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    with timer.measure("validation_predict_and_metrics"):
        model.eval()
        all_pclass, all_count_logits = [], []
        with torch.no_grad():
            for x_b, _, _, _ in val_loader:
                x_b = x_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(x_b)
                all_pclass.append(out["class_output"].float().cpu().numpy())
                all_count_logits.append(out["count_output"].float().cpu().numpy())

        pclass = np.concatenate(all_pclass).reshape(-1)
        count_probs = np.concatenate(all_count_logits, axis=0)

        yclass = cls[va]
        class_pred = (pclass >= 0.5).astype(int)
        count_pred = np.argmax(count_probs, axis=1) + 1
        count_true = count[va] + 1

        print("\n=== CLASS VALIDATION (threshold=0.50) ===")
        print(classification_report(yclass, class_pred, labels=[0, 1], target_names=["Single", "United"], zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(yclass, class_pred, labels=[0, 1]))
        print(f"Class accuracy: {accuracy_score(yclass, class_pred):.4f}")
        print(f"Count exact accuracy: {accuracy_score(count_true, count_pred):.4f}")

    with timer.measure("write_validation_report"):
        report = {
            "validation_paths": [paths[i] for i in va],
            "class_true": yclass.astype(int).tolist(),
            "class_probability_united": pclass.astype(float).tolist(),
            "class_prediction_threshold_0_5": class_pred.tolist(),
            "count_true": count_true.astype(int).tolist(),
            "count_predicted": count_pred.tolist(),
            "timing_seconds": timer.durations,
            "epoch_timings": epoch_records,
        }
        with open(MODEL_DIR / "validation_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Модель збережено: {MODEL_PATH}")


if __name__ == "__main__":
    main()
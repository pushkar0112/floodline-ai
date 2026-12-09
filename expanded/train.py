"""Resumable CPU training for the expanded surrogate.

    python -m expanded.train --arch dilated_residual_cnn --train-rows 14000 \
        --epochs 40 --tag arch_dilated_14k

Every epoch rewrites the history JSON and the last checkpoint, so an interrupted
run resumes with ``--resume`` without losing completed epochs or restarting the
learning-rate schedule.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import models
from .dataset import collect_index, loader
from .metrics import full_metrics, land_mask

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "expanded"
CHECKPOINTS = ROOT / "models" / "expanded"
VAL_ROWS = 4000
BATCH_SIZE = 128
# Measured on this i7-13650HX: 8 threads beat 14 in 12 of 18 configurations
# (see results/expanded/training_benchmark.json); 14 oversubscribes the
# memory-bound convolutions.
THREADS = 8


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def configure_threads(threads: int) -> None:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


@torch.no_grad()
def evaluate(model: torch.nn.Module, entries, batch_size: int = 128,
             limit: int | None = None) -> dict:
    model.eval()
    if limit is not None:
        entries = entries[:limit]
    predictions, targets, lands = [], [], []
    for features, target in loader(entries, batch_size=batch_size, shuffle=False):
        prediction = model(features)
        predictions.append(prediction.numpy())
        targets.append(target.numpy())
        lands.append(land_mask(features.numpy()))
    prediction = np.concatenate(predictions)[:, 0]
    target = np.concatenate(targets)[:, 0]
    land = np.concatenate(lands)
    metrics = full_metrics(prediction, target, land)
    metrics["rows"] = int(len(prediction))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="dilated_residual_cnn",
                        choices=sorted(models.REGISTRY))
    parser.add_argument("--train-rows", type=int, default=70_000,
                        help="plan prefix size; train rows = 70%% of it")
    parser.add_argument("--val-rows", type=int, default=VAL_ROWS)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    configure_threads(args.threads)

    train_entries = collect_index("train", max_plan_rows=args.train_rows)
    val_entries = collect_index("val")[:args.val_rows]
    if not train_entries:
        raise SystemExit("No training rows found; generate the dataset first.")
    print(f"train rows {len(train_entries)} | val rows {len(val_entries)} | "
          f"threads {torch.get_num_threads()}")

    model = models.build(args.arch)
    parameters = models.count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.02)

    history_path = RESULTS / f"history_{args.tag}.json"
    last_path = CHECKPOINTS / f"{args.tag}_last.pth"
    best_path = CHECKPOINTS / f"{args.tag}_best.pth"

    history: list[dict] = []
    best_mae = float("inf")
    best_epoch = -1
    start_epoch = 0

    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state.get("arch") != args.arch:
            raise SystemExit(f"Checkpoint arch {state.get('arch')} != {args.arch}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"] + 1
        best_mae = state.get("best_mae", best_mae)
        best_epoch = state.get("best_epoch", best_epoch)
        history = state.get("history", [])
        print(f"resumed {args.tag} at epoch {start_epoch} (best MAE "
              f"{best_mae * 1000:.3f} mm)")

    train_started = time.perf_counter()
    epochs_run = 0
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_started = time.perf_counter()
        total_loss = 0.0
        seen = 0
        for features, target in loader(train_entries, batch_size=args.batch_size,
                                       shuffle=True, seed=args.seed + epoch):
            land = 1.0 - features[:, 6:7]
            prediction = model(features)
            loss = models.masked_mse(prediction, target, land)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(features)
            seen += len(features)
        train_loss = total_loss / max(seen, 1)
        seconds = time.perf_counter() - epoch_started

        validation = evaluate(model, val_entries, batch_size=args.batch_size)
        scheduler.step()
        epochs_run += 1

        improved = validation["mae_m"] < best_mae - 1e-6
        if improved:
            best_mae = validation["mae_m"]
            best_epoch = epoch
            torch.save({
                "model": model.state_dict(), "arch": args.arch,
                "parameters": parameters, "channels": models.CHANNELS,
                "epoch": epoch, "val_mae_m": best_mae,
                "val_f1": validation["f1"], "train_rows": len(train_entries),
                "tag": args.tag, "seed": args.seed,
            }, best_path)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mae_mm": validation["mae_mm"],
            "val_rmse_mm": validation["rmse_mm"],
            "val_f1": validation["f1"],
            "val_iou": validation["iou"],
            "lr": scheduler.get_last_lr()[0],
            "seconds": round(seconds, 2),
            "samples_per_second": round(seen / seconds, 1),
            "best": improved,
        }
        history.append(record)
        print(f"epoch {epoch:3d} | loss {train_loss:.6f} | "
              f"val MAE {validation['mae_mm']:6.3f} mm | F1 {validation['f1']:.4f} | "
              f"{record['samples_per_second']:.0f} samples/s | "
              f"{seconds:.1f}s{'' if improved else ''}", flush=True)

        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "epoch": epoch,
            "best_mae": best_mae, "best_epoch": best_epoch, "arch": args.arch,
            "parameters": parameters, "history": history,
            "train_rows": len(train_entries), "tag": args.tag,
        }, last_path)
        history_path.write_text(json.dumps({
            "tag": args.tag, "arch": args.arch, "parameters": parameters,
            "train_rows": len(train_entries), "val_rows": len(val_entries),
            "epochs_planned": args.epochs, "epochs_done": len(history),
            "best_epoch": best_epoch, "best_val_mae_mm": best_mae * 1000,
            "threads": args.threads, "batch_size": args.batch_size,
            "lr": args.lr, "seed": args.seed,
            "wall_seconds": round(time.perf_counter() - train_started, 1),
            "records": history,
        }, indent=2), encoding="utf-8")

        if epoch - best_epoch >= args.patience:
            print(f"early stopping at epoch {epoch} "
                  f"(no improvement for {args.patience} epochs)")
            break

    duration = time.perf_counter() - train_started
    summary = {
        "tag": args.tag, "arch": args.arch, "parameters": parameters,
        "train_rows": len(train_entries), "epochs_run": epochs_run,
        "best_epoch": best_epoch, "best_val_mae_mm": best_mae * 1000,
        "duration_seconds": round(duration, 1),
        "duration_minutes": round(duration / 60, 2),
        "mean_samples_per_second": round(
            len(train_entries) * epochs_run / max(duration, 1e-9), 1),
        "threads": args.threads, "batch_size": args.batch_size,
        "lr": args.lr, "seed": args.seed,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_checkpoint": str(best_path.relative_to(ROOT)),
    }
    (RESULTS / f"summary_{args.tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{args.tag}: {epochs_run} epochs in {duration / 60:.2f} min | "
          f"best val MAE {best_mae * 1000:.3f} mm at epoch {best_epoch}")
    print(f"checkpoint {best_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

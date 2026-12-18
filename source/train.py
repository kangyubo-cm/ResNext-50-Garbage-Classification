"""Train ResNext-50 on the 6-class garbage dataset.

Example (Ascend NPU):
    python train.py --data-root data --epochs 40 --batch-size 64 --device auto
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn

from src.data import GARBAGE_CLASSES, build_dataloaders
from src.engine import evaluate, train_one_epoch
from src.model import build_model
from src.utils import (count_parameters, get_device, make_grad_scaler,
                       save_json, seed_everything)
from src.visualize import (plot_confusion_matrix, plot_training_curves,
                           save_prediction_samples)


class Tee:
    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.file = open(path, "a", encoding="utf-8", buffering=1)
        self.stdout = sys.stdout

    def write(self, data: str) -> None:
        self.stdout.write(data)
        self.file.write(data)

    def flush(self) -> None:
        self.stdout.flush()
        self.file.flush()


def parse_args():
    p = argparse.ArgumentParser(description="ResNext-50 garbage classification training")
    p.add_argument("--data-root", default="data")
    p.add_argument("--output-dir", default="runs/resnext50")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    p.add_argument("--pretrained", action="store_true",
                   help="initialise compatible layers from torchvision ImageNet weights")
    p.add_argument("--balanced-sampler", action="store_true",
                   help="oversample minority classes (recommended for 'trash')")
    p.add_argument("--randaugment", action="store_true")
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA/NPU)")
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--resume", default="")
    p.add_argument("--skip-test-eval", action="store_true")
    return p.parse_args()


def build_scheduler(optimizer, epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + torch.cos(torch.tensor(3.141592653589793 * progress)).item())

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def strip_arrays(result: Dict) -> Dict:
    return {k: v for k, v in result.items()
            if k not in ("probs", "targets", "preds", "paths")}


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.output_dir, "train.log"))

    seed_everything(args.seed)
    device = get_device(args.device)
    print(f"device: {device}")
    print(f"args: {vars(args)}")

    train_loader, test_loader, class_names, counts = build_dataloaders(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        img_size=args.img_size,
        balanced_sampler=args.balanced_sampler,
        randaugment=args.randaugment,
        pin_memory=device.type in ("cuda", "npu"),
    )
    print(f"class names: {class_names}")
    print(f"dataset counts: {counts}")

    model = build_model(num_classes=len(class_names), pretrained=args.pretrained).to(device)
    stats = count_parameters(model)
    print(f"parameters: {stats['total_params']:,} ({stats['size_mb_float32']:.2f} MB, float32)")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = make_grad_scaler(device, args.amp)

    start_epoch = 1
    best_top1 = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_top1 = ckpt.get("best_top1", 0.0)
        print(f"resumed from {args.resume} at epoch {start_epoch}, best top1={best_top1:.2f}")

    history: List[Dict] = []
    history_path = os.path.join(args.output_dir, "metrics.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "lr", "train_loss", "train_top1", "train_top5",
                           "val_loss", "val_top1", "val_top5", "seconds"]
        )
        writer.writeheader()

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch=epoch, scaler=scaler, amp=args.amp, grad_clip=args.grad_clip,
        )
        val_result = evaluate(model, test_loader, eval_criterion, device, class_names)
        scheduler.step()
        seconds = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_metrics["loss"], 4),
            "train_top1": round(train_metrics["top1"], 2),
            "train_top5": round(train_metrics["top5"], 2),
            "val_loss": round(float(val_result["loss"]), 4),
            "val_top1": round(float(val_result["top1"]), 2),
            "val_top5": round(float(val_result["top5"]), 2),
            "seconds": round(seconds, 1),
        }
        history.append(row)
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=list(row.keys())).writerow(row)
        print(
            f"epoch {epoch:03d}/{args.epochs:03d} | lr {row['lr']:.2e} | "
            f"train loss {row['train_loss']:.4f} acc@1 {row['train_top1']:.2f} | "
            f"val loss {row['val_loss']:.4f} acc@1 {row['val_top1']:.2f} "
            f"acc@5 {row['val_top5']:.2f} | {seconds:.1f}s",
            flush=True,
        )

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_top1": max(best_top1, float(val_result["top1"])),
            "args": vars(args),
            "class_names": class_names,
            "param_stats": stats,
        }
        torch.save(state, os.path.join(args.output_dir, "last.pt"))
        if float(val_result["top1"]) > best_top1:
            best_top1 = float(val_result["top1"])
            torch.save(state, os.path.join(args.output_dir, "best.pt"))
            print(f"  -> new best top-1: {best_top1:.2f}% (saved best.pt)")

    plot_training_curves(history, os.path.join(args.output_dir, "training_curves.png"))
    save_json(
        {"history": history, "best_val_top1": best_top1, "param_stats": stats},
        os.path.join(args.output_dir, "train_summary.json"),
    )

    if args.skip_test_eval:
        print("done. test evaluation skipped.")
        return

    # Final test evaluation with the best checkpoint.
    best_path = os.path.join(args.output_dir, "best.pt")
    if os.path.isfile(best_path):
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"loaded best checkpoint (epoch {ckpt['epoch']}, val top-1 {ckpt['best_top1']:.2f}%)")
    model.to(device)
    test_result = evaluate(model, test_loader, eval_criterion, device, class_names)
    print(
        f"TEST | top-1 {test_result['top1']:.2f}% | top-5 {test_result['top5']:.2f}% | "
        f"loss {float(test_result['loss']):.4f} | n={test_result['num_samples']}"
    )
    print("per-class:", test_result["per_class"])
    save_json(strip_arrays(test_result), os.path.join(args.output_dir, "test_metrics.json"))
    plot_confusion_matrix(test_result, os.path.join(args.output_dir, "confusion_matrix.png"))
    save_prediction_samples(test_result, os.path.join(args.output_dir, "samples"))
    print(f"results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

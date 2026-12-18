"""Evaluate a trained ResNext-50 checkpoint: top-1/top-5, per-class metrics,
confusion matrix and correct/wrong sample images.

Usage:
    python evaluate.py --checkpoint runs/resnext50/best.pt --data-root data \
        --out-dir runs/resnext50/eval
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn

from src.data import build_dataloaders
from src.engine import evaluate
from src.model import build_model
from src.utils import count_parameters, get_device, save_json
from src.visualize import (plot_confusion_matrix, save_prediction_samples)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ResNext-50 on garbage test set")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out-dir", default="runs/resnext50/eval")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--device", default="auto", choices=["auto", "npu", "cuda", "cpu"])
    p.add_argument("--num-correct", type=int, default=4)
    p.add_argument("--num-wrong", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(args.device)
    print(f"device: {device}")

    _, test_loader, class_names, counts = build_dataloaders(
        args.data_root, batch_size=args.batch_size, num_workers=args.workers,
        img_size=args.img_size, pin_memory=device.type in ("cuda", "npu"),
    )
    print(f"test counts: {counts['test']}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_class_names = ckpt.get("class_names")
    if state_class_names and list(state_class_names) != list(class_names):
        raise ValueError(f"checkpoint classes {state_class_names} != dataset classes {class_names}")

    model = build_model(num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"loaded {args.checkpoint} (epoch {ckpt.get('epoch')}, "
          f"val top-1 {ckpt.get('best_top1')})")
    print(f"parameters: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    result = evaluate(model, test_loader, criterion, device, class_names)
    print(f"TEST top-1: {result['top1']:.2f}%  top-5: {result['top5']:.2f}%  "
          f"loss: {float(result['loss']):.4f}  n={result['num_samples']}")
    for name, metrics in result["per_class"].items():
        print(f"  {name:10s} precision {metrics['precision']:6.2f}  "
              f"recall {metrics['recall']:6.2f}  f1 {metrics['f1']:6.2f}  "
              f"support {metrics['support']}")

    metrics = {k: v for k, v in result.items()
               if k not in ("probs", "targets", "preds", "paths")}
    save_json(metrics, os.path.join(args.out_dir, "test_metrics.json"))
    plot_confusion_matrix(result, os.path.join(args.out_dir, "confusion_matrix.png"))
    saved = save_prediction_samples(
        result, os.path.join(args.out_dir, "samples"),
        num_correct=args.num_correct, num_wrong=args.num_wrong,
    )
    print(f"saved samples: {saved}")
    print(f"results saved to {args.out_dir}")


if __name__ == "__main__":
    main()

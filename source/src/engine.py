"""Training / evaluation loops."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .utils import AverageMeter, accuracy, autocast_context

__all__ = ["train_one_epoch", "evaluate", "confusion_matrix"]


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    scaler=None,
    amp: bool = False,
    grad_clip: float = 5.0,
    log_interval: int = 20,
) -> Dict[str, float]:
    model.train()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp):
            logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        acc1, acc5 = accuracy(logits.detach().float(), targets, topk=(1, 5))
        n = images.size(0)
        loss_meter.update(loss.item(), n)
        top1_meter.update(acc1, n)
        top5_meter.update(acc5, n)

        if log_interval and (step + 1) % log_interval == 0:
            print(
                f"  epoch {epoch:03d} | iter {step + 1:04d}/{len(loader):04d} "
                f"| loss {loss_meter.avg:.4f} | top1 {top1_meter.avg:.2f}% "
                f"| top5 {top5_meter.avg:.2f}%",
                flush=True,
            )

    return {
        "loss": loss_meter.avg,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
        "steps": len(loader),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: Optional[nn.Module],
    device: torch.device,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Evaluate top-1 / top-5 accuracy and collect predictions for reports."""
    model.eval()
    loss_meter = AverageMeter()
    top1_meter = AverageMeter()
    top5_meter = AverageMeter()

    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        if criterion is not None:
            loss_meter.update(criterion(logits, targets).item(), images.size(0))
        acc1, acc5 = accuracy(logits.float(), targets, topk=(1, 5))
        top1_meter.update(acc1, images.size(0))
        top5_meter.update(acc5, images.size(0))
        all_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    preds = probs.argmax(axis=1)

    if class_names is None:
        class_names = [str(i) for i in range(probs.shape[1])]

    cm = confusion_matrix(targets, preds, len(class_names))
    per_class = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(100 * precision, 2),
            "recall": round(100 * recall, 2),
            "f1": round(100 * f1, 2),
            "support": int(cm[i, :].sum()),
        }

    # Dataset image paths in the same order as predictions.
    paths: List[str] = []
    if hasattr(loader.dataset, "samples"):
        paths = [s[0] for s in loader.dataset.samples]
    elif hasattr(loader.dataset, "imgs"):
        paths = [s[0] for s in loader.dataset.imgs]

    return {
        "loss": loss_meter.avg if loss_meter.count else None,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
        "probs": probs,
        "targets": targets,
        "preds": preds,
        "paths": paths,
        "class_names": class_names,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "num_samples": int(len(targets)),
    }


def confusion_matrix(targets: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets, preds):
        cm[int(t), int(p)] += 1
    return cm

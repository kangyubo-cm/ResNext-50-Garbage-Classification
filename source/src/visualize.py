"""Visualisation helpers: prediction samples, confusion matrix, curves."""

from __future__ import annotations

import csv
import os
import random
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

__all__ = [
    "save_prediction_samples",
    "plot_confusion_matrix",
    "plot_training_curves",
]


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _select_samples(result: Dict, num_correct: int, num_wrong: int, seed: int):
    """Pick representative correct/wrong samples with class diversity."""
    rng = random.Random(seed)
    probs = result["probs"]
    targets = result["targets"]
    preds = result["preds"]
    paths = result["paths"]
    class_names = result["class_names"]
    confidences = probs.max(axis=1)

    correct_idx = np.where(preds == targets)[0].tolist()
    wrong_idx = np.where(preds != targets)[0].tolist()

    def pick(indices: List[int], k: int, prefer_high_conf: bool) -> List[int]:
        by_class: Dict[int, List[int]] = {}
        for i in indices:
            by_class.setdefault(int(targets[i]), []).append(i)
        # one sample per class first
        chosen: List[int] = []
        classes = list(by_class.keys())
        rng.shuffle(classes)
        for c in classes:
            if len(chosen) >= k:
                break
            candidates = by_class[c]
            if prefer_high_conf:
                candidates = sorted(candidates, key=lambda i: -confidences[i])
            else:
                rng.shuffle(candidates)
            chosen.append(candidates[0])
        remaining = [i for i in indices if i not in chosen]
        if prefer_high_conf:
            remaining.sort(key=lambda i: -confidences[i])
        else:
            rng.shuffle(remaining)
        chosen.extend(remaining[: max(0, k - len(chosen))])
        return chosen[:k]

    correct = pick(correct_idx, num_correct, prefer_high_conf=True)
    wrong = pick(wrong_idx, num_wrong, prefer_high_conf=True)
    return correct, wrong


def save_prediction_samples(
    result: Dict,
    out_dir: str,
    num_correct: int = 4,
    num_wrong: int = 4,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Save >=4 correct and >=4 wrong test examples (individual + grids)."""
    _ensure_dir(out_dir)
    class_names = result["class_names"]
    probs = result["probs"]
    targets = result["targets"]
    preds = result["preds"]
    paths = result["paths"]

    correct, wrong = _select_samples(result, num_correct, num_wrong, seed)
    saved: Dict[str, List[str]] = {"correct": [], "wrong": []}
    rows = []

    for tag, indices in (("correct", correct), ("wrong", wrong)):
        subdir = os.path.join(out_dir, tag)
        _ensure_dir(subdir)
        if not indices:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.axis("off")
            ax.text(0.5, 0.5, f"No {tag} samples found", ha="center", va="center",
                    fontsize=14)
            grid_path = os.path.join(out_dir, f"{tag}_samples.png")
            fig.savefig(grid_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            saved[tag + "_grid"] = grid_path
            continue
        for rank, i in enumerate(indices, start=1):
            true_name = class_names[int(targets[i])]
            pred_name = class_names[int(preds[i])]
            conf = float(probs[i, preds[i]])
            src = paths[i] if i < len(paths) else ""
            img = Image.open(src).convert("RGB")
            dst = os.path.join(subdir, f"{tag}_{rank:02d}_{true_name}_as_{pred_name}.jpg")
            img.save(dst, quality=92)
            saved[tag].append(dst)
            rows.append(
                {
                    "type": tag,
                    "file": dst,
                    "source": src,
                    "true": true_name,
                    "pred": pred_name,
                    "confidence": round(conf, 4),
                }
            )

        # grid figure (up to 4 columns)
        cols = min(4, max(1, len(indices)))
        rows_n = int(np.ceil(len(indices) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(4.0 * cols, 4.2 * rows_n))
        axes = np.atleast_1d(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, i in zip(axes, indices):
            true_name = class_names[int(targets[i])]
            pred_name = class_names[int(preds[i])]
            conf = float(probs[i, preds[i]])
            ax.imshow(Image.open(paths[i]).convert("RGB"))
            color = "#1a7f37" if tag == "correct" else "#c62828"
            ax.set_title(
                f"true: {true_name}\npred: {pred_name} ({conf:.2f})",
                color=color, fontsize=11,
            )
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(
            f"{'Correct' if tag == 'correct' else 'Incorrect'} test samples",
            fontsize=15,
        )
        fig.tight_layout()
        grid_path = os.path.join(out_dir, f"{tag}_samples.png")
        fig.savefig(grid_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        saved[tag + "_grid"] = grid_path

    csv_path = os.path.join(out_dir, "samples.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["type", "file", "source", "true", "pred", "confidence"])
        writer.writeheader()
        writer.writerows(rows)
    return saved


def plot_confusion_matrix(result: Dict, path: str) -> None:
    cm = np.asarray(result["confusion_matrix"])
    class_names = result["class_names"]
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (top-1 = {result['top1']:.2f}%)")
    thresh = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: List[Dict], path: str) -> None:
    if not history:
        return
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["train_top1"] for h in history], label="train top-1")
    axes[1].plot(epochs, [h["val_top1"] for h in history], label="val top-1")
    axes[1].plot(epochs, [h["val_top5"] for h in history], "--", label="val top-5")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

"""Shared utilities: device selection (Ascend NPU first), seeding, metrics."""

from __future__ import annotations

import contextlib
import json
import os
import random
from typing import Dict, Tuple

import numpy as np
import torch

__all__ = [
    "get_device",
    "seed_everything",
    "count_parameters",
    "accuracy",
    "AverageMeter",
    "autocast_context",
    "save_json",
]


def get_device(prefer: str = "auto") -> torch.device:
    """Select device: Ascend NPU > CUDA > CPU.

    ``prefer`` can be "auto", "npu", "cuda" or "cpu".  ``torch_npu`` is
    imported lazily so the same code runs on a CPU/CUDA machine.
    """
    prefer = prefer.lower()
    if prefer == "cpu":
        return torch.device("cpu")

    npu_available = False
    if prefer in ("auto", "npu"):
        try:
            import torch_npu  # noqa: F401

            npu_available = hasattr(torch, "npu") and torch.npu.is_available()
        except Exception:
            npu_available = False
        if npu_available:
            return torch.device("npu:0")
        if prefer == "npu":
            raise RuntimeError("NPU requested but torch_npu/torch.npu is not available")

    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    if prefer == "cuda":
        raise RuntimeError("CUDA requested but not available")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module, bytes_per_param: int = 4) -> Dict[str, float]:
    """Count parameters; memory size assumes float32 (4 bytes)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mb = total * bytes_per_param / (1024 ** 2)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "size_mb_float32": round(mb, 3),
    }


def accuracy(output: torch.Tensor, target: torch.Tensor,
             topk: Tuple[int, ...] = (1, 5)) -> list:
    """Top-k accuracy in percent (top-k capped by the number of classes)."""
    with torch.no_grad():
        maxk = min(max(topk), output.size(1))
        batch_size = target.size(0)
        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            k = min(k, maxk)
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
    return res


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


@contextlib.contextmanager
def autocast_context(device: torch.device, enabled: bool):
    """Mixed-precision context for CUDA / Ascend NPU; no-op on CPU."""
    if not enabled or device.type == "cpu":
        yield
        return
    if device.type == "npu":
        try:
            import torch_npu  # noqa: F401

            with torch.autocast(device_type="npu", dtype=torch.float16):
                yield
            return
        except Exception as exc:  # pragma: no cover - depends on torch_npu build
            raise RuntimeError(f"NPU autocast is not available: {exc}") from exc
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        yield


def make_grad_scaler(device: torch.device, enabled: bool):
    """GradScaler for CUDA/NPU, a transparent dummy for CPU."""
    if not enabled or device.type == "cpu":
        return _DummyScaler()
    if device.type == "npu":
        try:
            import torch_npu  # noqa: F401

            return torch.npu.amp.GradScaler(enabled=True)
        except Exception:  # pragma: no cover
            return _DummyScaler()
    return torch.cuda.amp.GradScaler(enabled=True)


class _DummyScaler:
    def scale(self, loss):
        return loss

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        pass

    def unscale_(self, optimizer):
        pass


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

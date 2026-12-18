"""CPU smoke test: forward, backward, parameter count and 6-class output.

This does NOT train the model; it only verifies the implementation.

Usage:
    python smoke_test.py
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn

from src.data import GARBAGE_CLASSES
from src.model import (ATTN_CONV3_BLOCKS, MS_CONV1_BLOCKS, AttnConv, CBAM,
                       MultiScaleConv, build_model)
from src.utils import count_parameters, get_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="cpu", choices=["cpu", "npu", "cuda", "auto"])
    args = parser.parse_args()

    seed_everything(42)
    device = get_device(args.device)
    print(f"[1] device used for smoke test: {device}")
    print(f"    torch: {torch.__version__}")

    model = build_model(num_classes=6).to(device)
    model.train()
    stats = count_parameters(model)
    print("[2] parameter statistics (float32)")
    print(f"    total params     : {stats['total_params']:,}")
    print(f"    trainable params : {stats['trainable_params']:,}")
    print(f"    size (MB, f32)   : {stats['size_mb_float32']:.3f} MB")

    ms_modules = [m for m in model.modules() if isinstance(m, MultiScaleConv)]
    attn_modules = [m for m in model.modules() if isinstance(m, AttnConv)]
    cbam_modules = [m for m in model.modules() if isinstance(m, CBAM)]
    print("[3] modification check")
    print(f"    multi-scale conv modules : {len(ms_modules)} (expected 20)")
    print(f"    attention conv modules   : {len(attn_modules)} (expected 5)")
    print(f"    CBAM modules             : {len(cbam_modules)} (expected 5)")
    assert len(ms_modules) == 20, len(ms_modules)
    assert len(attn_modules) == 5, len(attn_modules)

    records = model.layer_modifications()
    ms_records = [r for r in records if r["kind"] == "multi_scale"]
    attn_records = [r for r in records if r["kind"] == "attention"]
    ms_keys = {(r["stage"], r["block"], r["conv"]) for r in ms_records}
    attn_keys = {(r["stage"], r["block"], r["conv"]) for r in attn_records}
    assert len(ms_keys) == 20 and len(attn_keys) == 5
    assert not (ms_keys & attn_keys), "multi-scale and attention layers overlap!"
    print(f"    multi-scale layers       : {len(ms_keys)} (16x conv2 + 4x conv1)")
    print(f"    attention layers         : {len(attn_keys)} (conv3, disjoint)")
    print(f"    disjoint check           : OK (overlap = {len(ms_keys & attn_keys)})")

    gelu_layers = sum(1 for m in ms_modules if m.act.__class__.__name__ == "GELU")
    print(f"    multi-scale layers with GELU instead of ReLU: {gelu_layers}/20")
    assert gelu_layers == 20

    print("    detailed modification list:")
    for r in records:
        print(f"      stage{r['stage']} block{r['block']} {r['conv']:5s} -> "
              f"{r['kind']:<11s} {r['structure']}")

    print("[4] forward pass")
    images = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)
    logits = model(images)
    probs = torch.softmax(logits, dim=1)
    print(f"    input shape : {tuple(images.shape)}")
    print(f"    output shape: {tuple(logits.shape)} (expected [{args.batch_size}, 6])")
    assert logits.shape == (args.batch_size, 6)
    assert logits.shape[1] == len(GARBAGE_CLASSES) == 6
    assert torch.isfinite(logits).all()
    print(f"    classes     : {GARBAGE_CLASSES}")
    print(f"    prob sums   : {probs.sum(dim=1).tolist()} (should be ~1.0)")

    print("[5] backward pass")
    criterion = nn.CrossEntropyLoss()
    targets = torch.tensor([0, 5], device=device)[: args.batch_size]
    loss = criterion(logits, targets)
    loss.backward()
    print(f"    loss: {loss.item():.4f}")

    modified_params = []
    for m in ms_modules + attn_modules:
        modified_params.extend(m.parameters())
    n_with_grad = sum(1 for p in modified_params if p.grad is not None)
    grads_ok = all(torch.isfinite(p.grad).all() for p in modified_params if p.grad is not None)
    print(f"    modified-layer params with grad: {n_with_grad}/{len(modified_params)}")
    print(f"    all grads finite               : {grads_ok}")
    assert n_with_grad == len(modified_params) and grads_ok

    no_grad = [n for n, p in model.named_parameters()
               if p.requires_grad and p.grad is None]
    print(f"    parameters without grad        : {len(no_grad)}")
    assert not no_grad

    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    before = model.fc.weight.detach().clone()
    optimizer.step()  # plain SGD step with existing grads is enough for the check
    changed = not torch.allclose(before, model.fc.weight.detach())
    print(f"    optimizer step changed fc weight: {changed}")
    assert changed

    print("[6] smoke test PASSED: forward, backward, 6-class output and layer "
          "modifications are all OK.")


if __name__ == "__main__":
    main()

"""Export network-architecture figures, layer tables and parameter statistics.

Usage:
    python export_arch.py --out-dir report/figures --report-dir report
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

import torch
import torch.nn as nn

from src.data import GARBAGE_CLASSES
from src.model import (ATTN_CONV3_BLOCKS, MS_CONV1_BLOCKS, AttnConv,
                       MultiScaleConv, ResNext50, build_model)
from src.utils import count_parameters, save_json

STAGE_BLOCKS = {1: 3, 2: 4, 3: 6, 4: 3}
STAGE_RES = {1: "56x56", 2: "28x28", 3: "14x14", 4: "7x7"}
STAGE_CH = {1: 256, 2: 512, 3: 1024, 4: 2048}
COLORS = {
    "standard": ("#eceff1", "#90a4ae"),
    "multi": ("#f6a623", "#b26a00"),
    "attention": ("#2f6fdb", "#123f8c"),
}


def draw_box(ax, x, y, w, h, text, color="#eceff1", edge="#90a4ae",
             fontsize=8, textcolor="black", bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                           facecolor=color, edgecolor=edge, linewidth=1.1)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=textcolor,
            fontweight="bold" if bold else "normal")
    return patch


def draw_arrow(ax, x1, y1, x2, y2, color="#455a64"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.2, color=color))


def plot_architecture(model: ResNext50, path_png: str) -> None:
    fig, ax = plt.subplots(figsize=(19, 8.2))
    ax.set_xlim(0, 19.4)
    ax.set_ylim(0, 9)
    ax.axis("off")

    y_mid = 5.0
    # Input
    draw_box(ax, 0.15, y_mid - 0.55, 1.0, 1.1, "Input\n224x224x3",
             color="#e3f2fd", edge="#1565c0", fontsize=10)
    # Stem
    draw_box(ax, 1.45, y_mid - 1.0, 1.55, 2.0,
             "Stem\n7x7 conv /2, 64\nBN + ReLU\n3x3 maxpool /2",
             color="#e8eaed", fontsize=8.5)
    draw_arrow(ax, 1.15, y_mid, 1.45, y_mid)

    x = 3.35
    stage_names = {1: "Stage 1 (conv2_x)", 2: "Stage 2 (conv3_x)",
                   3: "Stage 3 (conv4_x)", 4: "Stage 4 (conv5_x)"}
    prev_x = 3.0
    for stage in range(1, 5):
        blocks = STAGE_BLOCKS[stage]
        bw = 0.50
        gap = 0.08
        inner = blocks * bw + (blocks - 1) * gap
        w = inner + 0.55
        h = 4.8
        y0 = y_mid - h / 2
        # container
        ax.add_patch(FancyBboxPatch((x, y0), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.10",
                                    facecolor="#fafafa", edgecolor="#607d8b",
                                    linewidth=1.3))
        ax.text(x + w / 2, y0 + h + 0.28,
                f"{stage_names[stage]}\n{STAGE_RES[stage]} | {STAGE_CH[stage]} ch",
                ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        draw_arrow(ax, prev_x, y_mid, x - 0.03, y_mid)

        bx = x + 0.275
        by = y0 + 1.55
        cell_h = 0.82
        for b in range(blocks):
            ms1 = (stage, b) in MS_CONV1_BLOCKS
            attn = (stage, b) in ATTN_CONV3_BLOCKS
            ax.text(bx + bw / 2, by + 3 * cell_h + 0.75, f"B{b}",
                    ha="center", va="bottom", fontsize=6.8, color="#37474f")
            convs = [("conv1", "1x1", ms1, False),
                     ("conv2", "3x3", True, False),
                     ("conv3", "1x1", False, attn)]
            for j, (cname, k, is_ms, is_attn) in enumerate(convs):
                cy = by + (2 - j) * cell_h
                if is_ms:
                    face, edge = COLORS["multi"]
                    label, tc = f"{cname}\n{k} MS", "black"
                elif is_attn:
                    face, edge = COLORS["attention"]
                    label, tc = f"{cname}\nCBAM", "white"
                else:
                    face, edge = COLORS["standard"]
                    label, tc = f"{cname}\n{k}", "#37474f"
                patch = FancyBboxPatch((bx, cy), bw, cell_h - 0.05,
                                       boxstyle="round,pad=0.01,rounding_size=0.04",
                                       facecolor=face, edgecolor=edge, linewidth=0.8)
                ax.add_patch(patch)
                ax.text(bx + bw / 2, cy + (cell_h - 0.05) / 2, label,
                        ha="center", va="center", fontsize=5.6, color=tc)
            bx += bw + gap
        prev_x = x + w + 0.28
        x = prev_x

    # Head
    head_x = x + 0.05
    draw_box(ax, head_x, y_mid - 0.9, 1.55, 1.8,
             "Head\nGlobal avg pool\nFC 2048 -> 6\n(6 classes)",
             color="#e8f5e9", edge="#2e7d32", fontsize=8.5)
    draw_arrow(ax, prev_x - 0.28, y_mid, head_x, y_mid)

    # Legend
    legend_items = [
        Patch(facecolor=COLORS["multi"][0], edgecolor=COLORS["multi"][1],
              label="Multi-scale conv (3x3+7x7 / 1x1+3x3), activation = GELU"),
        Patch(facecolor=COLORS["attention"][0], edgecolor=COLORS["attention"][1],
              label="Attention conv (CBAM channel + spatial)"),
        Patch(facecolor=COLORS["standard"][0], edgecolor=COLORS["standard"][1],
              label="Standard conv + ReLU"),
    ]
    ax.legend(handles=legend_items, loc="lower center", ncol=3,
              frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.015))

    total = sum(p.numel() for p in model.parameters())
    mb = total * 4 / 1024 ** 2
    ax.text(
        0.2, 8.55,
        "ResNext-50 architecture  |  20 multi-scale conv layers + 5 CBAM attention conv layers  "
        f"|  {total/1e6:.2f} M params ({mb:.1f} MB, float32)",
        fontsize=12, fontweight="bold", color="#263238",
    )
    ax.text(
        0.2, 0.62,
        "Multi-scale: 16 x conv2 (3x3 -> 3x3 || 1x1->7x7) + 4 x conv1 (1x1 -> 1x1 || 1x1->3x3), "
        "ReLU replaced by GELU.   Attention: 5 x conv3 (1x1) -> CBAM.   Sets are disjoint.",
        fontsize=9.5, color="#455a64",
    )

    fig.savefig(path_png, dpi=260, bbox_inches="tight", facecolor="white")
    fig.savefig(path_png.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _arrow(ax, xy1, xy2):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.3, color="#455a64"))


def plot_bottleneck_variants(path_png: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2))
    titles = ["(a) Standard bottleneck (unchanged blocks)",
              "(b) Multi-scale conv (20 layers, GELU)",
              "(c) Attention conv (5 layers, CBAM)"]
    for ax, title in zip(axes, titles):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    # (a) standard
    ax = axes[0]
    draw_box(ax, 0.4, 4.4, 1.3, 1.2, "input", color="#e3f2fd", edge="#1565c0", fontsize=9)
    draw_box(ax, 2.2, 3.9, 2.1, 2.2, "conv1\n1x1, BN\nReLU", fontsize=9)
    draw_box(ax, 4.8, 3.9, 2.1, 2.2, "conv2\n3x3, BN\nReLU", fontsize=9)
    draw_box(ax, 7.4, 3.9, 1.9, 2.2, "conv3\n1x1, BN", fontsize=9)
    for a, b in [((1.7, 5.0), (2.2, 5.0)), ((4.3, 5.0), (4.8, 5.0)), ((6.9, 5.0), (7.4, 5.0))]:
        _arrow(ax, a, b)
    ax.text(9.45, 5.0, "+", fontsize=20, ha="center", va="center")
    ax.annotate("identity", xy=(0.4, 2.0), xytext=(8.0, 1.2),
                fontsize=9, arrowprops=dict(arrowstyle="-|>", color="#78909c", ls="--"))
    ax.text(5.0, 0.45, "residual add -> ReLU", ha="center", fontsize=9.5)

    # (b) multi-scale
    ax = axes[1]
    draw_box(ax, 0.3, 4.4, 1.2, 1.2, "input", color="#e3f2fd", edge="#1565c0", fontsize=9)
    draw_box(ax, 2.1, 6.65, 3.3, 1.15, "3x3 conv (small branch)", color="#f6a623", fontsize=9)
    draw_box(ax, 2.1, 4.9, 1.5, 1.1, "1x1 conv\nreduction", color="#ffe0b2", fontsize=8.5)
    draw_box(ax, 3.9, 4.9, 1.5, 1.1, "7x7 conv\n(large branch)", color="#f6a623", fontsize=8.5)
    draw_box(ax, 5.9, 5.35, 1.5, 1.6, "concat\n+ BN\n+ GELU", color="#fff3e0",
             edge="#b26a00", fontsize=9)
    _arrow(ax, (1.5, 5.2), (2.1, 7.2))
    _arrow(ax, (1.5, 4.9), (2.1, 5.45))
    _arrow(ax, (3.6, 5.45), (3.9, 5.45))
    _arrow(ax, (5.4, 7.2), (5.9, 6.5))
    _arrow(ax, (5.4, 5.45), (5.9, 5.7))
    ax.text(5.0, 2.9, "Two kernel sizes in parallel; the 7x7 branch\n"
                      "uses a 1x1 bottleneck to limit parameters.",
            ha="center", fontsize=9.5, color="#5d4037")
    ax.text(5.0, 0.8, "GELU replaces ReLU in these 20 layers",
            ha="center", fontsize=10, color="#b26a00", fontweight="bold")

    # (c) attention
    ax = axes[2]
    draw_box(ax, 0.3, 4.4, 1.2, 1.2, "input", color="#e3f2fd", edge="#1565c0", fontsize=9)
    draw_box(ax, 2.0, 4.2, 2.0, 1.6, "1x1 conv\n+ BN", fontsize=9)
    draw_box(ax, 4.5, 6.0, 2.7, 1.3, "channel attention\navg/max pool + MLP", color="#2f6fdb",
             edge="#123f8c", textcolor="white", fontsize=8)
    draw_box(ax, 4.5, 3.0, 2.7, 1.3, "spatial attention\n7x7 conv on pooled maps", color="#2f6fdb",
             edge="#123f8c", textcolor="white", fontsize=8)
    draw_box(ax, 7.7, 4.65, 1.6, 1.9, "output\n(feature map)", fontsize=9)
    _arrow(ax, (1.5, 5.0), (2.0, 5.0))
    _arrow(ax, (4.0, 5.2), (4.5, 6.6))
    _arrow(ax, (4.0, 4.8), (4.5, 3.6))
    _arrow(ax, (7.2, 6.6), (7.7, 5.7))
    _arrow(ax, (7.2, 3.6), (7.7, 5.1))
    ax.text(5.5, 1.4, "CBAM: output = x * channel_attn(x) * spatial_attn(x)",
            ha="center", fontsize=9.5, color="#0d47a1")

    fig.tight_layout()
    fig.savefig(path_png, dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(path_png.replace(".png", ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_layer_tables(model: ResNext50, report_dir: str) -> None:
    records = model.layer_modifications()
    csv_path = os.path.join(report_dir, "layer_modifications.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["stage", "block", "conv", "kind", "structure", "activation", "params"]
        )
        writer.writeheader()
        writer.writerows(records)
    print(f"modified layers: {len(records)} "
          f"(multi-scale={sum(r['kind'] == 'multi_scale' for r in records)}, "
          f"attention={sum(r['kind'] == 'attention' for r in records)})")

    # All Conv2d layers with parameters and modification tag.
    mod_index = {(r["stage"], r["block"], r["conv"]): r for r in records}
    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        tag = ""
        if name.startswith("layer"):
            parts = name.split(".")
            stage, block = int(parts[0][-1]), int(parts[1])
            conv_name = parts[2]
            rec = mod_index.get((stage, block, conv_name))
            if rec is not None:
                tag = rec["kind"]
        rows.append(
            {
                "name": name,
                "in_channels": module.in_channels,
                "out_channels": module.out_channels,
                "kernel_size": f"{module.kernel_size[0]}x{module.kernel_size[1]}",
                "stride": module.stride[0],
                "groups": module.groups,
                "params": sum(p.numel() for p in module.parameters()),
                "modification": tag,
            }
        )
    with open(os.path.join(report_dir, "layer_table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Parameter breakdown per top-level module.
    rows = []
    for name, module in model.named_children():
        rows.append(
            {
                "module": name,
                "params": sum(p.numel() for p in module.parameters()),
                "size_mb_float32": round(sum(p.numel() for p in module.parameters()) * 4 / 1024 ** 2, 3),
            }
        )
    with open(os.path.join(report_dir, "param_breakdown.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ResNext-50 architecture figures/tables")
    parser.add_argument("--out-dir", default="report/figures")
    parser.add_argument("--report-dir", default="report")
    parser.add_argument("--num-classes", type=int, default=6)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    model = build_model(num_classes=args.num_classes)
    model.eval()

    stats = count_parameters(model)
    stats["num_classes"] = args.num_classes
    stats["classes"] = GARBAGE_CLASSES
    stats["num_conv_layers"] = sum(1 for m in model.modules() if isinstance(m, nn.Conv2d))
    stats["num_multiscale_layers"] = sum(1 for m in model.modules() if isinstance(m, MultiScaleConv))
    stats["num_attention_layers"] = sum(1 for m in model.modules() if isinstance(m, AttnConv))
    save_json(stats, os.path.join(args.report_dir, "model_summary.json"))

    plot_architecture(model, os.path.join(args.out_dir, "network_architecture.png"))
    plot_bottleneck_variants(os.path.join(args.out_dir, "bottleneck_variants.png"))
    export_layer_tables(model, args.report_dir)

    print(f"total params: {stats['total_params']:,}")
    print(f"trainable  : {stats['trainable_params']:,}")
    print(f"size (f32) : {stats['size_mb_float32']:.2f} MB")
    print(f"Conv2d count: {stats['num_conv_layers']}, "
          f"multi-scale modules: {stats['num_multiscale_layers']}, "
          f"attention modules: {stats['num_attention_layers']}")
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 224, 224))
    print(f"forward output shape: {tuple(out.shape)}")


if __name__ == "__main__":
    main()

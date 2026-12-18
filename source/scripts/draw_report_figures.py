#!/usr/bin/env python3
"""重画实验报告中的网络结构图与模块对比图（论文插图风格，矢量 PDF）。

风格：白底、细线、低饱和配色、宋体(SimSun)+Times New Roman、标签简短不重叠。
输出：
    report/figures/network_architecture.pdf
    report/figures/bottleneck_variants.pdf
（同时导出同名 PNG 供快速预览；LaTeX 中使用 PDF 矢量版。）

Usage:
    python scripts/draw_report_figures.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures")

FONT_DIR = "/mnt/c/Windows/Fonts/"
for fname in ("simsun.ttc", "simhei.ttf", "times.ttf", "timesbd.ttf"):
    path = os.path.join(FONT_DIR, fname)
    if os.path.isfile(path):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:
            pass

plt.rcParams.update({
    "font.family": "serif",
    # SimSun 放在首位：它同时含中文与拉丁字形，避免 matplotlib 逐字回退失败。
    # 纯英文/数字标签在需要时显式指定 fontfamily="Times New Roman"。
    "font.serif": ["SimSun", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,          # TrueType 嵌入 -> 矢量文字
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# 低饱和配色（灰蓝 / 浅赭 / 浅蓝紫 / 浅绿）
C_STD = ("#f2f4f5", "#7d8a91", "#37474f")     # 标准卷积
C_MS = ("#f6e6cf", "#b08d5b", "#5d4630")      # 多尺度
C_ATT = ("#dde6f2", "#6f86a8", "#2b3f5c")     # 注意力
C_IO = ("#eef3f6", "#7a98a8", "#294451")      # 输入/输出
C_STAGE = "#b7c3c9"
TEXT = "#263238"
LINE = "#6f7d85"


def box(ax, x, y, w, h, text, colors, fontsize=8.0, bold=False, lw=0.9):
    face, edge, tc = colors
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.05",
        facecolor=face, edgecolor=edge, linewidth=lw,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=fontsize, color=tc, fontweight="bold" if bold else "normal",
        linespacing=1.15,
    )
    return p


def arrow(ax, x1, y1, x2, y2, lw=0.9, color=LINE, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
        linewidth=lw, color=color, linestyle=ls, shrinkA=0, shrinkB=0,
    ))


def architecture(path_pdf: str) -> None:
    fig, ax = plt.subplots(figsize=(15.0, 5.6))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    y = 2.85
    # 输入
    box(ax, 0.15, y - 0.48, 1.05, 0.96, "输入\n224×224×3", C_IO, fontsize=8.8)
    arrow(ax, 1.22, y, 1.48, y)
    # stem
    box(ax, 1.50, y - 0.86, 1.45, 1.72,
        "Stem\n7×7 /2, 64\nBN+ReLU\n3×3 maxpool /2", C_STD, fontsize=7.6)
    arrow(ax, 2.97, y, 3.20, y)

    blocks = {1: 3, 2: 4, 3: 6, 4: 3}
    chans = {1: 256, 2: 512, 3: 1024, 4: 2048}
    res = {1: "56×56", 2: "28×28", 3: "14×14", 4: "7×7"}
    ms_conv1 = {(1, 2), (2, 3), (3, 5), (4, 2)}
    attn_conv3 = {(2, 0), (2, 2), (3, 1), (3, 4), (4, 1)}

    x = 3.22
    prev_right = 2.97
    for stage in range(1, 5):
        n = blocks[stage]
        bw, gap = 0.42, 0.06
        inner = n * bw + (n - 1) * gap
        w, h = inner + 0.34, 3.30
        y0 = y - h / 2
        ax.add_patch(FancyBboxPatch(
            (x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor="#fbfcfc", edgecolor=C_STAGE, linewidth=0.9,
        ))
        ax.text(x + w / 2, y0 + h + 0.12,
                f"Stage {stage}\n{res[stage]} · {chans[stage]}ch",
                ha="center", va="bottom", fontsize=8.6, color=TEXT,
                fontweight="bold", fontfamily="SimHei")
        arrow(ax, prev_right + 0.01, y, x - 0.02, y)

        bx = x + 0.17
        cell_h = 0.74
        cell_w = bw - 0.02
        top = y + 1.02
        for b in range(n):
            cx = bx + bw / 2
            ax.text(cx, top + 0.13, f"B{b}", ha="center", va="bottom",
                    fontsize=6.6, color="#60737d")
            rows = [
                ("conv1", "1×1", (stage, b) in ms_conv1, False),
                ("conv2", "3×3", True, False),
                ("conv3", "1×1", False, (stage, b) in attn_conv3),
            ]
            for j, (name, kern, is_ms, is_att) in enumerate(rows):
                cy = top - (j + 1) * cell_h + 0.06
                if is_ms:
                    colors, label = C_MS, f"{name}\n{kern}·MS"
                elif is_att:
                    colors, label = C_ATT, f"{name}\nCBAM"
                else:
                    colors, label = C_STD, f"{name}\n{kern}"
                box(ax, bx, cy, cell_w, cell_h - 0.06, label, colors, fontsize=6.2)
            bx += bw + gap
        prev_right = x + w
        x = prev_right + 0.34

    arrow(ax, prev_right + 0.01, y, x - 0.02, y)
    box(ax, x, y - 0.78, 1.35, 1.56,
        "输出\n全局平均池化\nFC 2048→6\n6 类", C_IO, fontsize=8.0)

    # 图例
    legend = [
        Patch(facecolor=C_STD[0], edgecolor=C_STD[1], label="标准卷积 + ReLU"),
        Patch(facecolor=C_MS[0], edgecolor=C_MS[1], label="多尺度卷积（GELU）"),
        Patch(facecolor=C_ATT[0], edgecolor=C_ATT[1], label="注意力卷积（CBAM）"),
    ]
    ax.legend(handles=legend, loc="lower center", ncol=3, frameon=False,
              fontsize=8.4, bbox_to_anchor=(0.5, -0.02), labelcolor=TEXT)

    ax.text(0.15, 5.30, "ResNext-50 整体结构（20 个多尺度层 + 5 个注意力层，互不重叠）",
            fontsize=11.5, fontweight="bold", color=TEXT,
            fontfamily="SimHei")
    ax.text(0.15, 0.55,
            "多尺度：16×conv2（3×3 ‖ 1×1→7×7）+ 4×conv1（1×1 ‖ 1×1→3×3），激活由 ReLU 改为 GELU；"
            "注意力：5×conv3（1×1）+ CBAM。",
            fontsize=7.8, color="#54626a")

    fig.savefig(path_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(path_pdf.replace(".pdf", ".png"), dpi=220,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def variants(path_pdf: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    # (a) 标准 bottleneck
    ax = axes[0]
    ax.set_title("(a) 标准 bottleneck（未改动）", fontsize=10.5,
                 fontfamily="SimHei", color=TEXT, pad=8)
    box(ax, 0.3, 4.4, 1.2, 1.2, "输入", C_IO, fontsize=9)
    box(ax, 2.0, 3.85, 2.0, 2.3, "conv1\n1×1, BN\nReLU", C_STD, fontsize=8.6)
    box(ax, 4.5, 3.85, 2.0, 2.3, "conv2\n3×3, BN\nReLU", C_STD, fontsize=8.6)
    box(ax, 7.0, 3.85, 1.8, 2.3, "conv3\n1×1, BN", C_STD, fontsize=8.6)
    for a, b in [((1.5, 5.0), (2.0, 5.0)), ((4.0, 5.0), (4.5, 5.0)),
                 ((6.5, 5.0), (7.0, 5.0))]:
        arrow(ax, *a, *b)
    ax.text(9.15, 5.0, "+", fontsize=19, ha="center", va="center", color=TEXT)
    arrow(ax, 0.9, 4.35, 8.6, 2.3, ls="--", color="#9aa7ad")
    ax.text(6.6, 1.85, "identity", fontsize=8, color="#6c7b82")
    ax.text(5.0, 0.7, "残差相加 → ReLU", fontsize=9.2, ha="center", color=TEXT)

    # (b) 多尺度
    ax = axes[1]
    ax.set_title("(b) 多尺度卷积模块（20 层，GELU）", fontsize=10.5,
                 fontfamily="SimHei", color=TEXT, pad=8)
    box(ax, 0.25, 4.4, 1.1, 1.2, "输入", C_IO, fontsize=9)
    box(ax, 1.85, 6.5, 3.1, 1.0, "3×3 卷积（小核分支）", C_MS, fontsize=8.5)
    box(ax, 1.85, 4.9, 1.45, 1.05, "1×1\n降维", C_MS, fontsize=8.2)
    box(ax, 3.55, 4.9, 1.4, 1.05, "7×7\n大核分支", C_MS, fontsize=8.2)
    box(ax, 5.55, 5.25, 1.4, 1.5, "concat\n+ BN\n+ GELU", C_MS, fontsize=8.2)
    arrow(ax, 1.35, 5.2, 1.85, 7.0)
    arrow(ax, 1.35, 5.0, 1.85, 5.42)
    arrow(ax, 3.30, 5.42, 3.55, 5.42)
    arrow(ax, 4.95, 7.0, 5.55, 6.3)
    arrow(ax, 4.95, 5.42, 5.55, 5.7)
    ax.text(5.0, 2.8, "两种卷积核并行；大核分支用 1×1 降维控制参数量",
            fontsize=8.6, ha="center", color="#6b5540")
    ax.text(5.0, 1.0, "这 20 层以 GELU 替代 ReLU", fontsize=9.4, ha="center",
            color="#8a6b43", fontweight="bold")

    # (c) 注意力
    ax = axes[2]
    ax.set_title("(c) 注意力卷积模块（5 层，CBAM）", fontsize=10.5,
                 fontfamily="SimHei", color=TEXT, pad=8)
    box(ax, 0.25, 4.4, 1.1, 1.2, "输入", C_IO, fontsize=9)
    box(ax, 1.8, 4.25, 1.9, 1.5, "1×1 conv\n+ BN", C_STD, fontsize=8.6)
    box(ax, 4.15, 6.1, 2.6, 1.2, "通道注意力\n平均/最大池化 + MLP", C_ATT, fontsize=8.0)
    box(ax, 4.15, 3.1, 2.6, 1.2, "空间注意力\n7×7 卷积", C_ATT, fontsize=8.0)
    box(ax, 7.35, 4.55, 1.5, 1.35, "输出\n特征图", C_IO, fontsize=8.4)
    arrow(ax, 1.35, 5.0, 1.8, 5.0)
    arrow(ax, 3.7, 5.25, 4.15, 6.7)
    arrow(ax, 3.7, 4.75, 4.15, 3.7)
    arrow(ax, 6.75, 6.7, 7.35, 5.6)
    arrow(ax, 6.75, 3.7, 7.35, 4.85)
    ax.text(5.0, 1.1, "F' = F × M_c × M_s", fontsize=9.6, ha="center", color="#334c6b",
            fontfamily="Times New Roman")

    fig.tight_layout(pad=1.0)
    fig.savefig(path_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(path_pdf.replace(".pdf", ".png"), dpi=220,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    architecture(os.path.join(OUT, "network_architecture.pdf"))
    variants(os.path.join(OUT, "bottleneck_variants.pdf"))
    print("redrawn figures saved to", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Redraw report figures 1 and 2 at print size (vertical layout, readable labels)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

# 输出到本仓库的 report/figures（xelatex 引用的就是这里的 PDF）
OUT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "report", "figures"))
os.makedirs(OUT, exist_ok=True)

# WSL 里通常没有 Noto CJK；直接注册 Windows 自带的中文字体，保证图内中文不缺字形
from matplotlib import font_manager as _fm
for _fp in ("/mnt/c/Windows/Fonts/simhei.ttf", "/mnt/c/Windows/Fonts/msyh.ttc",
            "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"):
    if os.path.exists(_fp):
        _fm.fontManager.addfont(_fp)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif CJK SC", "SimHei", "Microsoft YaHei",
                   "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})

C_STD = ("#f3f5f6", "#7d8a91", "#2f3d44")
C_MS = ("#f8e8cf", "#b08a52", "#5a4226")
C_ATT = ("#dce6f3", "#6b83a6", "#263a57")
C_IO = ("#eaf1f5", "#6f93a6", "#23404e")
C_STAGE_EDGE = "#9fb0b8"
C_STAGE_FACE = "#fbfcfc"
TEXT = "#263238"
LINE = "#5f6e76"


def box(ax, x, y, w, h, text, colors, fs=8.5, bold=False, lw=0.8, rounding=0.06):
    face, edge, tc = colors
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
        facecolor=face, edgecolor=edge, linewidth=lw, mutation_aspect=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, lw=0.9, color=LINE, ls="-", ms=9):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=ms, linewidth=lw, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, lw=0.9, color=LINE, ls="-"):
    ax.plot(xs, ys, lw=lw, color=color, ls=ls, solid_capstyle="round")


def architecture(path):
    W, H = 6.30, 8.55
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- top row: input -> stem, legend on the right ----
    top_y = H - 0.72
    box(ax, 0.05, top_y, 1.15, 0.62, "输入\n224×224×3", C_IO, fs=9.5)
    arrow(ax, 1.22, top_y + 0.31, 1.50, top_y + 0.31)
    box(ax, 1.52, top_y - 0.06, 2.05, 0.74,
        "Stem\n7×7/2 卷积, 64, BN+ReLU\n3×3 最大池化 /2", C_STD, fs=8.8)

    handles = [
        Patch(facecolor=C_STD[0], edgecolor=C_STD[1], label="标准卷积 + ReLU"),
        Patch(facecolor=C_MS[0], edgecolor=C_MS[1], label="多尺度卷积（GELU）"),
        Patch(facecolor=C_ATT[0], edgecolor=C_ATT[1], label="注意力卷积（CBAM）"),
    ]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(3.75 / W, (top_y + 0.31) / H),
              frameon=False, fontsize=9, handlelength=1.6, handleheight=1.1,
              labelspacing=0.45, borderaxespad=0)

    # stem -> stage 1
    blocks = {1: 3, 2: 4, 3: 6, 4: 3}
    chans = {1: 256, 2: 512, 3: 1024, 4: 2048}
    res = {1: "56×56", 2: "28×28", 3: "14×14", 4: "7×7"}
    ms_conv1 = {(1, 2), (2, 3), (3, 5), (4, 2)}
    attn_conv3 = {(2, 0), (2, 2), (3, 1), (3, 4), (4, 1)}

    stage_h = 1.62
    gap = 0.30
    y_top = top_y - 0.06 - 0.36          # top edge of stage 1
    cx_mid = W / 2 + 0.45
    arrow(ax, 2.545, top_y - 0.06, 2.545, y_top, lw=0.9)

    left = 0.05
    right = W - 0.05
    lab_w = 1.05
    content_l = left + lab_w + 0.10
    content_r = right - 0.14

    for i, stage in enumerate(range(1, 5)):
        y1 = y_top - i * (stage_h + gap)
        y0 = y1 - stage_h
        ax.add_patch(FancyBboxPatch((left, y0), right - left, stage_h,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=C_STAGE_FACE, edgecolor=C_STAGE_EDGE, linewidth=0.9))
        ax.text(left + lab_w / 2 + 0.02, y0 + stage_h / 2 + 0.22, f"Stage {stage}",
                ha="center", va="center", fontsize=11, fontweight="bold", color=TEXT)
        ax.text(left + lab_w / 2 + 0.02, y0 + stage_h / 2 - 0.06, f"layer{stage}",
                ha="center", va="center", fontsize=8.5, color="#546e7a")
        ax.text(left + lab_w / 2 + 0.02, y0 + stage_h / 2 - 0.30,
                f"{res[stage]}\n{chans[stage]} 通道",
                ha="center", va="center", fontsize=8.5, color="#546e7a", linespacing=1.2)
        line(ax, [left + lab_w, left + lab_w], [y0 + 0.12, y1 - 0.12], lw=0.6, color="#cfd8dc")

        n = blocks[stage]
        g = 0.09
        avail = content_r - content_l
        bw = min(1.05, (avail - (n - 1) * g) / n)
        total = n * bw + (n - 1) * g
        bx0 = content_l + (avail - total) / 2

        cell_h = 0.40
        row_gap = 0.03
        rows_h = 3 * cell_h + 2 * row_gap
        rows_top = y0 + (stage_h + rows_h) / 2 - 0.09
        # block labels
        for b in range(n):
            bx = bx0 + b * (bw + g)
            ax.text(bx + bw / 2, rows_top + 0.07, f"B{b}", ha="center", va="bottom",
                    fontsize=8.2, color="#546e7a")
            rows = [
                ("conv1", "1×1", (stage, b) in ms_conv1, False),
                ("conv2", "3×3", True, False),
                ("conv3", "1×1", False, (stage, b) in attn_conv3),
            ]
            for j, (name, kern, is_ms, is_att) in enumerate(rows):
                cy = rows_top - (j + 1) * cell_h - j * row_gap
                if is_ms:
                    colors, label = C_MS, f"{name}\n{kern} · MS"
                elif is_att:
                    colors, label = C_ATT, f"{name}\nCBAM"
                else:
                    colors, label = C_STD, f"{name}\n{kern}"
                box(ax, bx, cy, bw, cell_h, label, colors, fs=8.3, rounding=0.04, lw=0.7)

        if stage < 4:
            arrow(ax, cx_mid, y0, cx_mid, y0 - gap)

    # last stage -> output
    y0_last = y_top - 3 * (stage_h + gap) - stage_h
    out_h = 0.62
    out_top = y0_last - 0.34
    arrow(ax, cx_mid, y0_last, cx_mid, out_top)
    box(ax, cx_mid - 1.75, out_top - out_h, 3.5, out_h,
        "全局平均池化 → 全连接层 2048→6 → 输出 6 类", C_IO, fs=9.5)

    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def variants(path):
    W, H = 6.30, 7.60
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def panel(y0, y1, title):
        ax.add_patch(FancyBboxPatch((0.03, y0), W - 0.06, y1 - y0,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor="#fcfcfc", edgecolor="#c5d0d5", linewidth=0.8))
        ax.text(0.20, y1 - 0.24, title, ha="left", va="center", fontsize=10.5,
                fontweight="bold", color=TEXT)

    # ---------------- (a) ----------------
    a_top, a_bot = H - 0.02, H - 2.50
    panel(a_bot, a_top, "(a) 标准 bottleneck（未改动）")
    my = a_bot + 1.25
    bh = 0.78
    box(ax, 0.20, my - 0.30, 0.72, 0.60, "输入", C_IO, fs=9.5)
    arrow(ax, 0.94, my, 1.16, my)
    box(ax, 1.18, my - bh / 2, 1.30, bh, "conv1\n1×1, BN\nReLU", C_STD, fs=9)
    arrow(ax, 2.50, my, 2.72, my)
    box(ax, 2.74, my - bh / 2, 1.30, bh, "conv2\n3×3, BN\nReLU", C_STD, fs=9)
    arrow(ax, 4.06, my, 4.28, my)
    box(ax, 4.30, my - bh / 2, 1.20, bh, "conv3\n1×1, BN", C_STD, fs=9)
    arrow(ax, 5.52, my, 5.78, my)
    ax.add_patch(plt.Circle((5.92, my), 0.13, facecolor="white", edgecolor=LINE, lw=0.9))
    ax.text(5.92, my, "+", ha="center", va="center", fontsize=10, color=TEXT)
    # shortcut
    sc_y = my - 0.74
    line(ax, [0.56, 0.56], [my - 0.30, sc_y], lw=0.8, color="#8a979d", ls=(0, (3, 2)))
    line(ax, [0.56, 5.92], [sc_y, sc_y], lw=0.8, color="#8a979d", ls=(0, (3, 2)))
    arrow(ax, 5.92, sc_y, 5.92, my - 0.14, lw=0.8, color="#8a979d", ls=(0, (3, 2)))
    ax.text(2.95, sc_y + 0.10, "捷径连接（identity 或 1×1 下采样）", ha="center", va="bottom",
            fontsize=8.5, color="#607d8b")
    arrow(ax, 6.06, my, 6.24, my)
    ax.text(5.10, my + 0.52, "相加后 → ReLU", ha="center", va="center", fontsize=8.8, color=TEXT)

    # ---------------- (b) ----------------
    b_top, b_bot = a_bot - 0.10, a_bot - 0.10 - 2.55
    panel(b_bot, b_top, "(b) 多尺度卷积模块（共 20 层，激活为 GELU）")
    my = b_bot + 1.22
    box(ax, 0.20, my - 0.30, 0.72, 0.60, "输入", C_IO, fs=9.5)
    # split
    sx = 1.16
    line(ax, [0.94, sx], [my, my])
    up = my + 0.46
    dn = my - 0.46
    line(ax, [sx, sx], [dn, up])
    arrow(ax, sx, up, 1.46, up)
    arrow(ax, sx, dn, 1.46, dn)
    box(ax, 1.48, up - 0.30, 2.30, 0.60, "小核分支：3×3 卷积（全宽）", C_MS, fs=9)
    box(ax, 1.48, dn - 0.30, 1.02, 0.60, "1×1\n降维", C_MS, fs=8.8)
    arrow(ax, 2.52, dn, 2.70, dn)
    box(ax, 2.72, dn - 0.30, 1.06, 0.60, "7×7\n零初始化", C_MS, fs=8.8)
    # merge
    mx = 4.08
    line(ax, [3.80, mx], [up, up])
    line(ax, [3.80, mx], [dn, dn])
    line(ax, [mx, mx], [dn, up])
    arrow(ax, mx, my, 4.30, my)
    box(ax, 4.32, my - 0.46, 0.98, 0.92, "逐元素\n相加", C_MS, fs=9)
    arrow(ax, 5.32, my, 5.48, my)
    box(ax, 5.50, my - 0.46, 0.72, 0.92, "BN\nGELU", C_MS, fs=9, bold=True)
    ax.text(W / 2, b_bot + 0.22,
            "conv2：3×3 ‖ (1×1→7×7)；每 stage 末 block 的 conv1：1×1 ‖ (1×1→3×3)；"
            "两分支同宽相加",
            ha="center", va="center", fontsize=8.6, color="#6b5540")

    # ---------------- (c) ----------------
    c_top, c_bot = b_bot - 0.10, b_bot - 0.10 - 2.35
    panel(c_bot, c_top, "(c) 注意力卷积模块（共 5 层，CBAM）")
    my = c_bot + 1.10
    bh = 0.80
    box(ax, 0.20, my - 0.30, 0.72, 0.60, "输入", C_IO, fs=9.5)
    arrow(ax, 0.94, my, 1.14, my)
    box(ax, 1.16, my - bh / 2, 1.10, bh, "conv3\n1×1 + BN", C_STD, fs=9)
    arrow(ax, 2.28, my, 2.50, my)
    box(ax, 2.52, my - bh / 2, 1.55, bh, "通道注意力\n平均/最大池化\n+ 共享 MLP", C_ATT, fs=8.6)
    arrow(ax, 4.09, my, 4.29, my)
    box(ax, 4.31, my - bh / 2, 1.25, bh, "空间注意力\n7×7 卷积", C_ATT, fs=8.8)
    arrow(ax, 5.58, my, 5.76, my)
    box(ax, 5.78, my - 0.30, 0.44, 0.60, "输出", C_IO, fs=9)
    ax.text(W / 2, c_bot + 0.24,
            r"$y' = y + \gamma\,(CBAM(y) - y)$，$\gamma$ 初始为 0：注意力从恒等映射平滑介入",
            ha="center", va="center", fontsize=9.2, color="#2b3f5c")

    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(path.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    architecture(os.path.join(OUT, "network_architecture.pdf"))
    variants(os.path.join(OUT, "bottleneck_variants.pdf"))
    print("ok")

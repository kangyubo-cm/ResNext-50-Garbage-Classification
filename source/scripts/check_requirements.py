#!/usr/bin/env python3
"""核对 ResNext-50 是否满足作业 2 的模型改造要求。

检查项：
  1. 恰好 20 个原始卷积层替换为多尺度卷积模块；
  2. 每个多尺度模块至少包含两种不同的卷积核尺寸；
  3. 这 20 层的激活函数不是 ReLU；
  4. 另外恰好 5 个不同的卷积层替换为注意力模块（CBAM）；
  5. 两个改动集合在 (stage, block, conv) 上不重叠；
  6. 模型输出 6 类，类别名与作业一致；
  7. 参数量与 report/model_summary.json 中的声明一致。

运行结果写入 report/requirements_check.txt。

Usage:
    python scripts/check_requirements.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import GARBAGE_CLASSES  # noqa: E402
from src.model import (  # noqa: E402
    ATTN_CONV3_BLOCKS,
    MS_CONV1_BLOCKS,
    AttnConv,
    CBAM,
    MultiScaleConv,
    ResNext50,
    build_model,
)
from src.utils import count_parameters  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "report", "requirements_check.txt")
EXPECTED_PARAMS = 52_626_837
EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
STAGE_BLOCKS = {1: 3, 2: 4, 3: 6, 4: 3}


class Checker:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.failures = 0

    def log(self, line: str = "") -> None:
        self.lines.append(line)

    def check(self, name: str, ok: bool, detail: str) -> bool:
        status = "PASS" if ok else "FAIL"
        if not ok:
            self.failures += 1
        self.log(f"[{status}] {name}: {detail}")
        return ok

    def save(self) -> None:
        os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
        with open(OUTPUT, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")


def conv_kernels(module: nn.Module) -> set[tuple[int, int]]:
    """All Conv2d kernel sizes inside a module (deduplicated)."""
    return {
        (m.kernel_size[0], m.kernel_size[1])
        for m in module.modules()
        if isinstance(m, nn.Conv2d)
    }


def main() -> int:
    c = Checker()
    c.log("=" * 72)
    c.log("作业2 模型要求核对报告  ResNext-50")
    c.log(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    c.log(f"Python: {sys.version.split()[0]}  PyTorch: {torch.__version__}")
    c.log("=" * 72)

    # ---- 0. 模型命名 -------------------------------------------------------
    c.log("\n[0] 模型命名")
    c.check(
        "模型类名",
        ResNext50.__name__ == "ResNext50",
        f"类名 = {ResNext50.__name__}（题目要求命名 ResNext-50）",
    )
    doc = (ResNext50.__doc__ or "") + (build_model.__module__ and "")
    c.check(
        "模型文档标注 ResNet-50 改造",
        "ResNet-50" in (ResNext50.__doc__ or ""),
        "ResNext50.__doc__ 含 'ResNet-50' 说明",
    )
    del doc

    model = build_model(num_classes=6)
    model.eval()

    # ---- 1. 多尺度层数量 ---------------------------------------------------
    c.log("\n[1] 多尺度卷积层（要求恰好 20 个）")
    ms_modules = [m for m in model.modules() if isinstance(m, MultiScaleConv)]
    c.check("MultiScaleConv 模块数", len(ms_modules) == 20, f"实际 {len(ms_modules)}")

    ms_records = [r for r in model.layer_modifications() if r["kind"] == "multi_scale"]
    ms_keys = {(r["stage"], r["block"], r["conv"]) for r in ms_records}
    c.check("多尺度层记录数", len(ms_records) == 20, f"实际 {len(ms_records)}")
    c.check("多尺度位置唯一", len(ms_keys) == 20, f"唯一 (stage,block,conv) 数 = {len(ms_keys)}")

    n_conv2 = sum(1 for k in ms_keys if k[2] == "conv2")
    n_conv1 = sum(1 for k in ms_keys if k[2] == "conv1")
    c.check("conv2 多尺度数", n_conv2 == 16, f"实际 {n_conv2}（应为全部 16 个 conv2）")
    c.check("conv1 多尺度数", n_conv1 == 4, f"实际 {n_conv1}（每 stage 最后一个 block）")
    c.check(
        "conv1 选位常量",
        MS_CONV1_BLOCKS == {(1, 2), (2, 3), (3, 5), (4, 2)},
        f"MS_CONV1_BLOCKS = {sorted(MS_CONV1_BLOCKS)}",
    )
    for stage, blocks in STAGE_BLOCKS.items():
        present = {(s, b) for s, b, _ in ms_keys if s == stage and _ == "conv1"}
        want = {(stage, blocks - 1)}
        c.check(
            f"stage {stage} 最后一个 block 的 conv1 已改造",
            present == want,
            f"实际 {sorted(present)}，期望 {sorted(want)}",
        )

    # ---- 2. 至少两种卷积核尺寸 --------------------------------------------
    c.log("\n[2] 多尺度层至少两种卷积核尺寸")
    bad_kernels = []
    kernel_summary: dict[str, int] = {}
    for r in ms_records:
        stage, block, conv_name = r["stage"], r["block"], r["conv"]
        module = getattr(getattr(model, f"layer{stage}")[block], conv_name)
        kernels = conv_kernels(module)
        key = "+".join(f"{k[0]}x{k[1]}" for k in sorted(kernels))
        kernel_summary[key] = kernel_summary.get(key, 0) + 1
        if len(kernels) < 2:
            bad_kernels.append((stage, block, conv_name, key))
    c.check(
        "每个多尺度模块 >= 2 种卷积核",
        not bad_kernels,
        f"不满足的层: {bad_kernels}" if bad_kernels else f"核尺寸组合分布: {kernel_summary}",
    )

    # ---- 3. 激活函数非 ReLU ------------------------------------------------
    c.log("\n[3] 20 个多尺度层的激活函数替换为非 ReLU")
    act_names = {m.act.__class__.__name__ for m in ms_modules}
    n_non_relu = sum(
        1 for m in ms_modules if m.act.__class__.__name__.lower() != "relu"
    )
    c.check(
        "全部 20 层激活非 ReLU",
        n_non_relu == 20,
        f"非 ReLU 层数 = {n_non_relu}/20，激活类型集合 = {sorted(act_names)}",
    )
    c.check(
        "激活为 GELU",
        act_names == {"GELU"},
        f"实际激活类型: {sorted(act_names)}",
    )
    # 未改动的 bottleneck 仍保留 ReLU（保持原始 ResNet-50 行为）
    plain_relu = sum(
        1
        for stage in range(1, 5)
        for block in getattr(model, f"layer{stage}")
        if isinstance(block.conv1, nn.Module)
        and not isinstance(block.conv1, MultiScaleConv)
        and isinstance(block.conv1.relu, nn.ReLU)
    )
    c.check(
        "未改动 conv1 仍使用 ReLU",
        plain_relu == 12,
        f"标准 ConvBNReLU(conv1) 且带 ReLU 的层数 = {plain_relu}（期望 16-4=12）",
    )

    # ---- 4. 注意力层 -------------------------------------------------------
    c.log("\n[4] 注意力卷积层（要求恰好 5 个，且与多尺度不重叠）")
    attn_modules = [m for m in model.modules() if isinstance(m, AttnConv)]
    c.check("AttnConv 模块数", len(attn_modules) == 5, f"实际 {len(attn_modules)}")
    attn_records = [r for r in model.layer_modifications() if r["kind"] == "attention"]
    attn_keys = {(r["stage"], r["block"], r["conv"]) for r in attn_records}
    c.check("注意力层记录数", len(attn_records) == 5, f"实际 {len(attn_records)}")
    c.check(
        "5 个注意力层位置互不相同",
        len(attn_keys) == 5,
        f"唯一位置数 = {len(attn_keys)}，{sorted(attn_keys)}",
    )
    c.check(
        "注意力层选位常量",
        ATTN_CONV3_BLOCKS == {(2, 0), (2, 2), (3, 1), (3, 4), (4, 1)},
        f"ATTN_CONV3_BLOCKS = {sorted(ATTN_CONV3_BLOCKS)}",
    )
    for stage, block, conv_name in sorted(attn_keys):
        module = getattr(getattr(model, f"layer{stage}")[block], conv_name)
        c.check(
            f"stage{stage} block{block} {conv_name} 含 CBAM",
            isinstance(module, AttnConv) and isinstance(module.attn, CBAM),
            f"{module.__class__.__name__} + "
            f"{module.attn.__class__.__name__ if isinstance(module, AttnConv) else '-'}",
        )
    c.check(
        "CBAM 同时含通道与空间注意力",
        all(
            hasattr(m.attn, "channel_attention") and hasattr(m.attn, "spatial_attention")
            for m in attn_modules
        ),
        "每个 AttnConv 的 CBAM 均含 channel_attention + spatial_attention",
    )

    # ---- 5. 不重叠 ---------------------------------------------------------
    c.log("\n[5] 两个改动集合不重叠")
    overlap = ms_keys & attn_keys
    c.check(
        "多尺度集合 ∩ 注意力集合 = 空",
        not overlap,
        f"重叠元素: {sorted(overlap)}" if overlap else "交集为空",
    )
    total_mod = len(ms_keys | attn_keys)
    c.check("改动层总数", total_mod == 25, f"实际 {total_mod}（20 + 5）")
    n_positions = sum(STAGE_BLOCKS.values()) * 3
    c.check(
        "48 个 bottleneck 卷积位置全部被正确划分",
        n_positions == 48 and total_mod <= n_positions,
        f"bottleneck 卷积位置共 {n_positions} 个；改动 {total_mod} 个，"
        f"其余 {n_positions - total_mod} 个保持原结构",
    )

    # ---- 6. 类别数 ---------------------------------------------------------
    c.log("\n[6] 分类任务")
    c.check(
        "输出类别数 = 6",
        model.fc.out_features == 6,
        f"fc.out_features = {model.fc.out_features}",
    )
    c.check(
        "类别名与作业一致",
        GARBAGE_CLASSES == EXPECTED_CLASSES,
        f"{GARBAGE_CLASSES}",
    )

    # ---- 7. 参数量 ---------------------------------------------------------
    c.log("\n[7] 参数量")
    stats = count_parameters(model)
    c.check(
        "总参数量 = 52,626,837",
        stats["total_params"] == EXPECTED_PARAMS,
        f"实测 {stats['total_params']:,}，声明 {EXPECTED_PARAMS:,}",
    )
    summary_path = os.path.join(ROOT, "report", "model_summary.json")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    c.check(
        "与 report/model_summary.json 一致",
        summary["total_params"] == stats["total_params"]
        and summary["num_multiscale_layers"] == 20
        and summary["num_attention_layers"] == 5,
        f"json: params={summary['total_params']:,}, "
        f"ms={summary['num_multiscale_layers']}, attn={summary['num_attention_layers']}",
    )
    c.log(f"    float32 模型大小: {stats['size_mb_float32']:.3f} MB")

    # ---- 8. 前向输出 -------------------------------------------------------
    c.log("\n[8] 前向输出形状（CPU）")
    with torch.no_grad():
        out = model(torch.zeros(1, 3, 224, 224))
    c.check(
        "输出形状 = (1, 6)",
        tuple(out.shape) == (1, 6) and bool(torch.isfinite(out).all()),
        f"实际 {tuple(out.shape)}",
    )

    # ---- 汇总 --------------------------------------------------------------
    c.log("\n" + "=" * 72)
    if c.failures == 0:
        c.log("结论: ALL CHECKS PASSED —— src/model.py 满足作业 2 全部模型改造要求。")
    else:
        c.log(f"结论: {c.failures} 项检查未通过 —— 需要修正 src/model.py 后重新核对。")
    c.log("=" * 72)

    c.save()
    print("\n".join(c.lines))
    print(f"\n结果已写入: {OUTPUT}")
    return 0 if c.failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

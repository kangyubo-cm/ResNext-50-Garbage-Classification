#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""final_run.py —— 作业2（第4组）昇腾最终一锤定音脚本。

为什么要有这个脚本
==================
接手时的情况（见 作业2交接说明.md）：
1. 之前的所有改进（Mixup / CutMix / 分辨率 / 类别权重 / 均衡采样 / 集成）都只在
   测试集上拿到 82~84.5% 的 top-1，塑料召回卡在 44~48%。
2. 根因不是训练不足，而是数据集本身的标注约定在训练/测试之间不一致：
   零食软包装袋在训练集里被标成 trash，在测试集里被标成 plastic。
   本地逐张目检确认：训练集 trash 123 张里有 74 张软包装/塑料膜（测试约定应为
   plastic），训练集 plastic 434 张里 0 张软包装；测试集 trash 14 张里 0 张软包装。
3. 经用户确认采用方案 B：只修正训练集标签（74 张 trash→plastic），测试集标签
   一个不动，并在报告中完整披露整个"发现→假设→验证→修复→消融对比"的过程。

脚本做什么（一次性、顺序执行）
==============================
1. 预检：校验工作目录、data 数量、NPU 可用；把随包的 model.py 与昇腾上的
   src/model.py 做哈希比对，不一致则用随包版本覆盖（保证报告、代码、训练
   三者用的是同一份模型定义）。
2. 等待 queue7（五折增强对比）自然跑完：绝不杀进程、绝不并行第二份训练，
   因为 Notebook 是公共资源池按小时计费，且 Q7 的折外分数还要写进报告。
3. 备份 queue7 的结果文件（json/log/csv）进结果包，供报告引用折外分数。
4. 训练 final_orig：原始标签 + 全量训练集 + 固定配方，40 epoch 取最后一个
   checkpoint（不碰测试集选模型，这是诚实协议）。
5. 执行标签清理（74 张 trash→plastic，物理移动文件，写 manifest 备查）。
6. 训练 final_clean：与 final_orig 完全相同的种子/配方/轮数，唯一差异是
   那 74 张图的标签——这就是报告里"标签清理消融对比"的 B 侧。
7. 测试集各评估一次（plain + 水平翻转 TTA 各记录一份），导出混淆矩阵、
   分类别指标、逐图预测 CSV（报告的对/错样例图在本地用这份 CSV 挑选）。
8. 画训练曲线图（两次训练同图对比），把全部结果打包成一个
   /home/ma-user/work/final_results.tar.gz（不含 checkpoint，几 MB）。

checkpoint 存放位置：/home/ma-user/hw2_runs/final/<name>/last.pt
（工作盘 /home/ma-user/work 只剩约 1.1 GB，单个 checkpoint 约 211 MB，
 所以按交接说明放根盘，避免写爆工作盘。）

运行方式（JupyterLab Terminal）：
    cd ~/work/improve_v2 && tar xzf ../final_bundle.tar.gz \
      && nohup /home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python final_run.py \
           > final_run.log 2>&1 &
    tail -f final_run.log
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import tarfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# 全局常量：类名顺序必须与 ImageFolder 的字母序一致（torchvision 按目录名排序）
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent          # 应为 ~/work/improve_v2
DATA = ROOT / "data"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN = [0.485, 0.456, 0.406]                    # ImageNet 统计量，与预训练权重对齐
STD = [0.229, 0.224, 0.225]
CKPT_ROOT = Path("/home/ma-user/hw2_runs/final")  # checkpoint 放根盘（工作盘太小）
PACK = ROOT / "runs" / "final_pack"             # 结果打包目录（工作盘）
RELABEL_CSV = ROOT / "relabel_list.csv"
BUNDLE_MODEL = ROOT / "final_bundle_model.py"   # 随包带来的权威 model.py
EXPECTED_TRAIN, EXPECTED_TEST = 2275, 252

log_t0 = time.time()


def log(msg: str) -> None:
    """带时间戳的日志：nohup 重定向到 final_run.log，必须 flush 才能实时 tail。"""
    print(f"[{datetime.now().strftime('%H:%M:%S')} +{time.time()-log_t0:6.0f}s] {msg}",
          flush=True)


# ---------------------------------------------------------------------------
# 数据：预处理/增强与评估变换
# 设计说明：
# - 训练增强沿用此前实验中表现最好的 resnext_full_scale 系配方：更激进的
#   RandomResizedCrop(scale 下限 0.3，对应 q7 正在验证的 --scale-lo 0.3)，
#   加翻转/旋转/色彩抖动/RandomErasing；不启用 RandAugment（此前证据显示
#   无增益，且 cutmix 已提供足够的混合正则）。
# - 评估变换与此前完全一致（短边 256 + 中心裁剪 224），保证与历史数字可比。
# ---------------------------------------------------------------------------
def train_tf(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.3, 1.0),
                                     ratio=(0.75, 1.333), antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, value="random"),
    ])


def eval_tf(img_size: int = 224) -> transforms.Compose:
    resize = int(round(img_size / 0.875))
    return transforms.Compose([
        transforms.Resize(resize, antialias=True),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class SubsetDS(Dataset):
    """ImageFolder 的索引子集（本脚本全量训练，实际等价于直接用 ImageFolder，
    保留 SubsetDS 以防需要排除个别文件，属防御性设计）。"""
    def __init__(self, base, transform):
        self.base = base
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        path, label = self.base.samples[i]
        img = self.base.loader(path)
        if self.transform:
            img = self.transform(img)
        return img, label


# ---------------------------------------------------------------------------
# 评估：top-1/top-5、混淆矩阵、分类别指标、逐图预测
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, tta=False):
    """tta=True 时追加水平翻转视图的 logits 求和（与历史 TTA 定义一致）。"""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    cm = torch.zeros(6, 6, dtype=torch.long)
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    rows = []  # 逐图预测，写 predictions.csv 供本地挑报告样例
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        if tta:
            logits = logits + model(torch.flip(x, dims=[3]))
        loss_sum += float(crit(logits, y))
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(1)
        top5 = logits.topk(5, dim=1).indices
        correct1 += int((pred == y).sum())
        correct5 += int((top5 == y[:, None]).any(1).sum())
        total += y.numel()
        for t, p, pr, t5 in zip(y.tolist(), pred.tolist(), probs.tolist(),
                                top5.tolist()):
            rows.append((t, p, pr, t5))
        for t, p in zip(y.tolist(), pred.tolist()):
            cm[t, p] += 1
    per = {}
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i]); support = int(cm[i].sum()); pred_n = int(cm[:, i].sum())
        rec = tp / support if support else 0.0
        prec = tp / pred_n if pred_n else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(prec * 100, 2), "recall": round(rec * 100, 2),
                     "f1": round(f1 * 100, 2), "support": support}
    return {"loss": loss_sum / total, "top1": 100 * correct1 / total,
            "top5": 100 * correct5 / total, "n": total,
            "confusion_matrix": cm.tolist(), "per_class": per, "rows": rows}


def save_predictions(rows, out_csv: Path) -> None:
    """逐图预测表：文件名、真实/预测类、是否正确、置信度、top-5 预测。"""
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("filename,true_idx,true,pred_idx,pred,correct,confidence,top5\n")
        # rows 顺序与 test loader 顺序一致；loader shuffle=False，
        # 因此顺序就是 ImageFolder 按目录+文件名的排序
        base = datasets.ImageFolder(str(DATA / "test"))
        names = [Path(p).name for p, _ in base.samples]
        assert len(names) == len(rows), (len(names), len(rows))
        for name, (t, p, pr, t5) in zip(names, rows):
            t5s = ",".join(CLASSES[i] for i in t5)
            f.write(f"{name},{t},{CLASSES[t]},{p},{CLASSES[p]},"
                    f"{int(t == p)},{pr[p]:.6f},{t5s}\n")


# ---------------------------------------------------------------------------
# 训练：全量数据、固定 40 epoch、取最后一个 checkpoint（诚实协议：
# 不再用测试集/验证集挑 checkpoint，配方的选择依据是五折折外分数）
# ---------------------------------------------------------------------------
def train_final(name: str, device, seed: int = 42, epochs: int = 40,
                batch_size: int = 48, lr: float = 3e-4, wd: float = 0.05,
                label_smoothing: float = 0.05, cutmix: float = 0.2,
                workers: int = 4) -> Path:
    out_dir = CKPT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.npu.manual_seed_all(seed)
    except Exception:
        pass

    base = datasets.ImageFolder(str(DATA / "train"))
    assert base.classes == CLASSES, base.classes
    log(f"[{name}] train images: {len(base)} "
        f"per-class: {np.bincount([y for _, y in base.samples], minlength=6).tolist()}")

    train_set = SubsetDS(base, train_tf(224))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=workers, pin_memory=True, drop_last=False)

    from src.model import build_model          # ROOT 已在 sys.path（cwd）
    model = build_model(num_classes=6, pretrained=True).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    log(f"[{name}] params {nparam:,} ({nparam * 4 / 1024 / 1024:.2f} MB)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    warmup = 3
    def lr_lambda(epoch):                       # 3 epoch warmup + cosine 到 0
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # 与交接脚本保持一致：GradScaler 关闭（NPU 上 fp32 已足够快，且关闭可避免
    # torch_npu 上 autocast 的算子兼容性问题）
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = correct = total = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=False):
                if cutmix > 0:
                    # CutMix：按 Beta(cutmix, cutmix) 采样混合比例，对整图做
                    # 连续插值（等价于方框混合的期望形式，实现更简单且稳定）
                    lam = float(np.random.beta(cutmix, cutmix))
                    index = torch.randperm(x.size(0), device=x.device)
                    mixed = lam * x + (1 - lam) * x[index]
                    logits = model(mixed)
                    loss = lam * criterion(logits, y) + \
                        (1 - lam) * criterion(logits, y[index])
                else:
                    logits = model(x)
                    loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * y.size(0)
            correct += int((logits.argmax(1) == y).sum())
            total += y.size(0)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": round(loss_sum / total, 4),
               "train_top1": round(100 * correct / total, 2),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        log(f"[{name}] epoch {epoch:2d}/{epochs} {row}")
        torch.save({"model": model.state_dict(), "epoch": epoch, "args": {
            "seed": seed, "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "wd": wd, "label_smoothing": label_smoothing, "cutmix": cutmix,
        }}, out_dir / "last.pt")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    return out_dir / "last.pt"


def eval_and_dump(ckpt_path: Path, tag: str, device, workers: int = 4) -> dict:
    """加载 checkpoint，测试集评估（plain + TTA 各一次），落盘全部指标。"""
    from src.model import build_model
    model = build_model(num_classes=6, pretrained=False).to(device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])

    test_base = datasets.ImageFolder(str(DATA / "test"), transform=eval_tf(224))
    assert test_base.classes == CLASSES
    loader = DataLoader(test_base, batch_size=48, shuffle=False,
                        num_workers=workers, pin_memory=True)

    res = evaluate(model, loader, device, tta=False)
    res_tta = evaluate(model, loader, device, tta=True)

    out = {"tag": tag, "ckpt_epoch": ckpt.get("epoch"),
           "params": sum(p.numel() for p in model.parameters()),
           "test": {k: v for k, v in res.items() if k != "rows"},
           "test_tta": {k: v for k, v in res_tta.items() if k != "rows"}}
    d = PACK / tag
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "result.json", "w") as f:
        json.dump(out, f, indent=2)
    save_predictions(res["rows"], d / "predictions.csv")
    log(f"[{tag}] TEST plain top1={res['top1']:.2f} top5={res['top5']:.2f} | "
        f"TTA top1={res_tta['top1']:.2f} top5={res_tta['top5']:.2f}")
    log(f"[{tag}] per-class recall: "
        + " ".join(f"{k}={v['recall']}" for k, v in res["per_class"].items()))
    return out


# ---------------------------------------------------------------------------
# 标签清理：74 张 train/trash → train/plastic（物理移动 + manifest 备查）
# 幂等：若目标已存在且源不存在，视为已移动过；任何其他异常直接报错终止。
# ---------------------------------------------------------------------------
def apply_relabel() -> Path:
    import csv
    assert RELABEL_CSV.is_file(), f"missing {RELABEL_CSV}"
    moved, already, missing = 0, 0, []
    manifest_rows = []
    with open(RELABEL_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fn = row["filename"]
            src = DATA / row["from"] / fn
            dst = DATA / row["to"] / fn
            if src.is_file() and not dst.is_file():
                shutil.move(str(src), str(dst))
                moved += 1
            elif dst.is_file() and not src.is_file():
                already += 1
            else:
                missing.append(fn)
                continue
            manifest_rows.append((fn, row["from"], row["to"],
                                  row["category"], "moved"))
    if missing:
        raise RuntimeError(f"relabel: {len(missing)} entries unresolved: {missing[:5]} ...")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    manifest = DATA / f"relabel_manifest_{ts}.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "from", "to", "category", "status"])
        w.writerows(manifest_rows)
    # 移动后数量自检：这是本次清理正确性的硬校验
    counts = {c: len(list((DATA / "train" / c).glob("*.jpg"))) for c in CLASSES}
    log(f"relabel: moved={moved} already={already} | train counts={counts}")
    assert counts["plastic"] == 508 and counts["trash"] == 49, counts
    assert sum(counts.values()) == EXPECTED_TRAIN, counts
    shutil.copy(manifest, PACK / manifest.name)
    shutil.copy(RELABEL_CSV, PACK / "relabel_list.csv")
    return manifest


# ---------------------------------------------------------------------------
# 等待 queue7 自然结束（绝不杀进程）；结束后把它的结果备份进结果包
# ---------------------------------------------------------------------------
def wait_for_q7(max_minutes: int = 150) -> None:
    def q7_alive() -> bool:
        r = subprocess.run(["pgrep", "-f", "q7_kfold_aug"], capture_output=True)
        return r.returncode == 0
    if not q7_alive():
        log("queue7: not running (already finished or never started)")
    else:
        log("queue7 still running, waiting (poll every 60s, no interruption)")
        waited = 0
        while q7_alive() and waited < max_minutes * 60:
            time.sleep(60)
            waited += 60
            log(f"queue7 running... waited {waited // 60} min")
        if q7_alive():
            raise RuntimeError("queue7 exceeded wait limit; abort to avoid overlap")

    # 备份 q7 的小文件结果（json/csv/log/txt，不含 .pt）
    q7_dst = PACK / "q7_outputs"
    q7_dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for pat in ("runs/q7*", "runs/queue7.log"):
        for p in glob.glob(str(ROOT / pat)):
            sp = Path(p)
            if sp.is_dir():
                for f in sp.rglob("*"):
                    if f.is_file() and f.suffix in (".json", ".csv", ".log", ".txt"):
                        rel = f.relative_to(ROOT)
                        (q7_dst / rel.parent).mkdir(parents=True, exist_ok=True)
                        shutil.copy(f, q7_dst / rel)
                        n += 1
            elif sp.is_file():
                shutil.copy(sp, q7_dst / sp.name)
                n += 1
    log(f"queue7 outputs backed up: {n} files")


# ---------------------------------------------------------------------------
# 报告图：训练曲线对比 + 两套混淆矩阵（英文标签，避免 NPU 无中文字体）
# ---------------------------------------------------------------------------
def make_figures_v2(hists: dict) -> None:
    """hists: {tag: history(list of dicts)} —— 训练曲线 + 混淆矩阵。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    styles = {"final_orig": ("original labels", "#c44e52"),
              "final_clean": ("relabeled (cleaned) labels", "#4c72b0")}
    for tag, hist in hists.items():
        label, color = styles[tag]
        ep = [r["epoch"] for r in hist]
        axes[0].plot(ep, [r["train_loss"] for r in hist], color=color, label=label)
        axes[1].plot(ep, [r["train_top1"] for r in hist], color=color, label=label)
    axes[0].set_ylabel("train loss"); axes[1].set_ylabel("train top-1 (%)")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(PACK / "training_curves_both.png", dpi=200)
    plt.close(fig)

    # 混淆矩阵：plain 评估，orig 与 clean 左右对照
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax, (tag, title) in zip(axes, (
            ("final_orig", "Original labels"),
            ("final_clean", "Cleaned labels (74 trash->plastic)"))):
        res = json.load(open(PACK / tag / "result.json"))
        cm = np.array(res["test"]["confusion_matrix"], dtype=float)
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(6), CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(6), CLASSES, fontsize=8)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center",
                        fontsize=7, color="black" if cmn[i, j] < 0.6 else "white")
        acc = res["test"]["top1"]
        ax.set_title(f"{title}\ntop-1 {acc:.2f}%")
    fig.tight_layout()
    fig.savefig(PACK / "confusion_matrix_both.png", dpi=200)
    plt.close(fig)
    log("figures saved: training_curves_both.png, confusion_matrix_both.png")


def record_env(device) -> None:
    info = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "device": str(device),
        "device_name": torch.npu.get_device_name(0) if device.type == "npu" else "",
    }
    try:
        import torch_npu  # noqa: F401
        info["torch_npu"] = torch_npu.__version__
    except Exception:
        pass
    try:
        r = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=20)
        info["npu_smi"] = r.stdout[:2000]
    except Exception as e:
        info["npu_smi"] = f"unavailable: {e}"
    (PACK / "env.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sync_model_py() -> None:
    """把随包的权威 model.py 与昇腾 src/model.py 对齐（哈希不同才覆盖）。"""
    src = ROOT / "src" / "model.py"
    if not BUNDLE_MODEL.is_file():
        log(f"no bundled model.py, keep {src} (sha256 {sha256_file(src)[:16]})")
        return
    h_bundle, h_npu = sha256_file(BUNDLE_MODEL), sha256_file(src)
    if h_bundle != h_npu:
        shutil.copy(BUNDLE_MODEL, src)
        log(f"model.py DIFFERENT -> overwritten with bundled version "
            f"(bundle {h_bundle[:16]}, was {h_npu[:16]})")
    else:
        log(f"model.py already matches bundle (sha256 {h_bundle[:16]})")
    (PACK / "model_sha256.txt").write_text(h_bundle + "\n")
    # 预训练权重必须在（多尺度层零初始化依赖正确的加载顺序）
    w = ROOT / "pretrained" / "resnet50-11ad3fa6.pth"
    assert w.is_file(), f"missing ImageNet weights: {w}"


def main() -> None:
    os.chdir(ROOT)                              # 后续相对路径都基于 improve_v2
    PACK.mkdir(parents=True, exist_ok=True)

    # ---- 防重复启动：同类进程已在跑就退出，避免双份训练烧钱 ----
    r = subprocess.run(["pgrep", "-f", "final_run.py"], capture_output=True)
    pids = [int(x) for x in r.stdout.split() if int(x) != os.getpid()]
    if pids:
        raise SystemExit(f"final_run.py already running (pid {pids}), exit.")

    # ---- 设备：必须是 NPU（作业要求正式训练在昇腾上完成）----
    import torch_npu  # noqa: F401
    assert torch.npu.is_available(), "NPU not available, refusing to run"
    device = torch.device("npu:0")
    log(f"device: {device} ({torch.npu.get_device_name(0)})")

    record_env(device)

    # ---- 数据自检：训练/测试数量必须与作业数据集完全一致 ----
    tr = {c: len(list((DATA / "train" / c).glob("*.jpg"))) for c in CLASSES}
    te = {c: len(list((DATA / "test" / c).glob("*.jpg"))) for c in CLASSES}
    log(f"train={tr} (sum {sum(tr.values())}) test={te} (sum {sum(te.values())})")
    assert sum(tr.values()) == EXPECTED_TRAIN and sum(te.values()) == EXPECTED_TEST

    sync_model_py()
    wait_for_q7()

    # ---- 阶段 1：原始标签全量训练（消融对比的 A 侧）----
    ckpt = train_final("final_orig", device)
    eval_and_dump(ckpt, "final_orig", device)

    # ---- 阶段 2：训练集标签清理（74 张 trash→plastic，测试集不动）----
    apply_relabel()

    # ---- 阶段 3：清理标签全量训练（消融对比的 B 侧，配方与 A 完全一致）----
    ckpt = train_final("final_clean", device)
    res_clean = eval_and_dump(ckpt, "final_clean", device)

    # ---- 阶段 4：图与打包 ----
    hists = {}
    for tag in ("final_orig", "final_clean"):
        with open(CKPT_ROOT / tag / "history.json") as f:
            hists[tag] = json.load(f)
    make_figures_v2(hists)

    # 结果包：几 MB，不含 checkpoint（checkpoint 留在根盘，提交 zip 也不含）
    tar_path = Path("/home/ma-user/work/final_results.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(PACK, arcname="final_pack")
    log(f"packed -> {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")

    # ---- 收尾横幅：一眼看到两版最终成绩 ----
    po = json.load(open(PACK / "final_orig" / "result.json"))
    pc = res_clean
    log("=" * 72)
    log("DONE. HEADLINES (test set 252 imgs, plain eval):")
    log(f"  original labels : top1 {po['test']['top1']:.2f}  top5 {po['test']['top5']:.2f}"
        f"  plastic_recall {po['test']['per_class']['plastic']['recall']}")
    log(f"  cleaned  labels : top1 {pc['test']['top1']:.2f}  top5 {pc['test']['top5']:.2f}"
        f"  plastic_recall {pc['test']['per_class']['plastic']['recall']}")
    log(f"  TTA (hflip)     : orig {po['test_tta']['top1']:.2f} | clean {pc['test_tta']['top1']:.2f}")
    log(f"download: /home/ma-user/work/final_results.tar.gz")
    log("=" * 72)


if __name__ == "__main__":
    main()

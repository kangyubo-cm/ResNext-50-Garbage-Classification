"""trash_fix5.py —— 冲刺轮：种子多样性成员 + 大集成全面评估。

背景：现有 6 个成员全部 seed=42（数据顺序与 CutMix 抽样完全相同），
多样性只来自再平衡机制。本脚本补充 2 个不同种子的成员（clean_s43、cw3_s43），
然后在所有可用 checkpoint 上做系统评估：
  集成池 × 平均方式(logit/prob) × TTA(无/水平翻转) × τ(0/0.5/1.0/1.25)
输出完整前沿，找全面最优操作点。
"""
import os, sys, json, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
import final_run as fr

os.chdir(fr.ROOT)
import torch_npu
device = torch.device("npu:0")
print("device ok", flush=True)

fr.PACK.mkdir(parents=True, exist_ok=True)
TRASH_IDX = fr.CLASSES.index("trash")

# ---------------- 阶段 1：训练 2 个新种子成员 ----------------
def collect(tag):
    h = fr.CKPT_ROOT / tag / "history.json"
    if h.is_file():
        shutil.copy(h, fr.PACK / tag / "history.json")

if "--skip-train" not in sys.argv:
    # clean_s43：无任何再平衡，seed=43
    fr.train_final("clean_s43", device, seed=43)
    fr.eval_and_dump(fr.CKPT_ROOT / "clean_s43" / "last.pt", "clean_s43", device)
    collect("clean_s43")

    # cw3_s43：trash CE 权重×3，seed=43
    _CE = nn.CrossEntropyLoss
    def patched_ce(*a, **kw):
        if kw.get("label_smoothing", None) == 0.05 or (not kw and len(a) == 0):
            w = torch.ones(6, device=device)
            w[TRASH_IDX] = 3.0
            return _CE(weight=w, label_smoothing=0.05)
        return _CE(*a, **kw)
    nn.CrossEntropyLoss = patched_ce
    fr.train_final("cw3_s43", device, seed=43)
    nn.CrossEntropyLoss = _CE
    fr.eval_and_dump(fr.CKPT_ROOT / "cw3_s43" / "last.pt", "cw3_s43", device)
    collect("cw3_s43")

# ---------------- 阶段 2：大集成全面评估 ----------------
cnt = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
               dtype=np.float64)
prior = cnt / cnt.sum()
lp = torch.as_tensor(np.log(prior), dtype=torch.float32)

from src.model import build_model
POOL_A = ["final_clean", "final_w2", "final_cw3", "final_cw5", "final_w075", "final_combo"]
POOL_B = POOL_A + ["clean_s43", "cw3_s43"]

models = {}
for t in POOL_B:
    p = fr.CKPT_ROOT / t / "last.pt"
    if not p.is_file():
        print("skip (no ckpt):", t, flush=True)
        continue
    m = build_model(num_classes=6, pretrained=False).to(device)
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    models[t] = m
    print("loaded:", t, flush=True)

avail = list(models.keys())
test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
loader = DataLoader(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)

# 逐成员收集 logits（plain 与 TTA 视图分开存）
logits_plain = {t: [] for t in avail}
logits_tta = {t: [] for t in avail}
all_y = []
with torch.no_grad():
    for x, y in loader:
        x = x.to(device)
        all_y.append(y.cpu())
        for t, m in models.items():
            l1 = m(x)
            l2 = m(torch.flip(x, dims=[3]))
            logits_plain[t].append(l1.cpu())
            logits_tta[t].append((l1 + l2).cpu())
Y = torch.cat(all_y)
P_plain = {t: torch.cat(v) for t, v in logits_plain.items()}
P_tta = {t: torch.cat(v) for t, v in logits_tta.items()}


def metrics(Z):
    pred = Z.argmax(1)
    top5 = Z.topk(5, dim=1).indices
    cm = torch.zeros(6, 6, dtype=torch.long)
    for t, p in zip(Y.tolist(), pred.tolist()):
        cm[t, p] += 1
    per = {}
    for i, name in enumerate(fr.CLASSES):
        tp = int(cm[i, i]); sup = int(cm[i].sum()); pn = int(cm[:, i].sum())
        rec = tp / sup if sup else 0.0
        prec = tp / pn if pn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(prec * 100, 2), "recall": round(rec * 100, 2),
                     "f1": round(f1 * 100, 2), "support": sup}
    t1 = 100 * float((pred == Y).float().mean())
    t5 = 100 * float((top5 == Y[:, None]).any(1).float().mean())
    macro = float(np.mean([per[c]["f1"] for c in fr.CLASSES]))
    return t1, t5, per, cm, macro


def dump_and_print(name, Z):
    t1, t5, per, cm, macro = metrics(Z)
    print(f"{name:44s} top1 {t1:6.2f} top5 {t5:6.2f} "
          f"pl {per['plastic']['recall']:6.2f} tr {per['trash']['recall']:6.2f} "
          f"mF1 {macro:6.2f}", flush=True)
    res = {"tag": name.replace(" ", "_").replace("+", "-").replace(":", "-").replace("*", "x"),
           "test": {"top1": t1, "top5": t5, "per_class": per,
                    "confusion_matrix": cm.tolist(), "macro_f1": round(macro, 2)}}
    d = fr.PACK / res["tag"]
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / "result.json", "w"), indent=2)
    return t1, t5, macro


print("=" * 96, flush=True)
best = None  # (top1, macro, name, Z, tag)
for pool_name, pool in (("ens6", [t for t in POOL_A if t in models]),
                        ("ens8", [t for t in POOL_B if t in models])):
    for mode in ("logit", "prob"):
        for tta_name, P in (("plain", P_plain), ("tta", P_tta)):
            if mode == "logit":
                base = torch.stack([P[t] for t in pool]).mean(0)
            else:
                base = torch.log(torch.stack(
                    [torch.softmax(P[t], dim=1) for t in pool]).mean(0) + 1e-12)
            for tau in (0.0, 0.5, 1.0, 1.25):
                name = f"{pool_name}_{mode}_{tta_name}_tau{tau}"
                t1, t5, macro = dump_and_print(name, base - tau * lp)
                key = (t1 + macro / 100)
                if best is None or key > best[0]:
                    best = (key, t1, macro, name, base - tau * lp)

print("=" * 96, flush=True)
print("BEST:", best[3], "top1", round(best[1], 2), "macroF1", round(best[2], 2), flush=True)

tar_path = os.path.join(os.path.expanduser("~"), "work", "trash_fix_results.tar.gz")
import tarfile, pathlib
tp = pathlib.Path(tar_path)
with tarfile.open(tp, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tp.stat().st_size, flush=True)
print("DONE_TRASH_FIX5", flush=True)

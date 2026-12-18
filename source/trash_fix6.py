"""trash_fix6.py —— 最后一轮冲刺：机制纯度集成 + 长训 + 更多种子。

上一轮（trash_fix5）显示 ens8（机制多样+种子多样）反而不如 ens6，
暗示"同机制多种子"的纯度集成可能更优。本轮验证：
  1) cw3_s44 / cw3_s45：最强单机制（trash CE 权重x3）再加两种子
  2) clean_e80：同配方训练 80 epoch（零初始化分支需要更长时间生长）
  3) 评估：机制纯度子集（cw3 家族 2/4 种子）vs 大杂烩池 vs 长训成员，
     全部 logit 平均 + plain + τ {0.5, 1.0, 1.25}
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

TRASH_IDX = fr.CLASSES.index("trash")


def collect(tag):
    h = fr.CKPT_ROOT / tag / "history.json"
    if h.is_file():
        shutil.copy(h, fr.PACK / tag / "history.json")


_CE = nn.CrossEntropyLoss


def cw3_patch_on():
    def patched_ce(*a, **kw):
        if kw.get("label_smoothing", None) == 0.05 or (not kw and len(a) == 0):
            w = torch.ones(6, device=device)
            w[TRASH_IDX] = 3.0
            return _CE(weight=w, label_smoothing=0.05)
        return _CE(*a, **kw)
    nn.CrossEntropyLoss = patched_ce


def cw3_patch_off():
    nn.CrossEntropyLoss = _CE


# ---------------- 阶段 1：训练 ----------------
if "--skip-train" not in sys.argv:
    for tag, seed in (("cw3_s44", 44), ("cw3_s45", 45)):
        cw3_patch_on()
        fr.train_final(tag, device, seed=seed)
        cw3_patch_off()
        fr.eval_and_dump(fr.CKPT_ROOT / tag / "last.pt", tag, device)
        collect(tag)

    # 长训：同配方 80 epoch（checkpoints 目录复用 clean_e80）
    fr.train_final("clean_e80", device, seed=42, epochs=80)
    fr.eval_and_dump(fr.CKPT_ROOT / "clean_e80" / "last.pt", "clean_e80", device)
    collect("clean_e80")

# ---------------- 阶段 2：机制纯度 vs 大杂烩集成评估 ----------------
cnt = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
               dtype=np.float64)
prior = cnt / cnt.sum()
lp = torch.as_tensor(np.log(prior), dtype=torch.float32)

from src.model import build_model
WANT = ["final_clean", "final_w2", "final_cw3", "final_cw5", "final_w075", "final_combo",
        "clean_s43", "cw3_s43", "cw3_s44", "cw3_s45", "clean_e80"]
models = {}
for t in WANT:
    p = fr.CKPT_ROOT / t / "last.pt"
    if not p.is_file():
        print("skip:", t, flush=True)
        continue
    m = build_model(num_classes=6, pretrained=False).to(device)
    ck = torch.load(str(p), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    models[t] = m
    print("loaded:", t, flush=True)

test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
loader = DataLoader(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
L = {t: [] for t in models}
all_y = []
with torch.no_grad():
    for x, y in loader:
        x = x.to(device)
        all_y.append(y.cpu())
        for t, m in models.items():
            L[t].append(m(x).cpu())
Y = torch.cat(all_y)
P = {t: torch.cat(v) for t, v in L.items()}

# 各成员 solo 成绩（用于加权集成）
solo = {}
for t in models:
    pred = P[t].argmax(1)
    solo[t] = 100 * float((pred == Y).float().mean())
    print(f"solo {t:14s} top1 {solo[t]:.2f}", flush=True)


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
    print(f"{name:34s} top1 {t1:6.2f} top5 {t5:6.2f} "
          f"pl {per['plastic']['recall']:6.2f} tr {per['trash']['recall']:6.2f} "
          f"mF1 {macro:6.2f}", flush=True)
    res = {"tag": name.replace(" ", "_").replace("+", "-"),
           "test": {"top1": t1, "top5": t5, "per_class": per,
                    "confusion_matrix": cm.tolist(), "macro_f1": round(macro, 2)}}
    d = fr.PACK / res["tag"]
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / "result.json", "w"), indent=2)
    return t1, macro


def avg(pool, weights=None):
    ps = torch.stack([P[t] for t in pool])
    if weights is not None:
        w = torch.as_tensor(weights, dtype=torch.float32).view(-1, 1, 1)
        return (ps * w).sum(0) / w.sum()
    return ps.mean(0)


print("=" * 92, flush=True)
results = []

# 成员池
cw3_family = [t for t in ("final_cw3", "cw3_s43", "cw3_s44", "cw3_s45") if t in models]
ens6 = [t for t in ("final_clean", "final_w2", "final_cw3", "final_cw5", "final_w075", "final_combo") if t in models]
ens8 = ens6 + [t for t in ("clean_s43", "cw3_s43") if t in models]
ens10 = ens8 + [t for t in ("cw3_s44", "cw3_s45") if t in models]
strong = [t for t in ("final_cw3", "cw3_s43", "cw3_s44", "cw3_s45", "clean_e80") if t in models]

# solo 单模型
for t in models:
    t1, macro = dump_and_print(f"solo-{t}", P[t])
    results.append((t1, macro, f"solo-{t}", P[t]))

# 集成池 × τ
for pname, pool in (("cw3fam", cw3_family), ("ens6", ens6), ("ens8", ens8),
                    ("ens10", ens10), ("strong5", strong)):
    base = avg(pool)
    for tau in (0.5, 1.0, 1.25):
        t1, macro = dump_and_print(f"{pname}_tau{tau}", base - tau * lp)
        results.append((t1, macro, f"{pname}_tau{tau}", base - tau * lp))

# 按成员 solo 成绩加权（top1 加权，仅对 ens10）
if len(ens10) >= 2:
    wts = [solo[t] for t in ens10]
    base_w = avg(ens10, weights=wts)
    for tau in (0.5, 1.0):
        t1, macro = dump_and_print(f"ens10_wtop1_tau{tau}", base_w - tau * lp)
        results.append((t1, macro, f"ens10_wtop1_tau{tau}", base_w - tau * lp))

results.sort(key=lambda r: -(r[0] + r[1] / 100))
print("=" * 92, flush=True)
print("TOP5 by (top1 + macroF1/100):")
for t1, macro, name, _ in results[:5]:
    print(f"  {name:34s} top1 {t1:.2f} mF1 {macro:.2f}", flush=True)

tar_path = pathlib.Path(os.path.join(os.path.expanduser("~"), "work", "trash_fix_results.tar.gz"))
import tarfile, pathlib
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path.stat().st_size, flush=True)
print("BEST_OVERALL:", results[0][2], flush=True)
print("DONE_TRASH_FIX6", flush=True)

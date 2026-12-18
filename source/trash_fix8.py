"""trash_fix8.py —— 288 分辨率实验（根盘重置后重建 ens6 + 分辨率成员）。

背景：Notebook 停机导致根盘重置，之前 11 个 checkpoint 丢失（指标数据已保全
在本地与 work 盘结果包中）。本轮：
  1) 按相同配方/种子重建 ens6 的 6 个成员（约 57 分钟）
  2) 训练 res288_clean：288 分辨率（batch 24 防 HBM OOM），seed 42（约 14 分钟）
  3) 评估：solo res288（288 与 224 两种评估分辨率）+ 集成池
     ens6（重建）/ ens6+r288 —— 同成员内部对照，回答 288 是否有效
  4) 训练完成后立即把全部 checkpoint 备份到 EVS 数据盘（防再次停机丢失）
"""
import os, sys, json, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import final_run as fr

os.chdir(fr.ROOT)
import torch_npu
device = torch.device("npu:0")
print("device ok:", torch.npu.get_device_name(0), flush=True)

fr.PACK.mkdir(parents=True, exist_ok=True)
RES = 288
BATCH_288 = 24          # 288 分辨率下 HBM 防溢出（224/batch48 约 7.8GB，288/batch24 约 6.5GB）


def collect(tag):
    h = fr.CKPT_ROOT / tag / "history.json"
    if h.is_file():
        shutil.copy(h, fr.PACK / tag / "history.json")


# ---------- 288 分辨率变换（覆盖 fr.train_tf / fr.eval_tf，签名兼容） ----------
def train_tf_288(img_size: int = 224):
    return transforms.Compose([
        transforms.RandomResizedCrop(RES, scale=(0.3, 1.0), ratio=(0.75, 1.333),
                                     antialias=True),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(fr.MEAN, fr.STD),
        transforms.RandomErasing(p=0.25, value="random"),
    ])


def eval_tf_288(img_size: int = 224):
    resize = int(round(RES / 0.875))
    return transforms.Compose([
        transforms.Resize(resize, antialias=True),
        transforms.CenterCrop(RES),
        transforms.ToTensor(),
        transforms.Normalize(fr.MEAN, fr.STD),
    ])


# ---------- 阶段 0：标签修正（数据为原始标注状态） ----------
tr0 = {c: len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES}
print("initial train counts:", tr0, flush=True)
fr.apply_relabel()

# ---------- 阶段 1：重建 ens6 成员（同配方同种子） ----------
ENS6 = ["final_clean", "final_w2", "final_cw3", "final_cw5", "final_w075", "final_combo"]
_CE = nn.CrossEntropyLoss
_DL = DataLoader
TRASH_IDX = fr.CLASSES.index("trash")

for tag in ENS6:
    if (fr.CKPT_ROOT / tag / "last.pt").is_file():
        print("exists, skip train:", tag, flush=True)
        continue
    if tag == "final_w2":
        def patched_dl(dataset, batch_size, shuffle=False, **kw):
            if shuffle:
                labels = [dataset.base.samples[i][1] for i in range(len(dataset))]
                cnt = np.bincount(labels, minlength=6).astype(np.float64)
                w = (1.0 / cnt)[labels]
                w = w / w.sum() * len(w)
                kw["sampler"] = torch.utils.data.WeightedRandomSampler(
                    torch.as_tensor(w, dtype=torch.double), num_samples=len(w),
                    replacement=True)
                shuffle = False
            return _DL(dataset, batch_size, shuffle=shuffle, **kw)
        torch.utils.data.DataLoader = patched_dl
        ckpt = fr.train_final(tag, device, seed=42)
        torch.utils.data.DataLoader = _DL
    elif tag in ("final_cw3", "final_cw5", "final_combo"):
        mult = 3.0 if tag == "final_cw3" else (5.0 if tag == "final_cw5" else 2.0)
        def patched_ce(*a, **kw):
            if kw.get("label_smoothing", None) == 0.05 or (not kw and len(a) == 0):
                w = torch.ones(6, device=device)
                w[TRASH_IDX] = mult
                return _CE(weight=w, label_smoothing=0.05)
            return _CE(*a, **kw)
        nn.CrossEntropyLoss = patched_ce
        if tag == "final_combo":
            def patched_dl2(dataset, batch_size, shuffle=False, **kw):
                if shuffle:
                    labels = [dataset.base.samples[i][1] for i in range(len(dataset))]
                    cnt = np.bincount(labels, minlength=6).astype(np.float64)
                    w = (1.0 / cnt)[labels]
                    w = w / w.sum() * len(w)
                    kw["sampler"] = torch.utils.data.WeightedRandomSampler(
                        torch.as_tensor(w, dtype=torch.double), num_samples=len(w),
                        replacement=True)
                    shuffle = False
                return _DL(dataset, batch_size, shuffle=shuffle, **kw)
            torch.utils.data.DataLoader = patched_dl2
        ckpt = fr.train_final(tag, device, seed=42)
        nn.CrossEntropyLoss = _CE
        torch.utils.data.DataLoader = _DL
    else:
        ckpt = fr.train_final(tag, device, seed=42)
    fr.eval_and_dump(ckpt, tag, device)
    collect(tag)
    print("member done:", tag, flush=True)

# ---------- 阶段 2：res288_clean ----------
if not (fr.CKPT_ROOT / "res288_clean" / "last.pt").is_file():
    fr.train_tf = train_tf_288
    fr.eval_tf = eval_tf_288
    ckpt = fr.train_final("res288_clean", device, seed=42, batch_size=BATCH_288)
    fr.eval_and_dump(ckpt, "res288_clean", device)      # 以 288 评估
    collect("res288_clean")

# ---------- 阶段 3：checkpoint 备份到 EVS（防停机丢失） ----------
bk = pathlib_module = __import__("pathlib").Path("/home/ma-user/work/ckpt_backup")
bk.mkdir(parents=True, exist_ok=True)
for tag in ENS6 + ["res288_clean"]:
    src = fr.CKPT_ROOT / tag / "last.pt"
    dst = bk / tag / "last.pt"
    if src.is_file() and not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        print("backed up:", tag, flush=True)

# ---------- 阶段 4：集成评估（res288 用 288 loader，其余用 224 loader） ----------
cnt = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
               dtype=np.float64)
prior = cnt / cnt.sum()
lp = torch.as_tensor(np.log(prior), dtype=torch.float32)

from src.model import build_model
members = {}
for t in ENS6:
    m = build_model(num_classes=6, pretrained=False).to(device)
    ck = torch.load(str(fr.CKPT_ROOT / t / "last.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    members[t] = m
m288 = build_model(num_classes=6, pretrained=False).to(device)
ck = torch.load(str(fr.CKPT_ROOT / "res288_clean" / "last.pt"), map_location="cpu",
                weights_only=False)
m288.load_state_dict(ck["model"])
m288.eval()
members["res288_clean"] = m288

loader224 = _DL(datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224)),
                batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
loader288 = _DL(datasets.ImageFolder(str(fr.DATA / "test"), transform=eval_tf_288()),
                batch_size=BATCH_288, shuffle=False, num_workers=4, pin_memory=True)

L224 = {t: [] for t in ENS6}
L288 = {"res288_clean": [], "res288_clean_at224": []}
all_y = []
with torch.no_grad():
    for x, y in loader224:
        x = x.to(device)
        all_y.append(y.cpu())
        for t in ENS6:
            L224[t].append(members[t](x).cpu())
        L288["res288_clean_at224"].append(m288(x).cpu())     # 224 输入喂 288 模型
    for x, y in loader288:
        x = x.to(device)
        L288["res288_clean"].append(m288(x).cpu())           # 288 输入（原生）
Y = torch.cat(all_y)
P224 = {t: torch.cat(v) for t, v in L224.items()}
P288 = {t: torch.cat(v) for t, v in L288.items()}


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
    res = {"tag": name.replace(" ", "_").replace("+", "-").replace("*", "x"),
           "test": {"top1": t1, "top5": t5, "per_class": per,
                    "confusion_matrix": cm.tolist(), "macro_f1": round(macro, 2)}}
    d = fr.PACK / res["tag"]
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / "result.json", "w"), indent=2)
    return t1, macro


print("=" * 92, flush=True)
# solo
t1, macro = dump_and_print("solo-res288_at288", P288["res288_clean"])
t1, macro = dump_and_print("solo-res288_at224", P288["res288_clean_at224"])
# 集成池 × τ
pools = {"ens6": ENS6, "ens7r288": ENS6 + ["res288_clean"]}
for pname, pool in pools.items():
    for tau in (0.5, 1.0, 1.25):
        Zs = []
        for t in pool:
            Zs.append(P288[t] if t == "res288_clean" else P224[t])
        base = torch.stack(Zs).mean(0)
        t1, macro = dump_and_print(f"{pname}_logit_plain_tau{tau}", base - tau * lp)
print("=" * 92, flush=True)

tar_path = __import__("pathlib").Path("/home/ma-user/work/trash_fix_results.tar.gz")
import tarfile
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path.stat().st_size, flush=True)
print("DONE_TRASH_FIX8", flush=True)

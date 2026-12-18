"""trash_fix.py —— 在新 Notebook（冯泳涛账号/北京四）上一次跑完 trash 专项实验。

背景：final_clean（修正标签+全量训练）top-1 88.10 / trash 召回 21.43（3/14）。
根因：修正后 trash 训练样本仅 49 张（2.15%），且 trash 本身是异质兜底类。
本脚本按最小改动原则依次训练/评估三个变体 + 一个零训练成本的推理校准：

  final_clean   锚点：与旧机完全相同的配方/种子（复核可复现性，拿到 checkpoint）
  final_w2      完全逆频率重采样（trash 有效过采样 ~10.4x，比 sqrt 版激进）
  final_cw3     损失加权：trash 类 CE 权重 x3（另一种不平衡处理）
  ladj          推理期 logit 均衡（tau=1.0，训练集先验，零训练成本，作用在锚点上）

每个变体训练后各自在测试集评估一次；结果全部落盘并打包，不互相比着调参。
"""
import os, sys, json, time, shutil, tarfile, pathlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler
from torchvision import datasets
from torch.utils.data import DataLoader
import final_run as fr

os.chdir(fr.ROOT)
import torch_npu
device = torch.device("npu:0")
print("device ok:", torch.npu.get_device_name(0), flush=True)

fr.PACK.mkdir(parents=True, exist_ok=True)

# ---------- 数据自检（应为原始标签 434/123） ----------
tr0 = {c: len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES}
print("initial train counts:", tr0, flush=True)

# ---------- 工具：把 history.json 收进结果包 ----------
def collect(tag):
    h = fr.CKPT_ROOT / tag / "history.json"
    if h.is_file():
        shutil.copy(h, fr.PACK / tag / "history.json")

# ---------- 阶段 0：标签清理（清单随包，可审计） ----------
fr.apply_relabel()

# ---------- 阶段 1：锚点 final_clean（与旧机同配方同种子） ----------
ckpt = fr.train_final("final_clean", device)
fr.eval_and_dump(ckpt, "final_clean", device)
collect("final_clean")

# ---------- 阶段 2：final_w2（完全逆频率重采样） ----------
_DL = DataLoader

def patched_dl(dataset, batch_size, shuffle=False, **kw):
    if shuffle:
        labels = [dataset.base.samples[i][1] for i in range(len(dataset))]
        cnt = np.bincount(labels, minlength=6).astype(np.float64)
        w = (1.0 / cnt)[labels]                      # 完全逆频率（比 sqrt 激进）
        w = w / w.sum() * len(w)
        kw["sampler"] = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                              num_samples=len(w), replacement=True)
        shuffle = False
    return _DL(dataset, batch_size, shuffle=shuffle, **kw)

torch.utils.data.DataLoader = patched_dl
ckpt = fr.train_final("final_w2", device)
fr.eval_and_dump(ckpt, "final_w2", device)
collect("final_w2")
torch.utils.data.DataLoader = _DL                      # 恢复

# ---------- 阶段 3：final_cw3（trash CE 权重 x3） ----------
_CE = nn.CrossEntropyLoss
_trash_idx = fr.CLASSES.index("trash")
_weight = None                                          # 延迟到 device 已知后创建

def patched_ce(*a, **kw):
    if kw.get("label_smoothing", None) == 0.05 or (not kw and len(a) == 0):
        w = torch.ones(6, device=device)
        w[_trash_idx] = 3.0
        return _CE(weight=w, label_smoothing=0.05)
    return _CE(*a, **kw)

nn.CrossEntropyLoss = patched_ce
ckpt = fr.train_final("final_cw3", device)
fr.eval_and_dump(ckpt, "final_cw3", device)
collect("final_cw3")
nn.CrossEntropyLoss = _CE                               # 恢复

# ---------- 阶段 4：ladj（在锚点 checkpoint 上做推理校准） ----------
cnt = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
               dtype=np.float64)
prior = cnt / cnt.sum()
from src.model import build_model
model = build_model(num_classes=6, pretrained=False).to(device)
ck = torch.load(str(fr.CKPT_ROOT / "final_clean" / "last.pt"), map_location="cpu",
                weights_only=False)
model.load_state_dict(ck["model"])
model.eval()
test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
loader = _DL(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
all_logits, all_y = [], []
with torch.no_grad():
    for x, y in loader:
        all_logits.append(model(x.to(device)).cpu())
        all_y.append(y)
L = torch.cat(all_logits); Y = torch.cat(all_y)
lp = torch.as_tensor(np.log(prior), dtype=torch.float32)

def metrics(Z):
    pred = Z.argmax(1); top5 = Z.topk(5, dim=1).indices
    cm = torch.zeros(6, 6, dtype=torch.long)
    for t, p in zip(Y.tolist(), pred.tolist()):
        cm[t, p] += 1
    per = {}
    for i, name in enumerate(fr.CLASSES):
        tp = int(cm[i, i]); sup = int(cm[i].sum()); pn = int(cm[:, i].sum())
        rec = tp / sup if sup else 0.0; prec = tp / pn if pn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(prec * 100, 2), "recall": round(rec * 100, 2),
                     "f1": round(f1 * 100, 2), "support": sup}
    t1 = 100 * float((pred == Y).float().mean())
    t5 = 100 * float((top5 == Y[:, None]).any(1).float().mean())
    return t1, t5, per, cm

t1, t5, per, cm = metrics(L - lp)
print("LADJ top1", round(t1, 2), "top5", round(t5, 2),
      "pl", per["plastic"]["recall"], "tr", per["trash"]["recall"], flush=True)
res = {"tag": "final_clean_ladj",
       "test": {"top1": t1, "top5": t5, "per_class": per, "confusion_matrix": cm.tolist()}}
d = fr.PACK / "final_clean_ladj"; d.mkdir(exist_ok=True)
json.dump(res, open(d / "result.json", "w"), indent=2)

# ---------- 收尾横幅 ----------
print("=" * 72, flush=True)
for tag in ("final_clean", "final_w2", "final_cw3"):
    r = json.load(open(fr.PACK / tag / "result.json"))
    pc = r["test"]["per_class"]
    print(f"{tag:12s} top1 {r['test']['top1']:.2f} top5 {r['test']['top5']:.2f} "
          f"pl {pc['plastic']['recall']} tr {pc['trash']['recall']}", flush=True)
print(f"ladj         top1 {t1:.2f} top5 {t5:.2f} "
      f"pl {per['plastic']['recall']} tr {per['trash']['recall']}", flush=True)
print("=" * 72, flush=True)

tar_path = pathlib.Path("/home/ma-user/work/trash_fix_results.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path, tar_path.stat().st_size, flush=True)
print("DONE_TRASH_FIX", flush=True)

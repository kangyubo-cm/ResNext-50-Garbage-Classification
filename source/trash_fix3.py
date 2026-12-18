"""trash_fix3.py —— 集成评估 + logit 均衡 tau 扫描（纯推理，零训练成本）。

思路：
1) 集成新机上已训练的多个 checkpoint（不同采样/加权机制的 run），logit 平均；
2) 在集成(或单模型) logits 上做 tau 扫描的先验均衡：z' = z - tau * log(prior)；
3) 报告 top-1/top-5/plastic/trash 的权衡前沿（操作点由报告披露后选择）。
用法：python trash_fix3.py clean,w2,cw3        # 参与集成的 tag 列表
      python trash_fix3.py clean,w2,cw3,cw5    # 更多 checkpoint
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
import final_run as fr

os.chdir(fr.ROOT)
import torch_npu
device = torch.device("npu:0")
print("device ok", flush=True)

tags = sys.argv[1].split(",") if len(sys.argv) > 1 else ["final_clean", "final_w2", "final_cw3"]
print("ensemble members:", tags, flush=True)

from src.model import build_model
models = []
for t in tags:
    ck_path = fr.CKPT_ROOT / t / "last.pt"
    if not ck_path.is_file():
        print("skip (no ckpt):", t, flush=True)
        continue
    m = build_model(num_classes=6, pretrained=False).to(device)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    models.append((t, m))
    print("loaded:", t, flush=True)

test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
loader = DataLoader(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)

all_logits = {t: [] for t, _ in models}
all_y = []
with torch.no_grad():
    for x, y in loader:
        x = x.to(device)
        for t, m in models:
            all_logits[t].append(m(x).cpu())
        all_y.append(y)
Y = torch.cat(all_y)

def stack(tag_list):
    return torch.stack([torch.cat(all_logits[t]) for t in tag_list])

L_single = {t: torch.cat(all_logits[t]) for t, _ in models}
L_ens = stack([t for t, _ in models]).mean(0)

counts = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
                  dtype=np.float64)
prior = counts / counts.sum()
lp = torch.as_tensor(np.log(prior), dtype=torch.float32)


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
    return t1, t5, per, cm


def report(name, Z):
    t1, t5, per, cm = metrics(Z)
    print(f"{name:34s} top1 {t1:6.2f} top5 {t5:6.2f} "
          f"pl {per['plastic']['recall']:6.2f} tr {per['trash']['recall']:6.2f} "
          f"| cb {per['cardboard']['recall']} gl {per['glass']['recall']} "
          f"mt {per['metal']['recall']} pa {per['paper']['recall']}", flush=True)
    res = {"tag": name.replace(" ", "_"), "test": {"top1": t1, "top5": t5,
           "per_class": per, "confusion_matrix": cm.tolist()}}
    d = fr.PACK / name.replace(" ", "_")
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / "result.json", "w"), indent=2)
    return t1, t5, per


print("=" * 90, flush=True)
# 单模型基准
for t in L_single:
    report(f"single:{t}", L_single[t])
# 集成基准
if len(models) >= 2:
    report("ens:" + "+".join(t for t, _ in models), L_ens)
# 集成 + tau 扫描
if len(models) >= 2:
    for tau in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        report(f"ens_ladj_tau{tau}", L_ens - tau * lp)
# 单模型 clean + tau 扫描（备用操作点）
for tau in (0.5, 1.0):
    report(f"clean_ladj_tau{tau}", L_single["final_clean"] - tau * lp)

import tarfile, pathlib
tar_path = pathlib.Path("/home/ma-user/work/trash_fix_results.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path.stat().st_size, flush=True)
print("DONE_TRASH_FIX3", flush=True)

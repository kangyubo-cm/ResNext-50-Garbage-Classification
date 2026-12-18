"""trash_fix4.py —— 为最终模型（集成+先验校准）导出逐图预测。
用法：python trash_fix4.py final_clean,final_w2,final_cw3 1.25
     参数1=集成成员（逗号分隔），参数2=tau
输出：runs/final_pack/FINAL_v2/{result.json, predictions.csv}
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

members = sys.argv[1].split(",") if len(sys.argv) > 1 else ["final_clean", "final_w2", "final_cw3"]
tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1.25
print("members:", members, "tau:", tau, flush=True)

from src.model import build_model
models = []
for t in members:
    m = build_model(num_classes=6, pretrained=False).to(device)
    ck = torch.load(str(fr.CKPT_ROOT / t / "last.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()
    models.append((t, m))
    print("loaded:", t, flush=True)

test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
loader = DataLoader(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)

# 汇总 logits（用 evaluate 的 rows 结构：adjusted logits 直接算 pred/prob/top5）
rows = []
all_logits, all_y = [], []
with torch.no_grad():
    for x, y in loader:
        lg = sum(m(x.to(device)).cpu() for _, m in models) / len(models)
        all_logits.append(lg)
        all_y.append(y)
L = torch.cat(all_logits)
Y = torch.cat(all_y)
cnt = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
               dtype=np.float64)
prior = cnt / cnt.sum()
Z = L - tau * torch.as_tensor(np.log(prior), dtype=torch.float32)

probs = torch.softmax(Z, dim=1)
pred = Z.argmax(1)
top5 = Z.topk(5, dim=1).indices
for t, p, pr, t5 in zip(Y.tolist(), pred.tolist(), probs.tolist(), top5.tolist()):
    rows.append((t, p, pr, t5))

# 指标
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
crit = torch.nn.CrossEntropyLoss(reduction="sum")
loss = float(crit(Z, Y)) / Y.numel()

res = {"tag": "FINAL_v2", "members": members, "tau": tau,
       "test": {"top1": t1, "top5": t5, "loss": loss, "per_class": per,
                "confusion_matrix": cm.tolist()}}
d = fr.PACK / "FINAL_v2"
d.mkdir(parents=True, exist_ok=True)
json.dump(res, open(d / "result.json", "w"), indent=2)
fr.save_predictions(rows, d / "predictions.csv")
print(f"FINAL_v2 top1 {t1:.2f} top5 {t5:.2f} loss {loss:.4f} "
      f"pl {per['plastic']['recall']} tr {per['trash']['recall']}", flush=True)

import tarfile, pathlib
tar_path = pathlib.Path("/home/ma-user/work/trash_fix_results.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path.stat().st_size, flush=True)
print("DONE_TRASH_FIX4", flush=True)

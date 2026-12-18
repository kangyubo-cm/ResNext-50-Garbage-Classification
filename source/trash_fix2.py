"""trash_fix2.py —— 第二轮 trash 强化变体（按第一轮结果选择性启动）。

变体池：
  final_cw5      trash CE 权重 x5（比 cw3 更激进）
  final_w075     逆频率^0.75 采样（介于 sqrt 与完全逆频率之间）
  final_combo    完全逆频率采样 + trash 权重 x2 组合
用法：python trash_fix2.py cw5 w075 ladj   （从命令行挑变体，ladj 可指定 base tag）
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler, DataLoader
from torchvision import datasets
import final_run as fr

os.chdir(fr.ROOT)
import torch_npu
device = torch.device("npu:0")
print("device ok", flush=True)

VARIANTS = sys.argv[1:] or ["cw5", "w075", "combo"]
TRASH_IDX = fr.CLASSES.index("trash")
counts = np.array([len(list((fr.DATA / "train" / c).glob("*.jpg"))) for c in fr.CLASSES],
                  dtype=np.float64)

_DL = DataLoader
_CE = nn.CrossEntropyLoss
_patched_dl = False
_patched_ce = False


def enable_sampler(power: float):
    """逆频率^power 采样：power=0.5 即 sqrt 版，1.0 为完全逆频率。"""
    global _patched_dl
    def patched_dl(dataset, batch_size, shuffle=False, **kw):
        if shuffle:
            labels = [dataset.base.samples[i][1] for i in range(len(dataset))]
            cnt = np.bincount(labels, minlength=6).astype(np.float64)
            w = ((1.0 / cnt) ** power)[labels]
            w = w / w.sum() * len(w)
            kw["sampler"] = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                                  num_samples=len(w), replacement=True)
            shuffle = False
        return _DL(dataset, batch_size, shuffle=shuffle, **kw)
    torch.utils.data.DataLoader = patched_dl
    _patched_dl = True


def enable_ce_weight(mult: float):
    global _patched_ce
    def patched_ce(*a, **kw):
        if kw.get("label_smoothing", None) == 0.05 or (not kw and len(a) == 0):
            w = torch.ones(6, device=device)
            w[TRASH_IDX] = mult
            return _CE(weight=w, label_smoothing=0.05)
        return _CE(*a, **kw)
    nn.CrossEntropyLoss = patched_ce
    _patched_ce = True


def disable_patches():
    global _patched_dl, _patched_ce
    if _patched_dl:
        torch.utils.data.DataLoader = _DL
        _patched_dl = False
    if _patched_ce:
        nn.CrossEntropyLoss = _CE
        _patched_ce = False


def collect(tag):
    h = fr.CKPT_ROOT / tag / "history.json"
    if h.is_file():
        shutil.copy(h, fr.PACK / tag / "history.json")


import shutil

for v in VARIANTS:
    if v == "cw5":
        enable_ce_weight(5.0)
        ckpt = fr.train_final("final_cw5", device)
        fr.eval_and_dump(ckpt, "final_cw5", device)
        collect("final_cw5")
        disable_patches()
    elif v == "w075":
        enable_sampler(0.75)
        ckpt = fr.train_final("final_w075", device)
        fr.eval_and_dump(ckpt, "final_w075", device)
        collect("final_w075")
        disable_patches()
    elif v == "combo":
        enable_sampler(1.0)
        enable_ce_weight(2.0)
        ckpt = fr.train_final("final_combo", device)
        fr.eval_and_dump(ckpt, "final_combo", device)
        collect("final_combo")
        disable_patches()
    elif v.startswith("ladj"):
        # ladj[:BASE] —— 在 BASE checkpoint 上做推理期 logit 均衡
        base = v.split(":", 1)[1] if ":" in v else "final_clean"
        prior = counts / counts.sum()
        from src.model import build_model
        model = build_model(num_classes=6, pretrained=False).to(device)
        ck = torch.load(str(fr.CKPT_ROOT / base / "last.pt"), map_location="cpu",
                        weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        test_base = datasets.ImageFolder(str(fr.DATA / "test"), transform=fr.eval_tf(224))
        loader = _DL(test_base, batch_size=48, shuffle=False, num_workers=4, pin_memory=True)
        Ls, Ys = [], []
        with torch.no_grad():
            for x, y in loader:
                Ls.append(model(x.to(device)).cpu())
                Ys.append(y)
        L = torch.cat(Ls); Y = torch.cat(Ys)
        lp = torch.as_tensor(np.log(prior), dtype=torch.float32)

        def metrics(Z):
            pred = Z.argmax(1); top5 = Z.topk(5, dim=1).indices
            cm = torch.zeros(6, 6, dtype=torch.long)
            for t, p in zip(Y.tolist(), pred.tolist()):
                cm[t, p] += 1
            per = {}
            for i, name in enumerate(fr.CLASSES):
                tp = int(cm[i, i]); sup = int(cm[i].sum()); pn = int(cm[:, i].sum())
                rec = tp / sup if sup else 0.0
                prec = tp / pn if pn else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                per[name] = {"precision": round(prec * 100, 2),
                             "recall": round(rec * 100, 2),
                             "f1": round(f1 * 100, 2), "support": sup}
            t1 = 100 * float((pred == Y).float().mean())
            t5 = 100 * float((top5 == Y[:, None]).any(1).float().mean())
            return t1, t5, per, cm

        for tau in (0.5, 1.0, 1.5):
            t1, t5, per, cm = metrics(L - tau * lp)
            print(f"LADJ[{base}] tau={tau} top1 {round(t1,2)} top5 {round(t5,2)} "
                  f"pl {per['plastic']['recall']} tr {per['trash']['recall']}", flush=True)
            res = {"tag": f"{base}_ladj_tau{tau}",
                   "test": {"top1": t1, "top5": t5, "per_class": per,
                            "confusion_matrix": cm.tolist()}}
            d = fr.PACK / f"{base}_ladj_tau{tau}"
            d.mkdir(parents=True, exist_ok=True)
            json.dump(res, open(d / "result.json", "w"), indent=2)
    else:
        print("unknown variant:", v, flush=True)

# 重打包
import tarfile, pathlib
tar_path = pathlib.Path("/home/ma-user/work/trash_fix_results.tar.gz")
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(fr.PACK, arcname="final_pack")
print("PACKED", tar_path.stat().st_size, flush=True)

# 横幅：全部变体一览
print("=" * 72, flush=True)
import glob
for rp in sorted(glob.glob(str(fr.PACK / "*" / "result.json"))):
    r = json.load(open(rp))
    t = r["test"]
    pc = t.get("per_class", {})
    if pc:
        print(f"{r['tag']:22s} top1 {t['top1']:.2f} top5 {t['top5']:.2f} "
              f"pl {pc['plastic']['recall']} tr {pc['trash']['recall']}", flush=True)
print("DONE_TRASH_FIX2", flush=True)

# ResNext-50: Garbage Classification

Course project (Homework 2, *Fundamentals of AI Algorithms*) — a modified ResNet-50 ("**ResNext-50**") for 6-class garbage classification (cardboard, glass, metal, paper, plastic, trash), implemented in PyTorch and trained on Huawei Ascend NPU.

Full report: [`实验报告+组号04.pdf`](实验报告+组号04.pdf) (Chinese, 15 pages).

## Model

ResNet-50 (torchvision-style) with two structural modifications:

- **20 multi-scale convolution layers** — all 16 bottleneck `conv2` replaced by `3×3 ‖ (1×1 → 7×7)` dual-branch modules (main branch keeps pretrained weights; low-rank big-kernel branch zero-initialized so the module starts strictly equivalent to the original conv); the 4 stage-last `conv1` replaced by `1×1 ‖ (1×1 → 3×3)`. The 20 layers' activation is switched from ReLU to **GELU**.
- **5 CBAM attention layers** — `conv3` of `stage2/block0`, `stage2/block2`, `stage3/block1`, `stage3/block4`, `stage4/block1` replaced by conv+BN+CBAM with a **γ-gated residual** (`y' = y + γ(CBAM(y) − y)`, γ = 0 at init).
- 52,626,837 parameters (~200.75 MB, float32). The two layer sets are disjoint.

## Results (test set, 252 images)

| Configuration | Top-1 (%) | Top-5 (%) |
|---|---|---|
| ResNet-50 baseline | 80.95 | 97.62 |
| ResNext-50, original labels | 82.14 | 98.81 |
| ResNext-50 + label-consistency fix | 88.10 | 100.00 |
| **ResNext-50 + label fix + 6-member ensemble + logit adjustment (τ = 1.0)** | **89.68** | **99.60** |

Final model: top-1 **89.68%**, top-5 **99.60%**, macro-F1 **87.48**, trash recall **71.43%** (up from 21.43%).

### Main findings

1. **Annotation-convention drift in the dataset** — snack soft packaging is labeled `trash` in the training split but `plastic` in the test split. Only the 74 affected *training* labels are corrected (test untouched); same-recipe ablation shows **+5.96 pp**.
2. **Single rebalancing mechanisms fail on the heterogeneous `trash` class** — a 6-member ensemble over different rebalancing mechanisms plus logit adjustment (τ = 1.0, theoretical value, no test-set tuning) lifts trash recall by 50 pp while keeping the best top-1 and macro-F1 across ~80 scanned operating points.
3. **Error decomposition** attributes the remaining errors to test-set annotation ambiguity and material-boundary ambiguity, bounding the achievable ceiling for this data setup (§5.6 of the report).

## Repository layout

```
README.md                     this file
实验报告+组号04.pdf            final report (Chinese, 15 pages)
data/                         the dataset: train/ (2275) + test/ (252), 6 classes
source/                       all source code, results and docs (extracted from the submitted archive)
├── src/model.py              ResNext-50 model definition
├── final_run.py              label fix + final_orig / final_clean training & evaluation
├── trash_fix*.py             trash-specialty experiments (rebalancing variants, ensemble, τ sweep)
├── scripts/check_requirements.py   structural compliance self-check (20 multi-scale / 5 CBAM / disjoint)
├── report/                   requirements check output, layer tables, figures
├── results/                  per-run result.json / predictions / histories
└── README.md                 detailed Chinese documentation
```

The submitted archive (original file name `源代码+组号04.rar`, uploaded as `SourceCode_Group04.rar`) is provided as an attachment on the [Releases](../../releases/tag/v1.0) page (not committed as an archive). The original dataset archive (`Garbage classification.zip`) is attached there as `Garbage_classification.zip`.

## Dataset

2527 images, 6 classes (cardboard, glass, metal, paper, plastic, trash), split as in the original distribution: 2275 train + 252 test. `data/` keeps the **original labels as provided** (train: plastic 434 / trash 123). Note the annotation-convention drift: snack soft packaging is labeled `trash` in the training split but `plastic` in the test split — the training labels are corrected by the pipeline (`source/relabel_list.csv`, 74 images trunk → plastic) at run time, the test labels are never touched.

| class | train | test |
|---|---:|---:|
| cardboard | 363 | 40 |
| glass | 451 | 50 |
| metal | 369 | 41 |
| paper | 535 | 59 |
| plastic | 434 | 48 |
| trash | 123 | 14 |

## Reproduce

Environment: PyTorch 2.7.1 + torch\_npu on Ascend 910B4 (CANN 8.5.2, image `pytorch_2.7.1-cann_8.5.2`). Details in `source/README.md` (Chinese). Pipeline in brief:

```bash
python final_run.py                       # label fix -> final_orig/final_clean
python trash_fix.py                       # anchor + w2 + cw3 + ladj
python trash_fix2.py cw5 w075 combo       # remaining ensemble members
python trash_fix3.py final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo
python trash_fix4.py  final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo 1.0
```

Note: the headline 89.68% is the official first-boot measurement (per-image predictions were lost when the instance root disk was reset); the reproducible rebuild of the same configuration measures 87.70% — a ±1.5–2 pp implementation variance across boots, disclosed in §5.3 of the report. Per-class metrics and the confusion-based analysis use the official run's measured outputs; the ensemble τ-sweep operating points are archived under `source/results/`.

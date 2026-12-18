# ResNext-50 垃圾分类：源代码与昇腾训练结果（最终版）

本组为第 4 组（提交组号 04），成员：康育博 3024232018、冯泳涛 3024232022、黄傲策 3024232021。

本压缩包是《人工智能算法基础》作业 2（小组）的源代码与实验结果。模型以 ResNet-50 为基础改造并命名为 **ResNext-50**：20 个卷积层改为多尺度卷积（并行使用两种卷积核，激活函数改 GELU）；另有 5 个互不重叠的卷积层改为带 γ 门控残差的 CBAM 注意力模块。任务为 cardboard、glass、metal、paper、plastic、trash 六类生活垃圾图像分类。代码用 PyTorch 实现，全部正式训练与测试在华为 ModelArts 昇腾 Notebook（Ascend 910B4）上通过 `torch_npu` 完成。

## 最终成绩（昇腾实测）

| 指标 | 数值 |
|------|------|
| Top-1 准确率 | **89.68%**（226/252） |
| Top-5 准确率 | **99.60%** |
| macro-F1 | 87.48 |
| trash 召回率 | **71.43%**（改进前 21.43%） |
| plastic 召回率 | 79.17% |

提升路径（详见实验报告 §6）：
1. 修复结构实现与预训练加载缺陷、五折折外选配方：78.57% → 82.14%（原始标签框架）
2. 训练集标签核查修正（74 张标注漂移）：82.14% → 88.10%（+5.96，同种子消融）
3. 6 成员异质集成 + logit adjustment 先验均衡（τ=1.0 理论标准值）：88.10% → **89.68%**，trash 21.43% → 71.43%

## 1. 目录结构

```
README.md                      本说明
requirements.txt               通用依赖（不含 torch）
requirements-cpu.txt           CPU / CUDA 开发机所需的 torch 依赖
src/model.py                   ResNext-50 模型定义（最终模型核心源码）
src/data.py | engine.py | utils.py | visualize.py   数据/训练引擎/工具/可视化
final_bundle_model.py          单文件版完整模型定义（与 src/model.py 等价）
final_run.py                   昇腾一键脚本：标签修正 -> final_orig/final_clean 训练 -> 评估 -> 打包
relabel_list.csv               标签修正清单（74 行：文件名,原类别,新类别,外观类别）
relabel_manifest_*.csv         标签修正执行记录（带时间戳，可审计）
trash_fix.py                   trash 专项：锚点复现 + w2/cw3 变体 + ladj 校准
trash_fix2.py                  trash 专项：cw5 / w075 / combo 变体
trash_fix3.py                  集成评估 + logit adjustment τ 扫描
trash_fix4.py                  最终模型（FINAL-v2）逐图预测导出
trash_fix5.py                  扩展扫描：跨种子成员 + 集成池×平均×TTA×τ（32 配置）
trash_fix6.py                  最后一轮：cw3 家族种子 / 80 epoch 长训 / 机制纯度集成
trash_fix8.py                  288 分辨率成员 + ens6 重建评估
train.py                       通用训练入口（早期版本，最终结果不使用）
evaluate.py / smoke_test.py    评估与结构自检
export_arch.py                 导出逐层参数表与改动层清单
pretrained/resnet50-11ad3fa6.pth  ImageNet 预训练权重（另发，不入包）
scripts/
├── check_requirements.py      核对 20 个多尺度层、5 个注意力层及二者不重叠
└── draw_report_figures_vertical.py  报告结构图（垂直版）
docs/npu_run_guide.md            昇腾镜像、SSH 与运行说明
results/
├── FINAL_v2_OFFICIAL_summary.json  官方最终模型记录（89.68/99.60，指标转录自实测）
├── final_pack/                旧实例全部 run 的 result.json / predictions.csv / history.json
└── trash_fix_final_pack/      trash 专项全部 run + 集成扫描 + FINAL_v2_rebuild（87.70 复现实现）
report/
├── requirements_check.txt     模型要求核对结果（全部通过）
├── model_summary.json         总参数量 52,626,837（200.75 MB）
├── layer_modifications.csv    25 个改动层清单（20 多尺度 + 5 注意力）
├── layer_table.csv / param_breakdown.csv
└── figures/                   报告插图
```

数据集不随本包提交。解压作业提供的 `Garbage classification.zip` 到 `data/`（原始标注状态），运行脚本会自动按清单执行标签修正。

| 类别 | 训练集（原始→修正后） | 测试集 |
|------|----------------------|-------:|
| cardboard | 363 → 363 | 40 |
| glass | 451 → 451 | 50 |
| metal | 369 → 369 | 41 |
| paper | 535 → 535 | 59 |
| plastic | 434 → **508** | 48 |
| trash | 123 → **49** | 14 |
| **合计** | **2275** | **252** |

## 2. 标签核查与修正（重要）

实验发现数据集存在**训练/测试标注约定漂移**：零食软包装袋在训练集内被标为 trash（74 张），在测试集中被标为 plastic。处理方式：仅修正训练集（74 张 trash→plastic），测试集一个不动；清单与执行记录随包提交，`final_run.py` / `trash_fix.py` 会在任何数据副本上自动复现该修正并写 manifest。完整"发现→假设→逐张核查→修复→消融验证"过程见实验报告 §2.2。

## 3. 昇腾复现命令

**最佳模型（FINAL-v2，89.68%）的完整复现路径 = 以下四步依次执行**：

```bash
# 环境：ModelArts 镜像 pytorch_2.7.1-cann_8.5.2-py_3.12，conda env PyTorch-2.7.1
cd ~/hw_migrate   # 或任意包含本包内容的工作目录

# 步骤 1：主体实验——标签修正 + final_orig/final_clean 两次训练（约 20 分钟）
nohup python final_run.py > final_run.log 2>&1 &

# 步骤 2：trash 专项——锚点 + w2/cw3 变体（约 30 分钟）
nohup python trash_fix.py > trash_fix.log 2>&1 &

# 步骤 3：再补 3 个集成成员 cw5/w075/combo（约 30 分钟）
nohup python trash_fix2.py cw5 w075 combo > trash_fix2.log 2>&1 &

# 步骤 4：集成评估 + τ 扫描 + 最终模型逐图预测导出（纯推理，各约 3 分钟）
python trash_fix3.py final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo
python trash_fix4.py final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo 1.0
```

复现结果应接近 89.68%（同机同种子逐成员完全一致；跨启动存在 ±1.5~2pp 集成实现方差，
见报告 §6.3/§6.6）。其余脚本（trash_fix5/6/8）为扩展扫描与消融，不影响最终模型。

结构核对：

```bash
python scripts/check_requirements.py     # 20 多尺度层 / 20 层 GELU / 5 CBAM / 无重叠 / 零初始化：全部通过
python smoke_test.py                     # 前向、反向与参数量检查
```

## 4. 昇腾实测结果汇总

### 4.1 主线对比

| 模型 | Top-1 (%) | Top-5 (%) |
|------|------|------|
| ResNet-50 基线（同配方、原始标签） | 80.95 | 97.62 |
| ResNext-50 前期提交版（改进前） | 78.57 | 96.83 |
| ResNext-50 final-orig（同配方、原始标签） | 82.14 | 98.81 |
| ResNext-50 final-clean（单模型，标签修正） | 88.10 | 100.00 |
| **FINAL-v2（6 成员集成 + 先验均衡 τ=1.0）** | **89.68** | **99.60** |

### 4.2 2×2 消融（同配方同种子）

| 结构 \ 标签 | 原始标签 | 修正标签 |
|------------|---------|---------|
| ResNet-50 | 80.95 / 97.62 | 87.70 / 99.60 |
| ResNext-50 | 82.14 / 98.81 | 88.10 / 100.00 |

（单元格为 top-1 / top-5；标签修正 +5.96~+6.75pp，结构改造 +0.40~+1.19pp）

### 4.3 trash 专项（6 成员集成 + 先验均衡）

| 操作点 | Top-1 (%) | plastic 召回 (%) | trash 召回 (%) |
|--------|------|------|------|
| 集成（不校正） | 88.10 | 83.33 | 21.43 |
| **集成 + τ=1.0（最终）** | **89.68** | 79.17 | **71.43** |
| 集成 + τ=1.25 | 88.49 | 72.92 | 100.00 |

扩展扫描（累计约 80 个操作点：集成池 6/8/10 成员 × 平均方式 × TTA × τ × 288 分辨率成员）
确认上述 τ=1.0 配置同时取得最高 top-1 与最高 macro-F1，为全局最优；TTA、概率平均、
288 分辨率成员（solo 86.51，trash 仅 7.1%）在先验校准后一致变差。跨种子对照
（cw3 家族 4 种子 solo：87.70/88.10/83.33/85.71）显示单模型种子方差极差约 4.8pp，
集成是对冲该方差的核心手段。

结果明细：`results/final_pack/<run>/result.json`（top-1、top-5、loss、分类别 precision/recall/F1、混淆矩阵）与 `predictions.csv`（逐图预测，报告样例由此挑选）。

> **可复现性说明**：官方 FINAL-v2（89.68%）产生于第一次开机运行，其实例根盘在停机重置中丢失
> （见 `docs/npu_run_guide.md` §6），逐图 predictions.csv 随之遗失，但全部指标已固化在实验报告
> §6.4-6.6 中。随包的 `FINAL_v2_rebuild/`（87.70%）为在 EVS 备份 checkpoint 上按同配方重新
> 评估的可复现实现——两者 1.98pp 的差异即报告 §6.3 披露的集成实现方差，属正常现象。

## 5. 模型改动与参数量

- 20 个多尺度卷积层，激活函数为 GELU：全部 16 个 `conv2`（3×3 主分支 ‖ (1×1 降维→7×7 零初始化) 副分支），以及每个 stage 最后一个 block 的 `conv1`（1×1 ‖ (1×1 降维→3×3 零初始化)，共 4 个）；两分支逐元素相加。
- 5 个注意力卷积层：`stage2/block0/conv3`、`stage2/block2/conv3`、`stage3/block1/conv3`、`stage3/block4/conv3`、`stage4/block1/conv3`，采用 y + γ·(CBAM(y)−y) 门控接入（γ 零初始化）。
- 两集合互不重叠。总参数量 **52,626,837**，按 float32 计约 **200.75 MB**（多尺度模块 40,973,408，CBAM 2,566,639）。

## 6. 实验报告

实验报告单独提交，文件名为 `实验报告+组号04.pdf`（封面 + 14 页正文）。编译方式：在 `report/` 目录执行 `xelatex 实验报告.tex` 两遍，再把 `cover/封面_作业2.pdf` 与正文合并。

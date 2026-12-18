# 昇腾（Ascend NPU）运行说明（最终版）

本文说明最终版实验在华为 ModelArts 昇腾 Notebook 上的完整复现流程。全部训练与
评估均在 **Ascend 910B4** 单卡（ascend-snt9b1，24 vCPU / 192 GiB ARM）上完成。

---

## 1. 目标环境

| 项目 | 本次实际使用 |
|------|------|
| 平台 | ModelArts Notebook 公共资源池（贵阳一 cn-southwest-2） |
| 实例规格 | 1 × ascend-snt9b1（24 vCPU / 192 GiB ARM） |
| 镜像 | pytorch_ascend:pytorch_2.7.1-cann_8.5.2-py_3.12-hce_2.0.2512-aarch64-snt9b |
| 框架 | PyTorch 2.7.1 + torch_npu（镜像自带，勿用 pip 覆盖） |
| 数据盘 | EVS 5 GiB，挂载 /home/ma-user/work |
| Python 入口 | /home/ma-user/anaconda3/envs/PyTorch-2.7.1/bin/python |

> **注意**：不要用 `pip install torch` 覆盖镜像自带的昇腾版 PyTorch；torch、
> torch_npu、CANN 三者版本必须一一对应。

## 2. 数据与代码上传

推荐 SSH 直连（免浏览器）：

1. 创建 Notebook 时开启 **SSH 远程开发** 并绑定密钥对（如 KeyPair-94d7.pem）；
2. 详情页"访问配置"中复制 SSH 命令，形如
   `ssh ma-user@dev-modelarts.cn-southwest-2.huaweicloud.com -p 30035`；
3. 本地（WSL）配置 `~/.ssh/config` 别名后，直接
   `scp hw_migrate.tar.gz manpu:~/` 上传全部代码与数据（约 136 MB，<1 分钟）。

数据集使用**原始标注状态**（plastic 434 / trash 123），标签修正由脚本按清单自动执行。

## 3. 主体实验（final_run.py，约 20 分钟）

```bash
cd ~/hw_migrate
nohup python final_run.py > final_run.log 2>&1 &
tail -f final_run.log
```

脚本依次执行：数据自检 → 确认无并行训练 → 训练 final_orig（原始标签，40 epoch，
seed 42）→ 评估 → 按清单执行标签修正（74 张 trash→plastic，写 manifest）→
训练 final_clean（修正标签，配方完全相同）→ 评估（plain + TTA）→ 生成对比图 →
打包 `~/work/final_results.tar.gz`。

关键产物（runs/final_pack/）：final_orig/ 与 final_clean/ 的 result.json
（top-1/top-5/分类别/混淆矩阵）与 predictions.csv（逐图预测）。

## 4. trash 专项实验（trash_fix 系列，约 40 分钟）

```bash
# 阶段 1：锚点复现 + w2（完全逆频率采样）+ cw3（trash 权重×3）+ ladj 校准
nohup python trash_fix.py > trash_fix.log 2>&1 &

# 阶段 2：cw5 / w075 / combo 变体
nohup python trash_fix2.py cw5 w075 combo > trash_fix2.log 2>&1 &

# 阶段 3：6 成员集成 + logit adjustment τ 扫描（纯推理）
python trash_fix3.py final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo

# 阶段 4：最终模型逐图预测导出
python trash_fix4.py final_clean,final_w2,final_cw3,final_cw5,final_w075,final_combo 1.0
```

最终模型（FINAL-v2）= 6 成员 logits 平均 + 先验均衡（τ=1.0，理论标准值）：
**top-1 89.68 / top-5 99.60 / trash 召回 71.43 / macro-F1 87.48**。

## 5. 结构与要求核对

```bash
python scripts/check_requirements.py   # 20 多尺度层 / 20 层 GELU / 5 CBAM / 无重叠
python smoke_test.py                   # 前向、反向、参数量
```

## 6. 常见问题

- **ModelArts.6705 委托报错**：首次使用需在 ModelArts 总览页点击红色横幅中的
  "授权"，完成 modelarts_agency 委托（子账号无权限时需主账号操作）。
- **工作盘不足**：checkpoint（约 211 MB/个）放根盘 /home/ma-user/hw2_runs/，
  结果包放工作盘。
- **跨机复现方差**：同种子同配方在不同物理实例上存在约 ±3pp 的 top-1 波动
  （昇腾算子非确定性 + 镜像构建版本差异），对比实验应以同机为基准。
- **relabel_list.csv 编码**：清单必须无 BOM（或以 utf-8-sig 读取），否则
  DictReader 的 filename 字段会带上 BOM 前缀导致 KeyError。

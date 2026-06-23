# KuaiRand-Pure 序列去偏基础实验设计（E0→E1→E2）

> **状态**：已确认方向 A（先打基础，暂不做 MMoE）  
> **日期**：2026-06-23  
> **依据**：[paper文献导读.md](../../paper文献导读.md) · `paper/2312.07036v1.pdf` · [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO)

---

## 1. 目标

在 **KuaiRand-Pure** 上建立可复现的 **序列 + 去偏** 基础管线，按顺序完成三组实验：

| 阶段 | 代号 | 方法 | 论文 |
|------|------|------|------|
| 1 | **E0** | SASRec + BCE（有偏训练） | Kang & McAuley, ICDM 2018 |
| 2 | **E1** | SASRec + IPS 加权 BCE | Schnabel et al., ICML 2016 |
| 3 | **E2** | SASRec + DRO 联合损失 | Yang et al., WSDM 2024 |

**本阶段不做**：MMoE 多任务（E3/E4）、1K 长序列、语义/caption。

**成功标准**：

1. E0 在 `standard` 测试集 AUC > 0.65（粗 baseline）
2. E0 在 `random` 测试集 AUC **明显低于** standard（验证曝光偏差存在）
3. E1/E2 在 `random` 测试集上 AUC **高于** E0，且 standard↔random gap 缩小
4. 三组实验共用同一数据切分与评估脚本，结果可对比

---

## 2. 任务定义

### 2.1 预测目标

- **主标签**：`is_click`（与 KuaiRand / SASRec / DRO 论文一致）
- **样本单位**：每一条曝光日志行 `(user_id, video_id, time_ms, is_click, is_rand, …)`

### 2.2 样本构造（左开右闭序列）

对每个用户，按 `time_ms` 排序后，对位置 `t`：

```
history_t = [video_id_{t-max_len}, …, video_id_{t-1}]   # 不足则左侧 pad
target_t  = video_id_t
label_t   = is_click_t
```

- `max_seq_len = 50`（与 DebiasedSR_DRO Appendix C 一致）
- 历史序列使用**全部曝光行**的 `video_id`（不仅 click=1），与曝光级预测一致

### 2.3 数据切分

| 集合 | 来源 | 用途 |
|------|------|------|
| **train** | `standard_4_08_4_21` + `standard_4_22_5_08`（`is_rand=0`） | 有偏训练 |
| **val** | 从 train 按时间取最后 10% 用户交互 | 调参 |
| **test_std** | 同上切分中 held-out 的 standard 行 | 有偏测试 |
| **test_rand** | `random_4_22_5_08`（`is_rand=1`） | **去偏测试**（近似无偏） |

**注意**：`test_rand` 不参与训练。`standard_4_08` 仅作历史 context，其行也可进入 train 标签（与 DRO 论文用历史+当前一致）。

可选过滤：`tab=1`（主 Feed，占 84.8%）——默认**先不过滤**，第二轮 ablation 再加。

---

## 3. 模型架构

### 3.1 共享骨干：SASRec

参考 [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO) 与 [kang205/SASRec](https://github.com/kang205/SASRec)：

```
item_emb(video_id) + pos_emb
    → L层 causal TransformerEncoder
    → 取最后有效位置 hidden
    → dot(history_repr, target_emb) → logit
```

| 超参 | 默认值 | 来源 |
|------|--------|------|
| `hidden_size` | 64 | DRO 论文 |
| `num_layers` | 2 | SASRec 常见设置 |
| `num_heads` | 2 | DRO 论文 |
| `dropout` | 0.2 | 项目惯例 |
| `max_seq_len` | 50 | DRO 论文 |

### 3.2 E1：IPS 加权损失

基于 Schnabel (2016) 与 DRO 论文 IPS 分支：

**Propensity（KuaiRand 简化版）**：

利用随机干预 `is_rand` 作为曝光机制的可观测代理：

```
π_rand = #(is_rand=1) / #all  ≈ 0.43  (Pure 实测)
π_std  = 1 - π_rand

propensity(row) = π_rand  if is_rand=1 else π_std
weight(row)     = 1 / propensity(row)
weight(row)     = min(weight, clip_max)   # clip_max=10 防方差爆炸
```

**损失**：

```
L_IPS = mean( weight_i * BCE(logit_i, label_i) )
```

### 3.3 E2：DRO 联合损失（简化首版）

完整复现 DebiasedSR_DRO 的 Expo-M（SASRec+GRU+流行度混合）工作量大。首版采用**可论文引用的简化 DRO**：

**Step 1 — 曝光模拟器**（预训练，参数冻结）：

- 输入：用户最近 `exposure_seq_len=200` 个曝光 `video_id`（DRO 论文设置）
- 模型：独立 SASRec（结构与骨干相同）
- 目标：预测下一个曝光 item（CE）
- 输出：对候选 `video_id` 的曝光概率 `q0(v)`（softmax 或 sigmoid）

**Step 2 — DRO 损失**（论文 Eq.30 闭式）：

```
L_DRO = mean_{(S,v)~q0} [ exp(BCE(logit, label)) ]
```

实现时用曝光模拟器给出的 `q0(v)` 对 batch 内样本加权近似期望。

**Step 3 — 高曝光惩罚**（论文 Eq.4 思想）：

```
penalty(v) = β * q0(v)     # β=0.3，DRO 论文默认值
L_total = L_rec + a * L_DRO - penalty 项并入 L_rec 的 sample weight
```

**联合目标**：

```
L = L_rec + a * L_DRO
```

`a` 默认 `1.0`，在 `{0.1, 1, 10}` 上网格搜索（论文 Fig.4）。

**评估**：除 AUC 外，实现 SNIPS 评估器（DRO 论文 Eq.10），propensity 来自**独立 evaluation simulator**（用 train 曝光数据、与训练模拟器不同时间切分），防泄漏。

---

## 4. 评估指标

| 指标 | 集合 | 说明 |
|------|------|------|
| **AUC** | test_std, test_rand | 主对比指标 |
| **LogLoss** | test_std, test_rand | 校准性 |
| **SNIPS-AUC** | test_std | 去偏评估（E1/E2） |
| **ΔAUC** | rand − std | gap 越小越好 |
| **Coverage@K** | test_std | DRO 论文 RQ4 流行度去偏参考 |

**核心对比表**（`outputs/results/debias_comparison.csv`）：

```
experiment | test_std_auc | test_rand_auc | gap | snips_auc
E0_baseline| ...          | ...           | ... | -
E1_ips     | ...          | ...           | ... | ...
E2_dro     | ...          | ...           | ... | ...
```

---

## 5. 代码结构

```
src/
├── data/
│   ├── load_kuairand.py      # 已有
│   ├── preprocess.py         # ID 映射、切分、propensity 常数
│   └── dataset.py            # PyTorch Dataset
├── models/
│   ├── sasrec.py             # 骨干
│   └── exposure_simulator.py # E2 曝光模拟器
├── trainers/
│   ├── losses.py             # BCE / IPS-BCE / DRO
│   └── train_loop.py         # 训练循环
└── eval/
    └── metrics.py            # AUC, LogLoss, SNIPS

configs/
├── e0_sasrec_baseline.yaml
├── e1_sasrec_ips.yaml
└── e2_sasrec_dro.yaml

scripts/
└── train_sasrec.py           # CLI 入口

outputs/
├── checkpoints/{e0,e1,e2}/
└── results/debias_comparison.csv
```

**不引入**：`src/utils/plot_style.py`、硬编码中文分析 JSON。

---

## 6. 依赖

`requirements.txt` 新增：

```
torch>=2.0
scikit-learn>=1.3
pyyaml>=6.0
tqdm>=4.66
```

---

## 7. 论文与代码对照（实现时必须引用）

| 组件 | 论文 | GitHub |
|------|------|--------|
| 数据集 | Gao et al., CIKM 2022 | [chongminggao/KuaiRand](https://github.com/chongminggao/KuaiRand) |
| SASRec | Kang & McAuley, ICDM 2018 | [kang205/SASRec](https://github.com/kang205/SASRec) |
| IPS | Schnabel et al., ICML 2016 | DRO repo IPS 分支 |
| DRO | Yang et al., WSDM 2024 | [nancheng58/DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO) |
| 去偏评估协议 | Zhao et al., SIGIR 2025 (CaseRec) | train std → test random |

每个模块文件头部用英文 docstring 注明 `References:` 链接，不写硬编码中文「分析」。

---

## 8. 阶段二预留（本 spec 不实现）

- **E3**：SASRec + MMoE（click + long_view）— Ma et al., KDD 2018
- **E4**：E3 + DRO
- **E2 完整版**：Expo-M 三模型混合曝光模拟器
- **1K 长序列**：独立 spec

---

## 9. 风险与简化说明

| 风险 | 应对 |
|------|------|
| Pure 序列不完整（池外 item 缺失） | 接受为已知限制；文档中注明 |
| IPS 方差大 | `clip_max=10`；报告 SNIPS |
| DRO 曝光模拟器训练慢 | 首版单 SASRec simulator，不用 Expo-M |
| 算力不足 | `subsample_users` 配置项（如 5000 用户 smoke test） |

---

## 10. 验收清单

- [ ] `python scripts/train_sasrec.py --config configs/e0_sasrec_baseline.yaml` 可跑通
- [ ] E0/E1/E2 产出 `outputs/results/debias_comparison.csv`
- [ ] E0：`test_rand_auc` < `test_std_auc`
- [ ] E2：`test_rand_auc` > E0 的 `test_rand_auc`（或 gap 显著缩小）
- [ ] 代码中每个 loss 函数可追溯到论文公式编号

---

*下一阶段：MMoE 多任务见独立 spec（待 E0–E2 验收后开启）。*

# Paper 文献导读：序列推荐去偏与多任务学习

> 面向本项目 **KuaiRand-Pure** 实验：多任务学习、因果加权（IPS）、DRO、序列 + 去偏。  
> 更新：2026-06-23  
> 本地 `paper/` 目录目前仅有 **1 篇 PDF**；其余为项目将直接引用的公开论文与代码仓库。

---

## 目录

1. [本地论文：DebiasedSR_DRO（WSDM 2024）](#1-本地论文debiasedsr_drowsdm-2024)
2. [数据集论文：KuaiRand（CIKM 2022）](#2-数据集论文kuairandcikm-2022)
3. [因果加权基线：IPS / SNIPS（ICML 2016 等）](#3-因果加权基线ips--snipsicml-2016-等)
4. [多任务学习：MMoE（KDD 2018）](#4-多任务学习mmoe-kdd-2018)
5. [序列骨干：SASRec（ICDM 2018）](#5-序列骨干sasrecicdm-2018)
6. [后续工作：CaseRec（SIGIR 2025）](#6-后续工作caserec-sigir-2025)
7. [Pure 实验：论文 → 代码映射表](#7-pure-实验论文--代码映射表)
8. [推荐阅读与实现顺序](#8-推荐阅读与实现顺序)

---

## 1. 本地论文：DebiasedSR_DRO（WSDM 2024）

| 项目 | 内容 |
|------|------|
| **本地文件** | `paper/2312.07036v1.pdf` |
| **标题** | *Debiasing Sequential Recommenders through Distributionally Robust Optimization over System Exposure* |
| **作者** | Jiyuan Yang 等（山东大学、上交、Leiden 等） |
| **会议** | WSDM 2024（Oral，Best Paper Honorable Mention） |
| **arXiv** | [2312.07036](https://arxiv.org/abs/2312.07036) |
| **代码** | [nancheng58/DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO) |
| **基于** | [S3-Rec](https://github.com/RUCAIBox/CIKM2020-S3Rec) |

### 1.1 要解决什么问题？

序列推荐（SR）模型通常在**有曝光偏差**的 user-item 交互上训练。用户只能对「被系统展示过」的物品反馈，日志里的点击混合了：

- 用户真实兴趣
- 上一版推荐策略的曝光机制（又称 **previous model bias**）

结果：模型学到的偏好分布 ≠ 真实偏好分布（论文 Fig.1a）。

传统 **IPS（逆倾向得分）** 去偏：

- 主要从**用户交互**估计 propensity，未充分利用**系统曝光**数据
- 方差大、训练不稳定

### 1.2 核心思想（DRO over System Exposure）

论文提出 **Distributionally Robust Optimization（DRO）**：

> 在「以系统曝光分布为名义分布」构造的不确定性集合上，优化**最坏情况**下的损失，使模型对分布偏移更鲁棒。

```
用户视角：交互序列 S_u  →  有偏 SR 模型  →  有偏偏好
系统视角：曝光序列 E_u  →  曝光模拟器  →  曝光分布 q0
                              ↓
                    DRO 不确定性集合 Q
                              ↓
                    去偏后的序列推荐
```

**为何用系统曝光作 nominal distribution？**

1. 曝光 = 推荐系统眼中的「用户可能喜欢的物品」，围绕真实偏好
2. 曝光数据同时编码了**曝光机制**与**先验偏好**信息

### 1.3 方法拆解（三块）

#### （1）曝光模拟器（Exposure Simulator）

- **输入**：系统曝光序列 \(E^u = (e_1^u, \ldots, e_n^u)\)（含曝光未点击）
- **结构**：**混合多路推荐器** Expo-M = SASRec + GRU4Rec + **流行度 booster**
- **输出**：每个 item 的曝光概率 \(q_0(S_u, v)\)
- **训练**：在曝光数据上预训练；推理时用**用户交互序列**作输入（模拟「给定历史，系统会推什么」）
- **代码入口**：`exposure.py`

#### （2）DRO 损失 + 高曝光惩罚

- 在 KL 散度约束下，DRO 损失有闭式解（论文 Eq.30）：

  \[
  \mathcal{L}''_{DRO}(\theta) = \mathbb{E}_{(S_u,v)\sim q_0}\left[e^{\ell(S_u,v;\theta)}\right]
  \]

- **联合目标**（Eq.8）：\(a \cdot \mathcal{L}_{DRO} + \mathcal{L}_{rec}\)，超参 \(a\) 控制去偏强度
- **高曝光惩罚**（Eq.4）：对系统认为「高曝光概率」的 item 降权，缓解对偏置样本的偏好高估

#### （3）去偏评估：SNIPS Evaluator

- 离线测试集本身也有偏 → 用 **Self-Normalized IPS（SNIPS）** 评估
- propensity = 曝光概率；用**另一份未见曝光数据**训练的 evaluation simulator 防泄漏
- **代码入口**：`evaluation.py`

### 1.4 实验数据集（注意：不是 KuaiRand）

| 数据集 | 用户 | 物品 | 曝光 | 点击 | 特点 |
|--------|------|------|------|------|------|
| **ZhihuRec** | 7,862 | 9,223 | 771,550 | 214,853 | 问答推荐，含 impression + click |
| **Tenrec** | 31,722 | 24,653 | 1,738,116 | 912,812 | 视频 Feed，含曝光未点击 |

**序列设置**（Appendix C）：

- 交互历史：最近 **50** 次点击
- 曝光历史：最近 **200** 次曝光
- 骨干：**SASRec**、**GRU4Rec**
- embedding dim = 64，Adam lr = 0.005

**主要结论**：

- DRO 在 Recall/NDCG 上优于 vanilla SASRec 和 RelMF
- 相比 IPS，DRO **方差更小**；IPS 有时 debias 好但精度差
- Expo-M 混合曝光模拟器显著优于单模型
- 适当 \(a\) 可同时提升去偏与精度；\(a\) 过大则损失个性化

### 1.5 迁移到 KuaiRand-Pure 的要点

| DRO 论文假设 | KuaiRand-Pure 对应 |
|--------------|-------------------|
| 系统曝光序列 \(E^u\) | **所有日志行**（含 `is_click=0` 的曝光未点击） |
| 用户交互序列 \(S^u\) | `is_click=1` 或 `long_view=1` 的子序列 |
| 曝光模拟器 | 可简化为：SASRec on 全曝光 + 流行度头；或直接用 `is_rand` 估计 propensity |
| 去偏评估 | **`log_random_4_22_5_08`（is_rand=1）** 作近似无偏测试集 |
| 骨干 | SASRec（与论文一致） |

**KuaiRand 的优势**：有真实随机干预 `is_rand=1`，propensity 不必完全依赖曝光模拟器——这是比 ZhihuRec/Tenrec 更强的因果识别。

---

## 2. 数据集论文：KuaiRand（CIKM 2022）

| 项目 | 内容 |
|------|------|
| **标题** | *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos* |
| **作者** | Chongming Gao 等 |
| **链接** | [arXiv:2208.08696](https://arxiv.org/pdf/2208.08696) · [kuairand.com](https://kuairand.com/) · [GitHub](https://github.com/chongminggao/KuaiRand) |

### 2.1 核心贡献

- 在快手 Feed 中**随机插入**候选池（7,583）视频，收集 **数百万** 干预曝光
- 每条交互 **12 种反馈**：click、like、long_view、play_time、follow、comment…
- 支持：**去偏、OPE、RL、长序列、多任务**

### 2.2 三版本

| 版本 | 用途 |
|------|------|
| **Pure** | 仅候选池日志；适合去偏、多任务、快速实验（序列不完整） |
| **1K** | 1000 用户完整序列；适合长序列 |
| **27K** | 完整数据；适合 OPE / RL |

### 2.3 与本项目 EDA 一致的关键事实（Pure）

- 随机曝光占比 ~**43%**（远高于 1K 的 ~0.4%）
- `is_click`：random **17.7%** vs standard **45.8%**
- `long_view`：random **8.5%** vs standard **33.0%**
- 主预测目标业界默认：**is_click**；多任务常加 **long_view**

---

## 3. 因果加权基线：IPS / SNIPS（ICML 2016 等）

| 项目 | 内容 |
|------|------|
| **奠基论文** | Schnabel et al., *Recommendations as Treatments: Debiasing Learning and Evaluation*, ICML 2016 |
| **链接** | [PDF](http://proceedings.mlr.press/v48/schnabel16.pdf) |
| **SNIPS** | Swaminathan & Joachims, 2015 |

### 3.1 思想

把推荐看成「治疗分配」：只有被展示（\(O_{u,i}=1\)）的 \((u,i)\) 才有观测。

**IPS 评估器**：

\[
\hat{R}_{IPS}(\hat{Y}|P) = \frac{1}{|O|}\sum_{(u,i):O_{u,i}=1} \frac{\delta_{u,i}(Y,\hat{Y})}{P_{u,i}}
\]

**训练**：损失乘以 \(1/\hat{P}_{u,i}\)，降低「常被曝光」样本权重。

### 3.2 在 KuaiRand-Pure 上的简化实现（有论文支撑）

KuaiRand 有 **`is_rand`**，可定义：

| 样本类型 | 近似 propensity |
|----------|----------------|
| `is_rand=1` | \(P \approx \pi_{rand}\)（候选池随机插入比例，可用全局或 per-user 估计） |
| `is_rand=0` | \(P \approx \pi_{std}\)（标准推荐曝光概率） |

**IPS 加权 BCE**（训练）：

\[
\mathcal{L}_{IPS} = \frac{1}{N}\sum_{i} \frac{\mathbb{1}[O_i] \cdot \ell_i}{\hat{p}_i}
\]

参考近期实践：[Counterfactual Risk Minimization with IPS-Weighted BPR](https://arxiv.org/html/2509.00333v1)（2025，含 SNIPS 与 variance reduction）。

### 3.3 与 DRO 的关系

- **IPS**：逐样本 reweight，实现简单，**方差大**
- **DRO**：优化最坏情况分布，**更稳定**（DebiasedSR_DRO 论文 Table 1 实证）
- **本项目**：两者都实现，作为 ablation 对照

---

## 4. 多任务学习：MMoE（KDD 2018）

| 项目 | 内容 |
|------|------|
| **论文** | Ma et al., *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*, KDD 2018 |
| **链接** | [KDD page](https://www.kdd.org/kdd2018/accepted-papers/view/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-) |
| **工业案例** | Zhao et al., *Recommending What Video to Watch Next: A Multitask Ranking System*, RecSys 2019（YouTube，MMoE + 多目标） |
| **代码参考** | [DeepCTR-Torch MMOE](https://github.com/shenweichen/DeepCTR-Torch) · [NextRec/mmoe.py](https://github.com/zerolovesea/NextRec/blob/main/nextrec/models/multitask/mmoe.py) |

### 4.1 思想

多个任务（click、long_view、like…）共享 **Expert 子网络池**，每个任务有独立 **Gate** 学习对 Expert 的加权组合，再进任务专属 Tower。

```
         ┌─ Gate_click ──→ Tower_click → ŷ_click
SASRec ──┤
  表征   ├─ Gate_lv ─────→ Tower_lv ──→ ŷ_long_view
         └─ Gate_like ───→ Tower_like → ŷ_like
              ↑
         Shared Experts (×K)
```

### 4.2 为何选 click + long_view（不首选 like）

| 目标 | Pure 正样本率 | 多任务可行性 |
|------|--------------|-------------|
| is_click | 33.6% | 主任务 |
| long_view | 22.4% | 与 click 相关 0.75，语义不同（观看深度） |
| is_like | 1.25% | 太稀疏，仅作第三任务或不做 |

KuaiRand 官方论文明确推动 **12 信号多任务**；KuaiSim 用 6 个正反馈；UniRank 在 KuaiRand 上评 click/like/long_view 等。

### 4.3 序列 + MMoE 的实现路径

1. **共享序列编码器**：SASRec encoder（与 DebiasedSR_DRO 骨干一致）
2. **任务头**：MMoE（Expert + Gate + Tower）
3. **损失**：\(\mathcal{L} = \mathcal{L}_{click} + \lambda \mathcal{L}_{long\_view}\)（可先不加 like）

---

## 5. 序列骨干：SASRec（ICDM 2018）

| 项目 | 内容 |
|------|------|
| **论文** | Kang & McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018 |
| **链接** | [arXiv:1808.09781](https://arxiv.org/abs/1808.09781) |
| **代码参考** | [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO)（内置 SASRec）· [kang205/SASRec](https://github.com/kang205/SASRec) |

### 5.1 思想

因果 self-attention 编码用户历史 item 序列，预测下一 item / 当前候选是否交互。

### 5.2 在本项目中的角色

- **所有去偏方法的共享骨干**（DRO 论文亦采用 SASRec）
- Pure 序列中位数 57，`max_seq_len=50` 与 DRO 论文设置一致
- 任务形式：**曝光行级二分类**（给定历史 + 候选 video，预测 click / long_view）

---

## 6. 后续工作：CaseRec（SIGIR 2025）

| 项目 | 内容 |
|------|------|
| **论文** | Zhao et al., *Improving Sequential Recommenders through Counterfactual Augmentation of System Exposure*, SIGIR 2025 |
| **链接** | [arXiv:2504.13482](https://arxiv.org/pdf/2504.13482) |
| **代码** | [ZiqiZhao1/CaseRec](https://github.com/ZiqiZhao1/CaseRec)（基于 DebiasedSR_DRO + S3-Rec） |

### 6.1 与 DRO 的关系

- **同一作者团队**的延伸工作
- DRO：鲁棒优化 + 曝光模拟器
- CaseRec：用**反事实曝光增强**（替换曝光序列中的 item）+ Decision Transformer + 用户模拟器
- **在 KuaiRand-Pure 上实验**：用 KuaiRand-15policies 训练，**KuaiRand-Random 评估**

### 6.2 本项目阶段建议

CaseRec 实现复杂（RL + 用户模拟器 + DT），**第二阶段**再考虑。第一阶段以 **SASRec + IPS + DRO + MMoE** 为主干，与 DRO 代码库一脉相承。

---

## 7. Pure 实验：论文 → 代码映射表

以下为 **有论文 + 有开源参考** 的实现计划（尚未编码，作为设计依据）：

| 实验模块 | 论文依据 | 代码参考 | Pure 数据用法 |
|----------|----------|----------|---------------|
| **数据管道** | KuaiRand CIKM'22 | [load_kuairand.py](../src/data/load_kuairand.py) | 三表合并、按 `time_ms` 排序 |
| **序列样本** | SASRec ICDM'18 | DebiasedSR_DRO `data_process_*.py` | 历史 50 步，预测当前曝光 |
| **Baseline** | SASRec | DebiasedSR_DRO `run_full.py` | standard 训练，standard 测试 |
| **IPS 训练** | Schnabel ICML'16 | DebiasedSR_DRO IPS 分支 | loss × 1/π(is_rand) |
| **SNIPS 评估** | Yang WSDM'18 / Schnabel | DebiasedSR_DRO `evaluation.py` | random 集 + propensity |
| **DRO 训练** | Yang WSDM'24 | [DebiasedSR_DRO](https://github.com/nancheng58/DebiasedSR_DRO) | 曝光模拟器 + Eq.8 联合损失 |
| **多任务 MMoE** | Ma KDD'18 | DeepCTR-Torch / NextRec | click + long_view 双任务 |
| **去偏对比评估** | KuaiRand + CaseRec | CaseRec 实验协议 | train standard → test random |

### 7.1 推荐实验矩阵（Ablation）

| ID | 模型 | 训练损失 | 训练数据 | 测试 A | 测试 B |
|----|------|----------|----------|--------|--------|
| E0 | SASRec | BCE | standard | standard AUC | random AUC |
| E1 | SASRec | IPS-BCE | standard | standard SNIPS | random AUC |
| E2 | SASRec | DRO+BCE | standard + 曝光模拟器 | standard SNIPS | random AUC |
| E3 | SASRec+MMoE | BCE 双任务 | standard | click/long_view AUC | random AUC |
| E4 | SASRec+MMoE | DRO+BCE | 同 E2 | 同 E3 | random 双任务 AUC |

**核心观察指标**：

- **E0 在 random 上 AUC 掉多少** → 曝光偏差有多严重
- **E2/E4 vs E0** → 去偏是否缩小 standard↔random gap
- **E3 vs E0** → 多任务是否提升 long_view 且不伤害 click

### 7.2 KuaiRand 相对 DRO 论文的简化

DRO 原文需要完整 impression 日志。KuaiRand 日志**本身就是曝光+反馈**，且 Pure 有 43% 随机曝光，因此：

1. **曝光序列** = 用户全部日志（按时间）
2. **交互序列** = click=1 子集
3. **Propensity** = 除曝光模拟器外，可直接用 `P(is_rand=1|context)` 或全局 π 作 IPS 下界
4. **无偏测试** = `log_random_4_22_5_08` 或 `is_rand=1` 切片

---

## 8. 推荐阅读与实现顺序

```
① KuaiRand 数据集论文（理解 is_rand、12 反馈）
        ↓
② SASRec 论文 + DebiasedSR_DRO README（跑通骨干与数据格式）
        ↓
③ 本地 paper/2312.07036v1.pdf 精读 §4 Method + §5 Experiments
        ↓
④ Schnabel IPS 论文 §3.3（理解加权训练与评估）
        ↓
⑤ MMoE 论文 + DeepCTR 示例（多任务头）
        ↓
⑥ CaseRec（可选，进阶反事实增强）
```

### 本地 `paper/` 目录现状

```
paper/
└── 2312.07036v1.pdf    ← DebiasedSR_DRO（WSDM 2024）
```

若后续补充 PDF（如 KuaiRand 原文、CaseRec、Schnabel IPS），可在此文档追加对应章节。

---

## 参考文献（BibTeX 简表）

```bibtex
@inproceedings{Yang2024DebiasedSR,
  title={Debiasing Sequential Recommenders through Distributionally Robust Optimization over System Exposure},
  author={Jiyuan Yang and others},
  booktitle={WSDM},
  year={2024}
}

@inproceedings{Gao2022KuaiRand,
  title={KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos},
  author={Chongming Gao and others},
  booktitle={CIKM},
  year={2022}
}

@inproceedings{Schnabel2016IPS,
  title={Recommendations as Treatments: Debiasing Learning and Evaluation},
  author={Tobias Schnabel and others},
  booktitle={ICML},
  year={2016}
}

@inproceedings{Ma2018MMoE,
  title={Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts},
  author={Jiaqi Ma and others},
  booktitle={KDD},
  year={2018}
}

@inproceedings{Kang2018SASRec,
  title={Self-Attentive Sequential Recommendation},
  author={Wang-Cheng Kang and Julian McAuley},
  booktitle={ICDM},
  year={2018}
}

@inproceedings{Zhao2025CaseRec,
  title={Improving Sequential Recommenders through Counterfactual Augmentation of System Exposure},
  author={Ziqi Zhao and others},
  booktitle={SIGIR},
  year={2025}
}
```

---

*本文档为 Pure 实验的设计依据。实现前请确认实验矩阵（§7.1）是否符合你的算力与时间预期。*

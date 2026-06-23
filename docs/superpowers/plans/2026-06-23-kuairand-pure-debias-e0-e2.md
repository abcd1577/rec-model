# KuaiRand-Pure 去偏基础实验（E0→E1→E2）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 KuaiRand-Pure 上实现 SASRec baseline（E0）、IPS 加权训练（E1）、DRO 去偏训练（E2），并产出可对比的去偏评估表。

**Architecture:** `load_kuairand` → `preprocess`（切分+ID映射）→ `dataset`（序列样本）→ `sasrec` 骨干 → `losses`（BCE/IPS/DRO）→ `train_sasrec.py` CLI → `metrics`（AUC+SNIPS）。E2 额外预训练 `exposure_simulator` 并冻结。

**Tech Stack:** Python 3.10+, PyTorch, pandas, scikit-learn, PyYAML

**Design spec:** [2026-06-23-kuairand-pure-debias-design.md](../specs/2026-06-23-kuairand-pure-debias-design.md)

---

## File Map

| File | Responsibility |
|------|----------------|
| `src/data/preprocess.py` | 用户内时间排序、train/val/test 切分、video_id→idx、propensity 常数 |
| `src/data/dataset.py` | `KuaiRandSeqDataset`：返回 history, target, label, is_rand, weight |
| `src/models/sasrec.py` | Causal Transformer + dot-product scorer |
| `src/models/exposure_simulator.py` | 曝光序列 SASRec，输出 q0(v) |
| `src/trainers/losses.py` | `bce_loss`, `ips_bce_loss`, `dro_loss` |
| `src/trainers/train_loop.py` | epoch 训练、验证、checkpoint |
| `src/eval/metrics.py` | AUC, LogLoss, SNIPS-weighted metric |
| `scripts/train_sasrec.py` | argparse + yaml 配置入口 |
| `configs/e{0,1,2}_*.yaml` | 三组实验超参 |
| `tests/test_dataset.py` | 数据集形状与切分不变量 |

---

### Task 1: 依赖与配置脚手架

**Files:**
- Modify: `requirements.txt`
- Create: `configs/e0_sasrec_baseline.yaml`, `configs/e1_sasrec_ips.yaml`, `configs/e2_sasrec_dro.yaml`

- [ ] **Step 1:** 在 `requirements.txt` 追加 `torch>=2.0`, `scikit-learn>=1.3`, `pyyaml>=6.0`, `tqdm>=4.66`
- [ ] **Step 2:** 创建三个 yaml，共享字段：`max_seq_len: 50`, `hidden_size: 64`, `batch_size: 256`, `lr: 0.001`, `epochs: 10`；E1 加 `ips_clip_max: 10`；E2 加 `dro_alpha: 1.0`, `exposure_seq_len: 200`, `popularity_beta: 0.3`
- [ ] **Step 3:** `pip install -r requirements.txt` 验证

---

### Task 2: 数据预处理 `preprocess.py`

**Files:**
- Create: `src/data/preprocess.py`
- Test: `tests/test_preprocess.py`

**References:** KuaiRand CIKM'22 field schema; design spec §2.3

- [ ] **Step 1:** 写失败测试：`build_splits()` 返回 train/val/test_std/test_rand，且 test_rand 全为 `is_rand=1`
- [ ] **Step 2:** 实现 `build_id_maps(logs)` → `{video_id: idx}`, `num_items`
- [ ] **Step 3:** 实现 `compute_propensity_constants(logs)` → `pi_rand`, `pi_std`
- [ ] **Step 4:** 实现 `build_splits(logs, val_ratio=0.1)`：
  - train = standard 两表
  - test_rand = random 表
  - val = train 按时间后 10%
- [ ] **Step 5:** 运行 `pytest tests/test_preprocess.py -v`

---

### Task 3: PyTorch Dataset `dataset.py`

**Files:**
- Create: `src/data/dataset.py`
- Test: `tests/test_dataset.py`

**References:** SASRec ICDM'18 left-to-right; DRO paper seq_len=50

- [ ] **Step 1:** 写失败测试：样本含 `history` shape `[max_len]`, `target` int, `label` float, `weight` float
- [ ] **Step 2:** 实现 `KuaiRandSeqDataset`：按 user 分组预计算样本索引
- [ ] **Step 3:** `__getitem__`：左侧 pad 0，causal 历史不含当前行
- [ ] **Step 4:** 支持 `ips_weight=True` 时用 propensity 填 `weight`
- [ ] **Step 5:** 运行 `pytest tests/test_dataset.py -v`

---

### Task 4: SASRec 模型 `sasrec.py`

**Files:**
- Create: `src/models/sasrec.py`
- Test: `tests/test_sasrec.py`

**References:** [kang205/SASRec](https://github.com/kang205/SASRec); DebiasedSR_DRO

- [ ] **Step 1:** 写失败测试：`forward(history, target)` → logits shape `[B]`
- [ ] **Step 2:** 实现 `ItemEmbedding` + `PositionalEncoding`
- [ ] **Step 3:** 实现 causal `nn.TransformerEncoder`（mask 上三角）
- [ ] **Step 4:** 取最后非 pad 位置 hidden，与 target embedding 点积
- [ ] **Step 5:** 运行 `pytest tests/test_sasrec.py -v`

---

### Task 5: 损失函数 `losses.py`

**Files:**
- Create: `src/trainers/losses.py`
- Test: `tests/test_losses.py`

**References:** Schnabel ICML'16 (IPS); Yang WSDM'24 Eq.8, Eq.30

- [ ] **Step 1:** 实现 `bce_loss(logits, labels, weights=None)`
- [ ] **Step 2:** 实现 `ips_bce_loss` = weighted BCE，`weights=1/propensity`，`clip_max`
- [ ] **Step 3:** 实现 `dro_loss(logits, labels, q0_probs, alpha=1.0)` = `mean(exp(bce_i))` 加权
- [ ] **Step 4:** 单元测试：IPS weight 在 `is_rand=1` 样本上更大
- [ ] **Step 5:** 运行 `pytest tests/test_losses.py -v`

---

### Task 6: 评估 `metrics.py`

**Files:**
- Create: `src/eval/metrics.py`

**References:** Schnabel SNIPS; DRO paper Eq.10

- [ ] **Step 1:** 实现 `auc_score(y_true, y_score)`
- [ ] **Step 2:** 实现 `snips_auc(y_true, y_score, propensity, k=0.5)` 自归一化加权
- [ ] **Step 3:** 实现 `evaluate(model, loader, device)` 返回 dict

---

### Task 7: 训练循环 + E0 baseline

**Files:**
- Create: `src/trainers/train_loop.py`
- Create: `scripts/train_sasrec.py`

- [ ] **Step 1:** 实现 `train_epoch`, `eval_epoch`, `save_checkpoint`
- [ ] **Step 2:** `scripts/train_sasrec.py` 读取 yaml，`experiment=e0` 用 `bce_loss`
- [ ] **Step 3:** Smoke test：`subsample_users: 500`, `epochs: 2`
  ```bash
  python scripts/train_sasrec.py --config configs/e0_sasrec_baseline.yaml
  ```
- [ ] **Step 4:** 验证输出 `outputs/checkpoints/e0/` 和 metrics json

---

### Task 8: E1 IPS 实验

**Files:**
- Modify: `scripts/train_sasrec.py`（`experiment=e1` 分支）

- [ ] **Step 1:** e1 配置启用 `loss: ips_bce`
- [ ] **Step 2:** 全量用户训练（或 config 指定 `subsample_users: null`）
- [ ] **Step 3:** 记录 `test_std_auc`, `test_rand_auc`, `snips_auc` 到 `outputs/results/e1_metrics.json`

---

### Task 9: E2 DRO 实验

**Files:**
- Create: `src/models/exposure_simulator.py`
- Modify: `scripts/train_sasrec.py`

**References:** DebiasedSR_DRO `exposure.py`

- [ ] **Step 1:** 实现 `ExposureSimulator`：SASRec next-exposure 预训练
- [ ] **Step 2:** 脚本先 `pretrain_exposure_simulator` 再训练主模型（simulator 冻结）
- [ ] **Step 3:** 主训练用 `loss: dro`（`L_rec + alpha * L_DRO`）
- [ ] **Step 4:** 用 evaluation simulator（train 曝光 80% 训练，20% 作 eval propensity）算 SNIPS
- [ ] **Step 5:** 产出 `outputs/results/e2_metrics.json`

---

### Task 10: 结果汇总

**Files:**
- Create: `scripts/summarize_results.py`
- Create: `outputs/results/debias_comparison.csv`

- [ ] **Step 1:** 读取 e0/e1/e2 metrics json，合并为 CSV
- [ ] **Step 2:** 打印 gap = rand_auc - std_auc 对比表
- [ ] **Step 3:** 在 `docs/记录.md` 追加一节实验结果（用户手写或脚本生成表格）

---

## 建议执行顺序

```
Task 1 → 2 → 3 → 4 → 5 → 6 → 7 (E0 跑通)
                              → 8 (E1)
                              → 9 (E2)
                              → 10 (汇总)
```

## Smoke vs Full

| 模式 | config 设置 | 用途 |
|------|-------------|------|
| smoke | `subsample_users: 500`, `epochs: 2` | 验证管线 |
| full | `subsample_users: null`, `epochs: 10` | 正式结果 |

---

*MMoE 多任务（E3/E4）在本 plan 完成后另开 plan。*

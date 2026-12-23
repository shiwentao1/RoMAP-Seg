# RoMAP-Seg

**ROI-Weighted Convex Tempered-MAP Personalization for Medical Image Segmentation**  
面向医学图像多医生标注分割的 **零训练、骨干无关、毫秒级凸优化测试时个性化** 框架。

---

## 一、30 秒看懂这个方法

给定任意冻结的分割骨干（Probabilistic U-Net、5× Deep Ensemble 或基础模型）输出的 **共识概率图 `p_mean`**、**逐像素不确定性图 `u_map`** 以及输入图像 `imgs`，只需目标标注者提供的 **K 张支撑样本**（K = 1..5），`RoMAP-Seg` 求解一个 **4 参数严格凸加权逻辑回归（Tempered-MAP）**：

- **核心基函数（`physics4`，4 个参数）**：`φ = [l, 1, w_soft · u_norm, w_soft · c_fisher]`
  - `l`：共识概率的 logit 缩放（温度校准）
  - `1`：全局偏置（控制分割阈值 / 面积偏好）
  - `w_soft · u_norm`：不确定性调制项（主要降低高不确定区域的校准误差 `U-ECE`）
  - `w_soft · c_fisher`：前景-环带 Fisher 对比度项（边界局部微调）
- **3D 扩展模式（`physics6_3d`，6 个参数）**：追加纵向解剖偏移项 `w_soft · z_signed` 与核心-两端截断项 `w_soft · z_cap`，配合 `volume_level=True` 体积级归一化（消除逐切片先验稀释与空切片噪声）和零参数 `bayes_expected_dice_thresh` 决策层（`2D` 时自动退化为 `physics4`）。
- **核心权重（Contribution #1）**：与标签 `y` 严格独立的 ROI 不确定性加权 `w_roi = u_norm + 0.05 · roi_bin`，避免大片简单背景淹没边界信号。
- **锁定先验（在 RIGA+ Cup Fold-0 验证集锁定，跨所有实验零调参迁移）**：`λ_a = 0.8, λ_b = 0.2, λ_v = 1.5`。
- **计算代价**：阻尼牛顿法求解，**零反向传播、零显存训练、2D 单次适配 ~0.4–2.9 ms**。

---

## 二、目录结构导览

```text
RoMAP-Seg/
├── README.md                              # 本说明文档（中文导览 + 论文结果对照表）
├── romap_seg/                             # 核心 Python 包（所有共用逻辑统一收口在这里）
│   ├── __init__.py                        # 导出 RoMAPPersonalizer（兼容别名 ConvexPhysicsPersonalizer）
│   ├── paths.py                           # 自动识别本地 / 实验室服务器路径与缓存目录
│   ├── personalizer.py                    # 核心算法：5 模式基函数（含 physics6_3d & volume_level）+ 阻尼牛顿凸 MAP
│   ├── metrics.py                         # Dice / HD95 / NSD@2 / ROI-ECE / U-ECE / 配对统计 / Δ_swap / bayes_expected_dice_thresh
│   ├── eval_core.py                       # 冻结 Stage-I 加载、缓存、固定支撑评测与通用求解器
│   ├── baselines.py                       # 外部对比基线（CM-Global, BitFit, LoRA, Pionono, 5× Deep Ensemble）
│   └── npc170_dataset.py                  # NPC-170 严格按患者隔离的 3D 数据加载与 4-Fold 划分
├── experiments/                           # 论文实验脚本（按 01–11 编号，零跨脚本耦合）
│   ├── 01_riga_cup_main.py                # 主实验：RIGA+ 视杯 4-Fold CV & MESSIDOR 440 盲测
│   ├── 02_riga_peft_baselines.py          # 外部小样本基线（Uniform-Platt, CM, BitFit, LoRA r=4）
│   ├── 03_riga_pionono_baseline.py        # Pionono (MICCAI'23) 4-Fold 训练与无偏 MAP/MLE 适配
│   ├── 04_riga_disc_and_rotR3.py          # RIGA+ 视盘（4-Fold + MESSIDOR）与 Rotated-R3 留出实验
│   ├── 05_mechanism_ablations.py          # 机制消融：w_roi vs 均匀权重、逐项剔除、先验敏感性、K=1..20
│   ├── 06_gperp_audit_and_oracle.py       # g_perp Fisher 曲率诊断（裁剪为 4 参数）& 478-shot Oracle 上界
│   ├── 07_lidc_ct_transfer.py             # LIDC-IDRI CT 跨模态零样本迁移（患者严格隔离）
│   ├── 08_backbone_deep_ensemble.py       # 跨骨干即插即用：收敛版 5× ResNet-34 Deep Ensemble
│   ├── 09_personalization_swap_audit.py   # 6×6 交叉标注者交换审计（验证个体特异性 Δ_swap）
│   ├── 10_npc170_4fold_loro.py            # NPC-170 120 例 3D MRI 4-Fold 患者 × LORO 联合交叉验证
│   └── 11_riga_holdout_r46_and_epoch_audit.py # RIGA+ Holdout [R4,R6] 4-Fold CV + Fold-0 Epoch 充分性审计
├── reports/                               # 与 experiments/ 01–11 一一对应的实测报告
│   ├── 01_riga_cup_main.txt ... 11_riga_holdout_r46_and_epoch_audit.txt
│   └── archive/                           # 已淘汰或中间阶段审计报告（Active Calibration、早期 swap）
├── tests/
│   └── test_personalizer.py               # 单元测试（含 3D 体积级模式）+ 与原版实现数值一致性检验（max|diff| < 1e-5）
├── scripts/
│   └── run_tests.sh                       # 服务器一键运行语法检查 + 单测 + 12 脚本 dry-import
├── dataset/       (服务器软链)            # 指向原数据目录（零拷贝）
└── checkpoints/   (服务器软链)            # 指向已训练权重目录（零拷贝）
```

> 原始参考代码保留在兄弟目录 `D-Persona/`（只读参照，未做改动）。  
> 历史 Colab 打包文件、旧上传压缩包与临时监控脚本已安全归档至 `_archive_legacy/`（无永久删除）。

---

## 三、论文实验 ↔ 脚本 ↔ 报告对照表（关键实测数字）

| 编号 | 实验内容 | 报告文件 | 核心结论 / 实测要点 |
|---|---|---|---|
| **01** | RIGA+ 视杯主基准（4-Fold & MESSIDOR 440） | [01_riga_cup_main.txt](reports/01_riga_cup_main.txt) | 4-Fold Unseen `[R5,R6]` (0-shot `81.37%`)：`Physics4` `K=1..5` 达 **`84.25→85.39%`**（HD95 `3.935`, NSD@2 `70.91%`, ROI-ECE `0.0374`, `2.9ms`）；MESSIDOR **`85.04→85.70%`** |
| **02** | 外部 PEFT / CM / Platt 对比 | [02_riga_peft_baselines.txt](reports/02_riga_peft_baselines.txt) | 全 `K=1..5` 显著击败 `Uniform-Platt` (`81.81→83.11%`)、`CM-Global`、`BitFit`、`LoRA r=4` (`82.87→85.01%`)（`p_holm <= 3.5e-24`），`U-ECE` 低 3–4.4×，快 20–50× |
| **03** | `Pionono (MICCAI'23)` 无偏公平对比 | [03_riga_pionono_baseline.txt](reports/03_riga_pionono_baseline.txt) | 修正推理先验后（Seen `86.77%`，Unseen MAP `83.38→84.04%` / MLE `83.47→84.19%`），`Physics4` 仍稳定领先 **`+0.78%..+1.20%` Dice**，`U-ECE` 低 3.8×，快 35–99× |
| **04** | RIGA+ 视盘 & Rotated-R3 留出 | [04_riga_disc_and_rotR3.txt](reports/04_riga_disc_and_rotR3.txt) | 视盘 Unseen `K=1` 避免 `Fcomb-FT` 崩溃（`96.74% vs 96.55%`）；Rotated-R3 上 `Tangent` 崩到 `B0_ROI` 以下，`Physics4` 稳稳提升 R6（`+2.60%`），诚实暴露异类 R3 的低自由度上限 |
| **05** | 机制消融 & 可解释性 | [05_mechanism_ablations.txt](reports/05_mechanism_ablations.txt) | **`w_roi` 贡献最大**（`+2.19..+2.76%` Dice，`+9.7..+11.4%` NSD@2px）；`12×` 先验扫描 Dice 变化 `<= 0.15%`；`corr(area, b) = +0.9967` |
| **06** | `g_perp` 曲率审计 & `Oracle_R56` | [06_gperp_audit_and_oracle.txt](reports/06_gperp_audit_and_oracle.txt) | 查明 `g_perp` Fisher 曲率比 `c_fisher` 小 19×，故干净裁剪为 `Physics4`；`Physics4 K=1` (`84.25%`) 已超越 478-shot 神经 `Oracle_R56` (`83.32%`) |
| **07** | LIDC-IDRI CT 跨模态零样本迁移 | [07_lidc_ct_transfer.txt](reports/07_lidc_ct_transfer.txt) | 患者严格隔离、零 CT 调参；在 Vanilla 与 DDC 主干下 `[A0, A3]` 极值组全 `K=1..5` 第一（`88.16→88.58%`，ECE `0.0379 vs FT 0.0706`）。*注：为面积排序匿名组 `A0..A3`，非真实医生 ID* |
| **08** | 跨骨干：5× ResNet-34 Deep Ensemble | [08_backbone_deep_ensemble.txt](reports/08_backbone_deep_ensemble.txt) | 零 VAE / `fcomb` / DDC：`Physics4` 全 `K=1..5` 击败 `Uniform-Platt`（4-Fold `+1.20%..+2.09%`，MESSIDOR `+0.40%..+0.78%`）；`K=5` 纯黑盒（`1.4ms`）全面反超白盒 `Ens-Head-FT`（`314.6ms`） |
| **09** | 6×6 交叉标注者交换审计（`Δ_swap`） | [09_personalization_swap_audit.txt](reports/09_personalization_swap_audit.txt) | **诚实边界发现**：RIGA+ 默认 `[R5,R6]` 上所有 4 种方法 `Δ_swap(R5,R6)` 在 `K=5` 均 `< 0.05%`（`Full` 最高仅 `0.100%`），说明默认留出组主要是群体偏移而非个体区分；而在面积差异大的 `R4` 上 `Physics4` 最强（`gap_R4 = +5.55%` / `Full +6.39%`），轮廓异类 `R3` 在 `Full` 下神经头更强 |
| **10** | `NPC-170` 3D MRI 4-Fold 患者 × LORO（`N=120` 唯一患者） | [10_npc170_4fold_loro.txt](reports/10_npc170_4fold_loro.txt) | 零 NPC 调参 + `volume_level=True`；`K=5` `RoMAP-3D(Bayes, τ*=0.411)` **`75.66±0.28%`**（HD95 **`6.26mm`**），胜 `B0_ROI`/`RoMAP-2D`/`Fcomb-Full-FT`（`p_holm <= 1.03e-02`）；`RoMAP-3D(t=0.5)` `75.37%` 将 `EmpFPR` 从 `32.2%` 压至 **`19.6%`**、`U-ECE=0.0769`（vs `Fcomb 0.2970`）；`Uniform-Platt` 几乎不适配（`75.23%`, `EmpFPR=32.6%`, `p_holm=0.71–0.81`）。4×4 交换 `diag-offdiag`：`K=5` **`+0.742%`** vs `RoMAP-2D +0.091%` / `Fcomb +0.073%`；`Full=15` **`+1.367%`**（`Δ_swap(a1,a3)=+2.030%`, `(a3,a4)=+1.954%`）vs `RoMAP-2D +0.224%` / `Fcomb -0.010%` |
| **11** | RIGA+ `Holdout [R4,R6]` + Epoch 充分性审计 | [11_riga_holdout_r46_and_epoch_audit.txt](reports/11_riga_holdout_r46_and_epoch_audit.txt) | `Holdout [R4,R6]`（0-shot `82.26%`）：`K=5` `RoMAP-2D` **`86.61±0.16%`** 胜 `Uniform-Platt` (`+2.51%`, `p_holm=7.55e-87`)、`Fcomb-Full-FT` (`+0.40%`, `p_holm=1.83e-45`, `U-ECE 0.0525 vs 0.1299`, `13.7ms vs 136.3ms`)；`Δ_swap(R4,R6)` `K=5` **`+11.802%`** / `Full` **`+13.786%`**（vs `Fcomb +9.994%`）。Part B：`long_80/100/120ep` 全停在 `best_ep=44`（`valDice=86.00%`），`orig_80ep best_ep=58`，证实 80 轮已完全收敛 |

---

## 四、在实验室服务器上运行

```bash
cd /hd_4t/lj/swt/RoMAP-Seg

# 1. 一键运行语法检查 + 单元测试 + 9 份实验脚本 dry-import 检查
bash scripts/run_tests.sh

# 2. 在指定空闲 GPU 上重跑任意单个实验（结果自动写入 reports/0X_*.txt）
CUDA_VISIBLE_DEVICES=1 /hd_4t/lj/swt/envs/dpersona/bin/python experiments/01_riga_cup_main.py
CUDA_VISIBLE_DEVICES=1 /hd_4t/lj/swt/envs/dpersona/bin/python experiments/08_backbone_deep_ensemble.py
CUDA_VISIBLE_DEVICES=1 /hd_4t/lj/swt/envs/dpersona/bin/python experiments/09_personalization_swap_audit.py
```

在自己的新代码中直接调用 `RoMAP-Seg`：

```python
from romap_seg import RoMAPPersonalizer

personalizer = RoMAPPersonalizer(mode="physics4", lam_a=0.8, lam_b=0.2, lam_v=1.5)
theta_r = personalizer.fit_rater(sup_imgs, sup_p_mean, sup_u_map, sup_masks)
probs_r = personalizer.predict(qry_imgs, qry_p_mean, qry_u_map, theta_r)
```

# 3. MOTTO：二维专家拓扑实验（v6）

论文：[MOTTO: A Mixture-of-Experts Framework for Multi-Treatment, Multi-Outcome Treatment Effect Estimation](https://dl.acm.org/doi/10.1145/3711896.3737056)；[作者公开代码](https://github.com/yilingmialiu/MOTTO)。

论文面向多 Treatment、多 Outcome 的潜在结果预测，使用按 Treatment 和 Outcome 组织的专家及格子 Gate，并提出 Selective Distribution Alignment（SDA）。本项目当前实现是 **MOTTO 式二维专家拓扑的消融版本**：保留专家路由，未实现 SDA，也不是论文完整模型。下文汇总 **宽、窄专家两组 v6** 实验。

## 1. 实验思路

- **Baseline**：Embedding 后经过同一套 Shared Bottom（`3784→2048→1024→512`）；Control、4 个 Uplift、4 个 Cost Head 都使用这份 `[B,512]` 表示。
- **MOTTO 式结构**：用「Outcome（CVR/Cost）× Treatment（Control/T1–T4）」的二维专家拓扑替换 Shared Bottom，共有 9 个有效格子（没有 Cost×Control）。8 个专家分别为全局 1 个、Outcome 行 2 个、Treatment 列 4 个、Control 专属 1 个；行、列表示**专家被哪些格子共享**，不是切分输入特征。
- **格子路由**：每格有独立 Gate，按样本对相关的 3 个专家加权。例如 CVR×T2 使用「全局、CVR、T2」，Cost×T2 使用「全局、Cost、T2」；两格共享 T2 专家，但得到各自的表示，再进入原有 Head。

本轮只检验二维专家路由；CVR 残差预测及 `stop_gradient` 沿用 EUEN，尚未加入论文的 SDA。

## 2. 实验数据与参数设置

- 数据：v6 Train `0716–0821`、Valid `0822–0827`、Test `0828–0910`；Baseline 与 MOTTO 使用相同切分。
- 输入：473 个特征槽位 × 8 维 Embedding，展平为 `[B,3784]`。8 个专家均接收这份输入，参数彼此独立。宽专家每个为 `3784→1024→512`，窄专家每个为 `3784→512→512`；两组输出维度均为 512。
- Gate：9 个独立的 `3784→128→3→Softmax` 网络；每个 Gate 输出 3 个权重，对本格子的三路 `[B,512]` 专家输出加权求和，得到一份 `[B,512]` 表示。
- Head：1 个 Control、4 个 Uplift、4 个 Cost；首层宽度 `hc_dim=hu_dim=256`。训练参数包括 `BATCH_SIZE=2048`、`LEARNING_RATE=1e-4`、`l2_reg=1e-6`、`patience=2`、`shuffle_seed=0`。
- 代码：[宽专家 euen_4t_motto_01.py](./euen_4t_motto_01.py)、[窄专家 euen_4t_motto_02.py](./euen_4t_motto_02.py)；对照：[EUEN+L2 euen_4t_02_l2.py](./euen_4t_02_l2.py)。三组均按 Valid mean AUUC 选最优 epoch，再报告 Test 指标；最优 epoch 均为 2。

## 3. 结果分析

以下指标来自 **v6 Test 集**。`diff(pp) = (MOTTO − Baseline) × 100`；mean 用日志原始精度计算，最后显示四位小数与两位 pp。AUUC 对应 CVR uplift，Cost AUC 对应 Cost 预测的 xAUC 计算口径。

| 指标 | Treatment | 宽专家 Baseline | 宽专家 MOTTO | diff(pp) | 窄专家 Baseline | 窄专家 MOTTO | diff(pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| AUUC | T1 | 0.9720 | 0.9655 | -0.65 | 0.9720 | 0.9679 | -0.41 |
| AUUC | T2 | 0.9315 | 0.9451 | +1.36 | 0.9315 | 0.9587 | +2.71 |
| AUUC | T3 | 0.8883 | 0.8994 | +1.11 | 0.8883 | 0.9087 | +2.04 |
| AUUC | T4 | 0.8405 | 0.8445 | +0.41 | 0.8405 | 0.8735 | +3.31 |
| **AUUC** | **mean** | **0.9081** | **0.9136** | **+0.56** | **0.9081** | **0.9272** | **+1.92** |
| Cost AUC | T1 | 0.8879 | 0.8898 | +0.20 | 0.8879 | 0.8899 | +0.20 |
| Cost AUC | T2 | 0.8880 | 0.8886 | +0.06 | 0.8880 | 0.8894 | +0.14 |
| Cost AUC | T3 | 0.8264 | 0.8267 | +0.03 | 0.8264 | 0.8286 | +0.23 |
| Cost AUC | T4 | 0.8565 | 0.8584 | +0.19 | 0.8565 | 0.8594 | +0.29 |
| **Cost AUC** | **mean** | **0.8647** | **0.8659** | **+0.12** | **0.8647** | **0.8668** | **+0.21** |

左右两组重复的是**同一份** EUEN+L2 Baseline。Best Valid mean AUUC 分别为 Baseline `0.9580`、宽专家 `0.9760`、窄专家 `0.9795`。Test 上，窄专家相对宽专家的 mean AUUC 高 `1.36pp`，mean Cost AUC 高 `0.10pp`。

两版 MOTTO 的 T2–T4 AUUC 和四组 Cost AUC 均高于 Baseline，但 T1 AUUC 均下降；窄专家在 T1 上的降幅较小。这一轮显示缩小第一隐藏层宽度后指标更好，但只有单次运行，尚不能判断差异是否稳定；当前实现也没有 SDA，不能将增益归因于该模块。

### 数据来源与范围

- Baseline：[v6 完整日志](./run_logs/euen_4t_l2_v6_train_0716_0821_valid_0822_0827_test_0828_0910.log)。
- MOTTO 宽专家：[v6 完整日志](./run_logs/euen_4t_motto_01_v6.log)。
- MOTTO 窄专家：[v6 完整日志](./run_logs/euen_4t_motto_02_v6.log)。

> 表中两版 MOTTO 均按各自的 v6 Test 日志填写；`diff(pp)` 由未四舍五入的日志值计算。

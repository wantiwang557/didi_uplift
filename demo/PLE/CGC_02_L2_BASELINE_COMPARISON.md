# EUEN+L2 Baseline vs CGC-02：v6 效果对比

数据口径：Train `0716–0821`、Valid `0822–0827`、Test `0828–0910`。下表均为 **Test** 指标；`diff(pp) = (CGC - Baseline) × 100`，正数为提升。AUUC 是四个 treatment 的增量效果排序指标；Cost AUC 是四个 treatment 的成本预测排序指标。`mean` 为 T1–T4 算术平均。

本次 Baseline 是启用了 L2 的 EUEN Shared Bottom，训练日志的 `l2_loss_mean` 大于 0。相较先前没有把 L2 加进优化目标的 EUEN 历史基线，本表更适合用于衡量 CGC 结构收益。

## 输入与结构

| 方案 | 主干结构 | 任务 Head | 正则化 |
|---|---|---|---|
| EUEN+L2 Baseline | Embedding flatten `3784→2048→1024→512`，一套 Shared Bottom | 1 个 control、4 个 uplift、4 个 cost | Dense kernel L2 `1e-6`，已进入训练总损失 |
| CGC-02 | 2 个 CVR 私有专家、2 个 Cost 私有专家、2 个共享专家；CVR/Cost 各有一个独立 Gate | 保持 EUEN 的 control、uplift、cost 输出结构 | Dense kernel L2 `1e-6`，已进入训练总损失 |

CGC 专家分别尝试 `3784→512→512` 与 `3784→1024→512`。无 Shortcut 时，两路 CGC 表示都是 `[B,512]`；有 Shortcut 时，各任务额外使用 `3784→128→64` 的私有 MLP，再与自身 CGC 表示拼接为 `[B,576]`，然后输入相应任务 Head。此 Shortcut 是 **concat 拼接**，不是逐元素残差相加。

## 专家参数一：`3784→512→512`

| 指标 | Treatment | no_shortcut Baseline | no_shortcut CGC | diff(pp) | with_shortcut Baseline | with_shortcut CGC | diff(pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| AUUC | T1 | 0.9720 | 0.9563 | -1.57 | 0.9720 | 0.9558 | -1.62 |
| AUUC | T2 | 0.9315 | 0.9606 | +2.91 | 0.9315 | 0.9639 | +3.24 |
| AUUC | T3 | 0.8883 | 0.8953 | +0.70 | 0.8883 | 0.8914 | +0.31 |
| AUUC | T4 | 0.8405 | 0.8719 | +3.14 | 0.8405 | 0.8688 | +2.83 |
| **AUUC** | **mean** | **0.9081** | **0.9210** | **+1.29** | **0.9081** | **0.9200** | **+1.19** |
| Cost AUC | T1 | 0.8879 | 0.8868 | -0.11 | 0.8879 | 0.8867 | -0.11 |
| Cost AUC | T2 | 0.8880 | 0.8876 | -0.05 | 0.8880 | 0.8872 | -0.08 |
| Cost AUC | T3 | 0.8264 | 0.8292 | +0.29 | 0.8264 | 0.8286 | +0.23 |
| Cost AUC | T4 | 0.8565 | 0.8576 | +0.11 | 0.8565 | 0.8577 | +0.12 |
| **Cost AUC** | **mean** | **0.8647** | **0.8653** | **+0.06** | **0.8647** | **0.8651** | **+0.04** |

## 专家参数二：`3784→1024→512`

| 指标 | Treatment | no_shortcut Baseline | no_shortcut CGC | diff(pp) | with_shortcut Baseline | with_shortcut CGC | diff(pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| AUUC | T1 | 0.9720 | 0.9423 | -2.97 | 0.9720 | 0.9401 | -3.19 |
| AUUC | T2 | 0.9315 | 0.9441 | +1.26 | 0.9315 | 0.9533 | +2.18 |
| AUUC | T3 | 0.8883 | 0.8900 | +0.17 | 0.8883 | 0.8875 | -0.08 |
| AUUC | T4 | 0.8405 | 0.8565 | +1.61 | 0.8405 | 0.8678 | +2.74 |
| **AUUC** | **mean** | **0.9081** | **0.9082** | **+0.02** | **0.9081** | **0.9122** | **+0.41** |
| Cost AUC | T1 | 0.8879 | 0.8875 | -0.03 | 0.8879 | 0.8876 | -0.03 |
| Cost AUC | T2 | 0.8880 | 0.8877 | -0.04 | 0.8880 | 0.8882 | +0.01 |
| Cost AUC | T3 | 0.8264 | 0.8268 | +0.04 | 0.8264 | 0.8277 | +0.14 |
| Cost AUC | T4 | 0.8565 | 0.8570 | +0.05 | 0.8565 | 0.8575 | +0.11 |
| **Cost AUC** | **mean** | **0.8647** | **0.8648** | **+0.01** | **0.8647** | **0.8653** | **+0.06** |

## 汇总与迭代判断

| 方案 | 专家宽度 | Shortcut | Best Valid AUUC | Best epoch | Test mean AUUC | AUUC vs Baseline | Test mean Cost AUC | Cost vs Baseline |
|---|---|---|---:|---:|---:|---:|---:|---:|
| EUEN+L2 | — | — | 0.9580 | 2 | 0.9081 | — | 0.8647 | — |
| CGC-02 A | 512→512 | 无 | 0.9711 | 1 | **0.9210** | **+1.29pp** | **0.8653** | **+0.06pp** |
| CGC-02 B | 512→512 | 有 | 0.9695 | 1 | 0.9200 | +1.19pp | 0.8651 | +0.04pp |
| CGC-02 C | 1024→512 | 无 | 0.9727 | 1 | 0.9082 | +0.02pp | 0.8648 | +0.01pp |
| CGC-02 D | 1024→512 | 有 | **0.9729** | 1 | 0.9122 | +0.41pp | 0.8653 | +0.06pp |

1. 相对 **EUEN+L2**，四组 CGC 的 mean AUUC 和 mean Cost AUC 都是正向或接近持平；其中紧凑专家无 Shortcut 同时取得本组最高的两项 mean 指标。
2. `512→512` 加 Shortcut 后，AUUC 比同容量无 Shortcut 低 `0.10pp`，Cost AUC 低 `0.02pp`；`1024→512` 加 Shortcut 后，AUUC 高 `0.40pp`，Cost AUC 高 `0.05pp`。这表明本次实验中 Shortcut 的效果与专家宽度有关。
3. T1 AUUC 四组均低于新 Baseline，T2/T4 通常提升；mean 提升不能掩盖各 treatment 方向不同。
4. 宽专家的 Best Valid AUUC 更高，但 Test AUUC 不如紧凑专家。这个现象提示跨时间泛化差异；单次运行不足以确定原因。

要估计 **Shortcut 本身的增益**，需要固定专家宽度逐对比较。要选 **最终方案**，可以让有/无 Shortcut 各自调专家参数，参数不必相同，但两侧应使用相同的搜索预算、验证集和选择规则。用 Valid 选参数，Test 用于最终报告；如果两侧参数不同，最终差异包含容量调优的影响，不能全部归因于 Shortcut。

## 指标来源

- Baseline：[EUEN+L2 v6 日志](./run_logs/euen_4t_l2_v6_train_0716_0821_valid_0822_0827_test_0828_0910.log)，脚本 [`euen_4t_02_l2.py`](./euen_4t_02_l2.py)。
- `512→512`：[无 Shortcut](./run_logs/cgc/euen_cgc_v6_512_512_l2_02_no_shortcut.log)、[有 Shortcut](./run_logs/cgc/euen_cgc_v6_512_512_l2_02_shortcut.log)。
- `1024→512`：[无 Shortcut](./run_logs/cgc/euen_cgc_v6_1024_512_l2_02_no_shortcut.log)、[有 Shortcut](./run_logs/cgc/euen_cgc_v6_1024_512_l2_02_shortcut.log)。

这些日志各为一次运行。表格四舍五入至四位小数，diff(pp) 使用日志原始精度计算后四舍五入至两位；因此显示数相减的末位可能与 diff(pp) 略有不同。

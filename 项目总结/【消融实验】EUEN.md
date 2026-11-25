<!-- 请注意：文档内的附件与图片将在 2026/11/26 19:39:45  失效，请您在有效期内及时下载并保存至本地
Note: Attachments and images in the document will expire at 2026/11/26 19:39:45. Please download and save them locally within the valid period.-->

# 【消融实验】EUEN

### 背景

- 目前 EUEN 采用以 T1 为残差基准的建模结构，分别学习 T1 相对 C 的增量，以及 T2、T3、T4 相对 T1 的残差，并通过残差相加得到各 T 相对 C 的 uplift；训练时对 C 和 T1 的输出路径使用 `stop_gradient`，使 treatment 样本不通过 C 路径更新 C head，同时使 T2、T3、T4 样本不通过 T1 路径更新 T1 uplift head。

- 理论上，这种方式能够减少不同 treatment 之间的梯度干扰，使 T1 成为相对稳定的基准，并让各 residual head 更专注于学习 T2、T3、T4 相对 T1 的差异，从而提升 treatment 间的 uplift 排序能力。

- 为了验证额外对 T1 使用 `stop_gradient` 是否确实带来收益，本实验设置“仅 sg C”和“sg C&T1”两组消融实验，对比各 T 相对 C 以及 T2/T3/T4 相对 T1 的 AUUC、raw AUUC 等指标。

- 如确有提升，后续可以进一步验证，该方法能否推广到以任意 treatment 为基准的两两排序。

### 结论

1. 通过三期实验数据验证，sg C&T1 相对于 sg C在auuc排序上**没有带来稳定收益**, 在值准指标上表现更稳定

- v5期T相对C mean auuc+0.18pp，T相对T1 mean auuc -11.19pp，

- v6期T相对C mean auuc -1.34pp，T相对T1 mean auuc -5.40pp，

- v9期 T相对C mean auuc +0.55pp,T相对T1 mean auuc +1.88pp

2. 其中***T相T1的AUUC波动幅度较大***主要是因为，t2 vs t1的实际label增益较小，导致auuc在归一化计算的时候被放大。

### 实验过程

#### 1.实验思路

**现有EUEN**：

- 主要是基于残差结构输出预测：

u_tau_1 = T1 - C      u_tau_2 = T2 - T1      u_tau_3 = T3 - T1      u_tau_4 = T4 - T1

- 最终对外输出的 T 相对 C 的 uplift 是：

T1-C = u_tau_1 ，T2-C = u_tau_1 + u_tau_2 ，

 T3-C = u_tau_1 + u_tau_3 ，T4-C = u_tau_1 + u_tau_4

- 在此过程中对**C & T1**采用**stop_gradient:**

C 样本  -> 更新 C head & shared_bottom

T1 样本 -> 更新 T1 uplift head  & cost head & shared_bottom

T2 样本 -> 更新 T2-T1 residual head & cost head & shared_bottom

T3 样本 -> 更新 T3-T1 residual head  & cost head & shared_bottom

T4 样本 -> 更新 T4-T1 residual head  & cost head & shared_bottom

为验证对c&T1是否真的有助于***T VS C*** 以及 ***T VS T1*** 之间的AUUC提升，进行消融实验：

- 一组设置为 stop_gradient C

T1预测：sg(C) + τ1

Tk预测：sg(C) + τ1 + τk

对于 T2/T3/T4 样本，其 outcome loss 可以同时更新：T1 uplift head + 对应的 residual head

- 一组设置为stop_gradient C & T1

T1预测：sg(C) + τ1

Tk预测：sg(C) + sg(τ1) + τk

对于 T2/T3/T4 样本，其 outcome loss：不再更新 C head 和 T1 uplift head,主要更新对应的 residual head和共享表征

采用***T VS C*** 以及 ***T VS T*** 之间的***AUUC，以及cost xauc作为评价指标，对比两组实验效果***

### 2. 结果分析

- 实验基于v5,v6,v9三期数据进行对比

> v5:     \[train\] 0511-0821    \[valid\]0822-0827    \[test\]0828-0910

> v6:     \[train\] 0716-0821    \[valid\]0822-0827    \[test\]0828-0910

> v9:     \[train\] 0716-1013    \[valid\]1014-1019    \[test\]1020-1102

- 序准指标效果如下

【v5】: VS sg c, sg c&t1组 ***T相对C mean auuc* **+0.18pp, ***T相对T1的mean auuc*** -11.19pp, ***mean auc*** +0.18pp

【v6】: VS sg c, sg c&t1组 ***T相对C mean auuc* **-1.34pp, ***T相对T1的mean auuc*** -5.40pp, ***mean auc*** -0.04pp

【v9】: VS sg c, sg c&t1组 ***T相对C mean auuc* **+0.55pp, ***T相对T1的mean auuc*** +1.88pp, ***mean auc*** +0.08pp

相比于sg c，三期数据下，sg c & t1没有带来稳定收益。

![](assets/EUEN消融/figure-01.png)

-  其中，T2相对T1的auuc波动较大，经验证发现主要是因为该指标采用`raw AUUC / final gain` 进行归一化，而 final gain 受两组 mean label 差影响。当 treatment 与 T1 的 mean label 差较小时，归一化分母较小，会显著放大 raw AUUC 的轻微变化。因此该波动主要是因为T2相对于T1的实际增益较小，以【v9】case为例：

sg c

![](assets/EUEN消融/figure-02.png)

sg c&t1

![](assets/EUEN消融/figure-03.png)

- 值准指标如下：

![](assets/EUEN消融/figure-04.png)

---

附录

- sg c & t1: wwt/demo/EUEN消融/euen_4t_02_sg_c.py

- sg c: wwt/demo/EUEN消融/euen_4t_02_sg_c.py

- 结果数据：https://cooper.didichuxing.com/docs2/sheet/2210458439485
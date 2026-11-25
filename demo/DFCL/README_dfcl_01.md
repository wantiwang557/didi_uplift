# EUEN + DFCL 离线实验说明

实现文件：`dfcl_calibrate_c_lambda.py` 和 `euen_dfcl_01.py`。两份都是独立入口，互相不 import，也不依赖原 `euen_4t.py`。

这是一套离线训练、离线验证方案。模型不会在线更新参数。历史 RCT 的成熟标签用于训练和 IPW 策略评估；真正执行时只需要用户特征、模型预测和预先固定的 `C/lambda`。

## 1. 联合损失

每条历史样本包含：特征 `x`、实际随机组 `t`、实际七日完单 `y`、实际七日成本 `c` 和实验分流概率 `p(t)`。

预测损失沿用 EUEN：

```text
L_prediction = MSE(y_hat_t, y) + MSE(c_hat_t, c)
```

CAC 约束为：

```text
incremental_cost / incremental_order <= C
```

对每个动作的预测打分为：

```text
score_a = (1 + lambda * C) * uplift_hat_a - lambda * cost_hat_a
pi_a = softmax(score_a / temperature)
```

历史样本只观察到实际组 `t` 的结果，因此使用 IPW 评价当前软策略：

```text
R = (1 + lambda * C) * y - lambda * c
L_decision = -mean(pi_t / p(t) * R)
L_total = L_prediction + beta * L_decision
```

`PL` 固定 `temperature=1`；`MER` 使用命令行传入的温度。当前训练通常在第2～3个 epoch 达到 best，因此默认从第1个 epoch 开始使用固定 beta，不做 warmup/ramp。

## 2. C 和 lambda 的确定方式

- `C` 是业务允许的目标增量 CAC，不是模型自动学习的参数。若当前业务线使用 5.6，可先固定 `C=5.6`，再额外跑 4.5、5.0、5.6 等业务可接受档位做敏感性实验。
- `lambda` 是 CAC 约束的影子价格。与在线运筹一致的求法是：固定一个 `C`，在 train 的 EUEN 预测上最小化 `sum_i max_a score(i,a)` 求对偶 `lambda`，再用后一段 valid 的 RCT 后验标签做 IPW 回放。
- `lambda` 只能用 train/valid 确定，test 只做一次最终报告。DFCL 训练时 `lambda` 必须固定，不能在同一轮反向传播中一边用标签调模型、一边用 test 或当前 batch 临时改 `lambda`。
- 当前代码默认 `C=5.6, lambda=0.1218002994` 只是沿用已有运筹参数作为第一轮起点，不代表已经在 v7 DFCL 样本上重新校准。

在线任务中的具体口径：

```text
C 候选（当前 DFCL 实验）：3.5, 3.6, ..., 6.5
lambda 区间：[0, 10]
score_a = (1 + lambda*C) * uplift_hat_a - lambda * cost_hat_a
dual(lambda) = sum_i max_a score_i,a
alpha = lambda / (1 + lambda*C)
```

代码使用 `scipy.optimize.minimize_scalar(method="bounded")` 求每个固定 `C` 的 `lambda`，并显式比较区间两个端点。`C=5.6, lambda=0.1218002994` 的归一化 `alpha=0.0724104549`。当前在线任务把这组数标记为人工初始值；之后才会滚动重求候选并用后验窗口决定是否更新。

推荐两阶段，两份脚本相互独立：

1. `dfcl_calibrate_c_lambda.py` 直接加载现有 EUEN 基线，train 预测求每个固定 C 的 lambda，valid 后验回放；该文件不依赖训练脚本且不读取 test；
2. `euen_dfcl_01.py` 内置 EUEN 模型、TFRecord 读取和原指标代码，固定选出的 `C/lambda` 后训练 PL 或 MER，在原 EUEN 的 AUUC、cost xAUC 等指标上追加 DFCL loss、IPW 策略指标、动作占比、ESS 和策略曲线。

只做校准、不训练 DFCL：

```bash
python dfcl_calibrate_c_lambda.py \
  --model_path "hdfs://.../existing_euen_model" \
  --train_tfr_path ".../train/part-*" \
  --valid_tfr_path ".../valid/part-*" \
  --c_search_grid "3.5:6.5:0.1" \
  --decision_action_ids "0,1,2,4"
```

输出 `[C/lambda calibration: train predictions -> valid posterior]`：每个 `C` 的 `lambda` 来自 train 预测对偶求解，valid 指标来自成熟后验标签；该模式不会读取 test 选参，也不会自动替业务选择 `C`。

训练阶段默认不会根据 valid 后验重新搜索 lambda。`--report_valid_lambda_grid` 仅用于敏感性诊断，不能代替上述 train 预测对偶求解，也绝不能在 test 上使用。

## 3. 运行示例

DFCL-PL：

```bash
nohup python -u euen_dfcl_01.py \
--train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v8/train_0716_0819/part-*" \
--valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v8/valid_0820_0826/part-*" \
--test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v8/test_0827_0909/part-*" \
--model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_dfcl_01/v8_pl_multi_c_lambda_b005" \
--version "euen_dfcl_v8_pl_multi_c_lambda_b005" \
--DENSE_FEA_SIZE 3500 \
--PADDING_SIZE 473 \
--token_size 15 \
--log_interval 100 \
--shuffle_seed 0 \
--parallel 4 \
--gpu 1 \
--dfcl_variant pl \
--train_c_lambda_pairs "3.5:0.2105789408,5.0:0.0785315172,5.6:0.0591558529,6.3:0.0084450788" \
--decision_loss_weight 0.05 \
--propensities "0.4916,0.1778,0.1185,0.0935,0.1186" \
--decision_action_ids "0,1,2,4" \
> ./run_logs/euen_dfcl_v8_pl_multi_c_lambda_b005.log 2>&1 &
```

DFCL-MER 只需改为：

```bash
--dfcl_variant mer --dfcl_temperature 0.5
```

如果训练已经完成、只需要重新加载最佳模型补跑 test 和策略曲线，在原命令中增加：

```bash
--eval_only
```

该模式不会重新训练或覆盖已有模型；`model_save_path` 必须指向已经保存的最佳模型目录。

当前业务保留 control、treatment 1、2、4，排除 treatment 3；PL、MER 和所有离线评估统一传：

```bash
--decision_action_ids "0,1,2,4"
```

## 4. 第一轮实验建议

保持网络结构、样本、随机种子和 `C/lambda` 一致，只改变 loss：

```text
B0: dfcl_variant=none
D1: dfcl_variant=pl,  beta=0.01 / 0.05 / 0.1
D2: dfcl_variant=mer, tau=1.0 / 0.5 / 0.2
```

同时比较：AUUC、hard/soft IPW 增量完单、增量成本、增量 CAC、动作占比和 ESS。不要只用 AUUC 判断 DFCL 是否有效。

默认沿用原 EUEN 的 valid `mean_auuc` early stop，保证 B0/D1 的选模口径一致；DFCL 的 hard/soft IPW 策略指标作为新增指标同时输出。若后续专门做策略导向选模，再显式传 `--early_stop_metric soft_policy_value`。

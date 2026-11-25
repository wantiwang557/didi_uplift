"""
用已保存的模型评估各 treatment 的 cost>0 排序，不重新训练。

例：
python cost_nonzero_diagnostics.py \
  --model-module euen_4t_l2 \
  --model-save-path 'hdfs://.../saved_model' \
  --test-tfr-path '/nfs/.../test_1020_1102/part-*'

输出：终端中的各 treatment 指标与正 cost 10 桶结果；不生成文件。

mkdir -p ./run_logs/cost_diagnostics

v5
nohup python cost_nonzero_diagnostics.py \
  --model-module euen_4t_adatt_01 \
  --model-save-path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v5_adatt_sp_one_level_2x2_native_01_512_512" \
  --test-tfr-path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/test_0828_0910/part-*" \
  --version "cost_nonzero_adatt01_v5_512_512" \
  --gpu 0 \
  > ./run_logs/cost_diagnostics/adatt01_v5_512_512.log 2>&1 &

nohup env LD_LIBRARY_PATH="/opt/conda-current/lib:${LD_LIBRARY_PATH:-}" \
  python cost_nonzero_diagnostics.py \
  --model-module euen_4t_adatt_01 \
  --model-save-path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v5_adatt_sp_one_level_2x2_native_01_512_512" \
  --test-tfr-path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/test_0828_0910/part-*" \
  --version "cost_nonzero_adatt01_v5_512_512" \
  --gpu 0 \
  > ./run_logs/cost_diagnostics/adatt01_v5_512_512_retry.log 2>&1 &

  nohup env LD_LIBRARY_PATH="/opt/conda-current/lib:${LD_LIBRARY_PATH:-}" \
  python cost_nonzero_diagnostics.py \
  --model-module euen_4t_l2 \
  --model-save-path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_4t_02_l2/v5_train_0511_0821_valid_0822_0827_test_0828_0910" \
  --test-tfr-path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/test_0828_0910/part-*" \
  --version "cost_nonzero_baseline_v5" \
  --gpu 0 \
  > ./run_logs/cost_diagnostics/baseline_v5.log 2>&1 &

  

v6
nohup python cost_nonzero_diagnostics.py \
  --model-module euen_4t_adatt_01 \
  --model-save-path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v6_adatt_sp_one_level_2x2_native_01_512_512" \
  --test-tfr-path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/test_0828_0910/part-*" \
  --version "cost_nonzero_adatt01_v6_512_512" \
  --gpu 0 \
  > ./run_logs/cost_diagnostics/adatt01_v6_512_512.log 2>&1 &


v11
nohup python cost_nonzero_diagnostics.py \
  --model-module euen_4t_adatt_01 \
  --model-save-path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v11_adatt_sp_one_level_2x2_native_01_512_512" \
  --test-tfr-path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/test_1020_1102/part-*" \
  --version "cost_nonzero_adatt01_v11_512_512" \
  --gpu 0 \
  > ./run_logs/cost_diagnostics/adatt01_v11_512_512.log 2>&1 &

"""

"""用已保存的模型评估各 treatment 的 cost 排序，不重新训练。

例：
python cost_nonzero_diagnostics.py \
  --model-module euen_4t_l2 \
  --model-save-path 'hdfs://.../saved_model' \
  --test-tfr-path '/nfs/.../test_1020_1102/part-*' \
  --cost-threshold 1

输出：终端中的 cost>0 指标；传入阈值时另输出 cost>阈值的排序指标和 10 桶结果。
不生成文件。
"""

import argparse
import importlib
from itertools import groupby
import math
import os
from types import SimpleNamespace


MODEL_MODULES = (
    "euen_4t_l2", "euen_4t_adatt_01", "euen_4t_adatt_02",
    "euen_4t_motto_01", "euen_4t_motto_02",
)


def concordance_index(labels, scores):
    """真实值不同的样本对中，预测顺序正确的比例；预测并列计半分。

    按真实值分组、用 Fenwick 树统计分数排名，时间复杂度 O(n log n)。
    真实值相等的样本对不参与分母；可用于二分类 AUC 或正 cost 排序。
    """
    pairs = [(float(y), float(s)) for y, s in zip(labels, scores)]
    if len(pairs) < 2:
        return math.nan, 0
    levels = sorted({score for _, score in pairs})
    ranks = {score: index + 1 for index, score in enumerate(levels)}
    tree = [0] * (len(levels) + 1)

    def prefix(index):
        result = 0
        while index > 0:
            result += tree[index]
            index -= index & -index
        return result

    def add(index):
        while index < len(tree):
            tree[index] += 1
            index += index & -index

    correct = 0.0
    comparable = 0
    seen = 0
    for _, group_iter in groupby(sorted(pairs), key=lambda pair: pair[0]):
        group = list(group_iter)
        for _, score in group:
            rank = ranks[score]
            lower = prefix(rank - 1)
            same = prefix(rank) - lower
            correct += lower + 0.5 * same
            comparable += seen
        for _, score in group:
            add(ranks[score])
        seen += len(group)
    return (correct / comparable if comparable else math.nan), comparable


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-module", required=True, choices=MODEL_MODULES)
    parser.add_argument("--model-save-path", required=True)
    parser.add_argument("--test-tfr-path", required=True)
    parser.add_argument("--test-dt", default="20261102")
    parser.add_argument("--token-size", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--version", default="cost_nonzero_diagnostics")
    parser.add_argument("--cost-threshold", type=float,
                        help="额外分析真实 cost 大于此值的样本，例如 1；不改变 cost>0 原指标")
    parser.add_argument("--output-prefix", help="兼容旧命令；忽略，不生成 CSV")
    return parser.parse_args()


def evaluate_cost_dataframe(df, legacy_xauc=None):
    import numpy as np
    import pandas as pd

    summary = []
    deciles = []
    for treatment in range(1, 5):
        score_col = f"predict_cost_7d_{treatment}"
        group = df.loc[df["real_treatment"] == treatment,
                       ["label_cost_7d", score_col]].copy()
        if group.empty:
            raise ValueError(f"T{treatment} 无测试样本")
        group = group.rename(columns={"label_cost_7d": "cost", score_col: "score"})
        if not np.isfinite(group[["cost", "score"]].to_numpy(dtype=float)).all():
            raise ValueError(f"T{treatment} 标签或预测存在 NaN/Inf")
        if (group["cost"] < 0).any():
            raise ValueError(f"T{treatment} 存在负 cost，请先检查标签口径")
        positive = group.loc[group["cost"] > 0].copy()
        binary_auc, binary_pairs = concordance_index(
            (group["cost"] > 0).astype(int), group["score"]
        )
        positive_cindex, positive_pairs = concordance_index(
            positive["cost"], positive["score"]
        )
        old_metric = (legacy_xauc(group["cost"], group["score"])
                      if legacy_xauc is not None else math.nan)
        positive_xauc = (legacy_xauc(positive["cost"], positive["score"])
                         if legacy_xauc is not None and len(positive) >= 2 else math.nan)
        if positive["cost"].nunique() > 1 and positive["score"].nunique() > 1:
            spearman = positive["cost"].rank().corr(positive["score"].rank())
        else:
            spearman = math.nan
        summary.append({
            "treatment": treatment,
            "n_all": len(group),
            "n_positive": len(positive),
            "positive_rate": len(positive) / len(group),
            "n_distinct_positive_cost": positive["cost"].nunique(),
            "legacy_xauc_all": old_metric,
            "legacy_xauc_positive": positive_xauc,
            "zero_vs_positive_auc": binary_auc,
            "binary_comparable_pairs": binary_pairs,
            "positive_cost_cindex": positive_cindex,
            "positive_comparable_pairs": positive_pairs,
            "positive_spearman": spearman,
        })

        # 只在正 cost 样本内部按预测值等频分桶，1 为低预测、10 为高预测。
        if len(positive) >= 10:
            positive["decile"] = pd.qcut(
                positive["score"].rank(method="first"), 10, labels=False
            ).astype(int) + 1
            for decile, bucket in positive.groupby("decile"):
                deciles.append({
                    "treatment": treatment,
                    "decile_low_to_high": int(decile),
                    "n": len(bucket),
                    "actual_mean_cost": bucket["cost"].mean(),
                    "actual_median_cost": bucket["cost"].median(),
                    "predicted_mean_cost": bucket["score"].mean(),
                })
    return pd.DataFrame(summary), pd.DataFrame(deciles)


def evaluate_cost_above_threshold(df, threshold, legacy_xauc=None):
    """在真实 cost>threshold 的样本中，评估金额排序；按实际 treatment 选择预测头。"""
    import numpy as np
    import pandas as pd

    summary = []
    deciles = []
    for treatment in range(1, 5):
        score_col = f"predict_cost_7d_{treatment}"
        group = df.loc[df["real_treatment"] == treatment,
                       ["label_cost_7d", score_col]]
        selected = group.loc[group["label_cost_7d"] > threshold].copy()
        selected = selected.rename(columns={"label_cost_7d": "cost", score_col: "score"})
        if not np.isfinite(selected[["cost", "score"]].to_numpy(dtype=float)).all():
            raise ValueError(f"T{treatment} 的 cost>{threshold} 样本含 NaN/Inf")
        threshold_auc, threshold_pairs = concordance_index(
            (group["label_cost_7d"] > threshold).astype(int), group[score_col]
        )
        cindex, comparable_pairs = concordance_index(selected["cost"], selected["score"])
        legacy_metric = (legacy_xauc(selected["cost"], selected["score"])
                         if legacy_xauc is not None and len(selected) >= 2 else math.nan)
        if selected["cost"].nunique() > 1 and selected["score"].nunique() > 1:
            spearman = selected["cost"].rank().corr(selected["score"].rank())
        else:
            spearman = math.nan
        total_pairs = len(selected) * (len(selected) - 1) // 2
        summary.append({
            "treatment": treatment,
            "cost_threshold_exclusive": threshold,
            "n_above_threshold": len(selected),
            "above_threshold_rate": len(selected) / len(group) if len(group) else math.nan,
            "n_distinct_cost": selected["cost"].nunique(),
            "above_threshold_vs_rest_auc": threshold_auc,
            "threshold_binary_pairs": threshold_pairs,
            "legacy_xauc": legacy_metric,
            "cost_cindex": cindex,
            "comparable_pairs": comparable_pairs,
            "same_cost_pair_rate": (1 - comparable_pairs / total_pairs
                                    if total_pairs else math.nan),
            "spearman": spearman,
        })
        if len(selected) >= 10:
            selected["decile"] = pd.qcut(
                selected["score"].rank(method="first"), 10, labels=False
            ).astype(int) + 1
            for decile, bucket in selected.groupby("decile"):
                deciles.append({
                    "treatment": treatment,
                    "decile_low_to_high": int(decile),
                    "n": len(bucket),
                    "actual_mean_cost": bucket["cost"].mean(),
                    "actual_median_cost": bucket["cost"].median(),
                    "predicted_mean_cost": bucket["score"].mean(),
                })
    return pd.DataFrame(summary), pd.DataFrame(deciles)


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.token_size <= 0 or args.parallel <= 0:
        raise ValueError("batch-size、token-size、parallel 必须为正")
    if args.cost_threshold is not None and (
        not math.isfinite(args.cost_threshold) or args.cost_threshold <= 0
    ):
        raise ValueError("--cost-threshold 必须是大于 0 的有限数")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import tensorflow as tf

    if not tf.io.gfile.glob(args.test_tfr_path):
        raise FileNotFoundError(f"test TFRecord 未匹配到文件: {args.test_tfr_path}")
    module = importlib.import_module(args.model_module)
    module.setup_gpu(args.gpu)
    model = tf.keras.models.load_model(args.model_save_path, compile=False)
    eval_args = SimpleNamespace(
        test_tfr_path=args.test_tfr_path,
        test_dt=args.test_dt,
        token_size=args.token_size,
        label_size=1,
        BATCH_SIZE=args.batch_size,
        parallel=args.parallel,
        parse_mode="batch_then_map",
        debug_mode=False,
        log_interval=100,
        version=args.version,
    )
    dataset = module.load_from_tfr("test", eval_args)
    predictions = module.predict_or_train_data_auuc(
        eval_args, model, dataset, test="test", train=False,
        valid_distribution=True,
    )
    summary, deciles = evaluate_cost_dataframe(predictions, module.xauc_score)
    print("\n按 treatment 的 cost 诊断（正值排序指标不包含 cost=0）：")
    print(summary.to_string(index=False))
    print("\n正 cost 样本按预测分数分桶：")
    print(deciles.to_string(index=False))
    if args.cost_threshold is not None:
        threshold_summary, threshold_deciles = evaluate_cost_above_threshold(
            predictions, args.cost_threshold, module.xauc_score
        )
        print(f"\n真实 cost>{args.cost_threshold:g} 的金额排序（按实际 treatment）：")
        print(threshold_summary.to_string(index=False))
        print(f"\n真实 cost>{args.cost_threshold:g} 的样本按预测分数分桶：")
        print(threshold_deciles.to_string(index=False))


if __name__ == "__main__":
    main()
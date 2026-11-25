"""固定 v9 checkpoint，对比 10/20-11/09 三周的 T2/T3 uplift 排序。

在训练环境的 demo/PLE 目录运行；需要与原训练脚本相同的 TensorFlow 环境，
且可读取 v9/v10 TFRecord 和 HDFS 中的 v9 最佳模型。

输出：group_stats.csv、model_metrics.csv、gain_curves.csv、
overlap_consistency.csv 和各窗口曲线图。
本脚本只做推理，不训练模型、不改写 checkpoint。
"""

import argparse
import gc
import importlib
from pathlib import Path


DATA_ROOT = (
    "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/"
    "tfrecord_cache/euen_010203/wwt"
)
MODEL_ROOT = "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model"
MODEL_SPECS = {
    "baseline": (
        "euen_4t_l2",
        f"{MODEL_ROOT}/euen_4t_02_l2/"
        "v9_train_0716_1013_valid_1014_1019_test_1020_1102",
    ),
    "adatt01": (
        "euen_4t_adatt_01",
        f"{MODEL_ROOT}/euen_adatt/"
        "v9_adatt_sp_one_level_2x2_native_01_512_512",
    ),
    "adatt02": (
        "euen_4t_adatt_02",
        f"{MODEL_ROOT}/euen_adatt/"
        "v9_adatt_sp_two_level_2x2_native_02_1024_512_512",
    ),
    "motto01": (
        "euen_4t_motto_01",
        f"{MODEL_ROOT}/euen_4t_motto_01/v9_train_0716_1013",
    ),
    "motto02": (
        "euen_4t_motto_02",
        f"{MODEL_ROOT}/euen_4t_motto_02/v9_train_0716_1013",
    ),
}
WEEKS = (
    ("10/20-10/26", "20261020", "20261026"),
    ("10/27-11/02", "20261027", "20261102"),
    ("11/03-11/09", "20261103", "20261109"),
)
PERIODS = (
    ("10/20-10/26", "v9"),
    ("10/27-11/02", "v9"),  # 重叠周以 v9 抽取结果为准
    ("11/03-11/09", "v10"),
    ("overlap_v10", "v10"),  # 对照同一重叠周两次抽数是否一致
    ("v9_total", "v9"),
    ("v10_total", "v10"),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v9-test", default=f"{DATA_ROOT}/v9/test_1020_1102/part-*"
    )
    parser.add_argument(
        "--v10-test", default=f"{DATA_ROOT}/v10/test_1027_1109/part-*"
    )
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_SPECS),
        default=list(MODEL_SPECS),
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--output-dir", default="./diagnostics/v9_shift")
    parser.add_argument("--log-batches", type=int, default=100)
    return parser.parse_args()


def normalize_date(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    digits = "".join(char for char in str(value) if char.isdigit())
    if len(digits) < 8:
        raise ValueError(f"无法解析 label_dt: {value!r}")
    return digits[:8]


def week_for(date):
    for name, start, end in WEEKS:
        if start <= date <= end:
            return name
    raise ValueError(f"日期不在预期的三个自然周内: {date}")


def make_dataset(tf, pattern, batch_size):
    files = sorted(tf.io.gfile.glob(pattern))
    if not files:
        raise FileNotFoundError(f"TFRecord 无匹配文件: {pattern}")
    print(f"{pattern}: {len(files)} files", flush=True)
    schema = {
        "feature": tf.io.FixedLenFeature([1], tf.string),
        "label": tf.io.FixedLenFeature([1], tf.string),
        "token": tf.io.FixedLenFeature([1], tf.string),
    }

    def parse_batch(serialized):
        parsed = tf.io.parse_example(serialized, schema)
        label = tf.strings.to_number(
            tf.strings.split(parsed["label"][:, 0], ","), tf.float32
        ).to_tensor()
        feature_parts = tf.strings.split(parsed["feature"][:, 0], ",")
        feature_parts = tf.strings.split(feature_parts, ":").flat_values
        feature = tf.strings.to_number(feature_parts, tf.float32)
        feature = tf.reshape(feature, [-1, 946])  # 473 个 index:value 槽
        token = tf.strings.split(parsed["token"][:, 0], ",").to_tensor(
            default_value=""
        )
        tf.debugging.assert_equal(tf.shape(label)[1], 1)
        tf.debugging.assert_equal(tf.shape(token)[1], 15)
        return feature, tf.reshape(label, [-1]), token

    # 按文件顺序逐个读，保证逐模型重复推理时行顺序一致。
    return (
        tf.data.TFRecordDataset(files, num_parallel_reads=1)
        .batch(batch_size, drop_remainder=False)
        .map(parse_batch, num_parallel_calls=1)
        .prefetch(1)
    )


def score_one_model(tf, name, model_path, args, reference):
    import numpy as np
    import pandas as pd

    # 加载原训练脚本中的自定义层定义，再加载该脚本保存的 Keras 模型。
    module_name = MODEL_SPECS[name][0]
    importlib.import_module(module_name)
    print(f"\n加载 {name}: {model_path}", flush=True)
    model = tf.keras.models.load_model(model_path, compile=False)
    scores_t2, scores_t3 = [], []
    meta_parts = []
    position = 0

    for source, pattern in (
        ("v9", args.v9_test),
        ("v10", args.v10_test),
    ):
        for batch_number, (features, labels, token) in enumerate(
            make_dataset(tf, pattern, args.batch_size), start=1
        ):
            token_np = token.numpy()
            dates = np.array([normalize_date(v) for v in token_np[:, -1]])
            if source == "v9" and (
                np.any(dates < "20261020") or np.any(dates > "20261102")
            ):
                raise ValueError("v9 test 含 10/20-11/02 以外日期")
            if source == "v10" and (
                np.any(dates < "20261027") or np.any(dates > "20261109")
            ):
                raise ValueError("v10 test 含 10/27-11/09 以外日期")
            outputs = model(features, training=False)
            if len(outputs) != 10:
                raise ValueError(f"{name} 输出数量不是预期的 10 个: {len(outputs)}")
            u1 = np.asarray(outputs[2]).reshape(-1)
            u2 = np.asarray(outputs[3]).reshape(-1)
            u3 = np.asarray(outputs[4]).reshape(-1)
            scores_t2.append(u1 + u2)  # EUEN 残差口径
            scores_t3.append(u1 + u3)

            selected_token = token_np
            selected_dates = dates
            selected_labels = labels.numpy()
            treatment_float = selected_token[:, -3].astype("float32")
            treatment = treatment_float.astype("int8")
            if not (
                np.isin(treatment, [0, 1, 2, 3, 4]).all()
                and np.all(treatment_float == treatment)
            ):
                raise ValueError("treatment token 不在 0-4 内，请检查 token 顺序")
            pids = [v.decode("utf-8") for v in selected_token[:, 2]]
            batch_meta = pd.DataFrame({
                "source": source,
                "date": selected_dates,
                "pid": pids,
                "treatment": treatment,
                "label": selected_labels,
                "cost": selected_token[:, -4].astype("float32"),
            })
            if reference is None:
                meta_parts.append(batch_meta)
            else:
                expected = reference.iloc[position:position + len(batch_meta)]
                if len(expected) != len(batch_meta) or not (
                    np.array_equal(batch_meta["source"].to_numpy(), expected["source"].to_numpy())
                    and np.array_equal(batch_meta["date"].to_numpy(), expected["date"].to_numpy())
                    and np.array_equal(batch_meta["pid"].to_numpy(), expected["pid"].to_numpy())
                    and np.array_equal(batch_meta["treatment"].to_numpy(), expected["treatment"].to_numpy())
                    and np.allclose(batch_meta["label"], expected["label"])
                ):
                    raise ValueError(f"{name} 的样本顺序或标签与首个模型不一致")
            position += len(batch_meta)
            if args.log_batches and batch_number % args.log_batches == 0:
                print(f"{name} {source}: {batch_number} batches", flush=True)

    if position == 0:
        raise ValueError("三个自然周内没有样本，请检查 token 的 label_dt")
    if reference is None:
        reference = pd.concat(meta_parts, ignore_index=True)
        reference["week"] = reference["date"].map(week_for)
    elif position != len(reference):
        raise ValueError(f"{name} 样本数 {position} != 首模型 {len(reference)}")
    scores_t2 = np.concatenate(scores_t2)
    scores_t3 = np.concatenate(scores_t3)
    if not (np.isfinite(scores_t2).all() and np.isfinite(scores_t3).all()):
        raise ValueError(f"{name} 存在 NaN/Inf 预测值")
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return reference, scores_t2, scores_t3


def uplift_curve(subset, score_column):
    """与训练脚本一致：累计组均值差 × 累计人数，再除以终点绝对值。"""
    import numpy as np
    import pandas as pd

    ranked = subset.sort_values(score_column, ascending=False).reset_index(drop=True)
    n = len(ranked)
    treated = (ranked["treatment"].to_numpy() != 0).astype(np.int64)
    label = ranked["label"].to_numpy(dtype=np.float64)
    count_t = np.cumsum(treated)
    count_c = np.arange(1, n + 1) - count_t
    sum_t = np.cumsum(label * treated)
    sum_c = np.cumsum(label * (1 - treated))
    lift = np.full(n + 1, np.nan)
    lift[0] = 0
    np.divide(sum_t, count_t, out=lift[1:], where=count_t > 0)
    control_mean = np.full(n, np.nan)
    np.divide(sum_c, count_c, out=control_mean, where=count_c > 0)
    lift[1:] -= control_mean
    lift = pd.Series(lift).interpolate().to_numpy()
    raw_gain = lift * np.arange(n + 1)
    end_gain = abs(raw_gain[-1])
    normalized_gain = raw_gain / end_gain if end_gain > 1e-12 else np.full(n + 1, np.nan)
    return lift, raw_gain, normalized_gain, count_t, count_c


def summarize(frame, model_names, output_dir):
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt

    group_rows = []
    metric_rows = []
    curve_rows = []
    for week, source in PERIODS:
        if week == "v9_total":
            weekly = frame.loc[frame["source"] == "v9"]
        elif week == "v10_total":
            weekly = frame.loc[frame["source"] == "v10"]
        elif week == "overlap_v10":
            weekly = frame.loc[
                (frame["source"] == "v10") & (frame["week"] == "10/27-11/02")
            ]
        else:
            weekly = frame.loc[
                (frame["source"] == source) & (frame["week"] == week)
            ]
        if weekly.empty:
            raise ValueError(f"{week} 没有样本")
        means = weekly.groupby("treatment")["label"].mean()
        for treatment, group in weekly.groupby("treatment"):
            group_rows.append({
                "week": week, "treatment": int(treatment), "n": len(group),
                "mean_label": group["label"].mean(),
                "mean_cost": group["cost"].mean(),
                "raw_diff_vs_control": group["label"].mean() - means.loc[0],
            })
        for treatment in (2, 3):
            subset = weekly.loc[weekly["treatment"].isin([0, treatment])]
            if subset["treatment"].nunique() != 2:
                raise ValueError(f"{week} 缺 T0 或 T{treatment} 样本")
            fig, ax = plt.subplots(figsize=(8, 5))
            for model_name in model_names:
                lift, raw_gain, normalized_gain, count_t, count_c = uplift_curve(
                    subset, f"{model_name}_t{treatment}"
                )
                n = len(subset)
                top10 = max(1, round(0.1 * n))
                top20 = max(1, round(0.2 * n))
                # 均值按全排序积分，与原脚本 gain.sum()/gain.shape[0] 同口径。
                metric_rows.append({
                    "week": week, "treatment": treatment, "model": model_name,
                    "n": n, "normalized_auuc": np.nanmean(normalized_gain),
                    "raw_auuc": np.nanmean(raw_gain),
                    "top10_lift": lift[top10], "top20_lift": lift[top20],
                    "total_lift": lift[-1], "normalizer": abs(raw_gain[-1]),
                    "top10_treated_n": int(count_t[top10 - 1]),
                    "top10_control_n": int(count_c[top10 - 1]),
                })
                for fraction in np.linspace(0, 1, 21):
                    idx = round(fraction * n)
                    curve_rows.append({
                        "week": week, "treatment": treatment,
                        "model": model_name, "fraction": fraction,
                        "raw_gain": raw_gain[idx],
                        "normalized_gain": normalized_gain[idx],
                        "cumulative_lift": lift[idx],
                    })
                ax.plot(np.linspace(0, 1, 21),
                        [raw_gain[round(f * n)] for f in np.linspace(0, 1, 21)],
                        label=model_name)
            ax.set(title=f"{week} T{treatment}: cumulative raw gain",
                   xlabel="top population fraction", ylabel="raw gain = top_n × uplift")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / f"gain_{week.replace('/', '').replace('-', '_')}_T{treatment}.png", dpi=150)
            plt.close(fig)

    group_df = pd.DataFrame(group_rows)
    metric_df = pd.DataFrame(metric_rows)
    curve_df = pd.DataFrame(curve_rows)
    baseline = metric_df.loc[metric_df["model"] == "baseline", [
        "week", "treatment", "normalized_auuc"
    ]].rename(columns={"normalized_auuc": "baseline_auuc"})
    metric_df = metric_df.merge(baseline, on=["week", "treatment"], how="left")
    metric_df["diff_pp_vs_baseline"] = 100 * (
        metric_df["normalized_auuc"] - metric_df["baseline_auuc"]
    )
    group_df.to_csv(output_dir / "group_stats.csv", index=False)
    metric_df.to_csv(output_dir / "model_metrics.csv", index=False)
    curve_df.to_csv(output_dir / "gain_curves.csv", index=False)

    # 同一重叠周在两份 TFRecord 中应尽量一致，否则先排查抽数差异。
    overlap = frame.loc[frame["week"] == "10/27-11/02"]
    keys = ["date", "pid", "treatment"]
    v9_keys = overlap.loc[overlap["source"] == "v9"].groupby(keys).agg(
        n_v9=("label", "size"), label_sum_v9=("label", "sum"),
        cost_sum_v9=("cost", "sum"),
    )
    v10_keys = overlap.loc[overlap["source"] == "v10"].groupby(keys).agg(
        n_v10=("label", "size"), label_sum_v10=("label", "sum"),
        cost_sum_v10=("cost", "sum"),
    )
    joined = v9_keys.join(v10_keys, how="outer")
    both = joined["n_v9"].notna() & joined["n_v10"].notna()
    mismatch = both & (
        (joined["n_v9"] != joined["n_v10"])
        | ~np.isclose(joined["label_sum_v9"], joined["label_sum_v10"])
        | ~np.isclose(joined["cost_sum_v9"], joined["cost_sum_v10"])
    )
    consistency = pd.DataFrame([{
        "v9_rows": len(overlap.loc[overlap["source"] == "v9"]),
        "v10_rows": len(overlap.loc[overlap["source"] == "v10"]),
        "v9_only_keys": int((joined["n_v10"].isna()).sum()),
        "v10_only_keys": int((joined["n_v9"].isna()).sum()),
        "shared_keys": int(both.sum()),
        "shared_keys_with_label_or_cost_mismatch": int(mismatch.sum()),
    }])
    consistency.to_csv(output_dir / "overlap_consistency.csv", index=False)
    print("\n重叠周两次抽数一致性：")
    print(consistency.to_string(index=False))
    print("\n各周真实结果：")
    print(group_df.to_string(index=False))
    print("\nT2/T3 排序效果（同周对比 baseline）：")
    print(metric_df[[
        "week", "treatment", "model", "n", "normalized_auuc",
        "diff_pp_vs_baseline", "top10_lift", "top20_lift", "total_lift",
        "top10_treated_n", "top10_control_n",
    ]].to_string(index=False))


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.log_batches < 0:
        raise ValueError("batch-size 必须为正，log-batches 不能为负")
    if "baseline" not in args.models:
        raise ValueError("--models 必须包含 baseline，才能计算同周差值")
    import pandas as pd  # noqa: F401 - 先检查训练环境的依赖
    import tensorflow as tf

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = None
    for name in args.models:
        _, path = MODEL_SPECS[name]
        frame, score_t2, score_t3 = score_one_model(tf, name, path, args, frame)
        frame[f"{name}_t2"] = score_t2
        frame[f"{name}_t3"] = score_t3
        print(f"{name}: {len(frame)} rows scored", flush=True)
    summarize(frame, args.models, output_dir)
    print(f"\n结果目录: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

"""
独立训练普通 EUEN、计算候选 C 对应的 lambda,并做 valid RCT 回放。
先用 train 训练普通 EUEN,用 valid mean AUUC 选择最佳 epoch;再用最佳模型的 train 预测求 lambda.
valid 后验只用于评价。若显式传入 --model_path,则跳过训练并复用已有模型。
脚本完全不读取 test,避免用 test 选择 C 或 lambda。

nohup python -u dfcl_calibrate_c_lambda.py \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_calibrate/v8_train_0716_0819_valid_0820_0826" \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v8/train_0716_0819/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v8/valid_0820_0826/part-*" \
  --c_search_grid "3.5:6.5:0.1" \
  --decision_action_ids "0,1,2,4" \
  --propensities "0.4916,0.1778,0.1185,0.0935,0.1186" \
  --lambda_upper_bound 10 \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --token_size 15 \
  --batch_size 2048 \
  --learning_rate 0.0001 \
  --num_epochs 100 \
  --patience 2 \
  --parallel 4 \
  --gpu 1 \
  --output_json "./run_logs/dfcl_c_lambda_v8.json" \
  > ./run_logs/dfcl_calibrate_c_lambda_v8.log 2>&1 &

tail -f ./run_logs/dfcl_calibrate_c_lambda_v8.log

"""

import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta
from functools import reduce

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.optimize import minimize_scalar


TREAT_INDEX = -3
COST_INDEX = -4


class IndexEmbedding(tf.keras.layers.Embedding):
    """普通 EUEN 使用的自定义 embedding 层，也支持模型反序列化。"""

    default_sparse_fea_dim = 473

    def __init__(
        self,
        dense_fea_dim=None,
        embedding_dim=None,
        sparse_fea_dim=None,
        input_dim=None,
        output_dim=None,
        **kwargs,
    ):
        dense_fea_dim = dense_fea_dim if dense_fea_dim is not None else input_dim
        embedding_dim = embedding_dim if embedding_dim is not None else output_dim
        if dense_fea_dim is None or embedding_dim is None:
            raise ValueError("IndexEmbedding 缺少 input/output dimension")
        super().__init__(input_dim=dense_fea_dim, output_dim=embedding_dim, **kwargs)
        self.sparse_fea_dim = (
            sparse_fea_dim
            if sparse_fea_dim is not None
            else self.default_sparse_fea_dim
        )
        self.out_dense_dim = self.sparse_fea_dim * embedding_dim

    def build(self, input_shape=None):
        self.embeddings = self.add_weight(
            shape=(self.input_dim, self.output_dim),
            initializer=self.embeddings_initializer,
            regularizer=self.embeddings_regularizer,
            constraint=self.embeddings_constraint,
            name=f"index_embedding_{self.input_dim}_{self.output_dim}",
        )
        self.built = True

    def call(self, feature, **kwargs):
        embedding = tf.nn.embedding_lookup(self.embeddings, feature)
        return tf.reshape(embedding, [-1, self.out_dense_dim])


class EUEN(tf.keras.Model):
    """与原 euen_4t.py 一致的 control + 4 uplift + 4 cost 网络。"""

    def __init__(self, args):
        super().__init__()
        self.treats_num = 4
        kernel_initializer = tf.keras.initializers.RandomNormal(
            mean=0.0, stddev=0.05
        )
        bias_initializer = tf.keras.initializers.Constant(value=0)
        kernel_regularizer = tf.keras.regularizers.l2(args.l2_reg)
        self.embedding_layer = IndexEmbedding(
            dense_fea_dim=args.dense_fea_size,
            embedding_dim=args.embedding_size,
            sparse_fea_dim=args.padding_size,
        )
        activations = [args.act_type] * 3

        def dense_stack(widths):
            return [
                tf.keras.layers.Dense(
                    units=width,
                    activation=activation,
                    kernel_initializer=kernel_initializer,
                    bias_initializer=bias_initializer,
                    kernel_regularizer=kernel_regularizer,
                )
                for width, activation in zip(widths, activations + [None])
            ]

        self.share_bottom = dense_stack(
            [args.emb_dim, args.emb_dim // 2, args.emb_dim // 4]
        )
        self.c_head = dense_stack(
            [args.hc_dim, args.hc_dim // 2, args.hc_dim // 4, 1]
        )
        self.u_head = [
            dense_stack([args.hu_dim, args.hu_dim // 2, args.hu_dim // 4, 1])
            for _ in range(self.treats_num)
        ]
        self.cost_head = [
            dense_stack([args.hu_dim, args.hu_dim // 2, args.hu_dim // 4, 1])
            for _ in range(self.treats_num)
        ]

    def call(self, inputs, training=False):
        del training
        input_index = tf.cast(inputs[:, 0::2], tf.int64) - 1
        hidden = self.embedding_layer(input_index)
        hidden = reduce(lambda value, layer: layer(value), self.share_bottom, hidden)
        control = reduce(lambda value, layer: layer(value), self.c_head, hidden)
        uplift = [
            reduce(lambda value, layer: layer(value), head, hidden)
            for head in self.u_head
        ]
        cost = [
            reduce(lambda value, layer: layer(value), head, hidden)
            for head in self.cost_head
        ]
        control_logit_fix = tf.stop_gradient(control)
        return (
            control,
            control_logit_fix,
            uplift[0],
            uplift[1],
            uplift[2],
            uplift[3],
            cost[0],
            cost[1],
            cost[2],
            cost[3],
        )


class LiteFeTFRecords(object):
    """TFRecord 数据读取器"""
    def __init__(self,
                 hdfs_pattern,
                 start_dt,
                 end_dt,
                 label_size=-1,
                 token_size=-1,
                 dt_fmt="%Y%m%d",
                 parse_mode='batch_then_map'):
        self.hdfs_pattern = hdfs_pattern.strip()
        self.label_size = label_size
        self.token_size = token_size
        self.start_dt = datetime.strptime(start_dt.strip(), dt_fmt)
        self.end_dt = datetime.strptime(end_dt.strip(), dt_fmt)
        self.parse_mode = parse_mode

    def _get_hdfs_path_list(self):
        tfr_path_list = []
        days = (self.end_dt - self.start_dt).days
        for i in range(days + 1):
            _pattern = (self.start_dt + timedelta(days=i)).strftime(self.hdfs_pattern)
            tfr_path = tf.io.gfile.glob(_pattern)
            tfr_path_list.extend(tfr_path)
        return tfr_path_list
    
    # 创建dataset，模型训练时会按照batch从这个dataset里拿数据
    def get_dataset(self,
                    epoch=1,
                    batch_size=1,
                    parallel=1,
                    shuffle_size=0,
                    shuffle_seed=None,
                    drop_remainder=True,
                    return_token=False,
                    token_dtype=str):
        # 这个字段固定长度是 1，是字符串类型。
        feature_dict = {
            "label":   tf.io.FixedLenFeature([1], tf.string),
            "feature": tf.io.FixedLenFeature([1], tf.string),
            "token":   tf.io.FixedLenFeature([1], tf.string),
        }

        _token2str, _token_dtype = {
            int: (False, tf.int64),
            float: (False, tf.float32),
            str: (True, tf.string)
        }[token_dtype]

        def _parse_single_example(example):
            feature_map = tf.io.parse_single_example(example, feature_dict)
            _labels = tf.strings.split(feature_map["label"], ",").values
            _labels = tf.strings.to_number(_labels, tf.float32)
            label = tf.reshape(_labels, [self.label_size])
            
            libsvm_kv = tf.strings.split(feature_map["feature"], ",").values
            libsvm_kv = tf.strings.split(libsvm_kv, ":").values
            feature = tf.strings.to_number(libsvm_kv, tf.float32)
            
            if return_token:
                _token = tf.strings.split(feature_map["token"], ",").values
                if not _token2str:
                    _token = tf.strings.to_number(_token, _token_dtype)
                token = tf.reshape(_token, [self.token_size])
                return (feature, label, token)
            return (feature, label)

        # 解析一个 batch 的 TFRecord，改成tensor.
        def _parse_batch_example(serialized_batch):
            feature_map = tf.io.parse_example(serialized_batch, feature_dict)
            
            _labels = tf.strings.split(feature_map["label"][:, 0], ",")
            _labels = tf.strings.to_number(_labels, tf.float32)
            label = _labels.to_tensor()
            label = tf.reshape(label, [-1, self.label_size])
            # 根据样本1 feature = "12:1,45:1"的格式对feature进行解析，最后reshape回batch的形状。
            libsvm_kv = tf.strings.split(feature_map["feature"][:, 0], ",")
            libsvm_kv = tf.strings.split(libsvm_kv, ":")
            libsvm_kv = libsvm_kv.flat_values
            feature = tf.strings.to_number(libsvm_kv, tf.float32)
            feature = tf.reshape(feature, [-1, tf.shape(feature)[0] // tf.shape(label)[0]])

            if return_token:
                _token = tf.strings.split(feature_map["token"][:, 0], ",")
                if not _token2str:
                    _token = tf.strings.to_number(_token, _token_dtype)
                    token = _token.to_tensor()
                else:
                    token = _token.to_tensor(default_value="")
                token = tf.reshape(token, [-1, self.token_size])
                return (feature, label, token)
            else:
                return (feature, label)

        tfr_path_list = self._get_hdfs_path_list()
        print(f"[LiteFeTFRecords] Found {len(tfr_path_list)} files, parse_mode={self.parse_mode}")
        
        dataset = tf.data.TFRecordDataset(
            filenames=tfr_path_list,
            num_parallel_reads=parallel
        )
        
        if shuffle_size > 0:
            dataset = dataset.shuffle(
                buffer_size=shuffle_size,
                seed=shuffle_seed,
                reshuffle_each_iteration=True
            )
        
        if self.parse_mode == 'batch_then_map':
            dataset = dataset.batch(
                batch_size=batch_size,
                drop_remainder=drop_remainder
            ).map(
                map_func=_parse_batch_example,
                num_parallel_calls=parallel
            )
        else:
            dataset = dataset.map(
                map_func=_parse_single_example,
                num_parallel_calls=parallel
            ).batch(
                batch_size=batch_size,
                drop_remainder=drop_remainder
            )
        
        dataset = dataset.repeat(epoch).prefetch(
            buffer_size=tf.data.experimental.AUTOTUNE
        )
        
        return dataset


def parse_float_list(raw_value, expected_len=None, name="values"):
    values = [float(item.strip()) for item in raw_value.split(",") if item.strip()]
    if expected_len is not None and len(values) != expected_len:
        raise ValueError(f"{name} 必须包含 {expected_len} 个数，当前为 {len(values)}")
    return values


def parse_int_list(raw_value, name="values"):
    values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{name} 不能为空")
    return values


def parse_float_grid(raw_value, name="grid"):
    raw_value = raw_value.strip()
    if ":" not in raw_value:
        return parse_float_list(raw_value, name=name)
    parts = [item.strip() for item in raw_value.split(":")]
    if len(parts) != 3:
        raise ValueError(f"{name} 格式必须是 start:end:step")
    start, end, step = map(float, parts)
    if step <= 0 or end < start:
        raise ValueError(f"{name} 要求 step>0 且 end>=start")
    count = int(round((end - start) / step))
    values = [round(start + index * step, 10) for index in range(count + 1)]
    if not values or abs(values[-1] - end) > 1e-8:
        raise ValueError(f"{name} 的 end 必须能由 start+n*step 到达")
    return values


def setup_gpu(gpu_id):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    physical_gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in physical_gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Using GPU: {gpu_id}; visible GPU count: {len(physical_gpus)}")


def load_dataset(args, split_name):
    if split_name in ("train", "train_eval"):
        path, start_dt, end_dt = (
            args.train_tfr_path,
            args.train_start_dt,
            args.train_end_dt,
        )
    elif split_name == "valid":
        path, start_dt, end_dt = (
            args.valid_tfr_path,
            args.valid_start_dt,
            args.valid_end_dt,
        )
    else:
        raise ValueError(f"不支持的数据集: {split_name}")

    # 当前 v8 参数通常直接传一个已经覆盖完整窗口的 part-* 路径。
    # 这种路径不能按日期循环，否则会把同一批文件重复读取多次。
    if "%" not in path:
        end_dt = start_dt

    reader = LiteFeTFRecords(
        hdfs_pattern=path,
        start_dt=start_dt,
        end_dt=end_dt,
        token_size=args.token_size,
        label_size=args.label_size,
        parse_mode=args.parse_mode,
    )
    dataset = reader.get_dataset(
        epoch=1,
        batch_size=args.batch_size,
        parallel=args.parallel,
        shuffle_size=args.shuffle_size if split_name == "train" else 0,
        shuffle_seed=args.shuffle_seed if split_name == "train" else None,
        token_dtype=str,
        drop_remainder=False,
        return_token=True,
    )
    if args.debug_batches > 0:
        dataset = dataset.take(args.debug_batches)
    return dataset


def build_euen_model(args):
    """构建可保存的 Functional EUEN，输出顺序与原模型完全一致。"""
    raw_model = EUEN(args)
    input_feature = tf.keras.Input(
        shape=(args.padding_size * 2,), name="input_feature"
    )
    raw_outputs = raw_model(input_feature)
    output_names = [
        "control",
        "control_logit_fix",
        "uplift_1",
        "uplift_2",
        "uplift_3",
        "uplift_4",
        "cost_1",
        "cost_2",
        "cost_3",
        "cost_4",
    ]
    named_outputs = [
        tf.keras.layers.Lambda(lambda value: value, name=name)(output)
        for name, output in zip(output_names, raw_outputs)
    ]
    model = tf.keras.Model(inputs=input_feature, outputs=named_outputs)
    print(
        "[EUEN model]",
        f"input_shape={model.input_shape}",
        f"outputs={model.output_names}",
        f"params={model.count_params()}",
    )
    return model


def load_euen_model(model_path, padding_size):
    IndexEmbedding.default_sparse_fea_dim = padding_size
    model = tf.keras.models.load_model(
        model_path, custom_objects={"IndexEmbedding": IndexEmbedding}
    )
    print(
        "[EUEN model loaded]",
        f"path={model_path}",
        f"input_shape={model.input_shape}",
        f"outputs={model.output_names}",
        f"params={model.count_params()}",
    )
    if len(model.outputs) != 10:
        raise ValueError(f"EUEN 模型必须有10个输出，当前为 {len(model.outputs)}")
    return model


def prediction_loss(model_outputs, labels, treatment, factual_cost):
    """复现原 EUEN 的 outcome MSE + cost MSE prediction loss。"""
    (
        control,
        control_logit_fix,
        uplift_1,
        uplift_2_residual,
        uplift_3_residual,
        uplift_4_residual,
        cost_1,
        cost_2,
        cost_3,
        cost_4,
    ) = model_outputs
    uplift_1_fix = tf.stop_gradient(uplift_1)
    outcome_predictions = tf.concat(
        [
            control,
            control_logit_fix + uplift_1,
            control_logit_fix + uplift_1_fix + uplift_2_residual,
            control_logit_fix + uplift_1_fix + uplift_3_residual,
            control_logit_fix + uplift_1_fix + uplift_4_residual,
        ],
        axis=1,
    )
    cost_predictions = tf.concat(
        [tf.zeros_like(cost_1), cost_1, cost_2, cost_3, cost_4], axis=1
    )
    treatment_ids = tf.cast(tf.reshape(treatment, [-1]), tf.int32)
    row_ids = tf.range(tf.shape(treatment_ids)[0], dtype=tf.int32)
    factual_indices = tf.stack([row_ids, treatment_ids], axis=1)
    observed_outcome = tf.gather_nd(outcome_predictions, factual_indices)
    observed_cost = tf.gather_nd(cost_predictions, factual_indices)
    labels = tf.cast(tf.reshape(labels, [-1]), tf.float32)
    factual_cost = tf.cast(tf.reshape(factual_cost, [-1]), tf.float32)
    outcome_mse = tf.reduce_mean(tf.square(observed_outcome - labels))
    cost_mse = tf.reduce_mean(tf.square(observed_cost - factual_cost))
    return outcome_mse + cost_mse, outcome_mse, cost_mse


def train_one_epoch(model, optimizer, dataset, args, epoch_num):
    losses = []
    outcome_losses = []
    cost_losses = []
    start_time = time.time()
    batch_count = 0
    for batch_count, (features, labels, tokens) in enumerate(dataset, start=1):
        treatment = tf.strings.to_number(tokens[:, TREAT_INDEX], tf.float32)
        factual_cost = tf.strings.to_number(tokens[:, COST_INDEX], tf.float32)
        with tf.GradientTape() as tape:
            outputs = model(features, training=True)
            total_loss, outcome_mse, cost_mse = prediction_loss(
                outputs, labels, treatment, factual_cost
            )
        gradients = tape.gradient(total_loss, model.trainable_variables)
        gradient_pairs = [
            (gradient, variable)
            for gradient, variable in zip(gradients, model.trainable_variables)
            if gradient is not None
        ]
        if args.gradient_clip_norm > 0:
            clipped, _ = tf.clip_by_global_norm(
                [item[0] for item in gradient_pairs], args.gradient_clip_norm
            )
            gradient_pairs = list(
                zip(clipped, [item[1] for item in gradient_pairs])
            )
        optimizer.apply_gradients(gradient_pairs)
        losses.append(float(total_loss.numpy()))
        outcome_losses.append(float(outcome_mse.numpy()))
        cost_losses.append(float(cost_mse.numpy()))
        if batch_count % args.log_interval == 0:
            elapsed = max(time.time() - start_time, 1e-8)
            print(
                f"[EUEN train] epoch={epoch_num}, batch={batch_count}, "
                f"samples/sec={batch_count * args.batch_size / elapsed:.0f}, "
                f"loss={losses[-1]:.6f}, outcome_mse={outcome_losses[-1]:.6f}, "
                f"cost_mse={cost_losses[-1]:.6f}"
            )
    if batch_count == 0:
        raise ValueError("训练集为空，无法训练 EUEN")
    summary = {
        "epoch": epoch_num,
        "prediction_loss": float(np.mean(losses)),
        "outcome_mse": float(np.mean(outcome_losses)),
        "cost_mse": float(np.mean(cost_losses)),
        "batch_count": batch_count,
    }
    print("[EUEN train summary]", json.dumps(summary, ensure_ascii=False))
    return summary


def predict_dataset(model, dataset, args, split_name):
    """生成求解和 IPW 回放所需的预测值与事实后验。"""
    output_lists = [[] for _ in range(11)]
    start_time = time.time()
    batch_count = 0

    for batch_count, (features, labels, tokens) in enumerate(dataset, start=1):
        treatment = tf.strings.to_number(tokens[:, TREAT_INDEX], tf.float32)
        factual_cost = tf.strings.to_number(tokens[:, COST_INDEX], tf.float32)
        outputs = model(features, training=False)
        if len(outputs) != 10:
            raise ValueError(f"EUEN 模型应输出10个张量，当前为 {len(outputs)} 个")

        uplift_1 = outputs[2]
        uplift = [
            uplift_1,
            uplift_1 + outputs[3],
            uplift_1 + outputs[4],
            uplift_1 + outputs[5],
        ]
        values = uplift + list(outputs[6:10]) + [
            tf.reshape(factual_cost, [-1]),
            tf.reshape(labels, [-1]),
            tf.reshape(treatment, [-1]),
        ]
        for target_list, value in zip(output_lists, values):
            target_list.append(value.numpy().reshape(-1))

        if batch_count % args.log_interval == 0:
            elapsed = max(time.time() - start_time, 1e-8)
            print(
                f"[{split_name}] batch={batch_count}, "
                f"samples/sec={batch_count * args.batch_size / elapsed:.0f}"
            )

    if batch_count == 0:
        raise ValueError(f"{split_name} 数据集为空")
    columns = [np.concatenate(items, axis=0) for items in output_lists]
    frame = pd.DataFrame(
        {
            "predict_delta_cvr_1": columns[0],
            "predict_delta_cvr_2": columns[1],
            "predict_delta_cvr_3": columns[2],
            "predict_delta_cvr_4": columns[3],
            "predict_cost_7d_1": columns[4],
            "predict_cost_7d_2": columns[5],
            "predict_cost_7d_3": columns[6],
            "predict_cost_7d_4": columns[7],
            "label_cost_7d": columns[8],
            "label": columns[9],
            "real_treatment": columns[10].astype(int),
        }
    )
    print(f"[{split_name}] prediction rows={len(frame)}")
    return frame


def calculate_auuc(frame, action_id, score_column):
    """按原 EUEN 口径计算 treatment vs control 的归一化累计 gain 面积。"""
    subset = frame[frame["real_treatment"].isin([0, action_id])][
        ["real_treatment", "label", score_column]
    ].copy()
    if subset.empty:
        return float("nan")
    subset = subset.sort_values(score_column, ascending=False).reset_index(drop=True)
    is_treatment = (subset["real_treatment"].to_numpy() == action_id).astype(float)
    outcome = subset["label"].to_numpy(dtype=float)
    cumulative_treatment = np.cumsum(is_treatment)
    cumulative_control = np.arange(1, len(subset) + 1) - cumulative_treatment
    cumulative_treatment_outcome = np.cumsum(outcome * is_treatment)
    cumulative_control_outcome = np.cumsum(outcome * (1.0 - is_treatment))
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = (
            cumulative_treatment_outcome / cumulative_treatment
            - cumulative_control_outcome / cumulative_control
        )
    lift = pd.Series(lift, index=np.arange(1, len(subset) + 1), dtype=float)
    lift.loc[0] = 0.0
    lift = lift.sort_index().interpolate(limit_direction="both")
    gain = lift.to_numpy() * lift.index.to_numpy(dtype=float)
    denominator = abs(gain[-1])
    if not math.isfinite(denominator) or denominator <= 1e-12:
        return float("nan")
    return float(np.mean(gain / denominator))


def calculate_xauc(y_true, y_score):
    """连续 cost 标签的排序一致率，和原代码的 xAUC 含义一致。"""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    if len(y_true) <= 1:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    values = y_true[order]

    def merge_count(array):
        if len(array) <= 1:
            return array, 0
        middle = len(array) // 2
        left, left_count = merge_count(array[:middle])
        right, right_count = merge_count(array[middle:])
        merged = []
        inverse_count = left_count + right_count
        left_index = right_index = 0
        while left_index < len(left) and right_index < len(right):
            if left[left_index] >= right[right_index]:
                merged.append(left[left_index])
                left_index += 1
            else:
                merged.append(right[right_index])
                inverse_count += len(left) - left_index
                right_index += 1
        merged.extend(left[left_index:])
        merged.extend(right[right_index:])
        return np.asarray(merged), inverse_count

    _, concordant = merge_count(values)
    pair_count = len(values) * (len(values) - 1) / 2.0
    return float(concordant / pair_count) if pair_count > 0 else 0.0


def prediction_metrics(frame, split_name):
    metrics = {}
    auuc_values = []
    for action_id in range(1, 5):
        uplift_column = f"predict_delta_cvr_{action_id}"
        cost_column = f"predict_cost_7d_{action_id}"
        auuc = calculate_auuc(frame, action_id, uplift_column)
        action_rows = frame[frame["real_treatment"] == action_id]
        xauc = calculate_xauc(
            action_rows["label_cost_7d"], action_rows[cost_column]
        )
        metrics[f"auuc_{action_id}"] = auuc
        metrics[f"cost_xauc_{action_id}"] = xauc
        if math.isfinite(auuc):
            auuc_values.append(auuc)
    metrics["mean_auuc"] = (
        float(np.mean(auuc_values)) if auuc_values else float("-inf")
    )
    print(
        f"[EUEN {split_name} metrics]",
        json.dumps(metrics, ensure_ascii=False, sort_keys=True),
    )
    return metrics


def train_and_select_euen(args):
    """普通 EUEN 训练；只使用 valid mean AUUC 早停和选模。"""
    if not args.model_save_path:
        raise ValueError("未传 --model_path 时必须提供 --model_save_path")
    tf.random.set_seed(args.random_seed)
    np.random.seed(args.random_seed)
    model = build_euen_model(args)
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    train_dataset = load_dataset(args, "train")
    best_mean_auuc = float("-inf")
    best_epoch = 0
    no_improvement_count = 0

    for epoch_num in range(1, args.num_epochs + 1):
        train_one_epoch(model, optimizer, train_dataset, args, epoch_num)
        valid_frame = predict_dataset(
            model, load_dataset(args, "valid"), args, f"valid_epoch_{epoch_num}"
        )
        valid_metrics = prediction_metrics(valid_frame, f"valid_epoch_{epoch_num}")
        mean_auuc = valid_metrics["mean_auuc"]
        epoch_model_path = f"{args.model_save_path}_epoch{epoch_num}"
        if args.save_each_epoch:
            model.save(epoch_model_path)
            print(f"[EUEN epoch model saved] {epoch_model_path}")
        if mean_auuc > best_mean_auuc:
            best_mean_auuc = mean_auuc
            best_epoch = epoch_num
            no_improvement_count = 0
            model.save(args.model_save_path)
            print(
                f"[EUEN best model updated] epoch={epoch_num}, "
                f"valid_mean_auuc={mean_auuc}, path={args.model_save_path}"
            )
        else:
            no_improvement_count += 1
            print(
                f"[EUEN no improvement] count={no_improvement_count}/"
                f"{args.patience}, best_epoch={best_epoch}, "
                f"best_mean_auuc={best_mean_auuc}"
            )
            if no_improvement_count >= args.patience:
                break
        del valid_frame

    print(
        f"[EUEN training complete] best_epoch={best_epoch}, "
        f"best_valid_mean_auuc={best_mean_auuc}"
    )
    return load_euen_model(args.model_save_path, args.padding_size)


def prediction_matrices(frame):
    uplift = np.column_stack(
        [
            np.zeros(len(frame)),
            frame["predict_delta_cvr_1"].to_numpy(dtype=float),
            frame["predict_delta_cvr_2"].to_numpy(dtype=float),
            frame["predict_delta_cvr_3"].to_numpy(dtype=float),
            frame["predict_delta_cvr_4"].to_numpy(dtype=float),
        ]
    )
    cost = np.column_stack(
        [
            np.zeros(len(frame)),
            frame["predict_cost_7d_1"].to_numpy(dtype=float),
            frame["predict_cost_7d_2"].to_numpy(dtype=float),
            frame["predict_cost_7d_3"].to_numpy(dtype=float),
            frame["predict_cost_7d_4"].to_numpy(dtype=float),
        ]
    )
    return uplift, cost


def mask_disallowed_scores(score, action_ids):
    disallowed = sorted(set(range(5)) - set(action_ids))
    if disallowed:
        score[:, disallowed] = -1e30
    return score


def predicted_dual_metrics(frame, args, target_cac, lambda_value):
    uplift, cost = prediction_matrices(frame)
    score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
    score = mask_disallowed_scores(score, args.action_ids)
    action = np.argmax(score, axis=1)
    row_index = np.arange(len(frame))
    selected_uplift = uplift[row_index, action]
    selected_cost = cost[row_index, action]
    total_uplift = float(np.sum(selected_uplift))
    total_cost = float(np.sum(selected_cost))
    residual = total_cost - target_cac * total_uplift
    return {
        "C": float(target_cac),
        "lambda": float(lambda_value),
        "alpha": float(lambda_value / (1.0 + lambda_value * target_cac)),
        "train_predicted_delta_outcome": total_uplift,
        "train_predicted_cost": total_cost,
        "train_predicted_cac": (
            total_cost / total_uplift if total_uplift > 1e-12 else float("inf")
        ),
        "train_constraint_residual": float(residual),
        "train_predicted_feasible": bool(total_uplift > 0 and residual <= 1e-8),
        "train_action_share": {
            str(action_id): float(np.mean(action == action_id))
            for action_id in args.action_ids
        },
    }


def solve_lambda(frame, args, target_cac):
    """固定 C，在 train 预测值上最小化对偶函数求 lambda。"""
    uplift, cost = prediction_matrices(frame)

    def objective(lambda_value):
        score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
        score = mask_disallowed_scores(score, args.action_ids)
        return float(np.sum(np.max(score, axis=1)))

    result = minimize_scalar(
        objective,
        bounds=(0.0, args.lambda_upper_bound),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError(f"lambda 求解失败: {result.message}")
    candidates = [0.0, float(result.x), float(args.lambda_upper_bound)]
    best_lambda = min(candidates, key=lambda value: (objective(value), value))
    return predicted_dual_metrics(frame, args, target_cac, best_lambda)


def posterior_policy_metrics(frame, args, target_cac, lambda_value):
    """用完整 valid RCT 后验做确定性策略 IPW 回放。"""
    uplift, cost = prediction_matrices(frame)
    score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
    score = mask_disallowed_scores(score, args.action_ids)
    action = np.argmax(score, axis=1)

    treatment = frame["real_treatment"].to_numpy(dtype=int)
    outcome = frame["label"].to_numpy(dtype=float)
    factual_cost = frame["label_cost_7d"].to_numpy(dtype=float)
    propensity = np.asarray(args.propensity_values, dtype=float)
    policy_weight = (action == treatment).astype(float) / propensity[treatment]
    control_weight = (treatment == 0).astype(float) / propensity[0]
    delta_outcome = float(
        np.mean(policy_weight * outcome) - np.mean(control_weight * outcome)
    )
    delta_cost = float(
        np.mean(policy_weight * factual_cost)
        - np.mean(control_weight * factual_cost)
    )
    return {
        "valid_posterior_delta_outcome": delta_outcome,
        "valid_posterior_delta_cost": delta_cost,
        "valid_posterior_cac": (
            delta_cost / delta_outcome if delta_outcome > 1e-12 else float("inf")
        ),
        "valid_policy_value": (
            (1.0 + lambda_value * target_cac) * delta_outcome
            - lambda_value * delta_cost
        ),
        "valid_ess": float(
            np.square(np.sum(policy_weight))
            / max(np.sum(np.square(policy_weight)), 1e-12)
        ),
        "valid_action_share": {
            str(action_id): float(np.mean(action == action_id))
            for action_id in args.action_ids
        },
    }


def calibrate(train_frame, valid_frame, args):
    rows = []
    for target_cac in args.c_values:
        row = solve_lambda(train_frame, args, target_cac)
        row.update(posterior_policy_metrics(valid_frame, args, target_cac, row["lambda"]))
        rows.append(row)
        print("[C/lambda row]", json.dumps(row, ensure_ascii=False, sort_keys=True))
    print(f"[calibration summary] rows={len(rows)}; test was not read")
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="独立训练普通 EUEN 并完成 DFCL C/lambda 校准"
    )
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument(
        "--model_path",
        type=str,
        default="",
        help="可选：已有普通 EUEN 模型；传入后跳过基线训练",
    )
    parser.add_argument(
        "--model_save_path",
        type=str,
        default="",
        help="未传 model_path 时必填：内部训练的最佳普通 EUEN 保存路径",
    )
    parser.add_argument("--train_tfr_path", type=str, required=True)
    parser.add_argument("--valid_tfr_path", type=str, required=True)
    parser.add_argument("--train_start_dt", type=str, default="20260716")
    parser.add_argument("--train_end_dt", type=str, default="20260716")
    parser.add_argument("--valid_start_dt", type=str, default="20260820")
    parser.add_argument("--valid_end_dt", type=str, default="20260820")
    parser.add_argument("--batch_size", "--BATCH_SIZE", type=int, default=2048)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--token_size", type=int, default=15)
    parser.add_argument("--padding_size", "--PADDING_SIZE", type=int, default=473)
    parser.add_argument(
        "--dense_fea_size", "--DENSE_FEA_SIZE", type=int, default=3500
    )
    parser.add_argument("--embedding_size", "--EMBEDDING_SIZE", type=int, default=8)
    parser.add_argument("--learning_rate", "--LEARNING_RATE", type=float, default=1e-4)
    parser.add_argument("--hc_dim", type=int, default=256)
    parser.add_argument("--hu_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=2048)
    parser.add_argument("--l2_reg", type=float, default=0.1)
    parser.add_argument("--act_type", type=str, default="relu")
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--shuffle_size", type=int, default=20480)
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--random_seed", type=int, default=0)
    parser.add_argument("--gradient_clip_norm", type=float, default=5.0)
    parser.add_argument("--save_each_epoch", action="store_true")
    parser.add_argument("--label_size", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--debug_batches", type=int, default=0)
    parser.add_argument(
        "--parse_mode",
        type=str,
        default="batch_then_map",
        choices=["batch_then_map", "map_then_batch"],
    )
    parser.add_argument(
        "--propensities",
        type=str,
        default="0.4916,0.1778,0.1185,0.0935,0.1186",
    )
    parser.add_argument("--decision_action_ids", type=str, default="0,1,2,4")
    parser.add_argument("--c_search_grid", type=str, default="3.5:6.5:0.1")
    parser.add_argument("--lambda_upper_bound", type=float, default=10.0)
    parser.add_argument("--output_json", type=str, default="")
    args = parser.parse_args()

    args.propensity_values = parse_float_list(
        args.propensities, expected_len=5, name="propensities"
    )
    args.action_ids = parse_int_list(args.decision_action_ids, "decision_action_ids")
    args.c_values = parse_float_grid(args.c_search_grid, "c_search_grid")
    if any(value <= 0 for value in args.propensity_values):
        raise ValueError("propensity 必须全部大于0")
    if abs(sum(args.propensity_values) - 1.0) > 1e-3:
        raise ValueError("propensity 之和必须接近1")
    if 0 not in args.action_ids or set(args.action_ids) - set(range(5)):
        raise ValueError("decision_action_ids 必须是0~4的子集且包含0")
    if any(value <= 0 for value in args.c_values):
        raise ValueError("C 必须大于0")
    if not args.model_path and not args.model_save_path:
        raise ValueError("model_path 与 model_save_path 至少提供一个")
    if args.num_epochs <= 0 or args.patience <= 0:
        raise ValueError("num_epochs 和 patience 必须大于0")
    return args


def main():
    args = parse_args()
    setup_gpu(args.gpu)
    print("[calibration config]", json.dumps(vars(args), ensure_ascii=False, default=str))
    if args.model_path:
        print("[workflow] 发现 model_path，跳过普通 EUEN 训练")
        model = load_euen_model(args.model_path, args.padding_size)
    else:
        print("[workflow] 未提供 model_path，开始训练普通 EUEN")
        model = train_and_select_euen(args)
    train_frame = predict_dataset(
        model, load_dataset(args, "train_eval"), args, "train_eval"
    )
    valid_frame = predict_dataset(model, load_dataset(args, "valid"), args, "valid")
    prediction_metrics(train_frame, "train_eval_best")
    prediction_metrics(valid_frame, "valid_best")
    rows = calibrate(train_frame, valid_frame, args)
    if args.output_json:
        with tf.io.gfile.GFile(args.output_json, "w") as output_file:
            json.dump(rows, output_file, ensure_ascii=False, indent=2)
        print(f"[calibration output] {args.output_json}")


if __name__ == "__main__":
    main()

"""
EUEN + DFCL-PL 一体化离线训练脚本。

一、当前模型定位
1. 采用dfcl架构,模型同时学习 EUEN 预测任务和决策任务。
2. 以下部分直接继承原版 euen_4t.py:
   - TFRecord 读取、IndexEmbedding 和 shared bottom;
   - control outcome head、4 个 uplift head、4 个 cost head;
   - treatment 1 作为基础 uplift,treatment 2/3/4 学习相对 treatment 1 的残差;
   - outcome/cost prediction loss、AUUC 和 cost xAUC 计算口径。
3. 当前业务决策仅允许 action 0/1/2/4;action 3 仍参与原 EUEN prediction loss
   和预测指标，但不会进入 DFCL soft policy 或最终用户级决策。

二、模型输入与输出
输入:v8 TFRecord 特征、finish_cnt_7d 标签、cost_7d、历史随机 treatment。
模型输出：
   control outcome;
   treatment 1/2/3/4 相对 control 的 uplift.
   treatment 1/2/3/4 的预测成本。

三、联合损失实现
1. 原 EUEN 预测损失保持为：
      prediction_loss = outcome_mse + cost_mse
2. 对每组训练工作点 (C, lambda)，按以下分数构造用户级 soft policy：
      score_a = (1 + lambda * C) * predicted_uplift_a
                - lambda * predicted_cost_a
3. 使用历史随机分流概率做 IPS:
      importance_weight = policy_probability(factual_action)
                          / propensity(factual_action)
   再使用事实 finish_cnt_7d 和 cost_7d 计算 policy value。
4. 当前联合训练使用四组c,lambda:
      (3.5, 0.2105789408)
      (5.0, 0.0785315172)
      (5.6, 0.0591558529)
      (6.3, 0.0084450788)
   四组 decision loss 取平均,让模型泛化学习到各种预算下的决策。
5. 最终损失：
      total_loss = prediction_loss + beta * decision_loss
   当前示例 beta=0.05
   默认关闭梯度裁剪，与原 EUEN 一致；可显式传 --gradient_clip_norm 开启。

四、训练与评价流程
TFRecord
  -> 随机初始化 EUEN 网络
  -> 每个 batch 计算 prediction loss 和四组平均 decision loss
  -> 每个 epoch 输出原 EUEN 的 train/valid AUUC、cost xAUC
  -> 分别输出四组 (C,lambda) 的 hard/soft IPW 策略指标和动作占比
  -> 默认按 valid mean AUUC early stop 并保存 best model
  -> 训练前先做本地模型保存/加载一致性检查
  -> best model 在 test 上输出原预测指标、四组策略指标、PCOC 和 Cal-N
  -> best model 在 train 预测上为 C=3.5~6.5 分别重求 lambda
  -> 使用 valid/test 后验回放并保存 D1 CAC-增量效果曲线。



beta=0.05 启动命令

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

tail -f ./run_logs/euen_dfcl_v8_pl_multi_c_lambda_b005.log
"""

import matplotlib
matplotlib.use("Agg")
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import random
import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Activation
from functools import reduce
from matplotlib import pyplot as plt
import datetime
from datetime import datetime, timedelta
import os
import json
import argparse
import sys
import time
import tempfile
from pcoc_evaluation import PCOCEvaluator
sys.stdout.reconfigure(line_buffering=True)



def setup_gpu(gpu_id="0"):
    """设置可使用的 GPU"""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    physical_gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in physical_gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"Using GPU: {gpu_id}")
    print(f"Num GPUs Available: {len(physical_gpus)}")

# 设置随机种子复现相同的结果
random_seed = 42
random.seed(random_seed)
np.random.seed(random_seed)
tf.random.set_seed(random_seed)
os.environ['TF_DETERMINISTIC_OPS'] = '1'

import pytz

# 北京时区
BEIJING_TZ = pytz.timezone('Asia/Shanghai')

def get_beijing_time_str():
    """获取当前北京时间字符串"""
    return datetime.now(BEIJING_TZ).strftime('%Y-%m-%d %H:%M:%S')

# 获取当前时间
now = datetime.now()
time_str = now.strftime('%Y%m%d_%H%M%S')


@tf.keras.utils.register_keras_serializable(package="wwt")
class IndexEmbedding(tf.keras.layers.Embedding):
    """Index embedding compatible with both legacy and current SavedModels.

    The legacy EUEN layer was constructed with ``dense_fea_dim`` and
    ``embedding_dim``, while ``Embedding.get_config()`` persisted those values
    as ``input_dim`` and ``output_dim``.  Accept both names so models saved by
    the old code can still be reconstructed.  Legacy configs also omitted
    ``sparse_fea_dim``; in that case it is recovered from the build input
    shape.
    """

    def __init__(self,
                 dense_fea_dim=None,
                 embedding_dim=None,
                 sparse_fea_dim=None,
                 embeddings_initializer="uniform", # 均匀分布初始化
                 embeddings_regularizer=None,
                 activity_regularizer=None,
                 embeddings_constraint=None, 
                 mask_zero=False, # 为什么不mask padding的0占位？
                 input_length=None,
                 **kwargs):

        legacy_input_dim = kwargs.pop("input_dim", None)
        legacy_output_dim = kwargs.pop("output_dim", None)
        if dense_fea_dim is None:
            dense_fea_dim = legacy_input_dim
        if embedding_dim is None:
            embedding_dim = legacy_output_dim
        if dense_fea_dim is None or embedding_dim is None:
            raise ValueError(
                "IndexEmbedding 缺少 dense/input dimension 或 "
                "embedding/output dimension"
            )

        super(IndexEmbedding, self).__init__(
            input_dim=dense_fea_dim,
            output_dim=embedding_dim,
            embeddings_initializer=embeddings_initializer,
            embeddings_regularizer=embeddings_regularizer,
            activity_regularizer=activity_regularizer,
            embeddings_constraint=embeddings_constraint,
            mask_zero=mask_zero,
            input_length=input_length,
            **kwargs
        )
        self.sparse_fea_dim = (
            None if sparse_fea_dim is None else int(sparse_fea_dim)
        )
        self.out_dense_dim = (
            None
            if self.sparse_fea_dim is None
            else self.sparse_fea_dim * int(embedding_dim)
        )

    def build(self, input_shape=None):
        if self.sparse_fea_dim is None:
            if input_shape is None or input_shape[-1] is None:
                raise ValueError(
                    "旧模型配置缺少 sparse_fea_dim，且无法从输入形状恢复"
                )
            self.sparse_fea_dim = int(input_shape[-1])
            self.out_dense_dim = self.sparse_fea_dim * int(self.output_dim)
        name = "index_embedding_{}_{}".format(self.input_dim, self.output_dim)
        self.embeddings = self.add_weight(
            shape=(self.input_dim, self.output_dim),
            initializer=self.embeddings_initializer,
            regularizer=self.embeddings_regularizer,
            constraint=self.embeddings_constraint,
            experimental_autocast=False,
            name=name
        )
        self.built = True

    def call(self, feature, **kwargs):
        _embedding = tf.nn.embedding_lookup(self.embeddings, feature)
        embedding = tf.reshape(_embedding, [-1, self.out_dense_dim])
        return embedding

    def get_config(self):
        config = super(IndexEmbedding, self).get_config()
        # 避免 input_dim/output_dim 与自定义参数同时传入构造函数。
        config.pop("input_dim", None)
        config.pop("output_dim", None)
        config.update({
            "dense_fea_dim": int(self.input_dim),
            "embedding_dim": int(self.output_dim),
            "sparse_fea_dim": self.sparse_fea_dim,
        })
        return config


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


def simple_gap_delta_cvr(
    df,
    prob_col,
    label_col,
    treatment_id=1,
    control_id=0,
):
    """按预测 uplift 做十分位分桶，并比较指定 treatment 与 control。

    原 EUEN 函数把 treatment 固定写成 1。这里保留原诊断口径，但让
    treatment 2/3/4 分别与 control 0 比较，避免其它组误用 treatment 1。
    """
    pair_df = df[df['real_treatment'].isin([treatment_id, control_id])].copy()
    bucket_col = '{}_freq_bucket'.format(prob_col)
    pair_df[bucket_col] = pd.qcut(
        pair_df[prob_col], q=10, labels=False, duplicates='drop'
    )
    bucket_ids = sorted(pair_df[bucket_col].dropna().unique())
    stats = {}
    for rank, bucket_id in enumerate(bucket_ids):
        group_df = pair_df[pair_df[bucket_col] == bucket_id]
        treatment_df = group_df[group_df['real_treatment'] == treatment_id]
        control_df = group_df[group_df['real_treatment'] == control_id]
        count_888 = treatment_df.shape[0]
        count_555 = control_df.shape[0]
        sum_label_888 = treatment_df[label_col].sum()
        sum_label_555 = control_df[label_col].sum()
        ingroup_cnt = len(group_df)
        cvt = group_df[label_col].sum()
        tCVR = group_df[label_col].mean()
        mean_label_888 = sum_label_888 / count_888 if count_888 > 0 else 0
        mean_label_555 = sum_label_555 / count_555 if count_555 > 0 else 0
        mean_true_label_diff = mean_label_888 - mean_label_555

        stats[rank] = {
            bucket_col: len(bucket_ids) - rank,
            'treatment_id': treatment_id,
            'control_id': control_id,
            'count_888': count_888,
            'count_555': count_555,
            'sum_label_888': sum_label_888,
            'sum_label_555': sum_label_555,
            'ingroup_cnt': ingroup_cnt,
            'cvt': cvt,
            'tCVR': tCVR,
            'mean_label_888': mean_label_888,
            'mean_label_555': mean_label_555,
            'mean_true_label_diff': mean_true_label_diff,
            prob_col: group_df[prob_col].mean()
        }
    stats_df = pd.DataFrame.from_dict(stats, orient='index').reset_index(drop=True)
    return stats_df


def evaluate_original_euen_diagnostics(df, args):
    """计算 test PCOC 与 Cal-N，不输出十分位分桶。"""
    evaluator = PCOCEvaluator()
    treatment_control_pairs = [
        (1, 0, 'predict_delta_cvr_1'),
        (2, 0, 'predict_delta_cvr_2'),
        (3, 0, 'predict_delta_cvr_3'),
        (4, 0, 'predict_delta_cvr_4'),
    ]
    summary = []

    print('\n' + '=' * 70)
    print('[test original EUEN diagnostics] PCOC / Cal-N')
    print('=' * 70)
    for treatment_id, control_id, pred_col in treatment_control_pairs:
        subset = df[
            df['real_treatment'].isin([treatment_id, control_id])
        ].copy()
        if subset.empty:
            print(f'[WARNING] treatment={treatment_id} 与 control 无可用样本，跳过')
            continue

        pcoc_stats = None
        cal_n = None
        try:
            pcoc_stats = evaluator.calculate_pcoc(
                pdf=subset,
                pred_col=pred_col,
                label_col='label',
                group_col='real_treatment',
                treatment_group=treatment_id,
                control_group=control_id,
            )
        except Exception as exc:
            print(f'[WARNING] treatment={treatment_id} PCOC 计算失败: {exc}')

        try:
            cal_n, _ = evaluator.calculate_cal_n(
                pdf=subset.copy(),
                pred_col=pred_col,
                label_col='label',
                group_col='real_treatment',
                treatment_group=treatment_id,
                control_group=control_id,
                n_bins=10,
            )
        except Exception as exc:
            print(f'[WARNING] treatment={treatment_id} Cal-N 计算失败: {exc}')

        summary.append({
            'treatment': treatment_id,
            'control': control_id,
            'pred_col': pred_col,
            'pcoc': None if pcoc_stats is None else pcoc_stats['pcoc'],
            'predicted_uplift': (
                None if pcoc_stats is None else pcoc_stats['predicted_uplift']
            ),
            'actual_uplift': (
                None if pcoc_stats is None else pcoc_stats['actual_uplift']
            ),
            'cal_n': cal_n,
        })

    print(
        '[test original EUEN diagnostics summary]',
        json.dumps(summary, ensure_ascii=False, default=float),
    )
    print('=' * 70 + '\n')
    return summary

# uplift-curve
def draw_auuc(path, prediction_pdf, treatments, ite_names, label_col='pv_label', 
              real_treatment='real_treatment', control_group_name='control_group', show_curve=True, verbose=True):
    metric_results = []
    
    for i, (treatment, ite_name, control_group) in enumerate(zip(treatments, ite_names, control_group_name)):
        subset = prediction_pdf[prediction_pdf[real_treatment].isin([treatment, control_group])]
        subset['exp_group'] = subset[real_treatment].apply(lambda x: 1 if x != control_group else 0)
        subset['label'] = subset[label_col]
    
    # 按照ite_name(ite_rank)排序，计算累计uplift:
    # topK 人群真实 uplift = topK 中 treatment 组平均 finish_cnt_7d - topK 中 control 组平均 finish_cnt_7d
        lift = get_cumlift(subset[['exp_group', 'label', ite_name]],
                                   outcome_col='label', treatment_col='exp_group', random_seed=4)
        gain = lift.mul(lift.index.values, axis=0)
        gain = gain.div(np.abs(gain.iloc[-1, :]), axis=1)
        if show_curve:
            real_path = "{base}_{num}.png".format(base=path, num=i)
            gain.plot()
            plt.savefig(real_path)
        res = gain.sum() / gain.shape[0]
        metric_results.append(res)
    
    return metric_results

import math

class InversePairsCalc:
    def InversePairs(self, data):
        if not data: return 0
        if len(data) == 1: return 0
        
        def merge(tuple_fir, tuple_sec):
            array_before = tuple_fir[0]
            cnt_before = tuple_fir[1]
            array_after = tuple_sec[0]
            cnt_after = tuple_sec[1]
            cnt = cnt_before + cnt_after
            flag = len(array_after) - 1
            array_merge = []
            for i in range(len(array_before) - 1, -1, -1):
                while flag >= 0 and array_before[i] < array_after[flag]:
                    array_merge.append(array_after[flag])
                    flag -= 1
                if flag == -1:
                    break
                else:
                    array_merge.append(array_before[i])
                    cnt += (flag + 1)
            
            if flag == -1:
                for j in range(i, -1, -1):
                    array_merge.append(array_before[j])
            else:
                for j in range(flag, -1, -1):
                    array_merge.append(array_after[j])
            return array_merge[::-1], cnt
        
        def mergesort(array):
            if len(array) == 1:
                return (array, 0)
            cut = math.floor(len(array) / 2)
            tuple_fir = mergesort(array[:cut])
            tuple_sec = mergesort(array[cut:])
            return merge(tuple_fir, tuple_sec)
        return mergesort(data)[1]

def xauc_score(y_labels, y_scores, verbose_name=None):
    if hasattr(y_labels, 'values'):
        y_labels = y_labels.values
    if hasattr(y_scores, 'values'):
        y_scores = y_scores.values
    
    y_labels = np.array(y_labels).reshape(-1)
    y_scores = np.array(y_scores).reshape(-1)
    n = len(y_labels)
    if n <= 1: return 0.0
    
    label_preds = list(zip(y_labels, y_scores))
    sorted_label_preds = sorted(label_preds, key=lambda lc: lc[1], reverse=True)
    labels_sort = [ele[0] for ele in sorted_label_preds]
    
    S = InversePairsCalc()
    total_positive = S.InversePairs(labels_sort)
    pairs_cnt = n * (n - 1) / 2
    return total_positive / pairs_cnt if pairs_cnt > 0 else 0.0

def load_from_tfr(train_type, args):
    shuffle_seed = getattr(args, 'shuffle_seed', None)
    parse_mode = getattr(args, 'parse_mode', 'batch_then_map')
    
    if train_type == "train":
        reader = LiteFeTFRecords(
            hdfs_pattern=args.train_tfr_path, start_dt=args.train_start_dt, end_dt=args.train_end_dt, # tfrecord文件的路径，起止时间，token,label_size
            token_size=args.token_size, label_size=args.label_size, parse_mode=parse_mode
        )
        dataset = reader.get_dataset(epoch=1, batch_size=args.BATCH_SIZE, parallel=args.parallel, 
                                     shuffle_size=args.shuffle_size, shuffle_seed=shuffle_seed, 
                                     token_dtype=str, drop_remainder=False, return_token=True)
    elif train_type == "train_eval":
        reader = LiteFeTFRecords(
            hdfs_pattern=args.train_tfr_path, start_dt=args.train_start_dt, end_dt=args.train_end_dt,
            token_size=args.token_size, label_size=args.label_size, parse_mode=parse_mode
        )
        dataset = reader.get_dataset(epoch=1, batch_size=args.BATCH_SIZE, parallel=args.parallel,
                                     shuffle_size=0, shuffle_seed=None,
                                     token_dtype=str, drop_remainder=False, return_token=True)
    elif train_type == "test":
        reader = LiteFeTFRecords(
            hdfs_pattern=args.test_tfr_path, start_dt=args.test_dt, end_dt=args.test_dt, 
            token_size=args.token_size, label_size=args.label_size, parse_mode=parse_mode
        )
        dataset = reader.get_dataset(epoch=1, batch_size=args.BATCH_SIZE, parallel=args.parallel, 
                                     token_dtype=str, drop_remainder=False, return_token=True)
    else:
        reader = LiteFeTFRecords(
            hdfs_pattern=args.valid_tfr_path, start_dt=args.test_dt, end_dt=args.test_dt, 
            token_size=args.token_size, label_size=args.label_size, parse_mode=parse_mode
        )
        dataset = reader.get_dataset(epoch=1, batch_size=args.BATCH_SIZE, parallel=args.parallel, 
                                     token_dtype=str, drop_remainder=False, return_token=True)

    if args.debug_mode:
        dataset = dataset.take(args.debug_batches)
        print(f"[DEBUG MODE] {train_type} dataset limited to {args.debug_batches} batches")
    return dataset


class EUEN(tf.keras.Model):
    def __init__(self, args):
        super(EUEN, self).__init__()
        # V2: 4个Treatment (1, 2, 3, 4)
        self.treats_num = args.treats_num 
        self.kernel_initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.05, seed=None) #
        self.bias_initializer = tf.keras.initializers.Constant(value=0)
        self.kernel_regularizer = tf.keras.regularizers.l2(args.l2_reg)

        # DENSE_FEA_SIZE：全局特征 ID 数量，也就是 embedding 表行数
        # EMBEDDING_SIZE：每个特征 ID 映射成多少维向量
        # PADDING_SIZE：每条样本固定有多少个特征槽位
        self.embedding_layer = IndexEmbedding(dense_fea_dim=args.DENSE_FEA_SIZE, embedding_dim=args.EMBEDDING_SIZE, sparse_fea_dim=args.PADDING_SIZE)
        
        self.activation = [args.act_type, args.act_type, args.act_type]
        # shared_bottomt通过三层MLP输出为emb
        self.share_bottom = [tf.keras.layers.Dense(units=unit, activation=act, kernel_initializer=self.kernel_initializer, 
                             bias_initializer=self.bias_initializer, kernel_regularizer=self.kernel_regularizer)
                             for unit, act in zip([args.emb_dim, args.emb_dim // 2, args.emb_dim // 4], self.activation)]

        self.c_head = [tf.keras.layers.Dense(units=hc_dim, activation=act, kernel_initializer=self.kernel_initializer, 
                       bias_initializer=self.bias_initializer, kernel_regularizer=self.kernel_regularizer)
                       for hc_dim, act in zip([args.hc_dim, args.hc_dim//2, args.hc_dim//4, 1], self.activation + [None])]

        # 生成 4 个 U-Head 和 4 个 Cost-Head
        self.u_head = [[tf.keras.layers.Dense(units=hu_dim, activation=act, kernel_initializer=self.kernel_initializer, 
                        bias_initializer=self.bias_initializer, kernel_regularizer=self.kernel_regularizer)
                        for hu_dim, act in zip([args.hu_dim, args.hu_dim//2, args.hu_dim//4, 1], self.activation + [None])] 
                       for _ in range(self.treats_num)]

        self.cost_head = [[tf.keras.layers.Dense(units=hu_dim, activation=act, kernel_initializer=self.kernel_initializer, 
                           bias_initializer=self.bias_initializer, kernel_regularizer=self.kernel_regularizer)
                           for hu_dim, act in zip([args.hu_dim, args.hu_dim//2, args.hu_dim//4, 1], self.activation + [None])] 
                          for _ in range(self.treats_num)]

    def call(self, inputs):
        input_index = tf.cast(inputs[:, 0::2], tf.int64) - 1 #取出所有特征索引 index. :样本batch维度，取出所有样本，0从下标0开始取,::2步长为2， 取 0、2、4、6…… 偶数下标）
        input_value = tf.cast(inputs[:, 1::2], tf.float32) #1::2：从下标 1 开始，步长 2，取 1、3、5、7…… 奇数下标
        inputs = self.embedding_layer(input_index[:, :])

        inputs = reduce(lambda x, layer: layer(x), self.share_bottom, inputs)

        c_head = reduce(lambda x, c_task: c_task(x), self.c_head, inputs)
        u_head = [reduce(lambda x, u_task: u_task(x), self.u_head[i], inputs) for i in range(self.treats_num)]
        cost_head = [reduce(lambda x, cost: cost(x), self.cost_head[i], inputs) for i in range(self.treats_num)]

        c_head_logit_fix = tf.stop_gradient(c_head)
        
        # 返回 Control, Fix-Logit, 及 1,2,3,4 的 uplift 和 cost
        return c_head, c_head_logit_fix, u_head[0], u_head[1], u_head[2], u_head[3], cost_head[0], cost_head[1], cost_head[2], cost_head[3]

# 训练模型，预测结果，计算AUUC指标
def predict_or_train_data_auuc(args, model, test_dataset, test='test', train=False,
                               valid_distribution=False, epoch_num=None, collect_predictions=True):
    # 为 V2 准备的数据列表 (Treatment: 1, 2, 3, 4)
    uplift_scores_list_1 = []
    uplift_scores_list_2 = []
    uplift_scores_list_3 = []
    uplift_scores_list_4 = []
    scores_cost_7d_1_list = []
    scores_cost_7d_2_list = []
    scores_cost_7d_3_list = []
    scores_cost_7d_4_list = []
    label_cost_7d_list = []
    label_list = [] #7天完单量
    real_treatment_list = []
    batch_count = 0
    loss_values = []
    collect_predictions = collect_predictions or (not train)
    
    mode_str = 'train' if train else test
    epoch_str = f"Epoch {epoch_num}" if epoch_num is not None else ""
    log_interval = getattr(args, 'log_interval', 100)
    debug_token_check = getattr(args, 'debug_token_check', False)
    epoch_start_time = time.time()
    
    TREAT_INDEX = -3
    COST_INDEX = -4

    for x, y, t in test_dataset:
        inputs = x
        

        try:
            is_treat_tensor = t[:, TREAT_INDEX]
            is_treat = tf.strings.to_number(is_treat_tensor, tf.float32)
            
            cost_tensor = t[:, COST_INDEX]
            label_cost_7d = tf.strings.to_number(cost_tensor, tf.float32)

            if debug_token_check and batch_count == 0:
                raw_token = [s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in t[0].numpy()]
                print("First token sample:")
                for idx, val in enumerate(raw_token):
                    print(f"   -> 索引 {idx} 的值是: {val}")
                print("unique treat:", np.unique(is_treat.numpy()))
                print("unique cost:", np.unique(label_cost_7d.numpy()))
        except Exception as e:
            print("\n" + "="*80)
            print("智能拦截：数据索引 (Index) 发生错位！")
            print("代码正试图把文本(例如日期或名称)转换成数字，说明cost_7d 或 treatment 字段不在代码预设的位置。")
            try:
                raw_token = [s.decode('utf-8') if isinstance(s, bytes) else str(s) for s in t[0].numpy()]
                for idx, val in enumerate(raw_token):
                    print(f"   -> 索引 {idx} 的值是:  {val}")
            except:
                pass
            print("\n【解决办法 - 仅需2步】：")
            print(f"1. 从上方打印的数据中，找到代表 '0/1/2/3/4' (treatment) 的索引数字。")
            print(f"2. 找到代表 '花费/cost' (如 0.0, 1.5) 的索引数字。")
            print(f"3. 返回代码大概第 500 行，把 TREAT_INDEX 和 COST_INDEX 的值改成你找到的真实数字，然后重新运行即可一通到底！")
            print("="*80 + "\n")
            sys.exit(1) # 拦截并安全退出
        # =========================================================

        label = tf.squeeze(y)
        label_cost_7d = tf.squeeze(label_cost_7d)

        if train:
            with tf.GradientTape() as tape:
                uc, c_logit_fix, u_tau_1, u_tau_2, u_tau_3, u_tau_4, cost_1, cost_2, cost_3, cost_4 = model(inputs)
                
                # 在 v2 中，以 treatment 1 作为 base 计算增量学习的残差
                t_logit_1_fix = tf.stop_gradient(u_tau_1) #为了不让其他treatement更新control组和t1组的参数
                is_treat = tf.reshape(is_treat, [-1, 1])
                label = tf.reshape(label, [-1, 1])
                label_cost_7d = tf.reshape(label_cost_7d, [-1, 1])
                
                # 只保留 [0, 1, 2, 3, 4] 五个组
                is_list = [tf.cast((is_treat == treat), tf.float32) for treat in [0, 1, 2, 3, 4]]

                # ut_1 为基底增量，ut_2、ut_3和ut_4 学习基于 1 的残差
                ut_1 = (c_logit_fix + u_tau_1)
                ut = [(c_logit_fix + t_logit_1_fix + tau) for tau in [u_tau_2, u_tau_3, u_tau_4]]
                
                loss1 = tf.reduce_mean(tf.square(is_list[0] * uc + is_list[1] * ut_1 + is_list[2] * ut[0] + is_list[3] * ut[1] + is_list[4] * ut[2] - label)
                                       + tf.square(is_list[1] * cost_1 + is_list[2] * cost_2 + is_list[3] * cost_3 + is_list[4] * cost_4 - label_cost_7d))
                
                total_loss = loss1
            
            gradients = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            loss_values.append(float(loss1.numpy()))
        else:
            _, _, u_tau_1, u_tau_2, u_tau_3, u_tau_4, cost_1, cost_2, cost_3, cost_4 = model(inputs)

        # 还原：真正的 delta cvr
        delta_cvr_1 = u_tau_1
        delta_cvr_2 = u_tau_2 + u_tau_1
        delta_cvr_3 = u_tau_3 + u_tau_1
        delta_cvr_4 = u_tau_4 + u_tau_1

        if collect_predictions:
            lists = [uplift_scores_list_1, uplift_scores_list_2, uplift_scores_list_3, uplift_scores_list_4,
                     scores_cost_7d_1_list, scores_cost_7d_2_list, scores_cost_7d_3_list, scores_cost_7d_4_list,
                     label_cost_7d_list, label_list, real_treatment_list]
            outs = [delta_cvr_1, delta_cvr_2, delta_cvr_3, delta_cvr_4, cost_1, cost_2, cost_3, cost_4,
                    label_cost_7d, label, is_treat]
            for list_name, value_name in zip(lists, outs):
                list_name.append(value_name.numpy())
        
        batch_count += 1
        
        if batch_count % log_interval == 0:
            elapsed = time.time() - epoch_start_time
            samples_processed = batch_count * args.BATCH_SIZE
            throughput = samples_processed / elapsed if elapsed > 0 else 0
            if train:
                print(f'[{epoch_str} {mode_str}] Batch {batch_count}: {samples_processed} samples, {throughput:.0f} samples/sec | loss={loss1.numpy():.6f}')
            else:
                print(f'[{epoch_str} {mode_str}] Batch {batch_count}: {samples_processed} samples, {throughput:.0f} samples/sec')
    
    total_epoch_time = time.time() - epoch_start_time
    throughput = batch_count * args.BATCH_SIZE / total_epoch_time if total_epoch_time > 0 else 0
    
    print(f'\n{"="*70}')
    print(f'[{epoch_str} {mode_str}] Epoch Summary')
    print(f'{"="*70}')
    print(f'Total batches: {batch_count}, Total time: {total_epoch_time:.2f}s')
    print(f'Throughput: {throughput:.0f} samples/sec')
    print(f'{"="*70}\n')
    
    mean_loss = float(np.mean(loss_values)) if loss_values else 0.0
    if train:
        print(f'loss1_mean: {mean_loss}')

    if train and not collect_predictions:
        return None, 0.0, mean_loss

    out_lists = [uplift_scores_list_1, uplift_scores_list_2, uplift_scores_list_3, uplift_scores_list_4,
                 scores_cost_7d_1_list, scores_cost_7d_2_list, scores_cost_7d_3_list, scores_cost_7d_4_list, 
                 label_cost_7d_list, label_list, real_treatment_list]
    print([len(lst) for lst in out_lists])
    output_col = [np.concatenate(list_name, axis=0) for list_name in out_lists]

    data = {
        'predict_delta_cvr_1': output_col[0].flatten(),
        'predict_delta_cvr_2': output_col[1].flatten(),
        'predict_delta_cvr_3': output_col[2].flatten(),
        'predict_delta_cvr_4': output_col[3].flatten(),
        'predict_cost_7d_1':   output_col[4].flatten(),
        'predict_cost_7d_2':   output_col[5].flatten(),
        'predict_cost_7d_3':   output_col[6].flatten(),
        'predict_cost_7d_4':   output_col[7].flatten(),
        'label_cost_7d':       output_col[8].flatten(),
        'label':               output_col[9].flatten(),
        'real_treatment':      output_col[-1].flatten()
    }
    df = pd.DataFrame(data)

    if not valid_distribution:
        ite_columns = ['predict_delta_cvr_1', 'predict_delta_cvr_2', 'predict_delta_cvr_3', 'predict_delta_cvr_4']
        print(f'\n{"="*70}\n[{epoch_str} {mode_str}] 指标评估\n{"="*70}')
        
        print(f'\n[AUUC 计算]')
        auuc = draw_auuc('', df,
            treatments=[1, 2, 3, 4],
            ite_names=ite_columns,
            label_col='label',
            real_treatment='real_treatment',
            control_group_name=[0, 0, 0, 0],
            show_curve=0,
            verbose=True
        )

        print(f'\n[AUUC 结果]')
        auuc_values = []
        for i, item in enumerate(auuc):
            key = ite_columns[i]
            auuc_value = item[key]
            auuc_values.append(auuc_value)
            print(f'auuc_{test}_{key}: {auuc_value}')
        mean_auuc = sum(auuc_values) / len(auuc_values) if auuc_values else 0
        print(f'mean_auuc_{test}: {mean_auuc}')

        skip_auc = getattr(args, 'skip_auc', False)
        if not skip_auc:
            print(f'\n[AUC 计算 (Cost)] - 使用 xAUC (归并排序, O(n log n))')
            auc = []
            cost_columns = ['predict_cost_7d_1', 'predict_cost_7d_2', 'predict_cost_7d_3', 'predict_cost_7d_4']
            for i, predict_cost in zip([1, 2, 3, 4], cost_columns):
                treat_i = df[df['real_treatment'] == i]
                auc_i = xauc_score(treat_i['label_cost_7d'], treat_i[predict_cost])
                auc.append(auc_i)
                print(f'  auc_{test}_{predict_cost}: {auc_i}')
        else:
            print(f'\n[AUC 计算] 已跳过 (--skip_auc)')
        
        print(f'[{get_beijing_time_str()}] [{epoch_str} {mode_str}] 指标评估完成')
        print(f'{"="*70}\n')

    if train:
        return df, mean_auuc, loss1
    if valid_distribution:
        return df
    if not valid_distribution and not train:
        return df, mean_auuc


def get_cumlift(
    df, outcome_col="y", treatment_col="w", treatment_effect_col="tau", random_seed=42
):
    """Get average uplifts of model estimates in cumulative population.

    If the true treatment effect is provided (e.g. in synthetic data), it's calculated
    as the mean of the true treatment effect in each of cumulative population.
    Otherwise, it's calculated as the difference between the mean outcomes of the
    treatment and control groups in each of cumulative population.

    For details, see Section 4.1 of Gutierrez and G{\'e}rardy (2016), `Causal Inference
    and Uplift Modeling: A review of the literature`.

    For the former, `treatment_effect_col` should be provided. For the latter, both
    `outcome_col` and `treatment_col` should be provided.

    Args:
        df (pandas.DataFrame): a data frame with model estimates and actual data as columns
        outcome_col (str, optional): the column name for the actual outcome
        treatment_col (str, optional): the column name for the treatment indicator (0 or 1)
        treatment_effect_col (str, optional): the column name for the true treatment effect
        random_seed (int, optional): random seed for numpy.random.rand()

    Returns:
        (pandas.DataFrame): average uplifts of model estimates in cumulative population
    """
    assert (
        (outcome_col in df.columns and df[outcome_col].notnull().all())
        and (treatment_col in df.columns and df[treatment_col].notnull().all())
        or (
            treatment_effect_col in df.columns
            and df[treatment_effect_col].notnull().all()
        )
    )

    df = df.copy()
    np.random.seed(random_seed)
    random_cols = []
    for i in range(10):
        random_col = "__random_{}__".format(i)
        df[random_col] = np.random.rand(df.shape[0])
        random_cols.append(random_col)

    model_names = [
        x
        for x in df.columns
        if x not in [outcome_col, treatment_col, treatment_effect_col]
    ]

    lift = []
    for i, col in enumerate(model_names):
        sorted_df = df.sort_values(col, ascending=False).reset_index(drop=True)
        sorted_df.index = sorted_df.index + 1

        if treatment_effect_col in sorted_df.columns:
            # When treatment_effect_col is given, use it to calculate the average treatment effects
            # of cumulative population.
            lift.append(sorted_df[treatment_effect_col].cumsum() / sorted_df.index)
        else:
            # When treatment_effect_col is not given, use outcome_col and treatment_col
            # to calculate the average treatment_effects of cumulative population.
            sorted_df["cumsum_tr"] = sorted_df[treatment_col].cumsum()
            sorted_df["cumsum_ct"] = sorted_df.index.values - sorted_df["cumsum_tr"]
            sorted_df["cumsum_y_tr"] = (
                sorted_df[outcome_col] * sorted_df[treatment_col]
            ).cumsum()
            sorted_df["cumsum_y_ct"] = (
                sorted_df[outcome_col] * (1 - sorted_df[treatment_col])
            ).cumsum()

            lift.append(
                sorted_df["cumsum_y_tr"] / sorted_df["cumsum_tr"]
                - sorted_df["cumsum_y_ct"] / sorted_df["cumsum_ct"]
            )

    lift = pd.concat(lift, join="inner", axis=1)
    lift.loc[0] = np.zeros((lift.shape[1],))
    lift = lift.sort_index().interpolate()

    lift.columns = model_names
    lift[RANDOM_COL] = lift[random_cols].mean(axis=1)
    lift.drop(random_cols, axis=1, inplace=True)

    return lift
TREAT_INDEX = -3
COST_INDEX = -4
RANDOM_COL = "Random"


def parse_float_list(raw_value, expected_len=None, name="values"):
    values = [float(item.strip()) for item in raw_value.split(",") if item.strip()]
    if expected_len is not None and len(values) != expected_len:
        raise ValueError(f"{name} 必须包含 {expected_len} 个数，当前为 {len(values)} 个")
    return values


def parse_float_grid(raw_value, name="grid"):
    """支持逗号列表，或 start:end:step（包含 end）的浮点网格。"""
    raw_value = raw_value.strip()
    if ":" not in raw_value:
        return parse_float_list(raw_value, name=name)
    parts = [item.strip() for item in raw_value.split(":")]
    if len(parts) != 3:
        raise ValueError(f"{name} 范围格式应为 start:end:step")
    start, end, step = map(float, parts)
    if step <= 0 or end < start:
        raise ValueError(f"{name} 要求 step>0 且 end>=start")
    count = int(round((end - start) / step))
    values = [round(start + index * step, 10) for index in range(count + 1)]
    if not values or abs(values[-1] - end) > 1e-8:
        raise ValueError(f"{name} 的 end 必须能由 start + n*step 到达")
    return values


def parse_c_lambda_pairs(raw_value, name="train_c_lambda_pairs"):
    """解析 C:lambda,C:lambda；训练时对全部组合的 decision loss 取平均。"""
    pairs = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        parts = [part.strip() for part in item.split(":")]
        if len(parts) != 2:
            raise ValueError(f"{name} 格式应为 C:lambda,C:lambda")
        target_cac, lambda_value = map(float, parts)
        if target_cac <= 0 or lambda_value < 0:
            raise ValueError(f"{name} 要求 C>0 且 lambda>=0，当前为 {item}")
        pair = (target_cac, lambda_value)
        if pair not in pairs:
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"{name} 不能为空")
    return pairs


def parse_int_list(raw_value, name="values"):
    values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{name} 不能为空")
    return values


def validate_dfcl_args(args):
    if args.eval_only and args.skip_eval:
        raise ValueError("--eval_only 与 --skip_eval 不能同时使用")
    args.propensity_values = parse_float_list(
        args.propensities, expected_len=5, name="propensities"
    )
    propensity_sum = sum(args.propensity_values)
    if any(value <= 0.0 for value in args.propensity_values):
        raise ValueError("所有 propensity 都必须大于 0")
    if abs(propensity_sum - 1.0) > 1e-3:
        raise ValueError(f"propensity 之和应接近 1，当前为 {propensity_sum:.6f}")

    args.decision_action_id_values = parse_int_list(
        args.decision_action_ids, name="decision_action_ids"
    )
    invalid_actions = sorted(set(args.decision_action_id_values) - set(range(5)))
    if invalid_actions:
        raise ValueError(f"decision_action_ids 存在非法动作: {invalid_actions}")
    if 0 not in args.decision_action_id_values:
        raise ValueError("decision_action_ids 必须包含 control 动作 0")

    args.lambda_search_values = parse_float_list(
        args.lambda_search_grid, name="lambda_search_grid"
    )
    args.c_search_values = parse_float_grid(
        args.c_search_grid, name="c_search_grid"
    )
    args.train_c_lambda_pair_values = parse_c_lambda_pairs(
        args.train_c_lambda_pairs, name="train_c_lambda_pairs"
    )
    if args.lambda_upper_bound <= 0:
        raise ValueError("lambda_upper_bound 必须大于 0")
    if any(value <= 0 for value in args.c_search_values):
        raise ValueError("c_search_grid 中的 C 必须大于 0")
    if args.decision_loss_weight < 0:
        raise ValueError("decision_loss_weight 不能小于 0")
    if args.dfcl_variant == "mer" and args.dfcl_temperature <= 0:
        raise ValueError("MER 的 dfcl_temperature 必须大于 0")
    if args.decision_ramp_epochs < 0 or args.decision_warmup_epochs < 0:
        raise ValueError("warmup/ramp epoch 不能小于 0")
    return args


def effective_temperature(args):
    # PL 对应普通 softmax；MER 显式使用最大熵温度。
    return args.dfcl_temperature if args.dfcl_variant == "mer" else 1.0


def effective_decision_weight(args, epoch_num):
    """先只拟合预测任务，再逐步打开决策损失，降低训练初期策略抖动。"""
    if args.dfcl_variant == "none" or epoch_num <= args.decision_warmup_epochs:
        return 0.0
    if args.decision_ramp_epochs == 0:
        return args.decision_loss_weight
    ramp_step = epoch_num - args.decision_warmup_epochs
    ramp_ratio = min(1.0, ramp_step / float(args.decision_ramp_epochs))
    return args.decision_loss_weight * ramp_ratio


def build_prediction_tensors(model_outputs):
    """把 EUEN 的残差式输出还原成五个动作的 outcome/uplift 与 cost 预测。"""
    (
        control_outcome,
        control_outcome_fixed,
        uplift_1,
        uplift_2_residual,
        uplift_3_residual,
        uplift_4_residual,
        cost_1,
        cost_2,
        cost_3,
        cost_4,
    ) = model_outputs

    # 与原 EUEN 的训练口径保持一致：treatment 2/3/4 在 prediction loss 中
    # 不反向更新 treatment 1 的 uplift head。
    uplift_1_fixed = tf.stop_gradient(uplift_1)
    factual_outcome_predictions = tf.concat(
        [
            control_outcome,
            control_outcome_fixed + uplift_1,
            control_outcome_fixed + uplift_1_fixed + uplift_2_residual,
            control_outcome_fixed + uplift_1_fixed + uplift_3_residual,
            control_outcome_fixed + uplift_1_fixed + uplift_4_residual,
        ],
        axis=1,
    )

    # 决策层只需要相对 control 的增量。数值上仍是 u1 + residual；
    # 不做 stop_gradient，让 decision loss 能训练所有 uplift heads。
    uplift_predictions = tf.concat(
        [
            tf.zeros_like(uplift_1),
            uplift_1,
            uplift_1 + uplift_2_residual,
            uplift_1 + uplift_3_residual,
            uplift_1 + uplift_4_residual,
        ],
        axis=1,
    )
    cost_predictions = tf.concat(
        [tf.zeros_like(cost_1), cost_1, cost_2, cost_3, cost_4], axis=1
    )
    return factual_outcome_predictions, uplift_predictions, cost_predictions


def calculate_dfcl_losses(
    args,
    model_outputs,
    factual_treatment,
    factual_outcome,
    factual_cost,
    epoch_num,
):
    """计算 EUEN prediction loss、DFCL decision loss 和联合损失。"""
    outcome_predictions, uplift_predictions, cost_predictions = build_prediction_tensors(
        model_outputs
    )
    treatment_ids = tf.cast(tf.reshape(factual_treatment, [-1]), tf.int32)
    tf.debugging.assert_greater_equal(
        treatment_ids, 0, message="treatment 必须在 0~4 之间"
    )
    tf.debugging.assert_less_equal(
        treatment_ids, 4, message="treatment 必须在 0~4 之间"
    )
    batch_indices = tf.range(tf.shape(treatment_ids)[0], dtype=tf.int32)
    factual_indices = tf.stack([batch_indices, treatment_ids], axis=1)

    observed_outcome_prediction = tf.gather_nd(outcome_predictions, factual_indices)
    observed_cost_prediction = tf.gather_nd(cost_predictions, factual_indices)
    factual_outcome = tf.cast(tf.reshape(factual_outcome, [-1]), tf.float32)
    factual_cost = tf.cast(tf.reshape(factual_cost, [-1]), tf.float32)

    outcome_mse = tf.reduce_mean(tf.square(observed_outcome_prediction - factual_outcome))
    cost_mse = tf.reduce_mean(tf.square(observed_cost_prediction - factual_cost))
    prediction_loss = outcome_mse + cost_mse

    # 同一个模型同时学习多个 CAC 压力点。每一组 (C, lambda) 都产生一套
    # soft policy 与 IPW 策略价值，最后对各组 decision loss 取平均。
    pair_c = tf.constant(
        [pair[0] for pair in args.train_c_lambda_pair_values], dtype=tf.float32
    )[:, None, None]
    pair_lambda = tf.constant(
        [pair[1] for pair in args.train_c_lambda_pair_values], dtype=tf.float32
    )[:, None, None]
    uplift_by_pair = uplift_predictions[None, :, :]
    cost_by_pair = cost_predictions[None, :, :]
    score = (1.0 + pair_lambda * pair_c) * uplift_by_pair - pair_lambda * cost_by_pair

    allowed_mask = np.zeros(5, dtype=np.float32)
    allowed_mask[args.decision_action_id_values] = 1.0
    allowed_mask = tf.constant(allowed_mask.reshape(1, 1, -1), dtype=tf.float32)
    masked_score = score + (1.0 - allowed_mask) * tf.constant(-1e9, tf.float32)
    policy_probability = tf.nn.softmax(
        masked_score / effective_temperature(args), axis=2
    )
    factual_one_hot = tf.one_hot(treatment_ids, depth=5, dtype=tf.float32)
    observed_policy_probability = tf.reduce_sum(
        policy_probability * factual_one_hot[None, :, :], axis=2
    )

    propensity = tf.constant(args.propensity_values, dtype=tf.float32)
    observed_propensity = tf.gather(propensity, treatment_ids)
    importance_weight = observed_policy_probability / observed_propensity[None, :]

    # y/c 是历史随机实验中事实 treatment 下的成熟后验；每组 (C,lambda)
    # 使用与其策略分数完全相同的事实效用口径。
    pair_c_2d = pair_c[:, :, 0]
    pair_lambda_2d = pair_lambda[:, :, 0]
    factual_utility = (
        (1.0 + pair_lambda_2d * pair_c_2d) * factual_outcome[None, :]
        - pair_lambda_2d * factual_cost[None, :]
    )
    weighted_utility = importance_weight * factual_utility
    if args.decision_estimator == "snips":
        pair_policy_value = tf.reduce_sum(weighted_utility, axis=1) / (
            tf.reduce_sum(importance_weight, axis=1) + 1e-8
        )
    else:
        pair_policy_value = tf.reduce_mean(weighted_utility, axis=1)
    policy_value = tf.reduce_mean(pair_policy_value)
    decision_loss = -policy_value

    decision_weight = effective_decision_weight(args, epoch_num)
    weighted_decision_loss = decision_weight * decision_loss
    decision_to_prediction_ratio = tf.abs(weighted_decision_loss) / (
        tf.abs(prediction_loss) + 1e-8
    )
    total_loss = prediction_loss + weighted_decision_loss
    return {
        "total_loss": total_loss,
        "prediction_loss": prediction_loss,
        "outcome_mse": outcome_mse,
        "cost_mse": cost_mse,
        "decision_loss": decision_loss,
        "weighted_decision_loss": weighted_decision_loss,
        "decision_to_prediction_ratio": decision_to_prediction_ratio,
        "policy_value": policy_value,
        "min_pair_policy_value": tf.reduce_min(pair_policy_value),
        "max_pair_policy_value": tf.reduce_max(pair_policy_value),
        "decision_weight": tf.constant(decision_weight, tf.float32),
        "mean_importance_weight": tf.reduce_mean(importance_weight),
        "max_importance_weight": tf.reduce_max(importance_weight),
        "mean_policy_entropy": -tf.reduce_mean(
            tf.reduce_sum(
                policy_probability * tf.math.log(policy_probability + 1e-8), axis=2
            )
        ),
    }


def train_one_epoch(args, model, optimizer, train_dataset, epoch_num):
    metric_names = [
        "total_loss",
        "prediction_loss",
        "outcome_mse",
        "cost_mse",
        "decision_loss",
        "weighted_decision_loss",
        "decision_to_prediction_ratio",
        "policy_value",
        "min_pair_policy_value",
        "max_pair_policy_value",
        "decision_weight",
        "mean_importance_weight",
        "max_importance_weight",
        "mean_policy_entropy",
    ]
    metrics = {name: [] for name in metric_names}
    start_time = time.time()
    batch_count = 0

    for batch_count, (features, labels, tokens) in enumerate(train_dataset, start=1):
        treatment = tf.strings.to_number(tokens[:, TREAT_INDEX], tf.float32)
        factual_cost = tf.strings.to_number(tokens[:, COST_INDEX], tf.float32)

        with tf.GradientTape() as tape:
            outputs = model(features, training=True)
            loss_dict = calculate_dfcl_losses(
                args=args,
                model_outputs=outputs,
                factual_treatment=treatment,
                factual_outcome=tf.squeeze(labels),
                factual_cost=factual_cost,
                epoch_num=epoch_num,
            )

        gradients = tape.gradient(loss_dict["total_loss"], model.trainable_variables)
        gradient_pairs = [
            (gradient, variable)
            for gradient, variable in zip(gradients, model.trainable_variables)
            if gradient is not None
        ]
        if args.gradient_clip_norm > 0:
            clipped_gradients, _ = tf.clip_by_global_norm(
                [pair[0] for pair in gradient_pairs], args.gradient_clip_norm
            )
            gradient_pairs = list(
                zip(clipped_gradients, [pair[1] for pair in gradient_pairs])
            )
        optimizer.apply_gradients(gradient_pairs)

        for name in metric_names:
            metrics[name].append(float(loss_dict[name].numpy()))

        if batch_count % args.log_interval == 0:
            elapsed = time.time() - start_time
            throughput = batch_count * args.BATCH_SIZE / max(elapsed, 1e-8)
            print(
                f"[Epoch {epoch_num} train] batch={batch_count} "
                f"samples/sec={throughput:.0f} "
                f"total={metrics['total_loss'][-1]:.6f} "
                f"pred={metrics['prediction_loss'][-1]:.6f} "
                f"decision={metrics['decision_loss'][-1]:.6f} "
                f"weighted_decision={metrics['weighted_decision_loss'][-1]:.6f} "
                f"decision/pred={metrics['decision_to_prediction_ratio'][-1]:.4f} "
                f"beta={metrics['decision_weight'][-1]:.4f}"
            )

    if batch_count == 0:
        raise ValueError("训练集为空，无法执行 DFCL 训练")
    summary = {name: float(np.mean(values)) for name, values in metrics.items()}
    summary["batch_count"] = batch_count
    summary["elapsed_seconds"] = time.time() - start_time
    print("[DFCL train summary]", json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return summary


def numpy_softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def prediction_matrices(df):
    """从 EUEN 预测结果构造 control + 4 个 treatment 的 uplift/cost 矩阵。"""
    uplift = np.column_stack(
        [
            np.zeros(len(df)),
            df["predict_delta_cvr_1"].to_numpy(dtype=float),
            df["predict_delta_cvr_2"].to_numpy(dtype=float),
            df["predict_delta_cvr_3"].to_numpy(dtype=float),
            df["predict_delta_cvr_4"].to_numpy(dtype=float),
        ]
    )
    cost = np.column_stack(
        [
            np.zeros(len(df)),
            df["predict_cost_7d_1"].to_numpy(dtype=float),
            df["predict_cost_7d_2"].to_numpy(dtype=float),
            df["predict_cost_7d_3"].to_numpy(dtype=float),
            df["predict_cost_7d_4"].to_numpy(dtype=float),
        ]
    )
    return uplift, cost


def mask_disallowed_scores(score, args):
    disallowed_actions = sorted(set(range(5)) - set(args.decision_action_id_values))
    if disallowed_actions:
        score[:, disallowed_actions] = -1e30
    return score


def predicted_dual_metrics(df, args, target_cac, lambda_value):
    """只用模型预测计算在线运筹同口径的对偶目标与约束残差。"""
    uplift, cost = prediction_matrices(df)
    score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
    score = mask_disallowed_scores(score, args)
    action = np.argmax(score, axis=1)
    row_index = np.arange(len(df))
    selected_uplift = uplift[row_index, action]
    selected_cost = cost[row_index, action]
    total_uplift = float(np.sum(selected_uplift))
    total_cost = float(np.sum(selected_cost))
    residual = total_cost - target_cac * total_uplift
    return {
        "C": float(target_cac),
        "lambda": float(lambda_value),
        "alpha": float(lambda_value / (1.0 + lambda_value * target_cac)),
        "dual_objective": float(np.sum(np.max(score, axis=1))),
        "predicted_delta_outcome": total_uplift,
        "predicted_cost": total_cost,
        "predicted_incremental_cac": (
            total_cost / total_uplift if total_uplift > 1e-12 else float("inf")
        ),
        "constraint_residual": float(residual),
        "predicted_feasible": bool(total_uplift > 0 and residual <= 1e-8),
        "action_share": {
            str(action_id): float(np.mean(action == action_id)) for action_id in range(5)
        },
    }


def find_prediction_dual_lambda(df, args, target_cac):
    """复现在线运筹：固定 C，在预测值上最小化对偶函数求 lambda。"""
    uplift, cost = prediction_matrices(df)

    def objective(lambda_value):
        score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
        score = mask_disallowed_scores(score, args)
        return float(np.sum(np.max(score, axis=1)))

    result = minimize_scalar(
        objective,
        bounds=(0.0, args.lambda_upper_bound),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError(f"lambda 对偶求解失败: {result.message}")
    # bounded 通常不访问端点；显式比较 0、内部解和上界，同值时取较小 lambda。
    candidates = [0.0, float(result.x), float(args.lambda_upper_bound)]
    best_lambda = min(candidates, key=lambda value: (objective(value), value))
    return predicted_dual_metrics(df, args, target_cac, best_lambda)


def policy_metrics_from_predictions(
    df, args, lambda_value, target_cac, temperature=None
):
    """用完整 RCT 的后验事实结果做离线 IPW 策略评价。"""
    uplift, cost = prediction_matrices(df)
    score = (1.0 + lambda_value * target_cac) * uplift - lambda_value * cost
    score = mask_disallowed_scores(score, args)

    treatment = df["real_treatment"].to_numpy().astype(int)
    outcome = df["label"].to_numpy(dtype=float)
    factual_cost = df["label_cost_7d"].to_numpy(dtype=float)
    propensity = np.asarray(args.propensity_values, dtype=float)
    row_index = np.arange(len(df))

    hard_action = np.argmax(score, axis=1)
    hard_weight = (hard_action == treatment).astype(float) / propensity[treatment]

    if temperature is None:
        temperature = effective_temperature(args)
    policy_probability = numpy_softmax(score / temperature)
    soft_weight = policy_probability[row_index, treatment] / propensity[treatment]

    control_weight = (treatment == 0).astype(float) / propensity[0]
    control_outcome = float(np.mean(control_weight * outcome))
    control_cost = float(np.mean(control_weight * factual_cost))

    def summarize(weight, action_share):
        policy_outcome = float(np.mean(weight * outcome))
        policy_cost = float(np.mean(weight * factual_cost))
        delta_outcome = policy_outcome - control_outcome
        delta_cost = policy_cost - control_cost
        incremental_cac = (
            delta_cost / delta_outcome if delta_outcome > 1e-12 else float("inf")
        )
        incremental_utility = (
            (1.0 + lambda_value * target_cac) * delta_outcome
            - lambda_value * delta_cost
        )
        return {
            "outcome": policy_outcome,
            "cost": policy_cost,
            "delta_outcome": delta_outcome,
            "delta_cost": delta_cost,
            "incremental_cac": incremental_cac,
            "incremental_utility": incremental_utility,
            "mean_weight": float(np.mean(weight)),
            "effective_sample_size": float(
                np.square(np.sum(weight)) / max(np.sum(np.square(weight)), 1e-12)
            ),
            "action_share": action_share,
        }

    hard_share = {
        str(action): float(np.mean(hard_action == action)) for action in range(5)
    }
    soft_share = {
        str(action): float(np.mean(policy_probability[:, action])) for action in range(5)
    }
    return {
        "lambda": float(lambda_value),
        "target_cac": float(target_cac),
        "hard": summarize(hard_weight, hard_share),
        "soft": summarize(soft_weight, soft_share),
    }


def policy_metrics_for_training_pairs(df, args):
    """分别评价参与 DFCL 训练的每一组 (C, lambda)。"""
    return [
        policy_metrics_from_predictions(
            df,
            args,
            lambda_value=lambda_value,
            target_cac=target_cac,
        )
        for target_cac, lambda_value in args.train_c_lambda_pair_values
    ]


def calibrate_c_lambda(train_df, valid_df, args):
    """train 预测求 lambda，valid 后验回放；不自动改训练参数，也不使用 test。"""
    rows = []
    for target_cac in args.c_search_values:
        dual = find_prediction_dual_lambda(train_df, args, target_cac)
        valid_policy = policy_metrics_from_predictions(
            valid_df,
            args,
            dual["lambda"],
            target_cac=target_cac,
        )
        rows.append(
            {
                "C": float(target_cac),
                "lambda": dual["lambda"],
                "alpha": dual["alpha"],
                "train_predicted_incremental_cac": dual[
                    "predicted_incremental_cac"
                ],
                "train_constraint_residual": dual["constraint_residual"],
                "train_predicted_feasible": dual["predicted_feasible"],
                "train_action_share": dual["action_share"],
                "valid_hard_delta_outcome": valid_policy["hard"]["delta_outcome"],
                "valid_hard_delta_cost": valid_policy["hard"]["delta_cost"],
                "valid_hard_incremental_cac": valid_policy["hard"][
                    "incremental_cac"
                ],
                "valid_hard_incremental_utility": valid_policy["hard"][
                    "incremental_utility"
                ],
                "valid_hard_ess": valid_policy["hard"]["effective_sample_size"],
                "valid_hard_action_share": valid_policy["hard"]["action_share"],
            }
        )
    print(
        "[C/lambda calibration: train predictions -> valid posterior]",
        json.dumps(rows, ensure_ascii=False),
    )
    print(
        "[calibration notice] C 是业务约束，不由本函数自动选择；"
        "lambda 是每个固定 C 下的对偶解。test 未参与选参。"
    )
    return rows


def build_policy_curve_rows(train_df, eval_df, args, split_name, dual_rows=None):
    """对同一个best模型扫描C，并用指定RCT数据回放D1策略曲线。"""
    if dual_rows is None:
        dual_rows = [
            find_prediction_dual_lambda(train_df, args, target_cac)
            for target_cac in args.c_search_values
        ]
    rows = []
    for dual in dual_rows:
        target_cac = dual["C"]
        posterior = policy_metrics_from_predictions(
            eval_df,
            args,
            dual["lambda"],
            target_cac=target_cac,
        )["hard"]
        row = {
            "model": "D1_DFCL_PL" if args.dfcl_variant == "pl" else "D1_DFCL_MER",
            "split": split_name,
            "C": float(target_cac),
            "lambda": dual["lambda"],
            "alpha": dual["alpha"],
            "train_predicted_cac": dual["predicted_incremental_cac"],
            "train_constraint_residual": dual["constraint_residual"],
            "posterior_delta_outcome": posterior["delta_outcome"],
            "posterior_delta_cost": posterior["delta_cost"],
            "posterior_cac": posterior["incremental_cac"],
            "posterior_ess": posterior["effective_sample_size"],
            "action_share": posterior["action_share"],
        }
        rows.append(row)
        print("[policy curve row]", json.dumps(row, ensure_ascii=False, sort_keys=True))
    return rows


def plot_policy_curve(rows, args):
    """直接在训练脚本内保存D1 valid/test CAC-增量效果曲线。"""
    plot_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "plot_log", args.version
    )
    os.makedirs(plot_dir, exist_ok=True)
    output_path = os.path.join(plot_dir, "d1_cac_cvr_curve.png")
    figure, axis = plt.subplots(figsize=(8, 6))
    for split_name in ("valid", "test"):
        split_rows = [
            row
            for row in rows
            if row["split"] == split_name
            and math.isfinite(row["posterior_cac"])
            and math.isfinite(row["posterior_delta_outcome"])
        ]
        split_rows.sort(key=lambda row: row["posterior_cac"])
        if split_rows:
            axis.plot(
                [row["posterior_cac"] for row in split_rows],
                [row["posterior_delta_outcome"] for row in split_rows],
                marker="o",
                markersize=3,
                label=split_name,
            )
    axis.set_xlabel("Posterior incremental CAC")
    axis.set_ylabel("Posterior incremental outcome per sample")
    axis.set_title("D1 DFCL user-level policy: CAC-effect curve")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    print(f"[policy curve plot] {output_path}")
    return output_path


def print_lambda_grid(df, args, dataset_name, target_cac):
    """后验 lambda 敏感性诊断；不是在线同口径的 lambda 求解来源。"""
    rows = []
    for lambda_value in args.lambda_search_values:
        metrics = policy_metrics_from_predictions(
            df, args, lambda_value, target_cac=target_cac
        )
        hard = metrics["hard"]
        rows.append(
            {
                "lambda": lambda_value,
                "delta_outcome": hard["delta_outcome"],
                "delta_cost": hard["delta_cost"],
                "incremental_cac": hard["incremental_cac"],
                "incremental_utility": hard["incremental_utility"],
                "action_share": hard["action_share"],
            }
        )
    feasible = [
        row
        for row in rows
        if row["delta_outcome"] > 0 and row["incremental_cac"] <= target_cac
    ]
    recommended = max(feasible, key=lambda row: row["delta_outcome"]) if feasible else None
    print(
        f"[{dataset_name} C={target_cac} lambda grid]",
        json.dumps(rows, ensure_ascii=False),
    )
    print(
        f"[{dataset_name} lambda recommendation]",
        json.dumps(recommended, ensure_ascii=False),
    )
    return rows, recommended


def build_model(args):
    raw_model = EUEN(args)
    input_len = args.PADDING_SIZE * 2
    raw_model.build(input_shape=[None, input_len])
    inputs = tf.keras.Input(shape=(input_len,), name="input_feature")
    outputs = raw_model(inputs)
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
        for name, output in zip(output_names, outputs)
    ]
    model = tf.keras.Model(inputs=inputs, outputs=named_outputs)
    if args.warm_start_model_path:
        warm_model = tf.keras.models.load_model(
            args.warm_start_model_path,
            custom_objects={
                "IndexEmbedding": IndexEmbedding,
                "wwt>IndexEmbedding": IndexEmbedding,
            },
            compile=False,
        )
        model.set_weights(warm_model.get_weights())
        print(f"已从 EUEN 基线 warm start: {args.warm_start_model_path}")
    return model


def verify_model_save_load(model, args):
    """在漫长的训练开始前验证本环境能重载并正确执行 SavedModel。"""
    probe = np.zeros((1, args.PADDING_SIZE * 2), dtype=np.float32)
    probe[:, ::2] = 1.0  # 特征 ID 从 1 开始；0 会在模型中减成 -1。
    expected_outputs = model(probe, training=False)
    with tempfile.TemporaryDirectory(prefix="dfcl_model_io_") as temp_dir:
        model_path = os.path.join(temp_dir, "model")
        model.save(model_path)
        restored_model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                "IndexEmbedding": IndexEmbedding,
                "wwt>IndexEmbedding": IndexEmbedding,
            },
            compile=False,
        )
        actual_outputs = restored_model(probe, training=False)
        if len(expected_outputs) != len(actual_outputs):
            raise AssertionError("保存/加载后模型输出数量不一致")
        for index, (expected, actual) in enumerate(
            zip(expected_outputs, actual_outputs)
        ):
            np.testing.assert_allclose(
                expected.numpy(), actual.numpy(), rtol=1e-5, atol=1e-6,
                err_msg=f"保存/加载后第 {index} 个模型输出不一致",
            )
    print("[model IO preflight] 本地 SavedModel 保存、加载及输出一致性检查通过")


def parse_args():
    parser = argparse.ArgumentParser(description="EUEN + DFCL 离线训练")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--PADDING_SIZE", type=int, default=473)
    parser.add_argument("--DENSE_FEA_SIZE", type=int, default=3500)
    parser.add_argument("--EMBEDDING_SIZE", type=int, default=8)
    parser.add_argument("--BATCH_SIZE", type=int, default=2048)
    parser.add_argument("--LEARNING_RATE", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--train_start_dt", type=str, default="20250106")
    parser.add_argument("--train_end_dt", type=str, default="20250106")
    parser.add_argument("--test_dt", type=str, default="20250118")
    parser.add_argument("--version", type=str, default="euen_dfcl_01")
    parser.add_argument("--hc_dim", type=int, default=256)
    parser.add_argument("--hu_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=2048)
    parser.add_argument("--treats_num", type=int, default=4)
    parser.add_argument("--l2_reg", type=float, default=0.1)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--act_type", type=str, default="relu")
    parser.add_argument("--shuffle_size", type=int, default=20480)
    parser.add_argument("--shuffle_seed", type=int, default=0)
    parser.add_argument("--label_size", type=int, default=1)
    parser.add_argument("--token_size", type=int, default=15)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--debug_mode", action="store_true")
    parser.add_argument("--debug_batches", type=int, default=10)
    parser.add_argument("--debug_token_check", action="store_true")
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--skip_auc", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="跳过训练，直接加载 model_save_path 中已保存的最佳模型完成 test/策略曲线",
    )
    parser.add_argument("--percentage", type=float, default=0.1)
    parser.add_argument("--saveDir", type=str)
    parser.add_argument("--fromPretrained", action="store_true")
    parser.add_argument("--scheduleDt", type=str, default="")
    parser.add_argument("--startDate", type=str, default="20250102")
    parser.add_argument("--train_tfr_path", type=str, required=True)
    parser.add_argument("--valid_tfr_path", type=str, required=True)
    parser.add_argument("--test_tfr_path", type=str, required=True)
    parser.add_argument("--model_save_path", type=str, required=True)
    parser.add_argument(
        "--parse_mode",
        type=str,
        default="batch_then_map",
        choices=["batch_then_map", "map_then_batch"],
    )

    parser.add_argument(
        "--dfcl_variant", choices=["none", "pl", "mer"], default="pl"
    )
    parser.add_argument(
        "--train_c_lambda_pairs",
        type=str,
        default=(
            "3.5:0.2105789408,5.0:0.0785315172,"
            "5.6:0.0591558529,6.3:0.0084450788"
        ),
        help="DFCL联合训练使用的 C:lambda 列表；各组合的decision loss取平均",
    )
    parser.add_argument("--dfcl_temperature", type=float, default=0.5)
    parser.add_argument("--decision_loss_weight", type=float, default=0.05)
    parser.add_argument(
        "--decision_warmup_epochs",
        type=int,
        default=0,
        help="默认0：从第1个epoch直接使用固定beta",
    )
    parser.add_argument(
        "--decision_ramp_epochs",
        type=int,
        default=0,
        help="默认0：不做beta递增",
    )
    parser.add_argument(
        "--decision_estimator", choices=["ips", "snips"], default="ips"
    )
    parser.add_argument(
        "--propensities",
        type=str,
        default="0.4916,0.1778,0.1185,0.0935,0.1186",
    )
    parser.add_argument(
        "--decision_action_ids",
        type=str,
        default="0,1,2,4",
        help="进入 DFCL softmax 的动作；当前业务为 control、1、2、4，排除 treatment 3",
    )
    parser.add_argument(
        "--lambda_search_grid",
        type=str,
        default="0,0.02,0.05,0.08,0.1,0.12,0.15,0.2,0.3,0.5,0.8,1.0",
    )
    parser.add_argument(
        "--lambda_upper_bound",
        type=float,
        default=10.0,
        help="预测对偶求解的 lambda 上界，与在线运筹保持一致",
    )
    parser.add_argument(
        "--c_search_grid",
        type=str,
        default="3.5:6.5:0.1",
        help="训练结束后策略曲线使用的候选 C；支持 3.5:6.5:0.1 或逗号列表",
    )
    parser.add_argument(
        "--report_dual_lambda",
        action="store_true",
        help="训练过程中额外在 train_eval 预测上报告在线同口径对偶 lambda",
    )
    parser.add_argument(
        "--report_valid_lambda_grid",
        action="store_true",
        help="仅做敏感性诊断：在 valid 后验上扫描 lambda；默认关闭且不得使用 test",
    )
    parser.add_argument(
        "--skip_policy_curve",
        action="store_true",
        help="默认训练结束后在本脚本内生成D1 valid/test CAC-CVR曲线",
    )
    parser.add_argument(
        "--gradient_clip_norm",
        type=float,
        default=0.0,
        help=(
            "全局梯度裁剪阈值；第一轮默认0表示关闭，与原EUEN一致。"
            "如需开启可显式传入5等正数"
        ),
    )
    parser.add_argument("--warm_start_model_path", type=str, default="")
    parser.add_argument(
        "--early_stop_metric",
        choices=["mean_auuc", "soft_policy_value", "hard_policy_value"],
        default="mean_auuc",
        help="默认沿用原EUEN的valid mean AUUC选模；另外两项只用于策略导向实验",
    )
    return validate_dfcl_args(parser.parse_args())


def main():
    args = parse_args()
    setup_gpu(args.gpu)
    print("Parsed arguments:")
    print(args)
    print(
        "DFCL config:",
        json.dumps(
            {
                "variant": args.dfcl_variant,
                "train_c_lambda_pairs": [
                    {"C": pair[0], "lambda": pair[1]}
                    for pair in args.train_c_lambda_pair_values
                ],
                "decision_pair_reduction": "mean",
                "temperature": effective_temperature(args),
                "propensities": args.propensity_values,
                "decision_action_ids": args.decision_action_id_values,
            },
            ensure_ascii=False,
        ),
    )

    train_dataset = None if args.eval_only else load_from_tfr("train", args)
    train_eval_dataset = load_from_tfr("train_eval", args)
    valid_dataset = None if args.skip_eval else load_from_tfr("valid", args)

    if args.eval_only:
        model = None
        optimizer = None
        print(
            "[evaluation only] 跳过训练，直接加载已保存模型: "
            f"{args.model_save_path}"
        )
    else:
        model = build_model(args)
        verify_model_save_load(model, args)
        optimizer = tf.keras.optimizers.Adam(learning_rate=args.LEARNING_RATE)

    best_metric = -float("inf")
    best_epoch = 0
    no_improvement_count = 0

    epochs_to_run = 0 if args.eval_only else args.num_epochs
    for epoch in range(1, epochs_to_run + 1):
        print(f"\n[{get_beijing_time_str()}] ========== Epoch {epoch} 开始 ==========")
        train_summary = train_one_epoch(args, model, optimizer, train_dataset, epoch)

        train_eval_df, train_auuc = predict_or_train_data_auuc(
            args,
            model,
            train_eval_dataset,
            test="train_eval",
            train=False,
            valid_distribution=False,
            epoch_num=epoch,
        )
        train_policies = policy_metrics_for_training_pairs(train_eval_df, args)
        print(
            "[train policy by C/lambda]",
            json.dumps(train_policies, ensure_ascii=False),
        )
        if args.report_dual_lambda:
            dual_lambdas = [
                find_prediction_dual_lambda(train_eval_df, args, target_cac)
                for target_cac, _ in args.train_c_lambda_pair_values
            ]
            print(
                "[train predicted dual lambdas: diagnostic only]",
                json.dumps(dual_lambdas, ensure_ascii=False),
            )
        del train_eval_df

        if args.skip_eval:
            metric_for_stop = -train_summary["total_loss"]
        else:
            valid_df, valid_auuc = predict_or_train_data_auuc(
                args,
                model,
                valid_dataset,
                test="val",
                train=False,
                valid_distribution=False,
                epoch_num=epoch,
            )
            valid_policies = policy_metrics_for_training_pairs(valid_df, args)
            print(
                "[valid policy by C/lambda]",
                json.dumps(valid_policies, ensure_ascii=False),
            )
            if args.report_valid_lambda_grid:
                for target_cac, _ in args.train_c_lambda_pair_values:
                    print_lambda_grid(
                        valid_df,
                        args,
                        "valid posterior diagnostic",
                        target_cac,
                    )
            if args.early_stop_metric == "mean_auuc":
                metric_for_stop = valid_auuc
            elif args.early_stop_metric == "hard_policy_value":
                metric_for_stop = float(
                    np.mean(
                        [
                            policy["hard"]["incremental_utility"]
                            for policy in valid_policies
                        ]
                    )
                )
            else:
                metric_for_stop = float(
                    np.mean(
                        [
                            policy["soft"]["incremental_utility"]
                            for policy in valid_policies
                        ]
                    )
                )
            print(
                f"early_stop_metric={args.early_stop_metric}, "
                f"value={metric_for_stop}"
            )
            del valid_df

        epoch_model_path = f"{args.model_save_path}_epoch{epoch}"
        model.save(epoch_model_path)
        print(f"Epoch {epoch} model saved to: {epoch_model_path}")

        if metric_for_stop > best_metric:
            best_metric = metric_for_stop
            best_epoch = epoch
            no_improvement_count = 0
            model.save(args.model_save_path)
            print(f"Best model updated at epoch {epoch}")
        else:
            no_improvement_count += 1
            if no_improvement_count >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break

    if args.eval_only:
        print(f"Evaluating saved model: {args.model_save_path}")
    else:
        print(f"Best model: {args.model_save_path}, best epoch={best_epoch}")

    if not args.skip_eval:
        best_model = tf.keras.models.load_model(
            args.model_save_path,
            custom_objects={
                "IndexEmbedding": IndexEmbedding,
                "wwt>IndexEmbedding": IndexEmbedding,
            },
            compile=False,
        )
        test_dataset = load_from_tfr("test", args)
        test_df, test_auuc = predict_or_train_data_auuc(
            args,
            best_model,
            test_dataset,
            test="test",
            train=False,
            valid_distribution=False,
        )
        # test 对训练前固定的四组 (C,lambda) 分别评价，不使用 test 搜索参数。
        test_policies = policy_metrics_for_training_pairs(test_df, args)
        print(f"test_mean_auuc: {test_auuc}")
        print(
            "[test policy by C/lambda]",
            json.dumps(test_policies, ensure_ascii=False),
        )
        # 计算原 EUEN 的校准指标，仅用于 test 最终评价，
        # 不参与 early stop、lambda 求解或模型训练。
        evaluate_original_euen_diagnostics(test_df, args)

        if not args.skip_policy_curve:
            # 每个C对应的lambda只由best模型在train_eval上的预测求得；
            # valid/test后验只负责回放评价，不参与lambda求解。
            curve_train_df = predict_or_train_data_auuc(
                args,
                best_model,
                train_eval_dataset,
                test="curve_train",
                train=False,
                valid_distribution=True,
            )
            curve_valid_df = predict_or_train_data_auuc(
                args,
                best_model,
                valid_dataset,
                test="curve_valid",
                train=False,
                valid_distribution=True,
            )
            curve_duals = [
                find_prediction_dual_lambda(curve_train_df, args, target_cac)
                for target_cac in args.c_search_values
            ]
            curve_rows = build_policy_curve_rows(
                curve_train_df, curve_valid_df, args, "valid", curve_duals
            )
            curve_rows.extend(
                build_policy_curve_rows(
                    curve_train_df, test_df, args, "test", curve_duals
                )
            )
            print(f"[policy curve summary] rows={len(curve_rows)}")
            plot_policy_curve(curve_rows, args)


if __name__ == "__main__":
    main()

"""
单层 MOTTO 式二维专家拓扑 + 原 EUEN 的 Control/Uplift 残差输出。

整体结构（默认参数，对应 v6 的 473 个特征槽位、每槽 8 维）：
  输入特征索引 -> Embedding [B, 3784]
  -> 8 个独立专家，每个都是 3784 -> 512 -> 512:
     1 个全局共享、2 个行共享(CVR/Cost)、4 个列共享(T1-T4),
     另有 1 个只用于 CVR x Control 的 Control 专属专家。
  -> 9 个独立 Gate,每个都是 3784 -> 128 -> 3 -> Softmax:
     CVR x Control 和 CVR x T1-T4 共 5 个,Cost x T1-T4 共 4 个。
     每个 Gate 根据同一份原始 Embedding,为该格子对应的全局、行、列
     专家输出分配 3 个权重;CVR x Control 的第三路是 Control 专属专家。
  -> 各自加权融合三路专家的 [B, 512] 输出，形成 9 份格子表征；
     格子表征是 Head 的输入，不是最终的 uplift 或 Cost 预测。
  -> 原 EUEN 的 1 个 Control Head、4 个 Uplift Head、4 个 Cost Head。

CVR 预测沿用 EUEN 的残差口径:
T1 = Control + Uplift1;
T2-T4 = Control + Uplift1 + 各自残差。Control 和 Uplift1 在相应
组合路径上使用 stop_gradient;评估时各组 uplift 均相对于 Control。
Cost x Control 固定为0.不建立对应的专家融合、Gate 或 Head
Cost x T1-T4 分别由四个 Cost Head 预测。
本版不加入 SDA、Shortcut、格子专属专家或 AdaTT 的 Native 残差。
训练与评估流程参考 euen_4t_02.py,L2 正则项加入总损失。
每轮验证后在完整验证集上另跑一次 Gate 诊断，逐格输出三路平均权重和逐样本熵的平均值（单位 nat,范围 0 到 ln(3)≈1.0986)。
熵越低表示单个样本的 Gate 越集中；诊断不参与反向传播。
可用 --gate_diagnostic_batches N 只统计前 N 个 batch,默认 0 表示全量。
跳过验证时,Gate 诊断改用固定顺序的训练集。


v5 
nohup python euen_4t_motto_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/train_0511_0821/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/valid_0822_0827/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/test_0828_0910/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_4t_motto_02/v5_train_0511_0821" \
  --version "euen_4t_motto_02_v5" \
  --log_interval 100 \
  --shuffle_seed 0 \
  --parallel 4 \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --EMBEDDING_SIZE 8 \
  --token_size 15 \
  --expert_units 512,512 \
  --gate_hidden_dim 128 \
  --gate_diagnostic_batches 0 \
  --l2_reg 1e-6 \
  --gpu 1 \
  > ./run_logs/euen_4t_motto_02_v5.log 2>&1 &

v6:

nohup python euen_4t_motto_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/train_0716_0821/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/valid_0822_0827/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/test_0828_0910/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_4t_motto_02/v6_train_0716_0821" \
  --version "euen_4t_motto_02_v6" \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --EMBEDDING_SIZE 8 \
  --token_size 15 \
  --expert_units 512,512 \
  --gate_hidden_dim 128 \
  --gate_diagnostic_batches 0 \
  --l2_reg 1e-6 \
  --gpu 2 \
  > ./run_logs/euen_4t_motto_02_v6.log 2>&1 &

v10:

nohup python euen_4t_motto_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/train_0716_1013/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/valid_1014_1019/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v10/test_1027_1109/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_4t_motto_02/v10_test_1027_1109" \
  --version "euen_4t_motto_02_v10" \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --EMBEDDING_SIZE 8 \
  --token_size 15 \
  --expert_units 512,512 \
  --gate_hidden_dim 128 \
  --gate_diagnostic_batches 0 \
  --l2_reg 1e-6 \
  --gpu 2 \
  > ./run_logs/euen_4t_motto_02_v10.log 2>&1 &

v11:

nohup python euen_4t_motto_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/train_0716_1013/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/valid_1014_1019/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/test_1020_1102/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_4t_motto_02/v11_train_0716_1013" \
  --version "euen_4t_motto_02_v11" \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --EMBEDDING_SIZE 8 \
  --token_size 15 \
  --expert_units 512,512 \
  --gate_hidden_dim 128 \
  --gate_diagnostic_batches 0 \
  --l2_reg 1e-6 \
  --gpu 1 \
  > ./run_logs/euen_4t_motto_02_v11.log 2>&1 &

  tail -f ./run_logs/euen_4t_motto_02_v11.log

"""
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
sys.stdout.reconfigure(line_buffering=True)


fextract_path = os.path.abspath("/nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wh/demo/offline_bigdata/python")
sys.path.append(fextract_path)
from fextract import LiteFeTFRecords
from fextract import IndexEmbedding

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

sys.path.append('/nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wh/demo/thirdparty/backflow/backflow/visualization')
try:
    import metrics
    print("load metric func from causalml...")
except:
    import metrics
    print("load metric func from local...")

from pcoc_evaluation import PCOCEvaluator
import pytz

# 北京时区
BEIJING_TZ = pytz.timezone('Asia/Shanghai')

def get_beijing_time_str():
    """获取当前北京时间字符串"""
    return datetime.now(BEIJING_TZ).strftime('%Y-%m-%d %H:%M:%S')

# 获取当前时间
now = datetime.now()
time_str = now.strftime('%Y%m%d_%H%M%S')


class IndexEmbedding(tf.keras.layers.Embedding):
    def __init__(self,
                 dense_fea_dim,
                 embedding_dim,
                 sparse_fea_dim,
                 embeddings_initializer="uniform", # 均匀分布初始化
                 embeddings_regularizer=None,
                 activity_regularizer=None,
                 embeddings_constraint=None, 
                 mask_zero=False, # 为什么不mask padding的0占位？
                 input_length=None,
                 **kwargs):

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
        self.sparse_fea_dim = sparse_fea_dim
        self.out_dense_dim = sparse_fea_dim * embedding_dim

    def build(self, input_shape=None):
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


def simple_gap_delta_cvr(df, prob_col, label_col):
    df['{}_freq_bucket'.format(prob_col)] = pd.qcut(df[prob_col], q=10, labels=False)
    stats = {}
    for i in range(10):
        group_df = df[df['{}_freq_bucket'.format(prob_col)] == i]
        count_888 = group_df[group_df['real_treatment'] == 1].shape[0]
        count_555 = group_df[group_df['real_treatment'] == 0].shape[0]
        sum_label_888 = group_df[group_df['real_treatment'] == 1][label_col].sum()
        sum_label_555 = group_df[group_df['real_treatment'] == 0][label_col].sum()
        ingroup_cnt = len(group_df)
        cvt = group_df[label_col].sum()
        tCVR = group_df[label_col].mean()
        mean_label_888 = sum_label_888 / count_888 if count_888 > 0 else 0
        mean_label_555 = sum_label_555 / count_555 if count_555 > 0 else 0
        mean_true_label_diff = mean_label_888 - mean_label_555

        stats[i] = {
            '{}_freq_bucket'.format(prob_col): 10-i,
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
        lift = metrics.get_cumlift(subset[['exp_group', 'label', ite_name]],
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


class MOTTOExtraction(tf.keras.layers.Layer):
    """8 个专家和 9 个格子 Gate。"""

    def __init__(self, expert_units, gate_hidden_dim, activation, initializer,
                 regularizer, name="motto_extraction"):
        super().__init__(name=name)
        if len(expert_units) != 2 or min(expert_units) <= 0:
            raise ValueError("expert_units must contain two positive dimensions")
        self.expert_names = [
            "global", "cvr_row", "cost_row", "control_private",
            "treatment_1", "treatment_2", "treatment_3", "treatment_4",
        ]
        self.cell_names = [
            "cvr_control", "cvr_t1", "cvr_t2", "cvr_t3", "cvr_t4",
            "cost_t1", "cost_t2", "cost_t3", "cost_t4",
        ]
        self.gate_candidate_names = [
            ("global", "cvr_row", "control_private"),
            *(("global", "cvr_row", f"treatment_{i}") for i in range(1, 5)),
            *(("global", "cost_row", f"treatment_{i}") for i in range(1, 5)),
        ]
        self.experts = [
            tf.keras.Sequential([
                tf.keras.layers.Dense(
                    width, activation=activation, kernel_initializer=initializer,
                    kernel_regularizer=regularizer, name=f"{expert_name}_dense_{i}",
                )
                for i, width in enumerate(expert_units)
            ], name=f"{expert_name}_expert")
            for expert_name in self.expert_names
        ]
        self.gates = [
            tf.keras.Sequential([
                tf.keras.layers.Dense(
                    gate_hidden_dim, activation=activation,
                    kernel_initializer=initializer, kernel_regularizer=regularizer,
                    name=f"{cell_name}_hidden",
                ),
                tf.keras.layers.Dense(
                    3, kernel_initializer=initializer,
                    kernel_regularizer=regularizer, name=f"{cell_name}_logits",
                ),
            ], name=f"{cell_name}_gate")
            for cell_name in self.cell_names
        ]

    def gate_weights(self, embedding):
        """按格子顺序返回 9 个形状为 [B, 3] 的 Softmax 权重。"""
        return [tf.nn.softmax(gate(embedding), axis=-1) for gate in self.gates]

    def call(self, embedding):
        # Each expert runs once per batch. All outputs have shape [B, expert_units[-1]].
        outputs = [expert(embedding) for expert in self.experts]
        global_output, cvr_row, cost_row, control_private = outputs[:4]
        treatment_outputs = outputs[4:]
        candidates = [(global_output, cvr_row, control_private)]
        candidates += [(global_output, cvr_row, treatment_output)
                       for treatment_output in treatment_outputs]
        candidates += [(global_output, cost_row, treatment_output)
                       for treatment_output in treatment_outputs]

        cell_representations = []
        for weights, cell_candidates in zip(self.gate_weights(embedding), candidates):
            # 每个格子仅融合全局、对应行、对应列或 Control 专属专家。
            stacked = tf.stack(cell_candidates, axis=1)  # [B, 3, D]
            cell_representations.append(tf.reduce_sum(
                stacked * tf.expand_dims(weights, axis=-1), axis=1,
            ))
        return cell_representations  # CVR T0-T4, then Cost T1-T4


class EUENMOTTO(tf.keras.Model):
    def __init__(self, args):
        super().__init__(name="euen_motto_02")
        # V2: 4个Treatment (1, 2, 3, 4)
        self.treats_num = args.treats_num 
        if self.treats_num != 4:
            raise ValueError("This 8-expert, 9-gate topology requires treats_num=4")
        self.kernel_initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.05, seed=None) #
        self.bias_initializer = tf.keras.initializers.Constant(value=0)
        self.kernel_regularizer = tf.keras.regularizers.l2(args.l2_reg)

        # DENSE_FEA_SIZE：全局特征 ID 数量，也就是 embedding 表行数
        # EMBEDDING_SIZE：每个特征 ID 映射成多少维向量
        # PADDING_SIZE：每条样本固定有多少个特征槽位
        self.embedding_layer = IndexEmbedding(dense_fea_dim=args.DENSE_FEA_SIZE, embedding_dim=args.EMBEDDING_SIZE, sparse_fea_dim=args.PADDING_SIZE)
        
        self.activation = [args.act_type, args.act_type, args.act_type]
        self.motto = MOTTOExtraction(
            expert_units=args.expert_units,
            gate_hidden_dim=args.gate_hidden_dim,
            activation=args.act_type,
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
        )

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

    def gate_weights(self, inputs):
        """使用与主干相同的 Embedding 和 Gate 参数计算诊断权重。"""
        input_index = tf.cast(inputs[:, 0::2], tf.int64) - 1
        embedding = self.embedding_layer(input_index)
        return self.motto.gate_weights(embedding)

    def call(self, inputs):
        input_index = tf.cast(inputs[:, 0::2], tf.int64) - 1
        embedding = self.embedding_layer(input_index)
        cell_representations = self.motto(embedding)

        c_head = reduce(lambda x, layer: layer(x), self.c_head, cell_representations[0])
        u_head = [
            reduce(lambda x, layer: layer(x), self.u_head[i], cell_representations[i + 1])
            for i in range(self.treats_num)
        ]
        cost_head = [
            reduce(lambda x, layer: layer(x), self.cost_head[i], cell_representations[i + 5])
            for i in range(self.treats_num)
        ]

        c_head_logit_fix = tf.stop_gradient(c_head)
        
        # 返回 Control, Fix-Logit, 及 1,2,3,4 的 uplift 和 cost
        return (c_head, c_head_logit_fix, *u_head, *cost_head)


def collect_gate_diagnostics(core_model, dataset, max_batches=0):
    """逐样本聚合 Gate 权重与熵；max_batches=0 表示遍历整个数据集。"""
    gate_count = len(core_model.motto.cell_names)
    weight_sums = np.zeros((gate_count, 3), dtype=np.float64)
    entropy_sums = np.zeros(gate_count, dtype=np.float64)
    sample_count = 0
    batch_count = 0

    diagnostic_dataset = dataset.take(max_batches) if max_batches else dataset
    for inputs, _, _ in diagnostic_dataset:
        probabilities = tf.stack(core_model.gate_weights(inputs), axis=1).numpy().astype(np.float64)
        if probabilities.shape[0] == 0:
            continue
        weight_sums += probabilities.sum(axis=0)
        entropy_sums += (-probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(axis=(0, 2))
        sample_count += probabilities.shape[0]
        batch_count += 1

    if sample_count == 0:
        raise ValueError("Gate 诊断数据集为空，无法计算平均权重及熵")

    return {
        "samples": sample_count,
        "batches": batch_count,
        "weights": weight_sums / sample_count,
        "entropy": entropy_sums / sample_count,
    }


def print_gate_diagnostics(core_model, diagnostics, split, epoch_num):
    """按实际的三路专家顺序打印每个格子的平均权重及平均样本熵。"""
    print(f"[Gate 诊断] Epoch {epoch_num} | {split} | "
          f"{diagnostics['samples']} 样本，{diagnostics['batches']} batch | "
          "熵为逐样本熵的平均值，单位 nat，最大值 ln(3)=1.0986")
    for i, (cell_name, candidate_names) in enumerate(zip(
            core_model.motto.cell_names, core_model.motto.gate_candidate_names)):
        weights = diagnostics["weights"][i]
        weight_text = ", ".join(
            f"{name}={weight:.4f}" for name, weight in zip(candidate_names, weights)
        )
        print(f"  {cell_name}: {weight_text} | entropy={diagnostics['entropy'][i]:.4f}")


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
                
                # Cost for control (T0) is the constant 0: there is no Cost-T0 head or gate.
                loss1 = tf.reduce_mean(tf.square(is_list[0] * uc + is_list[1] * ut_1 + is_list[2] * ut[0] + is_list[3] * ut[1] + is_list[4] * ut[2] - label)
                                       + tf.square(is_list[1] * cost_1 + is_list[2] * cost_2 + is_list[3] * cost_3 + is_list[4] * cost_4 - label_cost_7d))
                
                # The copied EUEN loop did not add model.losses, which left L2 inactive.
                regularization_loss = (
                    tf.add_n(model.losses)
                    if model.losses else tf.zeros((), dtype=loss1.dtype)
                )
                total_loss = loss1 + regularization_loss
            
            gradients = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            loss_values.append(float(total_loss.numpy()))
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
                print(f'[{epoch_str} {mode_str}] Batch {batch_count}: {samples_processed} samples, {throughput:.0f} samples/sec | data_loss={loss1.numpy():.6f} | l2_loss={regularization_loss.numpy():.6f} | total_loss={total_loss.numpy():.6f}')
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
        print(f'total_loss_mean: {mean_loss}')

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
        return df, mean_auuc, mean_loss
    if valid_distribution:
        return df
    if not valid_distribution and not train:
        return df, mean_auuc


def evaluate_pcoc_and_cal_n(df, args):
    plot_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plot_log', args.version)
    os.makedirs(plot_dir, exist_ok=True)
    evaluator = PCOCEvaluator()
    treatment_control_pairs = [(1, 0, 'predict_delta_cvr_1'), (2, 0, 'predict_delta_cvr_2'), (3, 0, 'predict_delta_cvr_3'), (4, 0, 'predict_delta_cvr_4')]
    pcoc_results, cal_n_results = [], []

    for treatment, control, pred_col in treatment_control_pairs:
        subset = df[df['real_treatment'].isin([treatment, control])].copy()
        if len(subset) == 0: continue
        try:
            pcoc_stats = evaluator.calculate_pcoc(pdf=subset, pred_col=pred_col, label_col='label', group_col='real_treatment', treatment_group=treatment, control_group=control)
            pcoc_results.append({'pred_col': pred_col, 'treatment': treatment, 'control': control, **pcoc_stats})
        except Exception: pass
        try:
            cal_n, binned_df = evaluator.calculate_cal_n(pdf=subset, pred_col=pred_col, label_col='label', group_col='real_treatment', treatment_group=treatment, control_group=control, n_bins=10)
            cal_n_results.append({'pred_col': pred_col, 'treatment': treatment, 'control': control, 'cal_n': cal_n})
        except Exception: pass

    return pcoc_results, cal_n_results

def valid_distribution(args):
    model = tf.keras.models.load_model(args.model_save_path)
    test_dataset = load_from_tfr("test", args)
    df = predict_or_train_data_auuc(args, model, test_dataset, test='test', train=False, valid_distribution=True)
    pcoc_results, cal_n_results = evaluate_pcoc_and_cal_n(df, args)

def evaluation_train(args):
    model = tf.keras.models.load_model(args.model_save_path)
    test_dataset = load_from_tfr("test", args)
    df, mean_auuc = predict_or_train_data_auuc(args, model, test_dataset, test='test', train=False, valid_distribution=False)
    print('test_mean_auuc:', mean_auuc)
    ite_columns = ['predict_delta_cvr_1', 'predict_delta_cvr_2', 'predict_delta_cvr_3', 'predict_delta_cvr_4']
    for ite_column in ite_columns:
        stats_new75 = simple_gap_delta_cvr(df, prob_col=ite_column, label_col='label')


def parse_units(value):
    try:
        units = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expert_units must be like 512,512") from exc
    if len(units) != 2 or any(unit <= 0 for unit in units):
        raise argparse.ArgumentTypeError("expert_units requires two positive integers")
    return units


def parse_args():
    parser = argparse.ArgumentParser(description="One-level MOTTO routing with EUEN residual heads")
    parser.add_argument('--gpu', type=str, default="0")
    parser.add_argument('--PADDING_SIZE', type=int, default=473)
    parser.add_argument('--DENSE_FEA_SIZE', type=int, default=3500)
    parser.add_argument('--EMBEDDING_SIZE', type=int, default=8) #每个embedding的维度
    parser.add_argument('--BATCH_SIZE', type=int, default=2048)
    parser.add_argument('--LEARNING_RATE', type=float, default=0.0001)
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--train_start_dt', type=str, default="20250106")
    parser.add_argument('--train_end_dt', type=str, default="20250106")
    parser.add_argument('--test_dt', type=str, default="20250118")
    parser.add_argument('--version', type=str, default="euen_4t_motto_02")
    parser.add_argument('--hc_dim', type=int, default=256)
    parser.add_argument('--hu_dim', type=int, default=256)
    parser.add_argument('--expert_units', type=parse_units, default=[512, 512])
    parser.add_argument('--gate_hidden_dim', type=int, default=128)
    parser.add_argument('--gate_diagnostic_batches', type=int, default=0,
                        help='每轮 Gate 诊断使用的 batch 数；0 表示完整验证集')
    parser.add_argument('--treats_num', type=int, default=4) # V2 固定为 4 个实验组 (1, 2, 3, 4)
    parser.add_argument('--l2_reg', type=float, default=1e-6)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--act_type', type=str, default='relu')
    parser.add_argument('--skip_eval', default=False, action='store_true', help='跳过验证集和测试集评估')
    parser.add_argument('--percentage', type=float, default=0.1)
    parser.add_argument('--saveDir', type=str)
    parser.add_argument('--fromPretrained', default=False, action='store_true')
    parser.add_argument('--scheduleDt', type=str, default='')
    parser.add_argument('--startDate', type=str, default="20250102")
    parser.add_argument('--shuffle_size', type=int, default=20480) #把数据随机打乱顺序
    parser.add_argument('--shuffle_seed', type=int, default=0)
    parser.add_argument('--label_size', type=int, default=1)
    parser.add_argument('--token_size', type=int, default=15)
    parser.add_argument('--parallel', type=int, default=4)
    parser.add_argument('--debug_mode', default=False, action='store_true')
    parser.add_argument('--debug_batches', type=int, default=10)
    parser.add_argument('--debug_token_check', default=False, action='store_true')
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--skip_auc', default=False, action='store_true')
    parser.add_argument('--train_tfr_path', type=str, required=True)
    parser.add_argument('--valid_tfr_path', type=str, required=True)
    parser.add_argument('--test_tfr_path', type=str, required=True)
    parser.add_argument('--model_save_path', type=str, required=True)
    parser.add_argument('--parse_mode', type=str, default='batch_then_map', choices=['batch_then_map', 'map_then_batch'])

    args = parser.parse_args()
    if args.treats_num != 4:
        parser.error("--treats_num must be 4 for the 8-expert, 9-gate topology")
    if args.gate_hidden_dim <= 0 or args.PADDING_SIZE <= 0 or args.EMBEDDING_SIZE <= 0:
        parser.error("gate_hidden_dim, PADDING_SIZE, and EMBEDDING_SIZE must be positive")
    if args.l2_reg < 0:
        parser.error("--l2_reg must be nonnegative")
    if args.gate_diagnostic_batches < 0:
        parser.error("--gate_diagnostic_batches must be nonnegative")
    return args


if __name__ == "__main__":
    args = parse_args()
    setup_gpu(args.gpu)
    print("Parsed arguments:"); print(args)

    train_dataset = load_from_tfr("train", args)
    print("Train dataset loaded")
    train_eval_dataset = load_from_tfr("train_eval", args)
    print("Train eval dataset loaded (fixed order, no shuffle)")
    
    if not args.skip_eval:
        valid_dataset = load_from_tfr("valid", args)
        print("Valid dataset loaded")
    else:
        valid_dataset = None
        print("Valid dataset loading skipped (--skip_eval 模式)")

    # 模型构建
    core_model = EUENMOTTO(args)
    input_len = args.PADDING_SIZE * 2
    core_model.build(input_shape=[None, input_len])
    inputs = tf.keras.Input(shape=(input_len,), name='input_feature')
    outputs = core_model(inputs)
    
    # 变更为 4 个 uplift 和 4 个 cost (对应 1, 2, 3, 4)
    output_names = ['control', 'control_logit_fix', 'uplift_1', 'uplift_2', 'uplift_3', 'uplift_4', 'cost_1', 'cost_2', 'cost_3', 'cost_4']
    named_outputs = []
    for i, output in enumerate(outputs):
        named_output = tf.keras.layers.Lambda(lambda x: x, name=output_names[i])(output)
        named_outputs.append(named_output)
        
    model = tf.keras.Model(inputs=inputs, outputs=named_outputs)
    print("Model built")

    optimizer = tf.keras.optimizers.Adam(learning_rate=args.LEARNING_RATE)
    num_epochs = args.num_epochs
    best_mean_auuc = -float('inf')
    best_epoch = 0
    no_improvement_count = 0

    for epoch in range(num_epochs):
        print(f'\n[{get_beijing_time_str()}] ========== Epoch {epoch+1} 开始 ==========')
        
        _, _, total_loss = predict_or_train_data_auuc(
            args, model, train_dataset, test='train', train=True,
            valid_distribution=False, epoch_num=epoch+1, collect_predictions=False
        )
        
        print(f'[{get_beijing_time_str()}] Epoch {epoch+1} 训练完成')
        print(f'Epoch {epoch+1}, Total Loss: {total_loss}')

        print(f'[{get_beijing_time_str()}] Epoch {epoch+1} 训练集最终模型评估开始')
        df_train_eval, mean_auuc_train_eval = predict_or_train_data_auuc(
            args, model, train_eval_dataset, test='train_eval', train=False,
            valid_distribution=False, epoch_num=epoch+1
        )
        print(f'[{get_beijing_time_str()}] Epoch {epoch+1} 训练集最终模型评估完成')
        print('final_train_mean_auuc:', mean_auuc_train_eval)
        del df_train_eval

        if not args.skip_eval:
            df_val, mean_auuc_val = predict_or_train_data_auuc(args, model, valid_dataset, test='val', train=False, valid_distribution=False, epoch_num=epoch+1)
            print(f'[{get_beijing_time_str()}] Epoch {epoch+1} 验证完成')
            mean_auuc_for_stop = mean_auuc_val
            print('early_stop_mean_auuc:', mean_auuc_for_stop)
        else:
            mean_auuc_for_stop = float(epoch)
            print(f'[{get_beijing_time_str()}] 验证集评估阶段已跳过 (--skip_eval 模式)')

        # 用同一组训练后权重统计 Gate；不更新参数，也不参与早停指标。
        diagnostic_split = 'valid' if valid_dataset is not None else 'train_eval'
        diagnostic_dataset = valid_dataset if valid_dataset is not None else train_eval_dataset
        gate_diagnostics = collect_gate_diagnostics(
            core_model, diagnostic_dataset, max_batches=args.gate_diagnostic_batches
        )
        print_gate_diagnostics(core_model, gate_diagnostics, diagnostic_split, epoch + 1)

        epoch_model_path = f"{args.model_save_path}_epoch{epoch+1}"
        model.save(epoch_model_path)
        print(f"Epoch {epoch+1} model saved to: {epoch_model_path}")

        if mean_auuc_for_stop > best_mean_auuc:
            best_mean_auuc = mean_auuc_for_stop
            best_epoch = epoch + 1
            no_improvement_count = 0
            model.save(args.model_save_path)
            print(f"Best model updated at epoch {epoch+1}")
        else:
            no_improvement_count += 1
            if no_improvement_count >= args.patience:
                print(f'Early stopping at Epoch {epoch + 1} with best_mean_AUUC: {best_mean_auuc}')
                break

    print(f"All epoch models saved to: {args.model_save_path}_epochX")
    print(f"Best model saved to: {args.model_save_path}")
    
    # 🌟 修改部分在这里：补上最终的 Best 判断指标总结打印
    print(f'Best mean AUUC_val: {best_mean_auuc}')
    print(f'Best epoch: {best_epoch}')
    print(f'Now epoch: {epoch + 1}')

    if not args.skip_eval:
        evaluation_train(args)
        valid_distribution(args)
    else:
        print("\n" + "="*80)
        print("因为使用了 --skip_eval 参数，测试集流程已跳过。")
        print("="*80 + "\n")

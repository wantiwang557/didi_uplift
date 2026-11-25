"""

EUEN + two-level AdaTT-sp

AdaTT-sp 结构（没有 Shared Expert.也没有 raw-input shortcut):
    embedding [B, 3784]
      -> Level 1: 2 CVR Experts + 2 Cost Experts
         每个 Expert: 3784 -> 1024 -> 512
         每个任务 Gate 均对全部 4 个 Expert 自适应加权
         任务输出 = 全专家 Gate 融合 + 本任务 Native Expert 线性残差
      -> Level 2: 2 CVR Experts + 2 Cost Experts
         每个 Expert: 512 -> 512(单层 MLP)
         再执行一次 Gate 融合 + Native 残差
      -> Task Tower: 512 -> 256 -> 128 -> 64 -> 1

CVR/Cost Gate 的输入分别是本任务上一层表示，输出是全部 4 个专家的 Softmax权重。
Native 残差只融合本任务的 2 个专家，避免 Gate 过度借用对方任务专家。
最终仍保留原 EUEN 的 1 个 Control、4 个 Uplift、4 个 Cost Head 及两处``stop_gradient``。

评估日志会逐层、逐 Gate 输出:平均专家权重、Top-1 比例、平均最大权重、归一化熵，以及每个专家权重在不同样本之间的方差。
方差接近 0 说明 Gate对所有样本给出近似固定权重;方差明显大于 0 才说明存在样本级动态路由。

v5:
nohup python euen_4t_adatt_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/train_0511_0821/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/valid_0822_0827/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v5/test_0828_0910/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v5_adatt_sp_two_level_2x2_native_02_1024_512_512" \
  --version "euen_adatt_sp_v5_two_level_2x2_native_02_1024_512_512" \
  --log_interval 100 --shuffle_seed 0 --parallel 4 \
  --DENSE_FEA_SIZE 3500 --PADDING_SIZE 473 --token_size 15 \
  --private_expert_num 2 --level1_expert_units 1024,512 --level2_expert_units 512 \
  --native_residual_scale 1.0 --l2_reg 1e-6 --gate_temperature 1.0 \
  --gpu 1 \
  > ./run_logs/euen_adatt_sp_v5_two_level_2x2_native_02_1024_512_512.log 2>&1 &

v10:

nohup python euen_4t_adatt_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/train_0716_1013/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/valid_1014_1019/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v10/test_1027_1109/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v10_adatt_sp_two_level_2x2_native_02_1024_512_512" \
  --version "euen_adatt_sp_v10_two_level_2x2_native_02_1024_512_512" \
  --log_interval 100 --shuffle_seed 0 --parallel 4 \
  --DENSE_FEA_SIZE 3500 --PADDING_SIZE 473 --token_size 15 \
  --private_expert_num 2 --level1_expert_units 1024,512 --level2_expert_units 512 \
  --native_residual_scale 1.0 --l2_reg 1e-6 --gate_temperature 1.0 \
  --gpu 1 \
  > ./run_logs/euen_adatt_sp_v10_two_level_2x2_native_02_1024_512_512.log 2>&1 &

v11:
nohup python euen_4t_adatt_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/train_0716_1013/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/valid_1014_1019/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v11/test_1020_1102/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v11_adatt_sp_two_level_2x2_native_02_1024_512_512" \
  --version "euen_adatt_sp_v11_two_level_2x2_native_02_1024_512_512" \
  --log_interval 100 --shuffle_seed 0 --parallel 4 \
  --DENSE_FEA_SIZE 3500 --PADDING_SIZE 473 --token_size 15 \
  --private_expert_num 2 --level1_expert_units 1024,512 --level2_expert_units 512 \
  --native_residual_scale 1.0 --l2_reg 1e-6 --gate_temperature 1.0 \
  --gpu 1 \
  > ./run_logs/euen_adatt_sp_v11_two_level_2x2_native_02_1024_512_512.log 2>&1 &

v6 启动命令：

nohup python euen_4t_adatt_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/train_0716_0821/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/valid_0822_0827/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/test_0828_0910/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v6_adatt_sp_two_level_2x2_native_02" \
  --log_interval 100 \
  --shuffle_seed 0 \
  --parallel 4 \
  --version "euen_adatt_sp_v6_two_level_2x2_native_02" \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --token_size 15 \
  --private_expert_num 2 \
  --level1_expert_units 1024,512 \
  --level2_expert_units 512 \
  --native_residual_scale 1.0 \
  --l2_reg 1e-6 \
  --gate_temperature 1.0 \
  --gpu 0 \
  > ./run_logs/euen_adatt_sp_v6_two_level_2x2_native_02.log 2>&1 &
  
  tail -f ./run_logs/euen_adatt_sp_v6_two_level_2x2_native_02.log

 专家参数 512,512
 nohup python euen_4t_adatt_02.py \
  --train_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/train_0716_0821/part-*" \
  --valid_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/valid_0822_0827/part-*" \
  --test_tfr_path "/nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/wwt/v6/test_0828_0910/part-*" \
  --model_save_path "hdfs://difed/user/prod_growstrategy/wwt/demo/multi_model/euen_adatt/v6_adatt_sp_two_level_2x2_native_02_512_512_512" \
  --log_interval 100 \
  --shuffle_seed 0 \
  --parallel 4 \
  --version "euen_adatt_sp_v6_two_level_2x2_native_02_512_512_512" \
  --DENSE_FEA_SIZE 3500 \
  --PADDING_SIZE 473 \
  --token_size 15 \
  --private_expert_num 2 \
  --level1_expert_units 512,512 \
  --level2_expert_units 512 \
  --native_residual_scale 1.0 \
  --l2_reg 1e-6 \
  --gate_temperature 1.0 \
  --gpu 1 \
  > ./run_logs/euen_adatt_sp_v6_two_level_2x2_native_02_512_512_512.log 2>&1 &

  tail -f ./run_logs/euen_adatt_sp_v6_two_level_2x2_native_02_512_512_512.log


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


def parse_units(value):
    """将 ``512,512`` 这样的命令行参数解析成 MLP 层维度列表。"""
    units = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not units or any(unit <= 0 for unit in units):
        raise argparse.ArgumentTypeError("units must be positive comma-separated integers")
    return units


class MLP(tf.keras.layers.Layer):
    """AdaTT-sp Expert 使用的 MLP；每个 extraction level 可配置不同维度。"""

    def __init__(self, units, activation, kernel_initializer, kernel_regularizer, name):
        super().__init__(name=name)
        self.network = [
            tf.keras.layers.Dense(
                unit,
                activation=activation,
                kernel_initializer=kernel_initializer,
                bias_initializer="zeros",
                kernel_regularizer=kernel_regularizer,
                name=f"{name}_dense_{index}",
            )
            for index, unit in enumerate(units)
        ]

    def call(self, inputs):
        return reduce(lambda value, layer: layer(value), self.network, inputs)


class AdaTTSPExtractionLevel(tf.keras.layers.Layer):
    """一层 AdaTT-sp：全任务 Expert Gate 融合 + 本任务 Native 残差。

    本实现只有 CVR/Cost 两组任务专家，没有 Shared Expert。两个 Gate 都能看到
    2 * private_expert_num 个专家，但 Gate 的输入仍是各任务自己的上一层表示。
    NativeExpertLF 使用可训练线性系数融合本任务专家，并与 Gate 结果逐元素相加。
    """

    def __init__(
        self,
        private_expert_num,
        expert_units,
        activation,
        gate_temperature,
        native_residual_scale,
        kernel_initializer,
        kernel_regularizer,
        name,
    ):
        super().__init__(name=name)
        self.gate_temperature = gate_temperature
        self.native_residual_scale = native_residual_scale

        def experts(prefix, count):
            return [
                MLP(
                    expert_units,
                    activation,
                    kernel_initializer,
                    kernel_regularizer,
                    name=f"{name}_{prefix}_expert_{index}",
                )
                for index in range(count)
            ]

        self.cvr_experts = experts("cvr", private_expert_num)
        self.cost_experts = experts("cost", private_expert_num)

        # AdaTT-sp 的每个任务 Gate 都融合全部 CVR/Cost Expert。
        all_expert_num = 2 * private_expert_num
        self.cvr_gate = tf.keras.layers.Dense(
            all_expert_num,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=kernel_regularizer,
            name=f"{name}_cvr_gate_logits",
        )
        self.cost_gate = tf.keras.layers.Dense(
            all_expert_num,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=kernel_regularizer,
            name=f"{name}_cost_gate_logits",
        )

        # NativeExpertLF：本任务 Expert 的可训练线性融合系数。
        # 初始化为均匀平均，使训练初期两位 Native Expert 都能稳定进入残差路径。
        native_initializer = tf.keras.initializers.Constant(1.0 / private_expert_num)
        self.cvr_native_weights = self.add_weight(
            name=f"{name}_cvr_native_weights",
            shape=(private_expert_num,),
            initializer=native_initializer,
            regularizer=kernel_regularizer,
            trainable=True,
        )
        self.cost_native_weights = self.add_weight(
            name=f"{name}_cost_native_weights",
            shape=(private_expert_num,),
            initializer=native_initializer,
            regularizer=kernel_regularizer,
            trainable=True,
        )

    def _gate_mix(self, gate_inputs, all_expert_outputs, gate):
        # 线性 Gate -> temperature/Softmax -> 对全部任务 Expert 输出加权求和。
        weights = tf.nn.softmax(gate(gate_inputs) / self.gate_temperature, axis=-1)
        candidates = tf.stack(all_expert_outputs, axis=1)
        representation = tf.reduce_sum(
            candidates * tf.expand_dims(weights, axis=-1), axis=1
        )
        return representation, weights

    @staticmethod
    def _native_mix(native_outputs, native_weights):
        # NativeExpertLF 不使用 Softmax；线性系数允许模型学习 Native 残差的方向和幅度。
        candidates = tf.stack(native_outputs, axis=1)
        return tf.reduce_sum(
            candidates * tf.reshape(native_weights, [1, -1, 1]), axis=1
        )

    def call(self, inputs):
        cvr_inputs, cost_inputs = inputs

        # 每组 Native Expert 只接收自己任务上一层的表示。
        cvr_outputs = [expert(cvr_inputs) for expert in self.cvr_experts]
        cost_outputs = [expert(cost_inputs) for expert in self.cost_experts]

        # 两个 Gate 均可直接借用对方任务 Expert；候选顺序固定为 CVR 后 Cost。
        all_outputs = cvr_outputs + cost_outputs
        cvr_gate_mix, self.last_cvr_gate_weights = self._gate_mix(
            cvr_inputs, all_outputs, self.cvr_gate
        )
        cost_gate_mix, self.last_cost_gate_weights = self._gate_mix(
            cost_inputs, all_outputs, self.cost_gate
        )

        # Native 残差保证本任务自己的 Expert 始终存在一条直接进入输出的路径。
        cvr_native = self._native_mix(cvr_outputs, self.cvr_native_weights)
        cost_native = self._native_mix(cost_outputs, self.cost_native_weights)
        cvr_representation = (
            cvr_gate_mix + self.native_residual_scale * cvr_native
        )
        cost_representation = (
            cost_gate_mix + self.native_residual_scale * cost_native
        )
        return cvr_representation, cost_representation


class GateUsageAccumulator:
    """在线汇总 Gate 使用情况，不保存逐样本权重。"""

    def __init__(self, gate_name, expert_names, own_expert_indices):
        self.gate_name = gate_name
        self.expert_names = list(expert_names)
        self.expert_num = len(self.expert_names)
        self.own_expert_indices = tuple(own_expert_indices)
        self.borrowed_expert_indices = tuple(
            index for index in range(self.expert_num)
            if index not in self.own_expert_indices
        )
        self.sample_count = 0
        self.weight_sum = np.zeros(self.expert_num, dtype=np.float64)
        self.weight_square_sum = np.zeros(self.expert_num, dtype=np.float64)
        self.top1_count = np.zeros(self.expert_num, dtype=np.int64)
        self.max_weight_sum = 0.0
        self.normalized_entropy_sum = 0.0
        self.borrowed_weight_sum = 0.0
        self.borrowed_weight_square_sum = 0.0

    def update(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 2 or weights.shape[1] != self.expert_num:
            raise ValueError(
                f"{self.gate_name} weights shape mismatch: "
                f"expected [B, {self.expert_num}], got {weights.shape}"
            )

        batch_size = weights.shape[0]
        if batch_size == 0:
            return

        self.sample_count += batch_size
        self.weight_sum += weights.sum(axis=0)
        self.weight_square_sum += np.square(weights).sum(axis=0)
        top1_index = weights.argmax(axis=1)
        self.top1_count += np.bincount(
            top1_index, minlength=self.expert_num
        )
        self.max_weight_sum += weights.max(axis=1).sum()
        borrowed_weight = weights[:, self.borrowed_expert_indices].sum(axis=1)
        self.borrowed_weight_sum += borrowed_weight.sum()
        self.borrowed_weight_square_sum += np.square(borrowed_weight).sum()

        safe_weights = np.clip(weights, 1e-12, 1.0)
        entropy = -np.sum(safe_weights * np.log(safe_weights), axis=1)
        if self.expert_num > 1:
            entropy = entropy / np.log(self.expert_num)
        self.normalized_entropy_sum += entropy.sum()

    def print_summary(self, mode_name):
        if self.sample_count == 0:
            print(f"[{mode_name}] {self.gate_name}: no samples")
            return

        mean_weight = self.weight_sum / self.sample_count
        # 对每个 Expert 的 Gate 权重计算跨样本总体方差 E[w^2] - E[w]^2。
        sample_variance = np.maximum(
            self.weight_square_sum / self.sample_count - np.square(mean_weight),
            0.0,
        )
        top1_rate = self.top1_count / self.sample_count
        avg_max_weight = self.max_weight_sum / self.sample_count
        normalized_entropy = self.normalized_entropy_sum / self.sample_count
        mean_borrowed_weight = self.borrowed_weight_sum / self.sample_count
        borrowed_weight_variance = max(
            self.borrowed_weight_square_sum / self.sample_count
            - mean_borrowed_weight ** 2,
            0.0,
        )

        def format_by_expert(values):
            return ", ".join(
                f"{name}={value:.4f}"
                for name, value in zip(self.expert_names, values)
            )

        print(f"\n[{mode_name}] {self.gate_name} Usage")
        print(f"  mean_weight: {format_by_expert(mean_weight)}")
        print(f"  sample_variance: {format_by_expert(sample_variance)}")
        print(f"  mean_sample_variance: {sample_variance.mean():.6f}")
        print(f"  top1_rate:   {format_by_expert(top1_rate)}")
        print(f"  avg_max_weight: {avg_max_weight:.4f}")
        print(f"  normalized_entropy: {normalized_entropy:.4f}")
        print(f"  mean_cross_task_borrowed_weight: {mean_borrowed_weight:.4f}")
        print(f"  cross_task_borrowed_weight_variance: {borrowed_weight_variance:.6f}")


def find_adatt_levels(model):
    """返回当前模型中的 AdaTT-sp extraction levels。"""
    levels = [
        layer for layer in model.submodules
        if isinstance(layer, AdaTTSPExtractionLevel)
    ]
    return sorted(levels, key=lambda layer: layer.name)


def build_adatt_gate_usage(levels):
    """按 AdaTT-sp 固定的 CVR Expert + Cost Expert 顺序创建统计器。"""
    level_gate_usage = []
    for level in levels:
        private_num = len(level.cvr_experts)
        level_name = level.name
        all_expert_names = (
            [f"cvr_native_{index}" for index in range(private_num)]
            + [f"cost_native_{index}" for index in range(private_num)]
        )

        stats = {
            "cvr": GateUsageAccumulator(
                f"{level_name} CVR Gate",
                all_expert_names,
                own_expert_indices=range(private_num),
            ),
            "cost": GateUsageAccumulator(
                f"{level_name} Cost Gate",
                all_expert_names,
                own_expert_indices=range(private_num, 2 * private_num),
            ),
        }
        level_gate_usage.append((level, stats))
    return level_gate_usage


class EUENAdaTTSP(tf.keras.Model):
    """Two-level AdaTT-sp followed by the unchanged EUEN output heads."""

    def __init__(self, args):
        super().__init__(name="euen_adatt_sp")
        self.treats_num = args.treats_num
        self.head_activation = args.act_type
        self.kernel_initializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.05)
        self.kernel_regularizer = tf.keras.regularizers.l2(args.l2_reg)

        self.embedding_layer = IndexEmbedding(
            dense_fea_dim=args.DENSE_FEA_SIZE,
            embedding_dim=args.EMBEDDING_SIZE,
            sparse_fea_dim=args.PADDING_SIZE,
            name="index_embedding",
        )
        common_level_args = dict(
            private_expert_num=args.private_expert_num,
            activation=args.act_type,
            gate_temperature=args.gate_temperature,
            native_residual_scale=args.native_residual_scale,
            kernel_initializer=self.kernel_initializer,
            kernel_regularizer=self.kernel_regularizer,
        )
        self.level_1 = AdaTTSPExtractionLevel(
            **common_level_args,
            # 第一层：每任务 2 个 3784 -> 1024 -> 512 Expert，输出两路 [B,512]。
            expert_units=args.level1_expert_units,
            name="adatt_level_1",
        )
        self.level_2 = AdaTTSPExtractionLevel(
            **common_level_args,
            # 第二层：每任务 2 个 512 -> 512 Expert；继续全专家融合 + Native残差。
            expert_units=args.level2_expert_units,
            name="adatt_level_2",
        )

        self.c_head = self._make_head("control", args.hc_dim)
        self.u_head = [self._make_head(f"uplift_{index + 1}", args.hu_dim) for index in range(self.treats_num)]
        self.cost_head = [self._make_head(f"cost_{index + 1}", args.hu_dim) for index in range(self.treats_num)]

    def _make_head(self, name, first_dim):
        units = [first_dim, first_dim // 2, first_dim // 4, 1]
        activations = [self.head_activation, self.head_activation, self.head_activation, None]
        return [
            tf.keras.layers.Dense(
                unit,
                activation=activation,
                kernel_initializer=self.kernel_initializer,
                bias_initializer="zeros",
                kernel_regularizer=self.kernel_regularizer,
                name=f"{name}_dense_{index}",
            )
            for index, (unit, activation) in enumerate(zip(units, activations))
        ]

    def call(self, inputs):
        input_index = tf.cast(inputs[:, 0::2], tf.int64) - 1
        embedding = self.embedding_layer(input_index)

        # Level 1：相同 embedding 进入两组 Native Experts；两个 Gate 都融合全部4个专家。
        cvr_level_1, cost_level_1 = self.level_1((embedding, embedding))
        # Level 2：各任务上一层表示进入自己的 Expert/Gate，再执行动态互借和Native残差。
        cvr_representation, cost_representation = self.level_2(
            (cvr_level_1, cost_level_1)
        )

        control = reduce(lambda value, layer: layer(value), self.c_head, cvr_representation)
        uplift = [
            reduce(lambda value, layer: layer(value), head, cvr_representation)
            for head in self.u_head
        ]
        costs = [
            reduce(lambda value, layer: layer(value), head, cost_representation)
            for head in self.cost_head
        ]
        control_fixed = tf.stop_gradient(control)
        return (control, control_fixed, *uplift, *costs)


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
    data_loss_values = []
    regularization_loss_values = []
    collect_predictions = collect_predictions or (not train)

    mode_str = 'train' if train else test
    epoch_str = f"Epoch {epoch_num}" if epoch_num is not None else ""
    mode_name = f"{epoch_str} {mode_str}".strip()
    log_interval = getattr(args, 'log_interval', 100)
    debug_token_check = getattr(args, 'debug_token_check', False)
    epoch_start_time = time.time()

    # 使用同一次前向的 Gate 权重做流式统计，不保存全量逐样本矩阵。
    adatt_levels = find_adatt_levels(model)
    level_gate_usage = build_adatt_gate_usage(adatt_levels)
    if not level_gate_usage:
        print(
            f"[{mode_name}] Gate Usage skipped: AdaTT-sp Python layers were not found. "
            "Prediction metrics are unaffected."
        )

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

                # kernel_regularizer 只会把正则项放入 model.losses；
                # 自定义训练循环必须显式加到优化目标中，L2 才真正生效。
                regularization_loss = (
                    tf.add_n(model.losses)
                    if model.losses
                    else tf.zeros((), dtype=loss1.dtype)
                )
                total_loss = loss1 + regularization_loss

            gradients = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            data_loss_values.append(float(loss1.numpy()))
            regularization_loss_values.append(float(regularization_loss.numpy()))
            loss_values.append(float(total_loss.numpy()))
        else:
            _, _, u_tau_1, u_tau_2, u_tau_3, u_tau_4, cost_1, cost_2, cost_3, cost_4 = model(inputs)

        # 使用同一次前向计算产生的 Gate 权重，不额外执行模型。
        for level, stats in level_gate_usage:
            stats["cvr"].update(level.last_cvr_gate_weights.numpy())
            stats["cost"].update(level.last_cost_gate_weights.numpy())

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
                print(
                    f'[{epoch_str} {mode_str}] Batch {batch_count}: '
                    f'{samples_processed} samples, {throughput:.0f} samples/sec | '
                    f'data_loss={loss1.numpy():.6f} | '
                    f'l2_loss={regularization_loss.numpy():.6f} | '
                    f'total_loss={total_loss.numpy():.6f}'
                )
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

    for _, stats in level_gate_usage:
        stats["cvr"].print_summary(mode_name)
        stats["cost"].print_summary(mode_name)

    # NativeExpertLF 不是 Gate，但同步打印其可训练线性系数便于检查残差幅度。
    for level in adatt_levels:
        print(f"\n[{mode_name}] {level.name} Native Residual")
        print(
            "  cvr_native_weights: "
            + ", ".join(f"{value:.4f}" for value in level.cvr_native_weights.numpy())
        )
        print(
            "  cost_native_weights: "
            + ", ".join(f"{value:.4f}" for value in level.cost_native_weights.numpy())
        )
        print(f"  native_residual_scale: {level.native_residual_scale:.4f}")

    mean_loss = float(np.mean(loss_values)) if loss_values else 0.0
    if train:
        mean_data_loss = float(np.mean(data_loss_values))
        mean_regularization_loss = float(np.mean(regularization_loss_values))
        print(f'data_loss_mean: {mean_data_loss}')
        print(f'l2_loss_mean: {mean_regularization_loss}')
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
        return df, mean_auuc, loss1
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

def valid_distribution(args, model=None):
    # 训练结束时传入恢复了 best weights 的 Python 模型，才能继续读取 Gate 权重。
    if model is None:
        model = tf.keras.models.load_model(args.model_save_path)
    test_dataset = load_from_tfr("test", args)
    df = predict_or_train_data_auuc(args, model, test_dataset, test='test', train=False, valid_distribution=True)
    pcoc_results, cal_n_results = evaluate_pcoc_and_cal_n(df, args)

def evaluation_train(args, model=None):
    if model is None:
        model = tf.keras.models.load_model(args.model_save_path)
    test_dataset = load_from_tfr("test", args)
    df, mean_auuc = predict_or_train_data_auuc(args, model, test_dataset, test='test', train=False, valid_distribution=False)
    print('test_mean_auuc:', mean_auuc)
    ite_columns = ['predict_delta_cvr_1', 'predict_delta_cvr_2', 'predict_delta_cvr_3', 'predict_delta_cvr_4']
    for ite_column in ite_columns:
        stats_new75 = simple_gap_delta_cvr(df, prob_col=ite_column, label_col='label')


def parse_args():
    parser = argparse.ArgumentParser(description="EUEN with two-level AdaTT-sp on v6, iteration 02")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--PADDING_SIZE", type=int, default=473)
    parser.add_argument("--DENSE_FEA_SIZE", type=int, default=3500)
    parser.add_argument("--EMBEDDING_SIZE", type=int, default=8)
    parser.add_argument("--BATCH_SIZE", type=int, default=2048)
    parser.add_argument("--LEARNING_RATE", type=float, default=0.0001)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--train_start_dt", type=str, default="20250106")
    parser.add_argument("--train_end_dt", type=str, default="20250106")
    parser.add_argument("--test_dt", type=str, default="20250118")
    parser.add_argument("--version", type=str, default="euen_adatt_sp_v6_02")
    parser.add_argument("--hc_dim", type=int, default=256)
    parser.add_argument("--hu_dim", type=int, default=256)
    parser.add_argument("--treats_num", type=int, default=4)
    parser.add_argument("--l2_reg", type=float, default=1e-6)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--act_type", type=str, default="relu")
    # 每个任务在每一层拥有的 Native Expert 数；启动命令固定使用 2。
    parser.add_argument("--private_expert_num", type=int, default=2)
    # 第一层每个 Expert 为两层 MLP：3784 -> 1024 -> 512。
    parser.add_argument(
        "--level1_expert_units", type=parse_units, default=parse_units("1024,512")
    )
    # 第二层每个 Expert 为单层 MLP：512 -> 512。
    parser.add_argument(
        "--level2_expert_units", type=parse_units, default=parse_units("512")
    )
    parser.add_argument("--gate_temperature", type=float, default=1.0)
    # NativeExpertLF 加到 Gate 融合结果时的固定倍率；1.0 对应标准直接相加。
    parser.add_argument("--native_residual_scale", type=float, default=1.0)
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--percentage", type=float, default=0.1)
    parser.add_argument("--saveDir", type=str)
    parser.add_argument("--fromPretrained", action="store_true")
    parser.add_argument("--scheduleDt", type=str, default="")
    parser.add_argument("--startDate", type=str, default="20250102")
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
    args = parser.parse_args()
    if args.gate_temperature <= 0:
        parser.error("--gate_temperature must be > 0")
    if args.private_expert_num <= 0:
        parser.error("--private_expert_num must be > 0")
    if args.native_residual_scale < 0:
        parser.error("--native_residual_scale must be >= 0")
    return args


def run(args):
    global optimizer
    setup_gpu(args.gpu)
    print("Parsed arguments:")
    print(args)
    print(
        "AdaTT-sp structure: "
        f"2 levels, {args.private_expert_num} CVR native experts + "
        f"{args.private_expert_num} Cost native experts per level, "
        "no shared expert, no raw-input shortcut; "
        f"native_residual_scale={args.native_residual_scale}"
    )

    train_dataset = load_from_tfr("train", args)
    train_eval_dataset = load_from_tfr("train_eval", args)
    valid_dataset = None if args.skip_eval else load_from_tfr("valid", args)

    architecture = EUENAdaTTSP(args)
    input_len = args.PADDING_SIZE * 2
    inputs = tf.keras.Input(shape=(input_len,), name="input_feature")
    outputs = architecture(inputs)
    output_names = [
        "control", "control_logit_fix", "uplift_1", "uplift_2", "uplift_3",
        "uplift_4", "cost_1", "cost_2", "cost_3", "cost_4",
    ]
    named_outputs = [
        tf.keras.layers.Lambda(lambda value: value, name=name)(output)
        for name, output in zip(output_names, outputs)
    ]
    model = tf.keras.Model(inputs=inputs, outputs=named_outputs, name="euen_adatt_sp_two_level_v6")
    # 与 EUEN 基线保持一致：只确认模型已构建，不向日志输出完整结构。
    print("Model built")

    optimizer = tf.keras.optimizers.Adam(learning_rate=args.LEARNING_RATE)
    best_mean_auuc = -float("inf")
    best_epoch = 0
    # 保留最佳 epoch 的 Python 模型权重，最终 test 时可读取各 AdaTT Gate 的权重。
    best_weights = None
    no_improvement_count = 0

    for epoch in range(args.num_epochs):
        epoch_number = epoch + 1
        print(f"\n[{get_beijing_time_str()}] ========== Epoch {epoch_number} 开始 ==========")
        _, _, total_loss = predict_or_train_data_auuc(
            args, model, train_dataset, test="train", train=True,
            valid_distribution=False, epoch_num=epoch_number, collect_predictions=False,
        )
        print(f"Epoch {epoch_number}, Total Loss: {total_loss}")

        train_df, train_auuc = predict_or_train_data_auuc(
            args, model, train_eval_dataset, test="train_eval", train=False,
            valid_distribution=False, epoch_num=epoch_number,
        )
        print("final_train_mean_auuc:", train_auuc)
        del train_df

        if args.skip_eval:
            stop_metric = float(epoch)
        else:
            val_df, stop_metric = predict_or_train_data_auuc(
                args, model, valid_dataset, test="val", train=False,
                valid_distribution=False, epoch_num=epoch_number,
            )
            del val_df
            print("early_stop_mean_auuc:", stop_metric)

        model.save(f"{args.model_save_path}_epoch{epoch_number}")
        if stop_metric > best_mean_auuc:
            best_mean_auuc = stop_metric
            best_epoch = epoch_number
            no_improvement_count = 0
            model.save(args.model_save_path)
            best_weights = model.get_weights()
            print(f"Best model updated at epoch {epoch_number}")
        else:
            no_improvement_count += 1
            if no_improvement_count >= args.patience:
                print(f"Early stopping at epoch {epoch_number}")
                break

    print("Best mean AUUC_val:", best_mean_auuc)
    print("Best epoch:", best_epoch)
    if not args.skip_eval:
        if best_weights is not None:
            model.set_weights(best_weights)
            print(f"Restored best epoch {best_epoch} weights for final test Gate statistics")
        evaluation_train(args, model=model)
        valid_distribution(args, model=model)


if __name__ == "__main__":
    run(parse_args())

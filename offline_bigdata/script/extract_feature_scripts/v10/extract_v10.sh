#!/bin/bash
# 注意：运行需要在 extract_feature_scripts 目录下。
# 用途：复用 v11 train/valid 和 v11 特征配置，只抽取 v10 test TFRecord。
#
# v11 train：2026-07-16 ~ 2026-10-13
# v11 valid：2026-10-14 ~ 2026-10-19
# v11 test：2026-10-27 ~ 2026-11-09
#
# 运行方式：
#   cd /nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wwt/offline_bigdata/script/extract_feature_scripts
#   nohup ./v10/extract_v10.sh test > extract_v10_test_1027_1109.log 2>&1 &
#   tail -f ./extract_v10_test_1027_1109.log

exec_date='20261118'
run_mode='client'
feature_version='v10'
stage=${1:-test}

if [ "${stage}" != "test" ]; then
    echo "Usage: $0 [test]"
    exit 1
fi

# parser / feature_list 固定使用 v11 train 版配置。
config_version='v11'
parser_stage='train'
parser_file="./feature_confs/${config_version}/parser_${config_version}_${parser_stage}.conf"
feature_list_file="./feature_confs/${config_version}/feature_${config_version}_${parser_stage}.conf"

# SQL 和输出目录使用 v10 test，避免覆盖 v11 的数据。
sql_file="./sqls/${feature_version}/feature_${feature_version}_${stage}.sql"
hdfs_work_space="/user/prod_growstrategy/tmp/wwt/${feature_version}/${stage}"
partition=100

cd ../

sh ./run_trans2tfr_spark32.sh \
    ${exec_date} \
    ${run_mode} \
    ${parser_file} \
    ${feature_list_file} \
    ${sql_file} \
    ${hdfs_work_space} \
    ${partition}

# HDFS 输出：/user/prod_growstrategy/tmp/wwt/v10/test/2026/11/17
# 检查示例：
#   hdfs dfs -ls /user/prod_growstrategy/tmp/wwt/v10/test/2026/11/17/part-* | wc -l
# 下载示例：
#   cd /nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/
#   mkdir -p wwt/v10/test_1027_1109
#   hdfs dfs -get /user/prod_growstrategy/tmp/wwt/v10/test/2026/11/18/* wwt/v10/test_1027_1109

# 注意：运行需要在 extract_feature_scripts 目录下。
# 用途：抽取 v9 train/valid/test TFRecord。
#
# v9 数据窗口：
#   train：2026-07-16 ~ 2026-10-13（排除 2026-08-02、2026-08-08、2026-08-09+1001-1012）
#   valid：2026-10-14 ~ 2026-10-19
#   test ：2026-10-20 ~ 2026-11-02
#
# 样本口径继承 v5/v6：
#   train 使用 finish_all_cnt/finish_cnt_7d 筛选；
#   valid/test 不使用该筛选，保留完整评价样本。
#
# feature/parser：固定使用 v11 train 配置，保证 train/valid/test 特征空间一致。
# exec_date：和 gen_feature_conf_v11.sh 的 exec_dt=2026-11-18 保持一致，
#            用于输出 HDFS 分区和 BIZ_DATE_LINE 参数，不按 split 日期窗口变化。
#
# 运行方式：
#   cd /nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wwt/offline_bigdata/script/extract_feature_scripts
#   chmod +x v11/extract_v11.sh
#   nohup ./v11/extract_v11.sh train > extract_v11_train.log 2>&1 &
#   nohup ./v11/extract_v11.sh valid > extract_v11_valid.log 2>&1 &
#   nohup ./v11/extract_v11.sh test  > extract_v11_test.log 2>&1 &

exec_date='20261118'
run_mode='client'
feature_version='v11'
stage=${1:-train}

if [ "${stage}" != "train" ] && [ "${stage}" != "valid" ] && [ "${stage}" != "test" ]; then
    echo "Usage: $0 [train|valid|test]"
    exit 1
fi

# parser / feature_list 固定使用 train 版配置。
parser_stage='train'
parser_file="./feature_confs/${feature_version}/parser_${feature_version}_${parser_stage}.conf"
feature_list_file="./feature_confs/${feature_version}/feature_${feature_version}_${parser_stage}.conf"

# SQL 和写入目录按 stage 区分。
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

echo "clean up..."
rm -f ./*.conf

# 输出路径：
#   train: /user/prod_growstrategy/tmp/wwt/v11/train/2026/11/18
#   valid: /user/prod_growstrategy/tmp/wwt/v11/valid/2026/11/18
#   test : /user/prod_growstrategy/tmp/wwt/v11/test/2026/11/18
#
# 检查示例：
#   hdfs dfs -ls /user/prod_growstrategy/tmp/wwt/v11/train/2026/11/18/part-* | wc -l
#   hdfs dfs -ls /user/prod_growstrategy/tmp/wwt/v11/valid/2026/11/18/part-* | wc -l
#   hdfs dfs -ls /user/prod_growstrategy/tmp/wwt/v11/test/2026/11/18/part-* | wc -l
#
# 下载示例：
#   cd /nfs/dataset-ofs-385-143496/yangliu/yangliu_data/tfrecord_cache/euen_010203/
#   mkdir -p wwt/v11/train_0716_1013
#   mkdir -p wwt/v11/valid_1014_1019
#   mkdir -p wwt/v11/test_1020_1102
#
#   hdfs dfs -get /user/prod_growstrategy/tmp/wwt/v11/train/2026/11/18/* wwt/v11/train_0716_1013
#   hdfs dfs -get /user/prod_growstrategy/tmp/wwt/v11/valid/2026/11/18/* wwt/v11/valid_1014_1019
#   hdfs dfs -get /user/prod_growstrategy/tmp/wwt/v11/test/2026/11/18/* wwt/v11/test_1020_1102

#    
#
# 查询 app_id：
#   grep -o "application_[0-9_]*" extract_v9_${stage}.log | tail -1
#
# 杀死 Yarn 任务：
#   yarn application -kill application_xxx
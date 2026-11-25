
本版本只拉长 v6 的日期周期，不改特征、treatment、label、cost 或样本筛选口径。

- train：2026-07-16 ~ 2026-10-13（排除 2026-08-02、2026-08-08、2026-08-09 + 1001-1012）
- valid：2026-10-14 ~ 2026-10-19（6 天）
- test：2026-10-20 ~ 2026-11-02（14 天）

配置口径：

- 特征：继承 v6 五个特征块，共 473 个 sparse features。
- token：继承 v6 的 15 个 token。
- `label = finish_cnt_7d`，`exp_label` 及 `cost_7d` 算法不变。
- treatment：`control_group=0`，四个 T 组仍映射为 1~4。
- valid/test 复用 train 生成的 feature/parser conf。

生成 train 配置：


cd /nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wwt/offline_bigdata/script/feature_confs/v11
chmod +x gen_feature_conf_v11.sh
nohup ./gen_feature_conf_11.sh > feature_conf_v11.log 2>&1 &
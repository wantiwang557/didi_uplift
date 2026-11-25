
本版本只拉长 v6 的日期周期，不改特征、treatment、label、cost 或样本筛选口径。

- train：2026-07-16 ~ 2026-10-13（自然日 90 天；排除 2026-08-02、2026-08-08、2026-08-09 后实际 87 天）
- valid：2026-10-14 ~ 2026-10-19（6 天）
- test：2026-10-20 ~ 2026-11-02（14 天）

配置口径：

- 特征：继承 v6 五个特征块，共 473 个 sparse features。
- token：继承 v6 的 15 个 token。
- `label = finish_cnt_7d`，`exp_label` 及 `cost_7d` 算法不变。
- treatment：`control_group=0`，四个 T 组仍映射为 1~4。
- valid/test 复用 train 生成的 feature/parser conf。
- 旧 v6 valid/test 末尾漏了 train 使用的 `finish_all_cnt` 样本筛选；v9 已补齐，保证三个 split 口径一致。

生成 train 配置：


cd /nfs/dataset-ofs-385-143496/yangliu/lite-fea-workspace/wwt/offline_bigdata/script/feature_confs/v9
chmod +x gen_feature_conf_v9.sh
nohup ./gen_feature_conf_v9.sh > feature_conf_v9.log 2>&1 &
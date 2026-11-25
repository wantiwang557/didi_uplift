#!/usr/bin/env python3
"""Compare sg C&T1 and sg C Test raw AUUC summaries without bootstrap.

Run after both models for the same data version have finished.

v5:
python compare_raw_auuc.py \
  --sg_c_t1 ./run_logs/auuc_summaries/euen_4t_02_sg_c_t1_v5_train_0511_0821_valid_0822_0827_test_0828_0910_raw_auuc_test_auuc_summary.json \
  --sg_c ./run_logs/auuc_summaries/euen_4t_02_sg_c_v5_train_0511_0821_valid_0822_0827_test_0828_0910_raw_auuc_test_auuc_summary.json

v6:
python compare_raw_auuc.py \
  --sg_c_t1 ./run_logs/auuc_summaries/euen_4t_02_sg_c_t1_v6_train_0716_0821_valid_0822_0827_test_0828_0910_raw_auuc_test_auuc_summary.json \
  --sg_c ./run_logs/auuc_summaries/euen_4t_02_sg_c_v6_train_0716_0821_valid_0822_0827_test_0828_0910_raw_auuc_test_auuc_summary.json

v9:
python compare_raw_auuc.py \
  --sg_c_t1 ./run_logs/auuc_summaries/euen_4t_02_sg_c_t1_v9_train_0716_1013_valid_1014_1019_test_1020_1102_raw_auuc_test_auuc_summary.json \
  --sg_c ./run_logs/auuc_summaries/euen_4t_02_sg_c_v9_train_0716_1013_valid_1014_1019_test_1020_1102_raw_auuc_test_auuc_summary.json
"""

import argparse
import json
import math


PAIR_ORDER = ["T2_vs_T1", "T3_vs_T1", "T4_vs_T1"]


def load_summary(path):
    with open(path, "r", encoding="utf-8") as reader:
        payload = json.load(reader)
    pairs = {item["pair"]: item for item in payload.get("pairs", [])}
    missing = set(PAIR_ORDER) - set(pairs)
    if missing:
        raise ValueError(f"{path} missing pairs: {sorted(missing)}")
    return payload.get("version", path), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sg_c_t1", required=True, help="sg C&T1 Test AUUC summary JSON")
    parser.add_argument("--sg_c", required=True, help="sg C Test AUUC summary JSON")
    args = parser.parse_args()

    version_a, pairs_a = load_summary(args.sg_c_t1)
    version_b, pairs_b = load_summary(args.sg_c)
    print(f"sg C&T1: {version_a}")
    print(f"sg C:    {version_b}")
    print("Difference sign: raw_AUUC(sg C&T1) - raw_AUUC(sg C)")

    for pair_name in PAIR_ORDER:
        a = pairs_a[pair_name]
        b = pairs_b[pair_name]
        for field in ("n_treatment", "n_control"):
            if int(a[field]) != int(b[field]):
                raise ValueError(f"{pair_name} mismatched {field}: {a[field]} vs {b[field]}")
        if not math.isclose(float(a["delta_mean_label"]), float(b["delta_mean_label"]),
                            rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"{pair_name} mean-label difference mismatch; the Test datasets are not aligned"
            )

        raw_a = float(a["raw_auuc"])
        raw_b = float(b["raw_auuc"])
        print(
            f"{pair_name}: n_t={a['n_treatment']}, n_c={a['n_control']}, "
            f"mean_label_t={float(a['mean_label_treatment']):.8f}, "
            f"mean_label_t1={float(a['mean_label_control']):.8f}, "
            f"delta_mean_label={float(a['delta_mean_label']):.8f}; "
            f"raw_AUUC_sg_c_t1={raw_a:.8f}, raw_AUUC_sg_c={raw_b:.8f}, "
            f"raw_AUUC_diff={raw_a - raw_b:.8f}; "
            f"normalized_sg_c_t1={float(a['normalized_auuc']):.8f}, "
            f"normalized_sg_c={float(b['normalized_auuc']):.8f}"
        )


if __name__ == "__main__":
    main()

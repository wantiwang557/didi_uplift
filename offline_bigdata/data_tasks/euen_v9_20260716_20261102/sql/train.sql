SELECT
    fin_order_wxmini_28d
    ,group_name_eve
    ,t.pid, t.oneid
    ,send_cnt, send_success_cnt, send_cost, remind_cost, coupon_cost
    ,dau_cnt
    ,finish_cnt_7d as label
    ,if(nvl(send_success_cnt_t, 0) > 0 or nvl(outcall_success_cnt, 0) > 0, 1, 0) as exp_label
    ,cost_7d
    ,case
        when group_name_eve = '10元留存5张3' then 4
        when group_name_eve = '留存6张5元' then 3
        when group_name_eve = '8元留存5张3' then 2
        when group_name_eve = '留存6张3元' then 1
        when group_name_eve = 'control_group' then 0
        else null
    end as fake_treatment_id
    ,'train' as flag
    ,t.dt as label_dt
    -- sirius画像特征
    ,t.sirius_city_id
    ,t.dm_user_base_oneid_info_didi_silent_days
    ,t.dm_user_base_oneid_info_didi_active_days
    ,cast(dm_user_base_oneid_info_last_use_htm as int) as dm_user_base_oneid_info_last_use_htm
    ,cast(dm_user_base_oneid_info_last_use_btls as int) as dm_user_base_oneid_info_last_use_btls
    ,t.dm_user_base_oneid_info_car_days
    ,case when dm_user_base_oneid_info_phone_os_type = 'ios' then 2
        when dm_user_base_oneid_info_phone_os_type = 'android' then 1
        else 0
    end as dm_user_base_oneid_info_phone_os_type
    ,cast(dm_user_base_oneid_info_phone_model as int) as dm_user_base_oneid_info_phone_model
    ,t.dm_user_base_oneid_info_oneid_create_days
    ,t.dm_user_base_oneid_info_oneid_openid_num
    ,t.dm_user_base_oneid_info_oneid_record_num
    ,cast(dm_user_base_oneid_info_oneid_has_rnid as int) as dm_user_base_oneid_info_oneid_has_rnid
    ,cast(dm_user_base_oneid_info_oneid_status as int) as dm_user_base_oneid_info_oneid_status
    ,cast(dm_user_vzt_pub_rfmpeat_flag as int) as dm_user_vzt_pub_rfmpeat_flag
    ,t.dm_user_vzt_pub_rfmpeat_r_score
    ,t.dm_user_vzt_pub_rfmpeat_f_score
    ,t.dm_user_vzt_pub_rfmpeat_m_score
    ,t.dm_user_vzt_pub_rfmpeat_p_score
    ,t.dm_user_vzt_pub_rfmpeat_e_score
    ,t.dm_user_vzt_pub_rfmpeat_a_score
    ,t.dm_user_vzt_pub_rfmpeat_t_score
    ,t.dm_user_vzt_pub_rfmpeat_synth_score
    ,t.dm_user_vzt_pub_rfmpeat_r_rank
    ,t.dm_user_vzt_pub_rfmpeat_f_rank
    ,t.dm_user_vzt_pub_rfmpeat_m_rank
    ,t.dm_user_vzt_pub_rfmpeat_p_rank
    ,t.dm_user_vzt_pub_rfmpeat_e_rank
    ,t.dm_user_vzt_pub_rfmpeat_a_rank
    ,t.dm_user_vzt_pub_rfmpeat_t_rank
    ,t.dm_user_vzt_pub_rfmpeat_ut_r
    ,t.dm_user_vzt_pub_rfmpeat_ut_f
    ,t.dm_user_vzt_pub_rfmpeat_ut_p
    ,t.dm_user_vzt_pub_rfmpeat_ut_a
    ,t.dm_user_vzt_pub_rfmpeat_ut_t
    ,t.dm_user_vzt_pub_rfmpeat_ut_synth
    ,t.dm_user_vzt_pub_rfmpeat_kflw_r
    ,t.dm_user_vzt_pub_rfmpeat_kflw_f
    ,t.dm_user_vzt_pub_rfmpeat_kflw_p
    ,t.dm_user_vzt_pub_rfmpeat_kflw_a
    ,t.dm_user_vzt_pub_rfmpeat_kflw_t
    ,t.dm_user_vzt_pub_rfmpeat_kflw_synth
    ,t.dm_user_vzt_pub_rfmpeat_taxi_r
    ,t.dm_user_vzt_pub_rfmpeat_taxi_f
    ,t.dm_user_vzt_pub_rfmpeat_taxi_m
    ,t.dm_user_vzt_pub_rfmpeat_taxi_e
    ,t.dm_user_vzt_pub_rfmpeat_taxi_a
    ,t.dm_user_vzt_pub_rfmpeat_taxi_t
    ,t.dm_user_vzt_pub_rfmpeat_taxi_synth
    ,t.dm_user_vzt_pub_rfmpeat_netcar_r
    ,t.dm_user_vzt_pub_rfmpeat_netcar_f
    ,t.dm_user_vzt_pub_rfmpeat_netcar_m
    ,t.dm_user_vzt_pub_rfmpeat_netcar_p
    ,t.dm_user_vzt_pub_rfmpeat_netcar_e
    ,t.dm_user_vzt_pub_rfmpeat_netcar_a
    ,t.dm_user_vzt_pub_rfmpeat_netcar_t
    ,t.dm_user_vzt_pub_rfmpeat_netcar_synth
    ,t.dm_user_vzt_pub_rfmpeat_btls_r
    ,t.dm_user_vzt_pub_rfmpeat_btls_f
    ,t.dm_user_vzt_pub_rfmpeat_btls_m
    ,t.dm_user_vzt_pub_rfmpeat_btls_p
    ,t.dm_user_vzt_pub_rfmpeat_btls_e
    ,t.dm_user_vzt_pub_rfmpeat_btls_a
    ,t.dm_user_vzt_pub_rfmpeat_btls_t
    ,t.dm_user_vzt_pub_rfmpeat_btls_synth
    ,t.dm_user_vzt_pub_rfmpeat_htm_r
    ,t.dm_user_vzt_pub_rfmpeat_htm_f
    ,t.dm_user_vzt_pub_rfmpeat_htm_p
    ,t.dm_user_vzt_pub_rfmpeat_htm_e
    ,t.dm_user_vzt_pub_rfmpeat_htm_a
    ,t.dm_user_vzt_pub_rfmpeat_htm_t
    ,t.dm_user_vzt_pub_rfmpeat_htm_synth
    ,t.dm_user_vzt_pub_rfmpeat_dj_r
    ,t.dm_user_vzt_pub_rfmpeat_dj_f
    ,t.dm_user_vzt_pub_rfmpeat_dj_m
    ,t.dm_user_vzt_pub_rfmpeat_dj_p
    ,t.dm_user_vzt_pub_rfmpeat_dj_e
    ,t.dm_user_vzt_pub_rfmpeat_dj_a
    ,t.dm_user_vzt_pub_rfmpeat_dj_t
    ,t.dm_user_vzt_pub_rfmpeat_dj_synth
    ,t.dm_user_vzt_pub_rfmpeat_other_r
    ,t.dm_user_vzt_pub_rfmpeat_other_p
    ,t.dm_user_vzt_pub_rfmpeat_other_a
    ,t.dm_user_vzt_pub_rfmpeat_other_t
    ,cast(dm_user_deal_pub_rfm_flag as int) as dm_user_deal_pub_rfm_flag
    ,t.dm_user_deal_pub_rfm_r_score
    ,t.dm_user_deal_pub_rfm_m_score
    ,t.dm_user_deal_pub_rfm_r_rank
    ,t.dm_user_deal_pub_rfm_f_rank
    ,case when dm_user_deal_pub_rfm_rfm_importance = '重要' then 2
        when dm_user_deal_pub_rfm_rfm_importance = '一般' then 1
        else 0 
    end as dm_user_deal_pub_rfm_rfm_importance
    ,case when dm_user_deal_pub_rfm_rfm_value = '高价值' then 5
        when dm_user_deal_pub_rfm_rfm_value = '发展' then 4
        when dm_user_deal_pub_rfm_rfm_value = '保持' then 3
        when dm_user_deal_pub_rfm_rfm_value = '挽留' then 2
        else 1
    end as dm_user_deal_pub_rfm_rfm_value
    ,t.dm_user_deal_pub_rfm_first_pref_name
    ,t.dm_user_deal_pub_rfm_first_pref_score
    ,t.dm_user_deal_pub_rfm_second_pref_score
    ,t.dm_user_deal_pub_rfm_netcar_f
    ,t.dm_user_deal_pub_rfm_netcar_m
    ,t.dm_user_deal_pub_rfm_netcar_rfm_score
    ,t.dm_user_deal_pub_rfm_netcar_score_rank
    ,t.dm_user_deal_pub_rfm_taxi_f
    ,t.dm_user_deal_pub_rfm_taxi_m
    ,t.dm_user_deal_pub_rfm_taxi_rfm_score
    ,t.dm_user_deal_pub_rfm_taxi_score_rank
    ,t.dm_user_deal_pub_rfm_btls_r
    ,t.dm_user_deal_pub_rfm_btls_f
    ,t.dm_user_deal_pub_rfm_btls_m
    ,t.dm_user_deal_pub_rfm_btls_rfm_score
    ,case when dm_user_deal_pub_rfm_btls_rfm_class = '重要高价值' then 9
        when dm_user_deal_pub_rfm_btls_rfm_class = '重要发展' then 8
        when dm_user_deal_pub_rfm_btls_rfm_class = '重要保持' then 7
        when dm_user_deal_pub_rfm_btls_rfm_class = '重要挽留' then 6
        when dm_user_deal_pub_rfm_btls_rfm_class = '一般高价值' then 5
        when dm_user_deal_pub_rfm_btls_rfm_class = '一般发展' then 4
        when dm_user_deal_pub_rfm_btls_rfm_class = '一般保持' then 3
        when dm_user_deal_pub_rfm_btls_rfm_class = '一般挽留' then 2
        else 1
    end as dm_user_deal_pub_rfm_btls_rfm_class
    ,t.dm_user_deal_pub_rfm_btls_score_rank
    ,t.dm_user_deal_pub_rfm_htm_f
    ,t.dm_user_deal_pub_rfm_htm_m
    ,t.dm_user_deal_pub_rfm_htm_rfm_score
    ,t.dm_user_deal_pub_rfm_bus_r
    ,t.dm_user_deal_pub_rfm_bus_f
    ,t.dm_user_deal_pub_rfm_bus_rfm_score
    ,case when dm_user_deal_pub_rfm_bus_rfm_class = '一般高价值' then 5
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般发展' then 4
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般保持' then 3
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般挽留' then 2
        else 1
    end as dm_user_deal_pub_rfm_bus_rfm_class
    ,t.dm_user_deal_pub_rfm_bus_score_rank
    ,cast(dm_user_mkt_netcar_ordacc_flag as int) as dm_user_mkt_netcar_ordacc_flag
    ,t.dm_user_mkt_netcar_ordacc_jie_call_decay
    ,t.dm_user_mkt_netcar_ordacc_jie_finish_order_ratio
    ,t.dm_user_mkt_netcar_ordacc_jie_last_second_call_day
    ,t.dm_user_mkt_netcar_ordacc_jie_pay_finish_time_diff_max
    ,t.dm_user_mkt_netcar_ordacc_jie_pay_finish_time_diff_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_spend_per_kilo_min
    ,t.dm_user_mkt_netcar_ordacc_jie_actual_amt_max
    ,t.dm_user_mkt_netcar_ordacc_jie_actual_amt_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_fee_diff_max
    ,t.dm_user_mkt_netcar_ordacc_jie_fee_diff_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_subsidy_c_order_ratio
    ,t.dm_user_mkt_netcar_ordacc_jie_subsidy_c_max
    ,t.dm_user_mkt_netcar_ordacc_jie_subsidy_c_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_gmv_max
    ,t.dm_user_mkt_netcar_ordacc_jie_gmv_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_order_charge_dis_max
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_charge_dur_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_driver_wait_get_on_time_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_order_charge_dis_sub_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_start_distance_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_end_distance_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_real_time_answer_dur_mean
    ,t.dm_user_mkt_netcar_ordacc_jie_interval_week_mean
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_recored_days
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_cnt
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_std
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_cost_mean
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_mean
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_std
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate_mean
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate_std
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_no_subsidy_mean
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_no_subsidy_std
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_wilson_left
    ,t.dm_user_mkt_netcar_ordacc_gcsv2_wilson_right
    ,cast(dm_user_mkt_netcar_ordacc_gcsv2_gcs_rank_level as int) as dm_user_mkt_netcar_ordacc_gcsv2_gcs_rank_level
    ,cast(dm_user_behv_netcar_htpp_flag as int) as dm_user_behv_netcar_htpp_flag
    ,t.dm_user_behv_netcar_htpp_pas2dri_prob
    ,t.dm_user_behv_netcar_htpp_car_ewma
    ,t.dm_user_behv_netcar_htpp_car_avg
    ,t.dm_user_behv_netcar_htpp_car_d4
    ,t.dm_user_behv_netcar_htpp_car_d3
    ,t.dm_user_behv_netcar_htpp_car_d2
    ,t.dm_user_behv_netcar_htpp_car_d1
    ,cast(dm_user_behv_netcar_htpp_car_is_churn as int) as dm_user_behv_netcar_htpp_car_is_churn
    ,t.dm_user_behv_netcar_htpp_taxi_score
    ,t.dm_user_behv_netcar_htpp_kflw_score
    ,t.dm_user_behv_netcar_htpp_fast_score
    ,t.dm_user_behv_netcar_htpp_aplus_score
    ,t.dm_user_behv_netcar_htpp_tehui_score
    ,t.dm_user_behv_netcar_htpp_pc_score
    ,t.dm_user_behv_netcar_htpp_uber_score
    ,t.dm_user_behv_netcar_htpp_gulf_score
    ,t.dm_user_behv_netcar_htpp_luxr_score
    ,t.dm_user_behv_netcar_htpp_yc_score
    ,t.dm_user_behv_netcar_htpp_first_pd_score
    ,t.dm_user_behv_netcar_htpp_second_pd_score
    ,t.dm_user_behv_netcar_htpp_low_price
    ,t.dm_user_behv_netcar_htpp_up_price
    ,case when dm_user_behv_netcar_htpp_d7_desc = 'climb' then 3
        when dm_user_behv_netcar_htpp_d7_desc = 'stable' then 2
        when dm_user_behv_netcar_htpp_d7_desc = 'drop' then 1
        else 0 
    end as dm_user_behv_netcar_htpp_d7_desc
    ,t.dm_user_behv_netcar_htpp_d30_call_rank
    ,t.dm_user_behv_netcar_htpp_d90_call_rank
    ,t.dm_user_behv_netcar_htpp_d180_call_rank
    ,t.dm_user_behv_netcar_htpp_d370_call_rank
    ,t.dm_user_behv_netcar_htpp_prefer_hour
    ,cast(dm_user_mkt_biz_abst_flag as int) as dm_user_mkt_biz_abst_flag
    ,t.dm_user_mkt_biz_abst_hy_amt_mean
    ,t.dm_user_mkt_biz_abst_hy_car_types_divg
    ,cast(dm_user_mkt_biz_abst_htm_hm_used as int) as dm_user_mkt_biz_abst_htm_hm_used
    ,t.dm_user_mkt_biz_abst_netcar_call_finish_ratio
    ,t.dm_user_mkt_biz_abst_netcar_call_time_divg
    ,t.dm_user_mkt_biz_abst_netcar_start_grid_divg
    ,t.dm_user_mkt_biz_abst_netcar_end_grid_divg
    ,t.dm_user_mkt_biz_abst_netcar_dist_types_divg
    ,t.dm_user_mkt_biz_abst_netcar_pd_ctgs_divg
    ,cast(dm_user_mkt_biz_abst_netcar_agency_used as int) as dm_user_mkt_biz_abst_netcar_agency_used
    ,cast(dm_user_mkt_biz_abst_netcar_appt_used as int) as dm_user_mkt_biz_abst_netcar_appt_used
    -- 补贴环境
    ,t.user_pref_weekend_prefer_score
    ,t.user_base_home_company_distance
    ,case when user_pref_prefer_end = 'native' then 3
        when user_pref_prefer_end = 'mini' then 2
        when user_pref_prefer_end = 'uncertain' then 1
        else 0
    end as user_pref_prefer_end
    ,t.user_behv_mixin_native_pct
    ,t.user_behv_mixin_mini_pct
    ,t.user_behv_native_pct
    ,t.user_behv_mini_pct
    ,t.user_behv_native_pct_91d
    ,t.user_behv_mini_pct_91d
    ,t.user_behv_g_cnt
    ,t.user_behv_g_native_cnt
    ,t.user_behv_g_mini_cnt
    ,t.user_behv_cnt_91d
    ,t.user_behv_native_cnt_91d
    ,t.user_behv_mini_cnt_91d
    ,t.user_behv_coupon_spend_cn
    ,t.user_behv_coupon_spend_ratio
    ,t.user_behv_coupon_coupon_cn
    ,t.user_behv_coupon_max_amount
    ,t.user_behv_coupon_amount_span
    ,t.user_behv_coupon_min_discount
    ,t.user_behv_coupon_discount_span
    ,t.user_behv_avg_bubble_dist
    ,t.user_behv_min_bubble_dist
    -- 双端特征
    ,t.app_dau_label_1d
    ,t.app_bubble_num_1d
    ,t.app_call_order_num_1d
    ,t.app_finish_order_num_1d
    ,t.app_bubble_dis_max_1d
    ,t.app_bubble_dis_min_1d
    ,t.app_bubble_dis_avg_1d
    ,t.app_order_dis_max_1d
    ,t.app_order_dis_min_1d
    ,t.app_order_dis_avg_1d
    ,t.app_coupon_count_1d
    ,t.app_coupon_amount_1d
    ,t.app_coupon_cost_1d
    ,t.app_bubble_rate_1d
    ,t.app_call_order_rate_1d
    ,t.app_finish_order_rate_1d
    ,t.app_coupon_order_rate_1d
    ,t.app_coupon_cost_order_rate_1d
    ,t.xcx_dau_label_1d
    ,t.xcx_bubble_num_1d
    ,t.xcx_call_order_num_1d
    ,t.xcx_finish_order_num_1d
    ,t.xcx_bubble_dis_max_1d
    ,t.xcx_bubble_dis_min_1d
    ,t.xcx_bubble_dis_avg_1d
    ,t.xcx_order_dis_max_1d
    ,t.xcx_order_dis_min_1d
    ,t.xcx_order_dis_avg_1d
    ,t.xcx_coupon_count_1d
    ,t.xcx_coupon_amount_1d
    ,t.xcx_coupon_cost_1d
    ,t.xcx_bubble_rate_1d
    ,t.xcx_call_order_rate_1d
    ,t.xcx_finish_order_rate_1d
    ,t.xcx_coupon_order_rate_1d
    ,t.xcx_coupon_cost_order_rate_1d
    ,t.app_dau_label_7d
    ,t.app_bubble_num_7d
    ,t.app_call_order_num_7d
    ,t.app_finish_order_num_7d
    ,t.app_bubble_dis_max_7d
    ,t.app_bubble_dis_min_7d
    ,t.app_bubble_dis_avg_7d
    ,t.app_order_dis_max_7d
    ,t.app_order_dis_min_7d
    ,t.app_order_dis_avg_7d
    ,t.app_coupon_count_7d
    ,t.app_coupon_amount_7d
    ,t.app_coupon_cost_7d
    ,t.app_bubble_rate_7d
    ,t.app_call_order_rate_7d
    ,t.app_finish_order_rate_7d
    ,t.app_coupon_order_rate_7d
    ,t.app_coupon_cost_order_rate_7d
    ,t.xcx_dau_label_7d
    ,t.xcx_bubble_num_7d
    ,t.xcx_call_order_num_7d
    ,t.xcx_finish_order_num_7d
    ,t.xcx_bubble_dis_max_7d
    ,t.xcx_bubble_dis_min_7d
    ,t.xcx_bubble_dis_avg_7d
    ,t.xcx_order_dis_max_7d
    ,t.xcx_order_dis_min_7d
    ,t.xcx_order_dis_avg_7d
    ,t.xcx_coupon_count_7d
    ,t.xcx_coupon_amount_7d
    ,t.xcx_coupon_cost_7d
    ,t.xcx_bubble_rate_7d
    ,t.xcx_call_order_rate_7d
    ,t.xcx_finish_order_rate_7d
    ,t.xcx_coupon_order_rate_7d
    ,t.xcx_coupon_cost_order_rate_7d
    ,t.app_dau_label_14d
    ,t.app_bubble_num_14d
    ,t.app_call_order_num_14d
    ,t.app_finish_order_num_14d
    ,t.app_bubble_dis_max_14d
    ,t.app_bubble_dis_min_14d
    ,t.app_bubble_dis_avg_14d
    ,t.app_order_dis_max_14d
    ,t.app_order_dis_min_14d
    ,t.app_order_dis_avg_14d
    ,t.app_coupon_count_14d
    ,t.app_coupon_amount_14d
    ,t.app_coupon_cost_14d
    ,t.app_bubble_rate_14d
    ,t.app_call_order_rate_14d
    ,t.app_finish_order_rate_14d
    ,t.app_coupon_order_rate_14d
    ,t.app_coupon_cost_order_rate_14d
    ,t.xcx_dau_label_14d
    ,t.xcx_bubble_num_14d
    ,t.xcx_call_order_num_14d
    ,t.xcx_finish_order_num_14d
    ,t.xcx_bubble_dis_max_14d
    ,t.xcx_bubble_dis_min_14d
    ,t.xcx_bubble_dis_avg_14d
    ,t.xcx_order_dis_max_14d
    ,t.xcx_order_dis_min_14d
    ,t.xcx_order_dis_avg_14d
    ,t.xcx_coupon_count_14d
    ,t.xcx_coupon_amount_14d
    ,t.xcx_coupon_cost_14d
    ,t.xcx_bubble_rate_14d
    ,t.xcx_call_order_rate_14d
    ,t.xcx_finish_order_rate_14d
    ,t.xcx_coupon_order_rate_14d
    ,t.xcx_coupon_cost_order_rate_14d
    ,t.app_dau_label_28d
    ,t.app_bubble_num_28d
    ,t.app_call_order_num_28d
    ,t.app_finish_order_num_28d
    ,t.app_bubble_dis_max_28d
    ,t.app_bubble_dis_min_28d
    ,t.app_bubble_dis_avg_28d
    ,t.app_order_dis_max_28d
    ,t.app_order_dis_min_28d
    ,t.app_order_dis_avg_28d
    ,t.app_coupon_count_28d
    ,t.app_coupon_amount_28d
    ,t.app_coupon_cost_28d
    ,t.app_bubble_rate_28d
    ,t.app_call_order_rate_28d
    ,t.app_finish_order_rate_28d
    ,t.app_coupon_order_rate_28d
    ,t.app_coupon_cost_order_rate_28d
    ,t.xcx_dau_label_28d
    ,t.xcx_bubble_num_28d
    ,t.xcx_call_order_num_28d
    ,t.xcx_finish_order_num_28d
    ,t.xcx_bubble_dis_max_28d
    ,t.xcx_bubble_dis_min_28d
    ,t.xcx_bubble_dis_avg_28d
    ,t.xcx_order_dis_max_28d
    ,t.xcx_order_dis_min_28d
    ,t.xcx_order_dis_avg_28d
    ,t.xcx_coupon_count_28d
    ,t.xcx_coupon_amount_28d
    ,t.xcx_coupon_cost_28d
    ,t.xcx_bubble_rate_28d
    ,t.xcx_call_order_rate_28d
    ,t.xcx_finish_order_rate_28d
    ,t.xcx_coupon_order_rate_28d
    ,t.xcx_coupon_cost_order_rate_28d
    ,t.app_dau_label_60d
    ,t.app_bubble_num_60d
    ,t.app_call_order_num_60d
    ,t.app_finish_order_num_60d
    ,t.app_bubble_dis_max_60d
    ,t.app_bubble_dis_min_60d
    ,t.app_bubble_dis_avg_60d
    ,t.app_order_dis_max_60d
    ,t.app_order_dis_min_60d
    ,t.app_order_dis_avg_60d
    ,t.app_coupon_count_60d
    ,t.app_coupon_amount_60d
    ,t.app_coupon_cost_60d
    ,t.app_bubble_rate_60d
    ,t.app_call_order_rate_60d
    ,t.app_finish_order_rate_60d
    ,t.app_coupon_order_rate_60d
    ,t.app_coupon_cost_order_rate_60d
    ,t.xcx_dau_label_60d
    ,t.xcx_bubble_num_60d
    ,t.xcx_call_order_num_60d
    ,t.xcx_finish_order_num_60d
    ,t.xcx_bubble_dis_max_60d
    ,t.xcx_bubble_dis_min_60d
    ,t.xcx_bubble_dis_avg_60d
    ,t.xcx_order_dis_max_60d
    ,t.xcx_order_dis_min_60d
    ,t.xcx_order_dis_avg_60d
    ,t.xcx_coupon_count_60d
    ,t.xcx_coupon_amount_60d
    ,t.xcx_coupon_cost_60d
    ,t.xcx_bubble_rate_60d
    ,t.xcx_call_order_rate_60d
    ,t.xcx_finish_order_rate_60d
    ,t.xcx_coupon_order_rate_60d
    ,t.xcx_coupon_cost_order_rate_60d
    ,t.app_dau_label_120d
    ,t.app_bubble_num_120d
    ,t.app_call_order_num_120d
    ,t.app_finish_order_num_120d
    ,t.app_bubble_dis_max_120d
    ,t.app_bubble_dis_min_120d
    ,t.app_bubble_dis_avg_120d
    ,t.app_order_dis_max_120d
    ,t.app_order_dis_min_120d
    ,t.app_order_dis_avg_120d
    ,t.app_coupon_count_120d
    ,t.app_coupon_amount_120d
    ,t.app_coupon_cost_120d
    ,t.app_bubble_rate_120d
    ,t.app_call_order_rate_120d
    ,t.app_finish_order_rate_120d
    ,t.app_coupon_order_rate_120d
    ,t.app_coupon_cost_order_rate_120d
    ,t.xcx_dau_label_120d
    ,t.xcx_bubble_num_120d
    ,t.xcx_call_order_num_120d
    ,t.xcx_finish_order_num_120d
    ,t.xcx_bubble_dis_max_120d
    ,t.xcx_bubble_dis_min_120d
    ,t.xcx_bubble_dis_avg_120d
    ,t.xcx_order_dis_max_120d
    ,t.xcx_order_dis_min_120d
    ,t.xcx_order_dis_avg_120d
    ,t.xcx_coupon_count_120d
    ,t.xcx_coupon_amount_120d
    ,t.xcx_coupon_cost_120d
    ,t.xcx_bubble_rate_120d
    ,t.xcx_call_order_rate_120d
    ,t.xcx_finish_order_rate_120d
    ,t.xcx_coupon_order_rate_120d
    ,t.xcx_coupon_cost_order_rate_120d
    ,t.app_dau_label_180d
    ,t.app_bubble_num_180d
    ,t.app_call_order_num_180d
    ,t.app_finish_order_num_180d
    ,t.app_bubble_dis_max_180d
    ,t.app_bubble_dis_min_180d
    ,t.app_bubble_dis_avg_180d
    ,t.app_order_dis_max_180d
    ,t.app_order_dis_min_180d
    ,t.app_order_dis_avg_180d
    ,t.app_coupon_count_180d
    ,t.app_coupon_amount_180d
    ,t.app_coupon_cost_180d
    ,t.app_bubble_rate_180d
    ,t.app_call_order_rate_180d
    ,t.app_finish_order_rate_180d
    ,t.app_coupon_order_rate_180d
    ,t.app_coupon_cost_order_rate_180d
    ,t.xcx_dau_label_180d
    ,t.xcx_bubble_num_180d
    ,t.xcx_call_order_num_180d
    ,t.xcx_finish_order_num_180d
    ,t.xcx_bubble_dis_max_180d
    ,t.xcx_bubble_dis_min_180d
    ,t.xcx_bubble_dis_avg_180d
    ,t.xcx_order_dis_max_180d
    ,t.xcx_order_dis_min_180d
    ,t.xcx_order_dis_avg_180d
    ,t.xcx_coupon_count_180d
    ,t.xcx_coupon_amount_180d
    ,t.xcx_coupon_cost_180d
    ,t.xcx_bubble_rate_180d
    ,t.xcx_call_order_rate_180d
    ,t.xcx_finish_order_rate_180d
    ,t.xcx_coupon_order_rate_180d
    ,t.xcx_coupon_cost_order_rate_180d
    -- 有端
    ,t.clue_score
    ,t.clue_score_rank
    -- 券敏感
    ,t.coupon_sensitive

from
(
    select t1.*, t.finish_cnt_7d, t.send_success_cnt as send_success_cnt_t, t.outcall_success_cnt, t.cost_7d, sum(t.finish_cnt_7d) over(partition by t1.pid) as finish_all_cnt
    from
    (
        select 
            *
        from dm.ut_alg_flowback_msg_outcall_feature_train_di
        where 
            dt BETWEEN '2026-07-16' AND '2026-10-13' AND dt NOT IN ('2026-08-02','2026-08-08','2026-08-09')
            and dt >= '2026-03-02'
            and new_exp = '迭代流量'
            and ((group_name_eve in ('留存6张5元', '留存6张3元', '8元留存5张3', '10元留存5张3')) or (flowtree_group_name = 'DS空白' and group_name_eve = 'control_group'))
        
    ) t1
    join 
    (
        select 
            flowtree_group_name, group_name_eve, dt, pid, finish_cnt_7d, send_success_cnt, outcall_success_cnt
            ,cast((nvl(send_cost, 0.0) + nvl(send_remind_cost, 0.0)+ nvl(outcall_cost, 0.0)+ nvl(remind_cost, 0.0)+ nvl(msg_coupon_cost_7d, 0.0)+ nvl(outcall_coupon_cost_7d, 0.0)+ nvl(outcall_coupon2_cost_7d, 0.0)) as double) as cost_7d
        from dm.ut_alg_flowback_msg_outcall_label_v2_di
        where 
            dt BETWEEN '2026-07-16' AND '2026-10-13' AND dt NOT IN ('2026-08-02','2026-08-08','2026-08-09')
            and dt >= '2026-03-02'
            and new_exp = '迭代流量'
            and ((group_name_eve in ('留存6张5元', '留存6张3元', '8元留存5张3', '10元留存5张3')) or (flowtree_group_name = 'DS空白' and group_name_eve = 'control_group'))
        
    )t
    on t1.flowtree_group_name = t.flowtree_group_name
    and t1.group_name_eve = t.group_name_eve
    and t1.dt = t.dt
    and t1.pid = t.pid
) t

WHERE
    (finish_all_cnt > 0 and finish_cnt_7d > 0) or (finish_all_cnt = 0)

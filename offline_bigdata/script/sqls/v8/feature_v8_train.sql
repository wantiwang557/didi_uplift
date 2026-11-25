-- v8：EUEN 与 DFCL 共用的“用户 × 固定7天窗口”样本。
--
-- 业务口径：
-- 1. 同一用户同一天只有一条入组记录，且用户不会跨 treatment。
-- 2. 以2026-07-16为统一日历锚点，每7个自然日划分一个完整窗口。
-- 3. train/valid/test 都由完整7天窗口组成，周期不会跨 split。
-- 4. 窗口内有正记录：只保留一条正记录，依次优先外呼触达、短信触达、普通归因；
--    同一优先级有多条时保留日期最晚的一条。
-- 5. 窗口内全负：保留日期最晚的一条入组记录。
-- 6. label、cost、特征都取最终代表行本身，不跨行汇总。
-- 7. 对照组 cost_7d 固定为0。
--
-- 切分口径：
-- train取2026-07-16～2026-08-19，共5个完整周期。
-- valid取之后7天，test再取之后14天；各SQL只读取本 split，不读取未来 split。

with label_raw as (
    select
        cast(t.pid as string) as pid,
        to_date(t.dt) as dt,
        t.flowtree_group_name,
        t.group_name_eve,
        case
            when t.flowtree_group_name = 'DS空白' and t.group_name_eve = 'control_group' then 0
            when t.group_name_eve = '留存6张3元' then 1
            when t.group_name_eve = '8元留存5张3' then 2
            when t.group_name_eve = '留存6张5元' then 3
            when t.group_name_eve = '10元留存5张3' then 4
        end as treatment_id,
        t.finish_cnt_7d,
        coalesce(t.send_success_cnt, 0) as send_success_cnt,
        coalesce(t.outcall_success_cnt, 0) as outcall_success_cnt,
        case
            when t.flowtree_group_name = 'DS空白' and t.group_name_eve = 'control_group'
                then cast(0.0 as double)
            else cast(coalesce(t.send_cost, 0.0) + coalesce(t.send_remind_cost, 0.0)
                 + coalesce(t.outcall_cost, 0.0) + coalesce(t.remind_cost, 0.0)
                 + coalesce(t.msg_coupon_cost_7d, 0.0) + coalesce(t.outcall_coupon_cost_7d, 0.0)
                 + coalesce(t.outcall_coupon2_cost_7d, 0.0) as double)
        end as cost_7d
    from dm.ut_alg_flowback_msg_outcall_label_v2_di t
    where t.dt between '2026-07-16' and '2026-08-19'
      and t.dt not in ('2026-03-26', '2026-03-27', '2026-04-08', '2026-08-02', '2026-08-08', '2026-08-09')
      and t.pid is not null
      and t.new_exp = '迭代流量'
      and (t.group_name_eve in ('留存6张3元', '8元留存5张3', '留存6张5元', '10元留存5张3')
           or (t.flowtree_group_name = 'DS空白' and t.group_name_eve = 'control_group'))
),
cycle_rows as (
    -- 使用统一日历锚点切分，周期边界不会因为用户首次出现日期而变化。
    select r.*,
        cast(floor(datediff(dt, to_date('2026-07-16')) / 7) as int) as cycle_no,
        date_add(
            to_date('2026-07-16'),
            cast(floor(datediff(dt, to_date('2026-07-16')) / 7) as int) * 7
        ) as cycle_start_dt
    from label_raw r
),
ranked as (
    -- 每个用户×7天窗口只选择一条代表记录：有正选正，全负取末次入组。
    -- 多条正记录依次优先：外呼触达正记录 > 短信触达正记录 > 普通归因正记录；
    -- 同一优先级仍有多条时取日期最晚的一条。
    select c.*,
        date_add(cycle_start_dt, 6) as cycle_end_dt,
        count(*) over (
            partition by pid, cycle_no
        ) as cycle_member_cnt,
        sum(case when finish_cnt_7d > 0 then 1 else 0 end) over (
            partition by pid, cycle_no
        ) as cycle_positive_record_cnt,
        row_number() over (
            partition by pid, cycle_no
            order by
                case when finish_cnt_7d > 0 then 0 else 1 end,
                case
                    when finish_cnt_7d > 0 and outcall_success_cnt > 0 then 1
                    when finish_cnt_7d > 0 and send_success_cnt > 0 then 2
                    when finish_cnt_7d > 0 then 3
                    else 4
                end,
                dt desc,
                coalesce(finish_cnt_7d, -1) desc,
                flowtree_group_name,
                group_name_eve
        ) as keep_rank
    from cycle_rows c
    where finish_cnt_7d is not null and finish_cnt_7d >= 0
),
selected_keys as (
    -- 当前SQL只含完整train周期；label和cost均取代表行本身。
    select r.*,
        case
            when finish_cnt_7d > 0 and outcall_success_cnt > 0 then 'outcall_success_positive'
            when finish_cnt_7d > 0 and send_success_cnt > 0 then 'sms_success_positive'
            when finish_cnt_7d > 0 then 'latest_attributed_positive'
            else 'latest_negative_entry'
        end as selected_priority_reason
    from ranked r
    where keep_rank = 1
      and dt between to_date('2026-07-16') and to_date('2026-08-19')
),
-- 读取当前 split 的原 v6 特征，并统计连接键对应的特征行数，防止连接放大样本。
feature_source as (
    select f.*,
        count(*) over (partition by pid, dt, flowtree_group_name, group_name_eve) as source_feature_row_cnt
    from dm.ut_alg_flowback_msg_outcall_feature_train_di f
    where dt between '2026-07-16' and '2026-08-19'
      and pid is not null and new_exp = '迭代流量'
      and (group_name_eve in ('留存6张3元', '8元留存5张3', '留存6张5元', '10元留存5张3')
           or (flowtree_group_name = 'DS空白' and group_name_eve = 'control_group'))
),
model_input as (
    -- 特征、标签和成本均连接到同一条代表记录；特征键必须唯一。
    select f.*, k.finish_cnt_7d, k.cost_7d,
        k.send_success_cnt as send_success_cnt_t,
        k.outcall_success_cnt
    from feature_source f
    inner join selected_keys k
        on cast(f.pid as string) = k.pid and to_date(f.dt) = k.dt
       and f.flowtree_group_name = k.flowtree_group_name
       and f.group_name_eve = k.group_name_eve
    where f.source_feature_row_cnt = 1
)
select --/*+ REPARTITION(100) */
    fin_order_wxmini_28d
    ,group_name_eve
    ,t.pid, t.oneid
    ,send_cnt, send_success_cnt, send_cost, remind_cost, coupon_cost
    ,dau_cnt
    -- 设置label
    ,finish_cnt_7d as label
    ,if(nvl(send_success_cnt_t, 0) > 0 or nvl(outcall_success_cnt, 0) > 0, 1, 0) as exp_label
    --,cast((nvl(remind_cost, 0.0) +  nvl(coupon_cost, 0.0)) as double) as cost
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
    ,sirius_city_id
    ,dm_user_base_oneid_info_didi_silent_days
    ,dm_user_base_oneid_info_didi_active_days
    ,cast(dm_user_base_oneid_info_last_use_htm as int) as dm_user_base_oneid_info_last_use_htm
    ,cast(dm_user_base_oneid_info_last_use_btls as int) as dm_user_base_oneid_info_last_use_btls
    ,dm_user_base_oneid_info_car_days
    ,case when dm_user_base_oneid_info_phone_os_type = 'ios' then 2
        when dm_user_base_oneid_info_phone_os_type = 'android' then 1
        else 0
    end as dm_user_base_oneid_info_phone_os_type
    ,cast(dm_user_base_oneid_info_phone_model as int) as dm_user_base_oneid_info_phone_model
    ,dm_user_base_oneid_info_oneid_create_days
    ,dm_user_base_oneid_info_oneid_openid_num
    ,dm_user_base_oneid_info_oneid_record_num
    ,cast(dm_user_base_oneid_info_oneid_has_rnid as int) as dm_user_base_oneid_info_oneid_has_rnid
    ,cast(dm_user_base_oneid_info_oneid_status as int) as dm_user_base_oneid_info_oneid_status
    ,cast(dm_user_vzt_pub_rfmpeat_flag as int) as dm_user_vzt_pub_rfmpeat_flag
    ,dm_user_vzt_pub_rfmpeat_r_score
    ,dm_user_vzt_pub_rfmpeat_f_score
    ,dm_user_vzt_pub_rfmpeat_m_score
    ,dm_user_vzt_pub_rfmpeat_p_score
    ,dm_user_vzt_pub_rfmpeat_e_score
    ,dm_user_vzt_pub_rfmpeat_a_score
    ,dm_user_vzt_pub_rfmpeat_t_score
    ,dm_user_vzt_pub_rfmpeat_synth_score
    ,dm_user_vzt_pub_rfmpeat_r_rank
    ,dm_user_vzt_pub_rfmpeat_f_rank
    ,dm_user_vzt_pub_rfmpeat_m_rank
    ,dm_user_vzt_pub_rfmpeat_p_rank
    ,dm_user_vzt_pub_rfmpeat_e_rank
    ,dm_user_vzt_pub_rfmpeat_a_rank
    ,dm_user_vzt_pub_rfmpeat_t_rank
    ,dm_user_vzt_pub_rfmpeat_ut_r
    ,dm_user_vzt_pub_rfmpeat_ut_f
    ,dm_user_vzt_pub_rfmpeat_ut_p
    ,dm_user_vzt_pub_rfmpeat_ut_a
    ,dm_user_vzt_pub_rfmpeat_ut_t
    ,dm_user_vzt_pub_rfmpeat_ut_synth
    ,dm_user_vzt_pub_rfmpeat_kflw_r
    ,dm_user_vzt_pub_rfmpeat_kflw_f
    ,dm_user_vzt_pub_rfmpeat_kflw_p
    ,dm_user_vzt_pub_rfmpeat_kflw_a
    ,dm_user_vzt_pub_rfmpeat_kflw_t
    ,dm_user_vzt_pub_rfmpeat_kflw_synth
    ,dm_user_vzt_pub_rfmpeat_taxi_r
    ,dm_user_vzt_pub_rfmpeat_taxi_f
    ,dm_user_vzt_pub_rfmpeat_taxi_m
    ,dm_user_vzt_pub_rfmpeat_taxi_e
    ,dm_user_vzt_pub_rfmpeat_taxi_a
    ,dm_user_vzt_pub_rfmpeat_taxi_t
    ,dm_user_vzt_pub_rfmpeat_taxi_synth
    ,dm_user_vzt_pub_rfmpeat_netcar_r
    ,dm_user_vzt_pub_rfmpeat_netcar_f
    ,dm_user_vzt_pub_rfmpeat_netcar_m
    ,dm_user_vzt_pub_rfmpeat_netcar_p
    ,dm_user_vzt_pub_rfmpeat_netcar_e
    ,dm_user_vzt_pub_rfmpeat_netcar_a
    ,dm_user_vzt_pub_rfmpeat_netcar_t
    ,dm_user_vzt_pub_rfmpeat_netcar_synth
    ,dm_user_vzt_pub_rfmpeat_btls_r
    ,dm_user_vzt_pub_rfmpeat_btls_f
    ,dm_user_vzt_pub_rfmpeat_btls_m
    ,dm_user_vzt_pub_rfmpeat_btls_p
    ,dm_user_vzt_pub_rfmpeat_btls_e
    ,dm_user_vzt_pub_rfmpeat_btls_a
    ,dm_user_vzt_pub_rfmpeat_btls_t
    ,dm_user_vzt_pub_rfmpeat_btls_synth
    ,dm_user_vzt_pub_rfmpeat_htm_r
    ,dm_user_vzt_pub_rfmpeat_htm_f
    ,dm_user_vzt_pub_rfmpeat_htm_p
    ,dm_user_vzt_pub_rfmpeat_htm_e
    ,dm_user_vzt_pub_rfmpeat_htm_a
    ,dm_user_vzt_pub_rfmpeat_htm_t
    ,dm_user_vzt_pub_rfmpeat_htm_synth
    ,dm_user_vzt_pub_rfmpeat_dj_r
    ,dm_user_vzt_pub_rfmpeat_dj_f
    ,dm_user_vzt_pub_rfmpeat_dj_m
    ,dm_user_vzt_pub_rfmpeat_dj_p
    ,dm_user_vzt_pub_rfmpeat_dj_e
    ,dm_user_vzt_pub_rfmpeat_dj_a
    ,dm_user_vzt_pub_rfmpeat_dj_t
    ,dm_user_vzt_pub_rfmpeat_dj_synth
    ,dm_user_vzt_pub_rfmpeat_other_r
    ,dm_user_vzt_pub_rfmpeat_other_p
    ,dm_user_vzt_pub_rfmpeat_other_a
    ,dm_user_vzt_pub_rfmpeat_other_t
    ,cast(dm_user_deal_pub_rfm_flag as int) as dm_user_deal_pub_rfm_flag
    ,dm_user_deal_pub_rfm_r_score
    ,dm_user_deal_pub_rfm_m_score
    ,dm_user_deal_pub_rfm_r_rank
    ,dm_user_deal_pub_rfm_f_rank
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
    ,dm_user_deal_pub_rfm_first_pref_name
    ,dm_user_deal_pub_rfm_first_pref_score
    ,dm_user_deal_pub_rfm_second_pref_score
    ,dm_user_deal_pub_rfm_netcar_f
    ,dm_user_deal_pub_rfm_netcar_m
    ,dm_user_deal_pub_rfm_netcar_rfm_score
    ,dm_user_deal_pub_rfm_netcar_score_rank
    ,dm_user_deal_pub_rfm_taxi_f
    ,dm_user_deal_pub_rfm_taxi_m
    ,dm_user_deal_pub_rfm_taxi_rfm_score
    ,dm_user_deal_pub_rfm_taxi_score_rank
    ,dm_user_deal_pub_rfm_btls_r
    ,dm_user_deal_pub_rfm_btls_f
    ,dm_user_deal_pub_rfm_btls_m
    ,dm_user_deal_pub_rfm_btls_rfm_score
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
    ,dm_user_deal_pub_rfm_btls_score_rank
    ,dm_user_deal_pub_rfm_htm_f
    ,dm_user_deal_pub_rfm_htm_m
    ,dm_user_deal_pub_rfm_htm_rfm_score
    ,dm_user_deal_pub_rfm_bus_r
    ,dm_user_deal_pub_rfm_bus_f
    ,dm_user_deal_pub_rfm_bus_rfm_score
    ,case when dm_user_deal_pub_rfm_bus_rfm_class = '一般高价值' then 5
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般发展' then 4
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般保持' then 3
        when dm_user_deal_pub_rfm_bus_rfm_class = '一般挽留' then 2
        else 1
    end as dm_user_deal_pub_rfm_bus_rfm_class
    ,dm_user_deal_pub_rfm_bus_score_rank
    ,cast(dm_user_mkt_netcar_ordacc_flag as int) as dm_user_mkt_netcar_ordacc_flag
    ,dm_user_mkt_netcar_ordacc_jie_call_decay
    ,dm_user_mkt_netcar_ordacc_jie_finish_order_ratio
    ,dm_user_mkt_netcar_ordacc_jie_last_second_call_day
    ,dm_user_mkt_netcar_ordacc_jie_pay_finish_time_diff_max
    ,dm_user_mkt_netcar_ordacc_jie_pay_finish_time_diff_mean
    ,dm_user_mkt_netcar_ordacc_jie_spend_per_kilo_min
    ,dm_user_mkt_netcar_ordacc_jie_actual_amt_max
    ,dm_user_mkt_netcar_ordacc_jie_actual_amt_mean
    ,dm_user_mkt_netcar_ordacc_jie_fee_diff_max
    ,dm_user_mkt_netcar_ordacc_jie_fee_diff_mean
    ,dm_user_mkt_netcar_ordacc_jie_subsidy_c_order_ratio
    ,dm_user_mkt_netcar_ordacc_jie_subsidy_c_max
    ,dm_user_mkt_netcar_ordacc_jie_subsidy_c_mean
    ,dm_user_mkt_netcar_ordacc_jie_gmv_max
    ,dm_user_mkt_netcar_ordacc_jie_gmv_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_order_charge_dis_max
    ,dm_user_mkt_netcar_ordacc_jie_real_time_charge_dur_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_driver_wait_get_on_time_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_order_charge_dis_sub_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_start_distance_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_end_distance_mean
    ,dm_user_mkt_netcar_ordacc_jie_real_time_answer_dur_mean
    ,dm_user_mkt_netcar_ordacc_jie_interval_week_mean
    ,dm_user_mkt_netcar_ordacc_gcsv2_recored_days
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_cnt
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_std
    ,dm_user_mkt_netcar_ordacc_gcsv2_cost_mean
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_mean
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_subsidy_std
    ,dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate_mean
    ,dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate_std
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_no_subsidy_mean
    ,dm_user_mkt_netcar_ordacc_gcsv2_gmv_with_no_subsidy_std
    ,dm_user_mkt_netcar_ordacc_gcsv2_subsidy_rate
    ,dm_user_mkt_netcar_ordacc_gcsv2_wilson_left
    ,dm_user_mkt_netcar_ordacc_gcsv2_wilson_right
    ,cast(dm_user_mkt_netcar_ordacc_gcsv2_gcs_rank_level as int) as dm_user_mkt_netcar_ordacc_gcsv2_gcs_rank_level
    ,cast(dm_user_behv_netcar_htpp_flag as int) as dm_user_behv_netcar_htpp_flag
    ,dm_user_behv_netcar_htpp_pas2dri_prob
    ,dm_user_behv_netcar_htpp_car_ewma
    ,dm_user_behv_netcar_htpp_car_avg
    ,dm_user_behv_netcar_htpp_car_d4
    ,dm_user_behv_netcar_htpp_car_d3
    ,dm_user_behv_netcar_htpp_car_d2
    ,dm_user_behv_netcar_htpp_car_d1
    ,cast(dm_user_behv_netcar_htpp_car_is_churn as int) as dm_user_behv_netcar_htpp_car_is_churn
    ,dm_user_behv_netcar_htpp_taxi_score
    ,dm_user_behv_netcar_htpp_kflw_score
    ,dm_user_behv_netcar_htpp_fast_score
    ,dm_user_behv_netcar_htpp_aplus_score
    ,dm_user_behv_netcar_htpp_tehui_score
    ,dm_user_behv_netcar_htpp_pc_score
    ,dm_user_behv_netcar_htpp_uber_score
    ,dm_user_behv_netcar_htpp_gulf_score
    ,dm_user_behv_netcar_htpp_luxr_score
    ,dm_user_behv_netcar_htpp_yc_score
    ,dm_user_behv_netcar_htpp_first_pd_score
    ,dm_user_behv_netcar_htpp_second_pd_score
    ,dm_user_behv_netcar_htpp_low_price
    ,dm_user_behv_netcar_htpp_up_price
    ,case when dm_user_behv_netcar_htpp_d7_desc = 'climb' then 3
        when dm_user_behv_netcar_htpp_d7_desc = 'stable' then 2
        when dm_user_behv_netcar_htpp_d7_desc = 'drop' then 1
        else 0 
    end as dm_user_behv_netcar_htpp_d7_desc
    ,dm_user_behv_netcar_htpp_d30_call_rank
    ,dm_user_behv_netcar_htpp_d90_call_rank
    ,dm_user_behv_netcar_htpp_d180_call_rank
    ,dm_user_behv_netcar_htpp_d370_call_rank
    ,dm_user_behv_netcar_htpp_prefer_hour
    ,cast(dm_user_mkt_biz_abst_flag as int) as dm_user_mkt_biz_abst_flag
    ,dm_user_mkt_biz_abst_hy_amt_mean
    ,dm_user_mkt_biz_abst_hy_car_types_divg
    ,cast(dm_user_mkt_biz_abst_htm_hm_used as int) as dm_user_mkt_biz_abst_htm_hm_used
    ,dm_user_mkt_biz_abst_netcar_call_finish_ratio
    ,dm_user_mkt_biz_abst_netcar_call_time_divg
    ,dm_user_mkt_biz_abst_netcar_start_grid_divg
    ,dm_user_mkt_biz_abst_netcar_end_grid_divg
    ,dm_user_mkt_biz_abst_netcar_dist_types_divg
    ,dm_user_mkt_biz_abst_netcar_pd_ctgs_divg
    ,cast(dm_user_mkt_biz_abst_netcar_agency_used as int) as dm_user_mkt_biz_abst_netcar_agency_used
    ,cast(dm_user_mkt_biz_abst_netcar_appt_used as int) as dm_user_mkt_biz_abst_netcar_appt_used
        
    -- 补贴环境
    ,user_pref_weekend_prefer_score
    ,user_base_home_company_distance
    ,case when user_pref_prefer_end = 'native' then 3
        when user_pref_prefer_end = 'mini' then 2
        when user_pref_prefer_end = 'uncertain' then 1
        else 0
    end as user_pref_prefer_end
    ,user_behv_mixin_native_pct
    ,user_behv_mixin_mini_pct
    ,user_behv_native_pct
    ,user_behv_mini_pct
    ,user_behv_native_pct_91d
    ,user_behv_mini_pct_91d
    ,user_behv_g_cnt
    ,user_behv_g_native_cnt
    ,user_behv_g_mini_cnt
    ,user_behv_cnt_91d
    ,user_behv_native_cnt_91d
    ,user_behv_mini_cnt_91d
    ,user_behv_coupon_spend_cn
    ,user_behv_coupon_spend_ratio
    ,user_behv_coupon_coupon_cn
    ,user_behv_coupon_max_amount
    ,user_behv_coupon_amount_span
    ,user_behv_coupon_min_discount
    ,user_behv_coupon_discount_span
    ,user_behv_avg_bubble_dist
    ,user_behv_min_bubble_dist

    -- 双端特征
    ,app_dau_label_1d
    ,app_bubble_num_1d
    ,app_call_order_num_1d
    ,app_finish_order_num_1d
    ,app_bubble_dis_max_1d
    ,app_bubble_dis_min_1d
    ,app_bubble_dis_avg_1d
    ,app_order_dis_max_1d
    ,app_order_dis_min_1d
    ,app_order_dis_avg_1d
    ,app_coupon_count_1d
    ,app_coupon_amount_1d
    ,app_coupon_cost_1d
    ,app_bubble_rate_1d
    ,app_call_order_rate_1d
    ,app_finish_order_rate_1d
    ,app_coupon_order_rate_1d
    ,app_coupon_cost_order_rate_1d
    ,xcx_dau_label_1d
    ,xcx_bubble_num_1d
    ,xcx_call_order_num_1d
    ,xcx_finish_order_num_1d
    ,xcx_bubble_dis_max_1d
    ,xcx_bubble_dis_min_1d
    ,xcx_bubble_dis_avg_1d
    ,xcx_order_dis_max_1d
    ,xcx_order_dis_min_1d
    ,xcx_order_dis_avg_1d
    ,xcx_coupon_count_1d
    ,xcx_coupon_amount_1d
    ,xcx_coupon_cost_1d
    ,xcx_bubble_rate_1d
    ,xcx_call_order_rate_1d
    ,xcx_finish_order_rate_1d
    ,xcx_coupon_order_rate_1d
    ,xcx_coupon_cost_order_rate_1d
    ,app_dau_label_7d
    ,app_bubble_num_7d
    ,app_call_order_num_7d
    ,app_finish_order_num_7d
    ,app_bubble_dis_max_7d
    ,app_bubble_dis_min_7d
    ,app_bubble_dis_avg_7d
    ,app_order_dis_max_7d
    ,app_order_dis_min_7d
    ,app_order_dis_avg_7d
    ,app_coupon_count_7d
    ,app_coupon_amount_7d
    ,app_coupon_cost_7d
    ,app_bubble_rate_7d
    ,app_call_order_rate_7d
    ,app_finish_order_rate_7d
    ,app_coupon_order_rate_7d
    ,app_coupon_cost_order_rate_7d
    ,xcx_dau_label_7d
    ,xcx_bubble_num_7d
    ,xcx_call_order_num_7d
    ,xcx_finish_order_num_7d
    ,xcx_bubble_dis_max_7d
    ,xcx_bubble_dis_min_7d
    ,xcx_bubble_dis_avg_7d
    ,xcx_order_dis_max_7d
    ,xcx_order_dis_min_7d
    ,xcx_order_dis_avg_7d
    ,xcx_coupon_count_7d
    ,xcx_coupon_amount_7d
    ,xcx_coupon_cost_7d
    ,xcx_bubble_rate_7d
    ,xcx_call_order_rate_7d
    ,xcx_finish_order_rate_7d
    ,xcx_coupon_order_rate_7d
    ,xcx_coupon_cost_order_rate_7d
    ,app_dau_label_14d
    ,app_bubble_num_14d
    ,app_call_order_num_14d
    ,app_finish_order_num_14d
    ,app_bubble_dis_max_14d
    ,app_bubble_dis_min_14d
    ,app_bubble_dis_avg_14d
    ,app_order_dis_max_14d
    ,app_order_dis_min_14d
    ,app_order_dis_avg_14d
    ,app_coupon_count_14d
    ,app_coupon_amount_14d
    ,app_coupon_cost_14d
    ,app_bubble_rate_14d
    ,app_call_order_rate_14d
    ,app_finish_order_rate_14d
    ,app_coupon_order_rate_14d
    ,app_coupon_cost_order_rate_14d
    ,xcx_dau_label_14d
    ,xcx_bubble_num_14d
    ,xcx_call_order_num_14d
    ,xcx_finish_order_num_14d
    ,xcx_bubble_dis_max_14d
    ,xcx_bubble_dis_min_14d
    ,xcx_bubble_dis_avg_14d
    ,xcx_order_dis_max_14d
    ,xcx_order_dis_min_14d
    ,xcx_order_dis_avg_14d
    ,xcx_coupon_count_14d
    ,xcx_coupon_amount_14d
    ,xcx_coupon_cost_14d
    ,xcx_bubble_rate_14d
    ,xcx_call_order_rate_14d
    ,xcx_finish_order_rate_14d
    ,xcx_coupon_order_rate_14d
    ,xcx_coupon_cost_order_rate_14d
    ,app_dau_label_28d
    ,app_bubble_num_28d
    ,app_call_order_num_28d
    ,app_finish_order_num_28d
    ,app_bubble_dis_max_28d
    ,app_bubble_dis_min_28d
    ,app_bubble_dis_avg_28d
    ,app_order_dis_max_28d
    ,app_order_dis_min_28d
    ,app_order_dis_avg_28d
    ,app_coupon_count_28d
    ,app_coupon_amount_28d
    ,app_coupon_cost_28d
    ,app_bubble_rate_28d
    ,app_call_order_rate_28d
    ,app_finish_order_rate_28d
    ,app_coupon_order_rate_28d
    ,app_coupon_cost_order_rate_28d
    ,xcx_dau_label_28d
    ,xcx_bubble_num_28d
    ,xcx_call_order_num_28d
    ,xcx_finish_order_num_28d
    ,xcx_bubble_dis_max_28d
    ,xcx_bubble_dis_min_28d
    ,xcx_bubble_dis_avg_28d
    ,xcx_order_dis_max_28d
    ,xcx_order_dis_min_28d
    ,xcx_order_dis_avg_28d
    ,xcx_coupon_count_28d
    ,xcx_coupon_amount_28d
    ,xcx_coupon_cost_28d
    ,xcx_bubble_rate_28d
    ,xcx_call_order_rate_28d
    ,xcx_finish_order_rate_28d
    ,xcx_coupon_order_rate_28d
    ,xcx_coupon_cost_order_rate_28d
    ,app_dau_label_60d
    ,app_bubble_num_60d
    ,app_call_order_num_60d
    ,app_finish_order_num_60d
    ,app_bubble_dis_max_60d
    ,app_bubble_dis_min_60d
    ,app_bubble_dis_avg_60d
    ,app_order_dis_max_60d
    ,app_order_dis_min_60d
    ,app_order_dis_avg_60d
    ,app_coupon_count_60d
    ,app_coupon_amount_60d
    ,app_coupon_cost_60d
    ,app_bubble_rate_60d
    ,app_call_order_rate_60d
    ,app_finish_order_rate_60d
    ,app_coupon_order_rate_60d
    ,app_coupon_cost_order_rate_60d
    ,xcx_dau_label_60d
    ,xcx_bubble_num_60d
    ,xcx_call_order_num_60d
    ,xcx_finish_order_num_60d
    ,xcx_bubble_dis_max_60d
    ,xcx_bubble_dis_min_60d
    ,xcx_bubble_dis_avg_60d
    ,xcx_order_dis_max_60d
    ,xcx_order_dis_min_60d
    ,xcx_order_dis_avg_60d
    ,xcx_coupon_count_60d
    ,xcx_coupon_amount_60d
    ,xcx_coupon_cost_60d
    ,xcx_bubble_rate_60d
    ,xcx_call_order_rate_60d
    ,xcx_finish_order_rate_60d
    ,xcx_coupon_order_rate_60d
    ,xcx_coupon_cost_order_rate_60d
    ,app_dau_label_120d
    ,app_bubble_num_120d
    ,app_call_order_num_120d
    ,app_finish_order_num_120d
    ,app_bubble_dis_max_120d
    ,app_bubble_dis_min_120d
    ,app_bubble_dis_avg_120d
    ,app_order_dis_max_120d
    ,app_order_dis_min_120d
    ,app_order_dis_avg_120d
    ,app_coupon_count_120d
    ,app_coupon_amount_120d
    ,app_coupon_cost_120d
    ,app_bubble_rate_120d
    ,app_call_order_rate_120d
    ,app_finish_order_rate_120d
    ,app_coupon_order_rate_120d
    ,app_coupon_cost_order_rate_120d
    ,xcx_dau_label_120d
    ,xcx_bubble_num_120d
    ,xcx_call_order_num_120d
    ,xcx_finish_order_num_120d
    ,xcx_bubble_dis_max_120d
    ,xcx_bubble_dis_min_120d
    ,xcx_bubble_dis_avg_120d
    ,xcx_order_dis_max_120d
    ,xcx_order_dis_min_120d
    ,xcx_order_dis_avg_120d
    ,xcx_coupon_count_120d
    ,xcx_coupon_amount_120d
    ,xcx_coupon_cost_120d
    ,xcx_bubble_rate_120d
    ,xcx_call_order_rate_120d
    ,xcx_finish_order_rate_120d
    ,xcx_coupon_order_rate_120d
    ,xcx_coupon_cost_order_rate_120d
    ,app_dau_label_180d
    ,app_bubble_num_180d
    ,app_call_order_num_180d
    ,app_finish_order_num_180d
    ,app_bubble_dis_max_180d
    ,app_bubble_dis_min_180d
    ,app_bubble_dis_avg_180d
    ,app_order_dis_max_180d
    ,app_order_dis_min_180d
    ,app_order_dis_avg_180d
    ,app_coupon_count_180d
    ,app_coupon_amount_180d
    ,app_coupon_cost_180d
    ,app_bubble_rate_180d
    ,app_call_order_rate_180d
    ,app_finish_order_rate_180d
    ,app_coupon_order_rate_180d
    ,app_coupon_cost_order_rate_180d
    ,xcx_dau_label_180d
    ,xcx_bubble_num_180d
    ,xcx_call_order_num_180d
    ,xcx_finish_order_num_180d
    ,xcx_bubble_dis_max_180d
    ,xcx_bubble_dis_min_180d
    ,xcx_bubble_dis_avg_180d
    ,xcx_order_dis_max_180d
    ,xcx_order_dis_min_180d
    ,xcx_order_dis_avg_180d
    ,xcx_coupon_count_180d
    ,xcx_coupon_amount_180d
    ,xcx_coupon_cost_180d
    ,xcx_bubble_rate_180d
    ,xcx_call_order_rate_180d
    ,xcx_finish_order_rate_180d
    ,xcx_coupon_order_rate_180d
    ,xcx_coupon_cost_order_rate_180d

    -- 有端
    ,clue_score
    ,clue_score_rank
    
    -- 券敏感
    ,coupon_sensitive
    
from model_input t
import numpy as np
import pandas as pd
from src.config import NUM_COLS, CAT_COLS, BOOL_COLS

DISCRETE_NUM_COLS = [
    "cvv_retry_count",
    "prior_disputes",
    "day_of_week",
    "txn_count_last_24h",
    "time_of_day_hour",
    "card_age_months",
    "customer_age",
]


def build_fe_v2(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """FE v2 tối ưu riêng cho cấu trúc rời rạc/lượng tử hóa của S6E11 (0 target leakage)."""
    n_tr = len(train_df)
    base_cols = NUM_COLS + CAT_COLS + BOOL_COLS
    df = pd.concat([train_df[base_cols], test_df[base_cols]], axis=0, ignore_index=True)

    # 1. Bitmask 6 cờ Boolean (64 trạng thái chính xác) + Tổng số cờ rủi ro
    bitmask = np.zeros(len(df), dtype=np.int32)
    flag_sum = np.zeros(len(df), dtype=np.int8)
    for i, c in enumerate(BOOL_COLS):
        v = df[c].astype(np.int32).values
        bitmask += (v << i)
        flag_sum += v.astype(np.int8)
        df[c] = v.astype(np.int8)
    df["bool_bitmask"] = bitmask
    df["risk_flag_sum"] = flag_sum

    # 2. Domain Ratios & Tín hiệu phi tuyến
    amt = np.clip(df["amount_usd"].values.astype(np.float32), 0.0, None)
    bal = np.clip(df["account_balance_usd"].values.astype(np.float32), 0.0, None)
    hrs = np.clip(df["hours_since_last_txn"].values.astype(np.float32), 0.0, None)
    dist = np.clip(df["distance_from_home_km"].values.astype(np.float32), 0.0, None)
    txn24 = np.clip(df["txn_count_last_24h"].values.astype(np.float32), 0.0, None)
    cage = np.clip(df["card_age_months"].values.astype(np.float32), 0.0, None)
    vel = df["velocity_score"].values.astype(np.float32)
    mrisk = df["merchant_risk_score"].values.astype(np.float32)

    df["amt_to_bal"] = amt / (bal + 1.0)
    df["bal_minus_amt"] = bal - amt
    df["log_amt"] = np.log1p(amt)
    df["log_bal"] = np.log1p(bal)
    df["log_dist"] = np.log1p(dist)
    df["log_hrs"] = np.log1p(hrs)
    df["travel_speed_kmh"] = dist / (hrs + 0.05)
    df["txn_per_card_age"] = txn24 / (cage + 1.0)
    df["amt_x_vel"] = amt * vel
    df["amt_x_mrisk"] = amt * mrisk
    df["vel_x_mrisk"] = vel * mrisk
    df["amt_cents"] = np.round(amt - np.floor(amt), 2).astype(np.float32)
    df["amt_is_round10"] = ((np.floor(amt) % 10 == 0) & (df["amt_cents"] == 0)).astype(np.int8)
    df["disputes_per_age"] = df["prior_disputes"].values.astype(np.float32) / (cage + 1.0)
    df["cvv_x_vel"] = df["cvv_retry_count"].values.astype(np.float32) * vel

    # 3. Thời gian tuần hoàn
    hr = df["time_of_day_hour"].values.astype(np.float32)
    dow = df["day_of_week"].values.astype(np.float32)
    df["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0).astype(np.float32)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)

    # 4. Mã hóa CAT_COLS + Cặp tương tác 2 chiều
    for c in CAT_COLS:
        df[c] = df[c].astype("category").cat.codes.astype(np.int32)

    pair_defs = [
        ("merchant_category", "auth_method"),
        ("merchant_category", "channel"),
        ("merchant_category", "bool_bitmask"),
        ("auth_method", "bool_bitmask"),
        ("channel", "device_type"),
        ("card_type", "auth_method"),
        ("device_type", "bool_bitmask"),
    ]
    pair_cols = []
    for c1, c2 in pair_defs:
        cname = f"{c1}__x__{c2}"
        df[cname] = (df[c1].astype(str) + "_" + df[c2].astype(str)).astype("category").cat.codes.astype(np.int32)
        pair_cols.append(cname)

    # 5. Tạo mã nguyên chính xác + Frequency Encoding cho TOÀN BỘ 13 NUM_COLS và các cột phân loại
    te_targets = NUM_COLS + CAT_COLS + ["bool_bitmask"] + pair_cols
    te_codes = {}
    te_cards = {}
    for c in te_targets:
        if c in NUM_COLS:
            # Làm tròn 2 chữ số thập phân sang int64 để tránh lệch dấu phẩy động
            key = np.round(df[c].values * 100.0).astype(np.int64)
        else:
            key = df[c].values
        codes, uniques = pd.factorize(key, sort=False)
        codes = codes.astype(np.int32)
        te_codes[c] = codes
        te_cards[c] = len(uniques)
        counts = np.bincount(codes, minlength=len(uniques))
        df[f"{c}_freq"] = counts[codes].astype(np.float32)

    # 6. Group Aggregations (Z-score & Ratio theo ngữ cảnh)
    grp_cols = ["merchant_category", "auth_method", "channel", "bool_bitmask"]
    val_cols = ["amount_usd", "velocity_score", "distance_from_home_km", "merchant_risk_score"]
    for g in grp_cols:
        grp = df.groupby(g, observed=True)
        for v in val_cols:
            vals = df[v].astype(np.float32)
            mean = grp[v].transform("mean").astype(np.float32)
            std = grp[v].transform("std").fillna(1.0).astype(np.float32) + 1e-5
            df[f"{v}_z_by_{g}"] = ((vals - mean) / std).astype(np.float32)
            df[f"{v}_ratio_by_{g}"] = (vals / (mean.abs() + 1e-5)).astype(np.float32)

    # Ép kiểu tiết kiệm RAM
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)

    cat_features = CAT_COLS + ["bool_bitmask"] + pair_cols
    X_train = df.iloc[:n_tr].reset_index(drop=True)
    X_test = df.iloc[n_tr:].reset_index(drop=True)
    te_codes_tr = {c: v[:n_tr] for c, v in te_codes.items()}
    te_codes_te = {c: v[n_tr:] for c, v in te_codes.items()}

    return X_train, X_test, cat_features, te_codes_tr, te_codes_te, te_cards
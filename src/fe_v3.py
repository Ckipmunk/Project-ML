import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.config import NUM_COLS, CAT_COLS, BOOL_COLS, SEED

DISCRETE_NUM_COLS = [
    "cvv_retry_count",
    "prior_disputes",
    "day_of_week",
    "txn_count_last_24h",
    "time_of_day_hour",
    "card_age_months",
    "customer_age",
]


def build_fe_v3(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """FE v3: giữ bản số gốc + tách 7 cột rời rạc sang cat + tổ hợp 2-3 chiều + group stats."""
    n_tr = len(train_df)
    base_cols = NUM_COLS + CAT_COLS + BOOL_COLS
    df = pd.concat([train_df[base_cols], test_df[base_cols]], axis=0, ignore_index=True)

    new_cols = {}

    # 1. Bitmask 6 cờ Boolean (64 trạng thái chính xác) + Tổng số cờ rủi ro
    bitmask = np.zeros(len(df), dtype=np.int32)
    flag_sum = np.zeros(len(df), dtype=np.int8)
    for i, c in enumerate(BOOL_COLS):
        v = df[c].astype(np.int32).values
        bitmask += (v << i)
        flag_sum += v.astype(np.int8)
        df[c] = v.astype(np.int8)
    new_cols["bool_bitmask"] = bitmask
    new_cols["risk_flag_sum"] = flag_sum

    # 2. Domain Ratios & Tín hiệu phi tuyến
    amt = np.clip(df["amount_usd"].values.astype(np.float32), 0.0, None)
    bal = np.clip(df["account_balance_usd"].values.astype(np.float32), 0.0, None)
    hrs = np.clip(df["hours_since_last_txn"].values.astype(np.float32), 0.0, None)
    dist = np.clip(df["distance_from_home_km"].values.astype(np.float32), 0.0, None)
    txn24 = np.clip(df["txn_count_last_24h"].values.astype(np.float32), 0.0, None)
    cage = np.clip(df["card_age_months"].values.astype(np.float32), 0.0, None)
    vel = df["velocity_score"].values.astype(np.float32)
    mrisk = df["merchant_risk_score"].values.astype(np.float32)
    cvv = df["cvv_retry_count"].values.astype(np.float32)
    disp = df["prior_disputes"].values.astype(np.float32)

    amt_cents = np.round(amt - np.floor(amt), 2).astype(np.float32)
    new_cols["amt_to_bal"] = amt / (bal + 1.0)
    new_cols["bal_minus_amt"] = bal - amt
    new_cols["log_amt"] = np.log1p(amt)
    new_cols["log_bal"] = np.log1p(bal)
    new_cols["log_dist"] = np.log1p(dist)
    new_cols["log_hrs"] = np.log1p(hrs)
    new_cols["travel_speed_kmh"] = dist / (hrs + 0.05)
    new_cols["txn_per_card_age"] = txn24 / (cage + 1.0)
    new_cols["amt_x_vel"] = amt * vel
    new_cols["amt_x_mrisk"] = amt * mrisk
    new_cols["vel_x_mrisk"] = vel * mrisk
    new_cols["amt_cents"] = amt_cents
    new_cols["amt_is_round10"] = ((np.floor(amt) % 10 == 0) & (amt_cents == 0)).astype(np.int8)
    new_cols["disputes_per_age"] = disp / (cage + 1.0)
    new_cols["cvv_x_vel"] = cvv * vel
    new_cols["risk_score_composite"] = (vel / 75.0) + (mrisk / 100.0) + (flag_sum / 6.0) + (cvv / 3.0)
    new_cols["amt_per_txn24"] = amt / (txn24 + 1.0)

    # 3. Thời gian tuần hoàn
    hr = df["time_of_day_hour"].values.astype(np.float32)
    dow = df["day_of_week"].values.astype(np.float32)
    new_cols["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0).astype(np.float32)
    new_cols["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0).astype(np.float32)
    new_cols["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    new_cols["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)

    # 4. Mã hóa CAT_COLS + bản categorical cho 7 cột số nguyên rời rạc
    for c in CAT_COLS:
        df[c] = df[c].astype("category").cat.codes.astype(np.int32)

    disc_cat_cols = []
    for c in DISCRETE_NUM_COLS:
        cname = f"{c}_cat"
        codes, _ = pd.factorize(np.round(df[c].values).astype(np.int32), sort=True)
        new_cols[cname] = codes.astype(np.int32)
        disc_cat_cols.append(cname)

    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)

    # 5. Tổ hợp 2 chiều & 3 chiều có trọng tâm
    combo_defs = [
        ("merchant_category", "auth_method"),
        ("merchant_category", "channel"),
        ("merchant_category", "bool_bitmask"),
        ("auth_method", "bool_bitmask"),
        ("channel", "device_type"),
        ("card_type", "auth_method"),
        ("device_type", "bool_bitmask"),
        ("bool_bitmask", "cvv_retry_count_cat"),
        ("bool_bitmask", "prior_disputes_cat"),
        ("bool_bitmask", "txn_count_last_24h_cat"),
        ("merchant_category", "auth_method", "bool_bitmask"),
        ("channel", "auth_method", "bool_bitmask"),
        ("merchant_category", "channel", "device_type"),
    ]
    combo_cols = []
    combo_dict = {}
    for cols in combo_defs:
        cname = "__x__".join(cols)
        key = df[cols[0]].astype(str)
        for col in cols[1:]:
            key = key + "_" + df[col].astype(str)
        codes, _ = pd.factorize(key, sort=False)
        combo_dict[cname] = codes.astype(np.int32)
        combo_cols.append(cname)
    df = pd.concat([df, pd.DataFrame(combo_dict)], axis=1)

    # 6. Frequency Encoding & Bảng mã nguyên chính xác cho Nested TE
    te_targets = NUM_COLS + CAT_COLS + ["bool_bitmask"] + combo_cols
    te_codes = {}
    te_cards = {}
    freq_dict = {}
    for c in te_targets:
        if c in NUM_COLS:
            key = np.round(df[c].values * 100.0).astype(np.int64)
        else:
            key = df[c].values
        codes, uniques = pd.factorize(key, sort=False)
        codes = codes.astype(np.int32)
        te_codes[c] = codes
        te_cards[c] = len(uniques)
        counts = np.bincount(codes, minlength=len(uniques))
        freq_dict[f"{c}_freq"] = counts[codes].astype(np.float32)
    df = pd.concat([df, pd.DataFrame(freq_dict)], axis=1)

    # 7. Group Aggregations (Z-score & Ratio theo ngữ cảnh)
    grp_cols = ["merchant_category", "auth_method", "channel", "bool_bitmask", "cvv_retry_count_cat"]
    val_cols = ["amount_usd", "velocity_score", "distance_from_home_km", "merchant_risk_score"]
    agg_dict = {}
    for g in grp_cols:
        grp = df.groupby(g, observed=True)
        for v in val_cols:
            vals = df[v].astype(np.float32)
            mean = grp[v].transform("mean").astype(np.float32)
            std = grp[v].transform("std").fillna(1.0).astype(np.float32) + 1e-5
            agg_dict[f"{v}_z_by_{g}"] = ((vals - mean) / std).astype(np.float32)
            agg_dict[f"{v}_ratio_by_{g}"] = (vals / (mean.abs() + 1e-5)).astype(np.float32)
    df = pd.concat([df, pd.DataFrame(agg_dict)], axis=1)

    # Ép kiểu tiết kiệm RAM
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)

    cat_features = CAT_COLS + ["bool_bitmask"] + disc_cat_cols + combo_cols
    X_train = df.iloc[:n_tr].reset_index(drop=True)
    X_test = df.iloc[n_tr:].reset_index(drop=True)
    te_codes_tr = {c: v[:n_tr] for c, v in te_codes.items()}
    te_codes_te = {c: v[n_tr:] for c, v in te_codes.items()}

    return X_train, X_test, cat_features, te_codes_tr, te_codes_te, te_cards


def add_nested_te_v3(
    tr_x, va_x, te_x, tr_mask, va_mask, y_tr,
    te_codes_tr, te_codes_te, te_cards,
    smooths=(10.0, 50.0), seed=SEED
):
    """Nested 5-Fold OOF Target Encoding 2 thang độ mượt bằng np.bincount (0 fragmentation)."""
    prior = float(y_tr.mean())
    y_tr_f64 = y_tr.astype(np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    inner_splits = list(skf.split(np.zeros(len(y_tr)), y_tr))

    tr_new, va_new, te_new = {}, {}, {}
    for c, K in te_cards.items():
        c_tr = te_codes_tr[c][tr_mask]
        c_va = te_codes_tr[c][va_mask]
        c_te = te_codes_te[c]

        cnt_full = np.bincount(c_tr, minlength=K)
        s_full = np.bincount(c_tr, weights=y_tr_f64, minlength=K)

        inner_stats = []
        for in_tr, in_va in inner_splits:
            cnt = np.bincount(c_tr[in_tr], minlength=K)
            s = np.bincount(c_tr[in_tr], weights=y_tr_f64[in_tr], minlength=K)
            inner_stats.append((in_va, cnt, s))

        for sm in smooths:
            col_name = f"{c}_te{int(sm)}"
            oof_te = np.empty(len(y_tr), dtype=np.float32)
            for in_va, cnt, s in inner_stats:
                enc = (s + sm * prior) / (cnt + sm)
                oof_te[in_va] = enc[c_tr[in_va]].astype(np.float32)
            enc_full = (s_full + sm * prior) / (cnt_full + sm)
            tr_new[col_name] = oof_te
            va_new[col_name] = enc_full[c_va].astype(np.float32)
            te_new[col_name] = enc_full[c_te].astype(np.float32)

    tr_out = pd.concat([tr_x.reset_index(drop=True), pd.DataFrame(tr_new)], axis=1)
    va_out = pd.concat([va_x.reset_index(drop=True), pd.DataFrame(va_new)], axis=1)
    te_out = pd.concat([te_x.reset_index(drop=True), pd.DataFrame(te_new)], axis=1)
    return tr_out, va_out, te_out         
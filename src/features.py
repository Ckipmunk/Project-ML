import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.config import NUM_COLS, CAT_COLS, BOOL_COLS, TARGET_COL, SEED

TE_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    "risk_pattern_cat",
    "mc_x_channel",
    "card_x_auth",
    "dev_x_channel",
]

EXTRA_CAT_COLS = [
    "risk_pattern_cat",
    "cvv_retry_cat",
    "prior_disputes_cat",
    "hour_cat",
    "dow_cat",
    "mc_x_channel",
    "card_x_auth",
    "dev_x_channel",
]

def build_base_features(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Tạo các đặc trưng không dùng nhãn y (an toàn khi gộp train + test)."""
    n_train = len(train_df)
    df = pd.concat([train_df.drop(columns=[TARGET_COL, "fold"]), test_df], axis=0, ignore_index=True)

    new_num_cols = []

    # 1. Tổ hợp 6 cờ rủi ro Boolean
    df["risk_flag_sum"] = df[BOOL_COLS].sum(axis=1).astype(np.float32)
    high_risk = [
        "ip_country_mismatch",
        "is_ai_generated_scam_attempt",
        "billing_shipping_mismatch",
        "is_foreign_transaction",
    ]
    df["high_risk_flag_sum"] = df[high_risk].sum(axis=1).astype(np.float32)

    # Mã hóa nhị phân 6-bit (0..63) đưa vào nhánh Embedding
    pattern = np.zeros(len(df), dtype=np.int32)
    for i, c in enumerate(BOOL_COLS):
        pattern += df[c].astype(np.int32).values * (1 << i)
    df["risk_pattern_cat"] = pattern.astype(str)
    new_num_cols += ["risk_flag_sum", "high_risk_flag_sum"]

    # 2. Đặc trưng tài chính & hành vi
    df["log_amount"] = np.log1p(df["amount_usd"]).astype(np.float32)
    df["log_balance"] = np.log1p(df["account_balance_usd"]).astype(np.float32)
    df["amount_to_balance"] = (df["amount_usd"] / (df["account_balance_usd"] + 1.0)).astype(np.float32)
    df["amount_cents"] = (df["amount_usd"] - np.floor(df["amount_usd"])).astype(np.float32)
    df["implied_speed_kmh"] = (df["distance_from_home_km"] / (df["hours_since_last_txn"] + 0.05)).astype(np.float32)
    df["log_speed"] = np.log1p(df["implied_speed_kmh"]).astype(np.float32)
    df["velocity_x_risk"] = (df["velocity_score"] * df["merchant_risk_score"]).astype(np.float32)
    df["amount_x_risk"] = (df["log_amount"] * df["merchant_risk_score"]).astype(np.float32)
    df["cvv_x_disputes"] = (df["cvv_retry_count"] * df["prior_disputes"]).astype(np.float32)
    df["card_age_ratio"] = (df["card_age_months"] / (df["customer_age"] * 12.0 + 1.0)).astype(np.float32)
    df["balance_minus_amount"] = (df["account_balance_usd"] - df["amount_usd"]).astype(np.float32)

    new_num_cols += [
        "log_amount", "log_balance", "amount_to_balance", "amount_cents",
        "implied_speed_kmh", "log_speed", "velocity_x_risk", "amount_x_risk",
        "cvv_x_disputes", "card_age_ratio", "balance_minus_amount",
    ]

    # 3. Thời gian tuần hoàn (Cyclical)
    df["hour_sin"] = np.sin(2 * np.pi * df["time_of_day_hour"] / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * df["time_of_day_hour"] / 24.0).astype(np.float32)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0).astype(np.float32)
    df["is_night"] = ((df["time_of_day_hour"] <= 5) | (df["time_of_day_hour"] >= 23)).astype(np.float32)
    new_num_cols += ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_night"]

    # 4. Biến rời rạc & cặp tương tác đưa vào nhánh Embedding
    df["cvv_retry_cat"] = df["cvv_retry_count"].astype(int).astype(str)
    df["prior_disputes_cat"] = df["prior_disputes"].astype(int).astype(str)
    df["hour_cat"] = df["time_of_day_hour"].astype(int).astype(str)
    df["dow_cat"] = df["day_of_week"].astype(int).astype(str)
    df["mc_x_channel"] = df["merchant_category"].astype(str) + "_" + df["channel"].astype(str)
    df["card_x_auth"] = df["card_type"].astype(str) + "_" + df["auth_method"].astype(str)
    df["dev_x_channel"] = df["device_type"].astype(str) + "_" + df["channel"].astype(str)

    # 5. GroupBy Aggregations (Z-score nội nhóm theo merchant_category, channel, card_type)
    for grp_col in ["merchant_category", "channel", "card_type"]:
        for val_col in ["amount_usd", "velocity_score"]:
            g_mean = df.groupby(grp_col)[val_col].transform("mean").astype(np.float32)
            g_std = df.groupby(grp_col)[val_col].transform("std").astype(np.float32)
            z_col = f"{val_col}_z_{grp_col}"
            df[z_col] = ((df[val_col] - g_mean) / (g_std + 1e-5)).astype(np.float32)
            new_num_cols.append(z_col)

    # 6. Frequency Encoding
    for col in CAT_COLS + ["mc_x_channel", "card_x_auth", "dev_x_channel", "risk_pattern_cat"]:
        freq = df[col].value_counts(normalize=True)
        f_col = f"{col}_freq"
        df[f_col] = df[col].map(freq).astype(np.float32)
        new_num_cols.append(f_col)

    all_num_cols = NUM_COLS + new_num_cols
    all_cat_cols = CAT_COLS + EXTRA_CAT_COLS

    tr_out = df.iloc[:n_train].copy()
    tr_out[TARGET_COL] = train_df[TARGET_COL].values
    tr_out["fold"] = train_df["fold"].values
    te_out = df.iloc[n_train:].copy().reset_index(drop=True)

    return tr_out, te_out, all_num_cols, all_cat_cols

def add_fold_target_encoding(tr_fold: pd.DataFrame, va_fold: pd.DataFrame, te_df: pd.DataFrame, m: float = 50.0):
    """Out-of-Fold Target Encoding bên trong từng fold (chống leak tuyệt đối)."""
    global_mean = float(tr_fold[TARGET_COL].mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_splits = list(inner_skf.split(tr_fold, tr_fold[TARGET_COL]))

    tr_te = np.zeros((len(tr_fold), len(TE_COLS)), dtype=np.float32)
    va_te = np.zeros((len(va_fold), len(TE_COLS)), dtype=np.float32)
    te_te = np.zeros((len(te_df), len(TE_COLS)), dtype=np.float32)

    for j, col in enumerate(TE_COLS):
        # Inner OOF cho tập train fold
        for in_tr_idx, in_va_idx in inner_splits:
            sub = tr_fold.iloc[in_tr_idx]
            stats = sub.groupby(col)[TARGET_COL].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
            tr_te[in_va_idx, j] = tr_fold.iloc[in_va_idx][col].map(smooth).fillna(global_mean).values

        # Full train fold cho val & test
        stats = tr_fold.groupby(col)[TARGET_COL].agg(["count", "mean"])
        smooth = (stats["count"] * stats["mean"] + m * global_mean) / (stats["count"] + m)
        va_te[:, j] = va_fold[col].map(smooth).fillna(global_mean).values
        te_te[:, j] = te_df[col].map(smooth).fillna(global_mean).values

    return tr_te, va_te, te_te
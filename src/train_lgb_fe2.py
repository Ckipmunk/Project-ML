import gc
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, SUB_DIR,
    ID_COL, TARGET_COL, N_FOLDS, SEED
)
from src.train_dcnv2 import save_log
from src.fe_v2 import build_fe_v2

EXP_NAME = "v9_lgb_fe2"


def add_nested_te_fast(tr_x, va_x, te_x, tr_mask, va_mask, y_tr, te_codes_tr, te_codes_te, te_cards, smooth=25.0):
    """Nested 5-Fold OOF Target Encoding bằng np.bincount (nhanh, chính xác tuyệt đối)."""
    tr_out = tr_x.copy()
    va_out = va_x.copy()
    te_out = te_x.copy()
    prior = float(y_tr.mean())
    y_tr_f64 = y_tr.astype(np.float64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_splits = list(skf.split(np.zeros(len(y_tr)), y_tr))

    for c, K in te_cards.items():
        c_tr = te_codes_tr[c][tr_mask]
        c_va = te_codes_tr[c][va_mask]
        c_te = te_codes_te[c]

        oof_te = np.empty(len(y_tr), dtype=np.float32)
        for in_tr, in_va in inner_splits:
            cnt = np.bincount(c_tr[in_tr], minlength=K)
            s = np.bincount(c_tr[in_tr], weights=y_tr_f64[in_tr], minlength=K)
            enc = (s + smooth * prior) / (cnt + smooth)
            oof_te[in_va] = enc[c_tr[in_va]].astype(np.float32)

        cnt_full = np.bincount(c_tr, minlength=K)
        s_full = np.bincount(c_tr, weights=y_tr_f64, minlength=K)
        enc_full = (s_full + smooth * prior) / (cnt_full + smooth)

        tr_out[f"{c}_te"] = oof_te
        va_out[f"{c}_te"] = enc_full[c_va].astype(np.float32)
        te_out[f"{c}_te"] = enc_full[c_te].astype(np.float32)

    return tr_out, va_out, te_out


def main():
    print(f"Đang xây dựng đặc trưng FE v2 cho {EXP_NAME}...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    X_tr_all, X_te_all, cat_features, te_codes_tr, te_codes_te, te_cards = build_fe_v2(train_df, test_df)
    y_all = train_df[TARGET_COL].values.astype(np.float32)
    folds = train_df["fold"].values
    print(f"Số đặc trưng trước TE: {X_tr_all.shape[1]} | TE cols: {len(te_cards)} | Cat: {len(cat_features)}")

    oof_preds = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "max_depth": 8,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.6,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    for fold in range(N_FOLDS):
        t0 = time.time()
        tr_mask = folds != fold
        va_mask = folds == fold

        X_tr, X_va, X_te = add_nested_te_fast(
            X_tr_all.loc[tr_mask], X_tr_all.loc[va_mask], X_te_all,
            tr_mask, va_mask, y_all[tr_mask], te_codes_tr, te_codes_te, te_cards, smooth=25.0
        )
        y_tr, y_va = y_all[tr_mask], y_all[va_mask]

        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_features, free_raw_data=True)
        dval = lgb.Dataset(X_va, label=y_va, categorical_feature=cat_features, reference=dtrain, free_raw_data=True)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=5000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(120, verbose=False), lgb.log_evaluation(500)],
        )

        va_preds = model.predict(X_va, num_iteration=model.best_iteration).astype(np.float32)
        va_auc = roc_auc_score(y_va, va_preds)
        oof_preds[va_mask] = va_preds
        fold_aucs.append(va_auc)

        test_preds += model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32) / N_FOLDS
        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best iter: {model.best_iteration} | Val AUC: {va_auc:.6f}")

        del X_tr, X_va, X_te, dtrain, dval, model
        gc.collect()

    overall_auc = roc_auc_score(y_all, oof_preds)
    print("\n==========================================")
    print(f"OVERALL 5-FOLD CV ROC AUC ({EXP_NAME}): {overall_auc:.6f}")
    print(f"MEAN FOLD AUC:                          {np.mean(fold_aucs):.6f}")
    print("==========================================")

    save_log(EXP_NAME, overall_auc, fold_aucs)
    np.save(OOF_DIR / f"{EXP_NAME}.npy", oof_preds)
    np.save(PREDS_DIR / f"{EXP_NAME}.npy", test_preds)

    sub = pd.DataFrame({ID_COL: test_df[ID_COL], TARGET_COL: test_preds})
    sub_path = SUB_DIR / f"sub_{EXP_NAME}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Đã lưu submission: {sub_path}")


if __name__ == "__main__":
    main()
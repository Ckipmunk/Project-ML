import gc
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, SUB_DIR,
    ID_COL, TARGET_COL, N_FOLDS, SEED
)
from src.train_dcnv2 import save_log
from src.fe_v2 import build_fe_v2
from src.train_lgb_fe2 import add_nested_te_fast

EXP_NAME = "v12_lgb_fe2_reg"


def main():
    print(f"Đang chạy {EXP_NAME} (LightGBM chính quy hóa mạnh + xuất Feature Importance)...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    X_tr_all, X_te_all, cat_features, te_codes_tr, te_codes_te, te_cards = build_fe_v2(train_df, test_df)
    y_all = train_df[TARGET_COL].values.astype(np.float32)
    folds = train_df["fold"].values

    oof_preds = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []
    fi_accum = None

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.02,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.35,
        "reg_alpha": 5.0,
        "reg_lambda": 20.0,
        "max_bin": 255,
        "random_state": SEED + 12,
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
            num_boost_round=6000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(1000)],
        )

        va_preds = model.predict(X_va, num_iteration=model.best_iteration).astype(np.float32)
        va_auc = roc_auc_score(y_va, va_preds)
        oof_preds[va_mask] = va_preds
        fold_aucs.append(va_auc)

        test_preds += model.predict(X_te, num_iteration=model.best_iteration).astype(np.float32) / N_FOLDS

        imp = pd.Series(model.feature_importance(importance_type="gain"), index=X_tr.columns)
        fi_accum = imp if fi_accum is None else fi_accum.add(imp, fill_value=0.0)

        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best iter: {model.best_iteration} | Val AUC: {va_auc:.6f}")

        del X_tr, X_va, X_te, dtrain, dval, model
        gc.collect()

    overall_auc = roc_auc_score(y_all, oof_preds)
    print("\n==========================================")
    print(f"OVERALL 5-FOLD CV ROC AUC ({EXP_NAME}): {overall_auc:.6f}")
    print(f"MEAN FOLD AUC:                          {np.mean(fold_aucs):.6f}")
    print("==========================================")

    print("\n=== TOP 25 FEATURE IMPORTANCE (GAIN) ===")
    top25 = (fi_accum / N_FOLDS).sort_values(ascending=False).head(25)
    for k, v in top25.items():
        print(f"  {k:40s}: {v:12.1f}")

    save_log(EXP_NAME, overall_auc, fold_aucs)
    np.save(OOF_DIR / f"{EXP_NAME}.npy", oof_preds)
    np.save(PREDS_DIR / f"{EXP_NAME}.npy", test_preds)

    sub = pd.DataFrame({ID_COL: test_df[ID_COL], TARGET_COL: test_preds})
    sub_path = SUB_DIR / f"sub_{EXP_NAME}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Đã lưu submission: {sub_path}")


if __name__ == "__main__":
    main()
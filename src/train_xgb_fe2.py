import gc
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, SUB_DIR,
    ID_COL, TARGET_COL, N_FOLDS, SEED
)
from src.train_dcnv2 import save_log
from src.fe_v2 import build_fe_v2
from src.train_lgb_fe2 import add_nested_te_fast

EXP_NAME = "v11_xgb_fe2"


def main():
    print(f"Đang xây dựng đặc trưng FE v2 cho {EXP_NAME}...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    X_tr_all, X_te_all, cat_features, te_codes_tr, te_codes_te, te_cards = build_fe_v2(train_df, test_df)
    y_all = train_df[TARGET_COL].values.astype(np.float32)
    folds = train_df["fold"].values

    # Ép kiểu category đồng nhất giữa train và test cho XGBoost enable_categorical
    for c in cat_features:
        cats = np.union1d(X_tr_all[c].unique(), X_te_all[c].unique())
        dtype = pd.CategoricalDtype(categories=cats)
        X_tr_all[c] = X_tr_all[c].astype(dtype)
        X_te_all[c] = X_te_all[c].astype(dtype)

    oof_preds = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "device": "cuda",
        "learning_rate": 0.02,
        "max_depth": 6,
        "min_child_weight": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.45,
        "reg_alpha": 3.0,
        "reg_lambda": 15.0,
        "max_cat_to_onehot": 8,
        "max_cat_threshold": 64,
        "seed": SEED,
    }

    for fold in range(N_FOLDS):
        t0 = time.time()
        tr_mask = folds != fold
        va_mask = folds == fold

        X_tr, X_va, X_te = add_nested_te_fast(
            X_tr_all.loc[tr_mask], X_tr_all.loc[va_mask], X_te_all,
            tr_mask, va_mask, y_all[tr_mask],
            te_codes_tr, te_codes_te, te_cards, smooth=25.0
        )
        y_tr, y_va = y_all[tr_mask], y_all[va_mask]

        dtrain = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
        dval = xgb.DMatrix(X_va, label=y_va, enable_categorical=True)
        dtest = xgb.DMatrix(X_te, enable_categorical=True)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=6000,
            evals=[(dval, "val")],
            early_stopping_rounds=200,
            verbose_eval=500,
        )

        va_preds = model.predict(dval, iteration_range=(0, model.best_iteration + 1)).astype(np.float32)
        va_auc = roc_auc_score(y_va, va_preds)
        oof_preds[va_mask] = va_preds
        fold_aucs.append(va_auc)

        test_preds += model.predict(dtest, iteration_range=(0, model.best_iteration + 1)).astype(np.float32) / N_FOLDS
        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best iter: {model.best_iteration} | Val AUC: {va_auc:.6f}")

        del X_tr, X_va, X_te, dtrain, dval, dtest, model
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
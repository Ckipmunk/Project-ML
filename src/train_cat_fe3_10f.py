import gc
import time
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, SUB_DIR,
    ID_COL, TARGET_COL, SEED
)
from src.train_dcnv2 import save_log
from src.fe_v3 import build_fe_v3, add_nested_te_v3

EXP_NAME = "v14_cat_fe3_10f"
N_SPLITS = 10


def main():
    print(f"Đang xây dựng đặc trưng FE v3 cho {EXP_NAME} ({N_SPLITS}-Fold)...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    X_tr_all, X_te_all, cat_features, te_codes_tr, te_codes_te, te_cards = build_fe_v3(train_df, test_df)
    y_all = train_df[TARGET_COL].values.astype(np.int32)
    print(f"Đặc trưng trước TE: {X_tr_all.shape[1]} | Cat: {len(cat_features)} | TE cols (x2): {len(te_cards)}")

    for c in cat_features:
        X_tr_all[c] = X_tr_all[c].astype(np.int32)
        X_te_all[c] = X_te_all[c].astype(np.int32)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_preds = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr_all, y_all)):
        t0 = time.time()
        tr_mask = np.zeros(len(train_df), dtype=bool)
        va_mask = np.zeros(len(train_df), dtype=bool)
        tr_mask[tr_idx] = True
        va_mask[va_idx] = True

        X_tr, X_va, X_te = add_nested_te_v3(
            X_tr_all.iloc[tr_idx], X_tr_all.iloc[va_idx], X_te_all,
            tr_mask, va_mask, y_all[tr_idx].astype(np.float32),
            te_codes_tr, te_codes_te, te_cards,
            smooths=(10.0, 50.0), seed=SEED + 50 + fold
        )
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]

        tr_pool = Pool(X_tr, y_tr, cat_features=cat_features)
        va_pool = Pool(X_va, y_va, cat_features=cat_features)
        te_pool = Pool(X_te, cat_features=cat_features)

        model = CatBoostClassifier(
            iterations=7000,
            learning_rate=0.025,
            depth=7,
            l2_leaf_reg=12.0,
            random_strength=1.0,
            border_count=128,
            loss_function="Logloss",
            eval_metric="AUC",
            task_type="GPU",
            random_seed=SEED + 200 + fold,
            early_stopping_rounds=300,
            verbose=1000,
        )
        model.fit(tr_pool, eval_set=va_pool, use_best_model=True)

        va_preds = model.predict_proba(va_pool)[:, 1].astype(np.float32)
        va_auc = roc_auc_score(y_va, va_preds)
        oof_preds[va_idx] = va_preds
        fold_aucs.append(va_auc)

        test_preds += model.predict_proba(te_pool)[:, 1].astype(np.float32) / N_SPLITS
        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best iter: {model.get_best_iteration()} | Val AUC: {va_auc:.6f}")

        del X_tr, X_va, X_te, tr_pool, va_pool, te_pool, model
        gc.collect()

    overall_auc = roc_auc_score(y_all, oof_preds)
    print("\n==========================================")
    print(f"OVERALL 10-FOLD CV ROC AUC ({EXP_NAME}): {overall_auc:.6f}")
    print(f"MEAN FOLD AUC:                           {np.mean(fold_aucs):.6f}")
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
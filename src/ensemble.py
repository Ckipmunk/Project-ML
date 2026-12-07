import numpy as np
import pandas as pd
from scipy.special import logit, expit
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from src.config import TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, SUB_DIR, ID_COL, TARGET_COL

MODELS = [
    "v1_resnet_baseline",
    "v2_resnet_plr_fe",
    "v3_dcnv2_compact",
    "v4_ft_transformer",
]

def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1.0 - 1e-6))

def optimize_weights(X: np.ndarray, y: np.ndarray, n_restarts: int = 8) -> tuple[np.ndarray, float]:
    n_models = X.shape[1]
    best_w = np.ones(n_models) / n_models
    best_auc = roc_auc_score(y, X @ best_w)

    rng = np.random.default_rng(42)
    starts = [np.ones(n_models) / n_models] + [rng.dirichlet(np.ones(n_models)) for _ in range(n_restarts)]

    for w0 in starts:
        res = minimize(
            lambda w: -roc_auc_score(y, X @ (np.maximum(w, 0) / (np.maximum(w, 0).sum() + 1e-12))),
            w0,
            method="Nelder-Mead",
            options={"maxiter": 600},
        )
        w = np.maximum(res.x, 0)
        if w.sum() == 0:
            continue
        w /= w.sum()
        auc = roc_auc_score(y, X @ w)
        if auc > best_auc:
            best_auc = auc
            best_w = w
    return best_w, best_auc

def main():
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    y = train_df[TARGET_COL].values

    oofs = [np.load(OOF_DIR / f"{m}.npy") for m in MODELS]
    preds = [np.load(PREDS_DIR / f"{m}.npy") for m in MODELS]

    print("=== 1. ĐIỂM CV ĐƠN LẺ TỪNG MÔ HÌNH ===")
    for m, o in zip(MODELS, oofs):
        print(f"  {m:22s}: {roc_auc_score(y, o):.6f}")

    # 1. Raw Logit
    L_oof = np.column_stack([to_logit(o) for o in oofs])
    L_test = np.column_stack([to_logit(p) for p in preds])
    w_raw, auc_raw = optimize_weights(L_oof, y)

    # 2. Standardized Logit (khắc phục lệch thang đo do label_smoothing)
    L_mean = L_oof.mean(axis=0, keepdims=True)
    L_std = L_oof.std(axis=0, keepdims=True) + 1e-8
    Z_oof = (L_oof - L_mean) / L_std
    Z_test = (L_test - L_test.mean(axis=0, keepdims=True)) / (L_test.std(axis=0, keepdims=True) + 1e-8)
    w_std, auc_std = optimize_weights(Z_oof, y)

    # 3. Weighted Rank Averaging
    R_oof = np.column_stack([rankdata(o) / len(o) for o in oofs])
    R_test = np.column_stack([rankdata(p) / len(p) for p in preds])
    w_rank, auc_rank = optimize_weights(R_oof, y)

    print("\n=== 2. SO SÁNH 3 PHƯƠNG PHÁP ENSEMBLE (4 MÔ HÌNH) ===")
    print(f"  Raw Logit          | CV: {auc_raw:.6f} | Weights: {np.round(w_raw, 3)}")
    print(f"  Standardized Logit | CV: {auc_std:.6f} | Weights: {np.round(w_std, 3)}")
    print(f"  Weighted Rank      | CV: {auc_rank:.6f} | Weights: {np.round(w_rank, 3)}")

    # Xuất 2 file tốt nhất: Standardized Logit (hoặc Raw Logit) và Weighted Rank
    best_logit_pred = expit(Z_test @ w_std) if auc_std >= auc_raw else expit(L_test @ w_raw)
    logit_tag = "std_logit" if auc_std >= auc_raw else "raw_logit"

    sub_logit = pd.DataFrame({ID_COL: test_df[ID_COL], TARGET_COL: best_logit_pred})
    path_logit = SUB_DIR / f"sub_ens4_{logit_tag}.csv"
    sub_logit.to_csv(path_logit, index=False)

    sub_rank = pd.DataFrame({ID_COL: test_df[ID_COL], TARGET_COL: R_test @ w_rank})
    path_rank = SUB_DIR / "sub_ens4_rank.csv"
    sub_rank.to_csv(path_rank, index=False)

    print(f"\nĐã xuất 2 file submission:")
    print(f"  1) {path_logit}")
    print(f"  2) {path_rank}")

if __name__ == "__main__":
    main()
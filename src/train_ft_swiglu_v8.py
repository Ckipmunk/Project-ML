import gc
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import QuantileTransformer, OrdinalEncoder
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, CKPT_DIR, SUB_DIR,
    ID_COL, TARGET_COL, BOOL_COLS, N_FOLDS, SEED, seed_everything
)
from src.train_dcnv2 import (
    add_compact_features, TabularDataset, ModelEMA, predict_loader, save_log
)
from src.train_ft_swiglu import FTTransformerSwiGLU, LinearPLRTokenizer

# --- HYPERPARAMETERS ---
BATCH_SIZE = 2048
VAL_BATCH_SIZE = 4096
EPOCHS = 38
WARMUP_EPOCHS = 3
LR = 6e-4
WEIGHT_DECAY = 6e-4
PATIENCE = 8
EMA_DECAY = 0.995
EXP_NAME = "v8_ft_swiglu_deep"


def build_model(num_cont_features: int, cat_cardinalities: list[int]) -> FTTransformerSwiGLU:
    model = FTTransformerSwiGLU(
        num_cont_features=num_cont_features,
        cat_cardinalities=cat_cardinalities,
        d_token=128,
        n_layers=5,
        n_heads=8,
        d_ff=320,
        dropout=0.25,
    )
    model.num_tokenizer = LinearPLRTokenizer(
        num_cont_features, d_token=128, n_frequencies=32, sigma=0.1
    )
    return model


def main():
    seed_everything(SEED + 20)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy {EXP_NAME} trên: {device}")

    train_df, num_cols, cat_cols = add_compact_features(pd.read_parquet(TRAIN_PARQUET))
    test_df, _, _ = add_compact_features(pd.read_parquet(TEST_PARQUET))
    all_cat_cols = cat_cols + BOOL_COLS

    oof_preds = np.zeros(len(train_df), dtype=np.float32)
    test_preds = np.zeros(len(test_df), dtype=np.float32)
    fold_aucs = []

    for fold in range(N_FOLDS):
        t0 = time.time()
        tr_mask = (train_df["fold"] != fold).values
        va_mask = (train_df["fold"] == fold).values
        tr_fold = train_df.loc[tr_mask]
        va_fold = train_df.loc[va_mask]

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=SEED)
        x_tr_num = qt.fit_transform(tr_fold[num_cols].values).astype(np.float32)
        x_va_num = qt.transform(va_fold[num_cols].values).astype(np.float32)
        x_te_num = qt.transform(test_df[num_cols].values).astype(np.float32)

        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_tr_cat = (oe.fit_transform(tr_fold[all_cat_cols].astype(str)) + 1).astype(np.int64)
        x_va_cat = (oe.transform(va_fold[all_cat_cols].astype(str)) + 1).astype(np.int64)
        x_te_cat = (oe.transform(test_df[all_cat_cols].astype(str)) + 1).astype(np.int64)
        cat_cards = [len(cats) + 1 for cats in oe.categories_]

        y_tr = tr_fold[TARGET_COL].values.astype(np.float32)
        y_va = va_fold[TARGET_COL].values.astype(np.float32)

        tr_loader = DataLoader(TabularDataset(x_tr_num, x_tr_cat, y_tr), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        va_loader = DataLoader(TabularDataset(x_va_num, x_va_cat), batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
        te_loader = DataLoader(TabularDataset(x_te_num, x_te_cat), batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

        model = build_model(x_tr_num.shape[1], cat_cards).to(device)
        ema = ModelEMA(model, decay=EMA_DECAY)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        def lr_lambda(ep):
            if ep < WARMUP_EPOCHS:
                return float(ep + 1) / float(WARMUP_EPOCHS)
            progress = (ep - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
            return 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        best_auc = 0.0
        best_va_preds = None
        no_improve = 0
        ckpt_path = CKPT_DIR / f"{EXP_NAME}_fold{fold}.pt"

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for x_num, x_cat, y in tr_loader:
                x_num = x_num.to(device, non_blocking=True)
                x_cat = x_cat.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x_num, x_cat)
                    loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)

            scheduler.step()
            va_preds = predict_loader(ema.ema, va_loader, device)
            va_auc = roc_auc_score(y_va, va_preds)

            if va_auc > best_auc:
                best_auc = va_auc
                best_va_preds = va_preds
                no_improve = 0
                torch.save(ema.ema.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"  Fold {fold} early stop tại epoch {epoch} | Best AUC: {best_auc:.6f}")
                    break

        oof_preds[va_mask] = best_va_preds
        fold_aucs.append(best_auc)

        model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        test_preds += predict_loader(model, te_loader, device) / N_FOLDS

        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best Val AUC: {best_auc:.6f}")

        del model, ema, tr_loader, va_loader, te_loader, x_tr_num, x_va_num, x_te_num
        gc.collect()
        torch.cuda.empty_cache()

    overall_auc = roc_auc_score(train_df[TARGET_COL].values, oof_preds)
    print("\n==========================================")
    print(f"OVERALL 5-FOLD CV ROC AUC: {overall_auc:.6f}")
    print(f"MEAN FOLD AUC:             {np.mean(fold_aucs):.6f}")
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
import gc
import csv
import copy
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import QuantileTransformer, OrdinalEncoder
from sklearn.metrics import roc_auc_score

from src.config import (
    TRAIN_PARQUET, TEST_PARQUET, OOF_DIR, PREDS_DIR, CKPT_DIR, SUB_DIR, LOG_DIR,
    ID_COL, TARGET_COL, NUM_COLS, CAT_COLS, BOOL_COLS, N_FOLDS, SEED, seed_everything
)

# --- HYPERPARAMETERS ---
BATCH_SIZE = 2048
VAL_BATCH_SIZE = 8192
EPOCHS = 35
LR = 5e-4
WEIGHT_DECAY = 5e-4
PATIENCE = 7
LABEL_SMOOTHING = 0.005
EMA_DECAY = 0.995
EXP_NAME = "v3_dcnv2_compact"

def add_compact_features(df: pd.DataFrame):
    """Chỉ thêm 7 đặc trưng cốt lõi, không tạo nhiễu hay leak."""
    df = df.copy()
    df["risk_flag_sum"] = df[BOOL_COLS].sum(axis=1).astype(np.float32)
    df["amount_to_balance"] = (df["amount_usd"] / (df["account_balance_usd"] + 1.0)).astype(np.float32)
    df["implied_speed_kmh"] = (df["distance_from_home_km"] / (df["hours_since_last_txn"] + 0.05)).astype(np.float32)
    df["velocity_x_risk"] = (df["velocity_score"] * df["merchant_risk_score"]).astype(np.float32)
    df["hour_sin"] = np.sin(2 * np.pi * df["time_of_day_hour"] / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * df["time_of_day_hour"] / 24.0).astype(np.float32)
    df["card_age_ratio"] = (df["card_age_months"] / (df["customer_age"] * 12.0 + 1.0)).astype(np.float32)

    pattern = np.zeros(len(df), dtype=np.int32)
    for i, c in enumerate(BOOL_COLS):
        pattern += df[c].astype(np.int32).values * (1 << i)
    df["risk_pattern_cat"] = pattern.astype(str)

    num_cols = NUM_COLS + [
        "risk_flag_sum", "amount_to_balance", "implied_speed_kmh",
        "velocity_x_risk", "hour_sin", "hour_cos", "card_age_ratio",
    ]
    cat_cols = CAT_COLS + ["risk_pattern_cat"]
    return df, num_cols, cat_cols

class TabularDataset(Dataset):
    def __init__(self, x_num, x_cat, y=None):
        self.x_num = torch.from_numpy(x_num)
        self.x_cat = torch.from_numpy(x_cat)
        self.y = torch.from_numpy(y) if y is not None else None

    def __len__(self):
        return len(self.x_num)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_num[idx], self.x_cat[idx], self.y[idx]
        return self.x_num[idx], self.x_cat[idx]

class CrossLayerV2(nn.Module):
    """Low-rank Cross Layer của DCNv2: x_{l+1} = x_0 * (U (V^T x_l) + b) + x_l"""
    def __init__(self, dim: int, rank: int = 64, dropout: float = 0.1):
        super().__init__()
        self.v = nn.Linear(dim, rank, bias=False)
        self.u = nn.Linear(rank, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x0, xl):
        cross = x0 * self.u(self.drop(self.v(xl)))
        return self.norm(xl + cross)

class DCNv2Model(nn.Module):
    def __init__(self, num_features: int, cat_cardinalities: list[int], cross_layers: int = 3, hidden_dim: int = 384, dropout: float = 0.25):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, min(24, max(4, (card + 1) // 2)))
            for card in cat_cardinalities
        ])
        emb_dim = sum(e.embedding_dim for e in self.embeddings)
        in_dim = num_features + emb_dim

        self.in_norm = nn.LayerNorm(in_dim)

        # Nhánh Cross
        self.cross_layers = nn.ModuleList([
            CrossLayerV2(in_dim, rank=min(64, in_dim), dropout=0.1)
            for _ in range(cross_layers)
        ])

        # Nhánh Deep
        self.deep = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )

        self.head = nn.Linear(in_dim + hidden_dim // 2, 1)

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x0 = self.in_norm(torch.cat([x_num] + embs, dim=1))

        xl = x0
        for layer in self.cross_layers:
            xl = layer(x0, xl)

        xd = self.deep(x0)
        return self.head(torch.cat([xl, xd], dim=1)).squeeze(-1)

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p, alpha=1.0 - self.decay)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)

@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        x_num = batch[0].to(device, non_blocking=True)
        x_cat = batch[1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x_num, x_cat)
        preds.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(preds)

def save_log(exp_name, overall_auc, fold_aucs):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "experiments.csv"
    exists = log_file.exists()
    with open(log_file, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not exists:
            w.writerow(["timestamp", "exp_name", "cv_auc", "mean_fold_auc", "fold_aucs"])
        w.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            exp_name,
            f"{overall_auc:.6f}",
            f"{np.mean(fold_aucs):.6f}",
            " | ".join(f"{s:.6f}" for s in fold_aucs),
        ])

def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy {EXP_NAME} trên: {device}")

    train_df, num_cols, cat_cols = add_compact_features(pd.read_parquet(TRAIN_PARQUET))
    test_df, _, _ = add_compact_features(pd.read_parquet(TEST_PARQUET))
    print(f"Số cột Numerical: {len(num_cols)} | Categorical: {len(cat_cols)} | Boolean: {len(BOOL_COLS)}")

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
        x_tr_num = np.hstack([qt.fit_transform(tr_fold[num_cols].values), tr_fold[BOOL_COLS].values]).astype(np.float32)
        x_va_num = np.hstack([qt.transform(va_fold[num_cols].values), va_fold[BOOL_COLS].values]).astype(np.float32)
        x_te_num = np.hstack([qt.transform(test_df[num_cols].values), test_df[BOOL_COLS].values]).astype(np.float32)

        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_tr_cat = (oe.fit_transform(tr_fold[cat_cols]) + 1).astype(np.int64)
        x_va_cat = (oe.transform(va_fold[cat_cols]) + 1).astype(np.int64)
        x_te_cat = (oe.transform(test_df[cat_cols]) + 1).astype(np.int64)
        cat_cards = [len(cats) + 1 for cats in oe.categories_]

        y_tr = tr_fold[TARGET_COL].values.astype(np.float32)
        y_va = va_fold[TARGET_COL].values.astype(np.float32)

        tr_loader = DataLoader(TabularDataset(x_tr_num, x_tr_cat, y_tr), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
        va_loader = DataLoader(TabularDataset(x_va_num, x_va_cat), batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
        te_loader = DataLoader(TabularDataset(x_te_num, x_te_cat), batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

        model = DCNv2Model(x_tr_num.shape[1], cat_cards).to(device)
        ema = ModelEMA(model, decay=EMA_DECAY)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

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
                # Label smoothing nhẹ chống overconfidence
                y_smooth = y * (1.0 - LABEL_SMOOTHING) + 0.5 * LABEL_SMOOTHING

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x_num, x_cat)
                    loss = criterion(logits, y_smooth)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)

            scheduler.step()
            # Đánh giá trên mô hình EMA (ổn định hơn)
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
    print(f"OVERALL 5-FOLD CV ROC AUC: {overall_auc:.6f} (Baseline: 0.940860)")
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
import gc
import csv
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
    ID_COL, TARGET_COL, BOOL_COLS, N_FOLDS, SEED, seed_everything
)
from src.features import build_base_features, add_fold_target_encoding

# --- HYPERPARAMETERS ---
BATCH_SIZE = 2048
VAL_BATCH_SIZE = 8192
EPOCHS = 30
LR = 1e-3
WEIGHT_DECAY = 2e-4
PATIENCE = 6
NOISE_STD = 0.015
EXP_NAME = "v2_resnet_plr_fe"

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

class PLREmbedding(nn.Module):
    """Periodic Linear-ReLU Embeddings cho biến số (Gorishniy et al., NeurIPS 2022)."""
    def __init__(self, num_features: int, n_frequencies: int = 12, d_embedding: int = 12, sigma: float = 0.1):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(num_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(num_features, 2 * n_frequencies, d_embedding))
        self.bias = nn.Parameter(torch.zeros(num_features, d_embedding))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / np.sqrt(2 * n_frequencies))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F)
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.frequencies.unsqueeze(0)
        v = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)  # (B, F, 2K)
        out = torch.einsum("bfk,fkd->bfd", v, self.weight) + self.bias
        return self.act(out).flatten(1)  # (B, F * D)

class ResNetBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)

class TabularResNetPLR(nn.Module):
    def __init__(self, num_features: int, cat_cardinalities: list[int], hidden_dim: int = 384, num_blocks: int = 3, dropout: float = 0.30):
        super().__init__()
        self.plr = PLREmbedding(num_features, n_frequencies=12, d_embedding=12, sigma=0.1)
        plr_dim = num_features * 12

        self.embeddings = nn.ModuleList([
            nn.Embedding(card, min(24, max(4, (card + 1) // 2)))
            for card in cat_cardinalities
        ])
        emb_dim = sum(e.embedding_dim for e in self.embeddings)

        self.input_layer = nn.Sequential(
            nn.Linear(plr_dim + emb_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([ResNetBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_num, x_cat):
        num_emb = self.plr(x_num)
        cat_embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([num_emb] + cat_embs, dim=1)
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)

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
    for d in [OOF_DIR, PREDS_DIR, CKPT_DIR, SUB_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy {EXP_NAME} trên: {device}")

    print("Đang tạo đặc trưng (Feature Engineering)...")
    train_raw = pd.read_parquet(TRAIN_PARQUET)
    test_raw = pd.read_parquet(TEST_PARQUET)
    train_df, test_df, num_cols, cat_cols = build_base_features(train_raw, test_raw)
    del train_raw, test_raw
    gc.collect()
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

        # 1. OOF Target Encoding trong fold
        tr_te, va_te, te_te = add_fold_target_encoding(tr_fold, va_fold, test_df, m=50.0)

        # 2. QuantileTransformer cho toàn bộ biến số + TE
        tr_num_raw = np.hstack([tr_fold[num_cols].values, tr_te]).astype(np.float32)
        va_num_raw = np.hstack([va_fold[num_cols].values, va_te]).astype(np.float32)
        te_num_raw = np.hstack([test_df[num_cols].values, te_te]).astype(np.float32)

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=SEED)
        x_tr_num = np.hstack([qt.fit_transform(tr_num_raw), tr_fold[BOOL_COLS].values]).astype(np.float32)
        x_va_num = np.hstack([qt.transform(va_num_raw), va_fold[BOOL_COLS].values]).astype(np.float32)
        x_te_num = np.hstack([qt.transform(te_num_raw), test_df[BOOL_COLS].values]).astype(np.float32)
        del tr_num_raw, va_num_raw, te_num_raw, tr_te, va_te, te_te

        # 3. OrdinalEncoder cho biến phân loại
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

        model = TabularResNetPLR(x_tr_num.shape[1], cat_cards).to(device)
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

                if NOISE_STD > 0:
                    x_num = x_num + torch.randn_like(x_num) * NOISE_STD

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x_num, x_cat)
                    loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            va_preds = predict_loader(model, va_loader, device)
            va_auc = roc_auc_score(y_va, va_preds)

            if va_auc > best_auc:
                best_auc = va_auc
                best_va_preds = va_preds
                no_improve = 0
                torch.save(model.state_dict(), ckpt_path)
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

        del model, tr_loader, va_loader, te_loader, x_tr_num, x_va_num, x_te_num, x_tr_cat, x_va_cat, x_te_cat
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
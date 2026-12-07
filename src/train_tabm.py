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
    add_compact_features, TabularDataset, ModelEMA, save_log
)

# --- HYPERPARAMETERS ---
BATCH_SIZE = 2048
VAL_BATCH_SIZE = 4096
EPOCHS = 35
WARMUP_EPOCHS = 2
LR = 1e-3
WEIGHT_DECAY = 3e-4
PATIENCE = 7
EMA_DECAY = 0.995
K_ENSEMBLE = 16
EXP_NAME = "v6_tabm_plr"

class PLREmbedding(nn.Module):
    """Periodic Linear-ReLU Embeddings chỉ áp dụng cho biến số liên tục."""
    def __init__(self, num_features: int, n_frequencies: int = 16, d_embedding: int = 12, sigma: float = 0.1):
        super().__init__()
        self.frequencies = nn.Parameter(torch.randn(num_features, n_frequencies) * sigma)
        self.weight = nn.Parameter(torch.empty(num_features, 2 * n_frequencies, d_embedding))
        self.bias = nn.Parameter(torch.zeros(num_features, d_embedding))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / np.sqrt(2 * n_frequencies))
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = 2.0 * np.pi * x.unsqueeze(-1) * self.frequencies.unsqueeze(0)
        v = torch.cat([torch.sin(v), torch.cos(v)], dim=-1)
        out = torch.einsum("bfk,fkd->bfd", v, self.weight) + self.bias
        return self.act(out).flatten(1)

class BatchEnsembleLinear(nn.Module):
    """Lớp Linear chia sẻ trọng số W cho k mạng con với adapter rank-1 (r, s)."""
    def __init__(self, in_features: int, out_features: int, k: int, r_std: float = 0.15):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, in_features) + torch.randn(k, in_features) * r_std)
        self.s = nn.Parameter(torch.ones(k, out_features))
        self.bias = nn.Parameter(torch.zeros(k, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_features)
        x = x * self.r.unsqueeze(0)
        x = torch.einsum("bki,oi->bko", x, self.weight)
        x = x * self.s.unsqueeze(0) + self.bias.unsqueeze(0)
        return x

class TabMBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, k: int, dropout: float = 0.2, r_std: float = 0.15):
        super().__init__()
        self.linear = BatchEnsembleLinear(in_dim, out_dim, k, r_std=r_std)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.norm(self.linear(x))))

class TabMModel(nn.Module):
    def __init__(
        self,
        num_cont_features: int,
        cat_cardinalities: list[int],
        k: int = K_ENSEMBLE,
        hidden_dim: int = 320,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.k = k
        self.plr = PLREmbedding(num_cont_features, n_frequencies=16, d_embedding=12, sigma=0.1)
        plr_dim = num_cont_features * 12

        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, min(24, max(4, (card + 1) // 2)))
            for card in cat_cardinalities
        ])
        emb_dim = sum(e.embedding_dim for e in self.cat_embeddings)
        in_dim = plr_dim + num_cont_features + emb_dim

        self.in_norm = nn.LayerNorm(in_dim)
        self.block1 = TabMBlock(in_dim, hidden_dim, k, dropout=dropout, r_std=0.25)
        self.block2 = TabMBlock(hidden_dim, hidden_dim, k, dropout=dropout, r_std=0.10)
        self.block3 = TabMBlock(hidden_dim, hidden_dim, k, dropout=dropout, r_std=0.10)

        # Head riêng cho từng thành viên trong k mạng con
        self.head_w = nn.Parameter(torch.empty(k, hidden_dim))
        self.head_b = nn.Parameter(torch.zeros(k))
        nn.init.normal_(self.head_w, mean=0.0, std=1.0 / np.sqrt(hidden_dim))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        num_plr = self.plr(x_num)
        cat_embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
        x = self.in_norm(torch.cat([x_num, num_plr] + cat_embs, dim=1))

        # Nhân bản thành (B, K, D) để chạy song song K mạng con
        x = x.unsqueeze(1).expand(-1, self.k, -1)
        h1 = self.block1(x)
        h2 = h1 + self.block2(h1)
        h3 = h2 + self.block3(h2)

        logits = torch.einsum("bkd,kd->bk", h3, self.head_w) + self.head_b.unsqueeze(0)
        return logits  # (B, K)

@torch.no_grad()
def predict_tabm(model, loader, device):
    model.eval()
    preds = []
    for batch in loader:
        x_num = batch[0].to(device, non_blocking=True)
        x_cat = batch[1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x_num, x_cat)  # (B, K)
        # Trung bình xác suất của K mạng con (chuẩn bài báo TabM)
        probs = torch.sigmoid(logits).float().mean(dim=1)
        preds.append(probs.cpu().numpy())
    return np.concatenate(preds)

def main():
    seed_everything(SEED + 2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang chạy {EXP_NAME} (K={K_ENSEMBLE}) trên: {device}")

    train_df, num_cols, cat_cols = add_compact_features(pd.read_parquet(TRAIN_PARQUET))
    test_df, _, _ = add_compact_features(pd.read_parquet(TEST_PARQUET))
    all_cat_cols = cat_cols + BOOL_COLS
    print(f"Số cột Numerical (PLR): {len(num_cols)} | Categorical + Boolean (Emb): {len(all_cat_cols)}")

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

        model = TabMModel(x_tr_num.shape[1], cat_cards).to(device)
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
                y = y.to(device, non_blocking=True).unsqueeze(1).expand(-1, K_ENSEMBLE)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x_num, x_cat)
                    loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema.update(model)

            scheduler.step()
            va_preds = predict_tabm(ema.ema, va_loader, device)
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
        test_preds += predict_tabm(model, te_loader, device) / N_FOLDS

        print(f"Fold {fold} xong ({time.time() - t0:.1f}s) | Best Val AUC: {best_auc:.6f}")

        del model, ema, tr_loader, va_loader, te_loader, x_tr_num, x_va_num, x_te_num
        gc.collect()
        torch.cuda.empty_cache()

    overall_auc = roc_auc_score(train_df[TARGET_COL].values, oof_preds)
    print("\n==========================================")
    print(f"OVERALL 5-FOLD CV ROC AUC: {overall_auc:.6f} (v5: 0.944263)")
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
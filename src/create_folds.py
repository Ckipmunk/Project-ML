import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from src.config import (
    TRAIN_CSV, TEST_CSV, TRAIN_PARQUET, TEST_PARQUET,
    NUM_COLS, BOOL_COLS, CAT_COLS, TARGET_COL, N_FOLDS, SEED
)

def downcast(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    for c in NUM_COLS:
        df[c] = df[c].astype(np.float32)
    for c in BOOL_COLS:
        df[c] = df[c].astype(np.int8)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)
    if is_train:
        df[TARGET_COL] = df[TARGET_COL].astype(np.float32)
    return df

def main():
    train = downcast(pd.read_csv(TRAIN_CSV), is_train=True)
    test = downcast(pd.read_csv(TEST_CSV), is_train=False)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    train["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(train, train[TARGET_COL])):
        train.loc[val_idx, "fold"] = fold
    train["fold"] = train["fold"].astype(np.int8)

    print("Phân bố 5 Fold:")
    print(train.groupby("fold")[TARGET_COL].agg(["count", "mean"]))

    train.to_parquet(TRAIN_PARQUET, index=False)
    test.to_parquet(TEST_PARQUET, index=False)
    print(f"\nĐã lưu thành công: {TRAIN_PARQUET.name} & {TEST_PARQUET.name}")

if __name__ == "__main__":
    main()
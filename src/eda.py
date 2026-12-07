import pandas as pd
from src.config import TRAIN_PARQUET, TEST_PARQUET, NUM_COLS, CAT_COLS, BOOL_COLS, TARGET_COL

def main():
    tr = pd.read_parquet(TRAIN_PARQUET)
    te = pd.read_parquet(TEST_PARQUET)

    print("=== 1. MISSING VALUES (TEST) ===")
    print(te.isna().sum()[te.isna().sum() > 0])

    print("\n=== 2. CATEGORICAL: SỐ LƯỢNG NHÃN & NHÃN LẠ Ở TEST ===")
    for c in CAT_COLS:
        tr_set, te_set = set(tr[c].unique()), set(te[c].unique())
        unseen = te_set - tr_set
        print(f"- {c:20s}: train={len(tr_set):3d} | test={len(te_set):3d} | unseen={len(unseen)}")

    print("\n=== 3. TỶ LỆ FRAUD THEO TỪNG CỘT BOOLEAN ===")
    for c in BOOL_COLS:
        rates = tr.groupby(c)[TARGET_COL].mean().to_dict()
        print(f"- {c:30s}: 0 -> {rates.get(0, 0):.4%} | 1 -> {rates.get(1, 0):.4%}")

    print("\n=== 4. ĐỘ LỆCH (SKEWNESS) & MIN/MAX CỦA BIẾN SỐ (TRAIN vs TEST) ===")
    rows = []
    for c in NUM_COLS:
        rows.append({
            "col": c,
            "tr_min": round(float(tr[c].min()), 2),
            "tr_max": round(float(tr[c].max()), 2),
            "te_min": round(float(te[c].min()), 2),
            "te_max": round(float(te[c].max()), 2),
            "skew": round(float(tr[c].skew()), 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    main()
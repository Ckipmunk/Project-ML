from pathlib import Path
import random
import os
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OOF_DIR = ROOT_DIR / "oof"
PREDS_DIR = ROOT_DIR / "preds"
CKPT_DIR = ROOT_DIR / "checkpoints"
SUB_DIR = ROOT_DIR / "submissions"
LOG_DIR = ROOT_DIR / "logs"

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
TRAIN_PARQUET = DATA_DIR / "train_folds.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"

ID_COL = "id"
TARGET_COL = "is_fraud"
N_FOLDS = 5
SEED = 42

NUM_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]

CAT_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

for d in [OOF_DIR, PREDS_DIR, CKPT_DIR, SUB_DIR, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)
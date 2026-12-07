import os
import random
import csv
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from src.config import LOG_DIR

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def log_experiment(
    exp_name: str,
    model_name: str,
    features_desc: str,
    cv_auc: float,
    fold_aucs: list[float],
    notes: str = "",
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "experiments.csv"
    file_exists = log_file.exists()

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "exp_name": exp_name,
        "model": model_name,
        "features": features_desc,
        "cv_auc": f"{cv_auc:.6f}",
        "fold_aucs": " | ".join(f"{s:.5f}" for s in fold_aucs),
        "public_lb": "",
        "notes": notes,
    }

    with open(log_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
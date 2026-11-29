import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

LABELS = [
    "Complaint",
    "Delivery status",
    "Order",
    "Price / availability question",
    "Spam",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_PATH = os.path.join(BASE_DIR, "artifacts", "seed_train.csv")
TEST_PATH = os.path.join(BASE_DIR, "artifacts", "fixed_test.csv")
V1_PATH = os.path.join(BASE_DIR, "artifacts", "model_v1.joblib")


def load_seed_df() -> pd.DataFrame:
    return pd.read_csv(SEED_PATH)


def load_test_df() -> pd.DataFrame:
    return pd.read_csv(TEST_PATH)


def build_pipeline():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(C=2.0, class_weight="balanced", max_iter=2000, random_state=42),
    )


def evaluate_model(model, test_df: pd.DataFrame):
    preds = model.predict(test_df["text"])
    macro = round(float(f1_score(test_df["label"], preds, average="macro")), 4)
    scores = f1_score(test_df["label"], preds, labels=LABELS, average=None)
    per_class = {lbl: round(float(sc), 4) for lbl, sc in zip(LABELS, scores)}
    return macro, per_class


def build_training_mix(seed_df: pd.DataFrame, corr_rows: list[dict], max_share: float = 0.30):
    if not corr_rows:
        return seed_df.copy(), 0
    corr_df = pd.DataFrame(
        [{"text": r["text"], "label": r["corrected_label"]} for r in corr_rows]
    )
    max_corr = int(len(seed_df) * max_share / (1.0 - max_share))
    capped_df = corr_df.tail(max_corr)
    combined = pd.concat([seed_df[["text", "label"]], capped_df], ignore_index=True)
    return combined, len(capped_df)


def check_promotion_gate(prev_per_class: dict, cand_per_class: dict, max_drop: float = 0.05):
    prev_macro = float(np.mean(list(prev_per_class.values())))
    cand_macro = float(np.mean(list(cand_per_class.values())))
    drops = {c: round(prev_per_class[c] - cand_per_class[c], 4) for c in LABELS}
    broken = {c: d for c, d in drops.items() if d > max_drop}
    passed = (cand_macro >= prev_macro - 1e-6) and (len(broken) == 0)
    return passed, drops, broken

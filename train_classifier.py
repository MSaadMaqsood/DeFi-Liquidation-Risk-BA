"""
train_classifier.py — Task 8: behavioral liquidation classifier.

Trains a Random Forest to predict liquidation from BEHAVIOR + ARCHETYPE only.
No health factor, no leaky features (recency_gap_days, withdraw_count excluded
upstream in split_data.py). The thesis test: can pre-liquidation behavior alone
predict who gets liquidated?

Reads: clean_ready/{train,val,test}/dataset.csv + model_columns.txt
Writes (clean_ready/):
    metrics.txt                 - val + test accuracy/precision/recall/F1/AUC
    confusion_matrix.png
    roc_curve.png
    precision_recall_curve.png
    feature_importance.png      - which behaviors drive liquidation risk
    model.joblib
    wallet_risk_scores.csv      - all wallets scored + lending verdict

Usage:
    python train_classifier.py --data clean_ready --n-estimators 300
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score, precision_recall_curve, average_precision_score,
    precision_recall_fscore_support, accuracy_score,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("classifier")


def load_split(data_dir, name, cols):
    df = pd.read_csv(Path(data_dir) / name / "dataset.csv")
    X = df[cols]
    y = df["label"]
    users = df["user"] if "user" in df.columns else pd.Series(range(len(df)))
    log.info("%-5s: %d rows | positives=%d (%.1f%%)",
             name, len(df), int(y.sum()), 100 * y.mean())
    return X, y, users


def evaluate(model, X, y, split):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    acc = accuracy_score(y, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0)
    auc = roc_auc_score(y, prob)
    ap = average_precision_score(y, prob)
    log.info("[%s] acc=%.3f  precision=%.3f  recall=%.3f  F1=%.3f  AUC=%.3f  AP=%.3f",
             split, acc, p, r, f1, auc, ap)
    return dict(acc=acc, p=p, r=r, f1=f1, auc=auc, ap=ap, pred=pred, prob=prob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clean_ready")
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cols = (Path(args.data) / "model_columns.txt").read_text().split("\n")
    cols = [c for c in cols if c.strip()]
    log.info("Model features (%d): %s", len(cols), cols)

    Xtr, ytr, _ = load_split(args.data, "train", cols)
    Xva, yva, _ = load_split(args.data, "val", cols)
    Xte, yte, _ = load_split(args.data, "test", cols)

    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        class_weight="balanced", random_state=args.seed, n_jobs=-1)
    model.fit(Xtr, ytr)
    log.info("Trained on %d rows.", len(Xtr))

    val = evaluate(model, Xva, yva, "val")
    test = evaluate(model, Xte, yte, "test")

    out = Path(args.data)
    # metrics.txt
    with open(out / "metrics.txt", "w") as f:
        f.write("Behavioral liquidation classifier — NO health factor used.\n\n")
        f.write("=== TEST SET (report these) ===\n")
        f.write(classification_report(yte, test["pred"], digits=3, zero_division=0))
        f.write(f"\nROC-AUC (test): {test['auc']:.3f}\n")
        f.write(f"Avg Precision (test): {test['ap']:.3f}\n\n")
        f.write("=== VALIDATION (reference) ===\n")
        f.write(classification_report(yva, val["pred"], digits=3, zero_division=0))
        f.write(f"\nROC-AUC (val): {val['auc']:.3f}\n")
    log.info("Wrote metrics.txt")

    # confusion matrix
    cm = confusion_matrix(yte, test["pred"])
    ConfusionMatrixDisplay(cm, display_labels=["Safe", "Liquidated"]).plot(
        cmap="Blues", values_format="d")
    plt.title("Confusion Matrix (Test)")
    plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()

    # ROC
    fpr, tpr, _ = roc_curve(yte, test["prob"])
    plt.plot(fpr, tpr, label=f"RF (AUC={test['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test) — behavior only"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "roc_curve.png", dpi=150); plt.close()

    # PR curve (better for imbalance)
    prec, rec, _ = precision_recall_curve(yte, test["prob"])
    plt.plot(rec, prec, label=f"AP={test['ap']:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall (Test)"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "precision_recall_curve.png", dpi=150); plt.close()

    # feature importance
    imp = pd.Series(model.feature_importances_, index=cols).sort_values()
    plt.figure(figsize=(8, 6))
    imp.plot(kind="barh", color="#2563eb")
    plt.title("Feature Importance — behavioral drivers of liquidation")
    plt.tight_layout(); plt.savefig(out / "feature_importance.png", dpi=150); plt.close()
    log.info("Top features:\n%s", imp.sort_values(ascending=False).head(8).to_string())

    joblib.dump({"model": model, "cols": cols}, out / "model.joblib")
    log.info("Saved model.joblib + charts")

    score_all(model, cols, args.data)


def score_all(model, cols, data_dir):
    """Score every wallet (train+val+test) for the dashboard."""
    parts = []
    for name in ["train", "val", "test"]:
        p = Path(data_dir) / name / "dataset.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return
    allw = pd.concat(parts, ignore_index=True)
    prob = model.predict_proba(allw[cols])[:, 1]
    allw["liquidation_probability"] = prob

    def verdict(x):
        if x >= 0.66: return "HIGH RISK - do not lend"
        if x >= 0.33: return "MODERATE RISK - lend with caution"
        return "LOW RISK - acceptable"

    def badge(x):
        if x >= 0.66: return "CRITICAL"
        if x >= 0.33: return "WARNING"
        return "SAFE"

    allw["risk_badge"] = allw["liquidation_probability"].map(badge)
    allw["lending_verdict"] = allw["liquidation_probability"].map(verdict)

    keep = ["user", "liquidation_probability", "risk_badge", "lending_verdict", "label"]
    arch_cols = [c for c in allw.columns if c.startswith("arch_")]
    allw.sort_values("liquidation_probability", ascending=False)[keep + arch_cols] \
        .to_csv(Path(data_dir) / "wallet_risk_scores.csv", index=False)
    log.info("Wrote wallet_risk_scores.csv (%d wallets)", len(allw))


if __name__ == "__main__":
    main()

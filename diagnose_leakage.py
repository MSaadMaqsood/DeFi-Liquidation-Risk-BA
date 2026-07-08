"""
diagnose_leakage.py — find features that individually predict the label too well
(a sign of leakage / truncation confound).

Run: python diagnose_leakage.py --in clean_ready/wallet_features.csv
"""
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="in_path", default="clean_ready/wallet_features.csv")
args = ap.parse_args()

df = pd.read_csv(args.in_path)
y = df["label"]
feats = [c for c in df.columns if c not in ("user", "label")]

print(f"{'feature':30} {'AUC':>7}  {'mean_safe':>12} {'mean_liq':>12}")
print("-" * 65)
rows = []
for c in feats:
    x = pd.to_numeric(df[c], errors="coerce").fillna(0)
    try:
        auc = roc_auc_score(y, x)
    except Exception:
        auc = float("nan")
    # AUC < 0.5 means the feature is inversely related; fold to |AUC-0.5|
    strength = abs(auc - 0.5)
    rows.append((c, auc, strength, x[y == 0].mean(), x[y == 1].mean()))

for c, auc, strength, ms, ml in sorted(rows, key=lambda r: -r[2]):
    flag = "  <-- LEAKY?" if strength > 0.30 else ("  <- strong" if strength > 0.20 else "")
    print(f"{c:30} {auc:7.3f}  {ms:12.3f} {ml:12.3f}{flag}")

print("\nAUC near 0 or 1 (strength > ~0.4) = the feature almost perfectly")
print("separates the classes alone -> almost certainly leakage/truncation.")

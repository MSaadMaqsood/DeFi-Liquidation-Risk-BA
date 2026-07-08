"""
split_data.py — merge features + archetypes, then stratified train/val/test split.

Combines wallet_features.csv with wallet_archetypes.csv (adds the discovered
archetype as a model input), drops leaky/confounded features, one-hot encodes
the archetype, and writes clean_ready/{train,val,test}/dataset.csv.

LEAKY / EXCLUDED features (must match build_archetypes.py):
    recency_gap_days      - AUC 1.0, measured to liquidation cutoff (leak)
    withdraw_count        - AUC 0.317, truncation-confounded
    prior_liquidations    - constant 0 by cutoff design

Usage:
    python split_data.py --features clean_ready/wallet_features.csv \
        --archetypes clean_ready/wallet_archetypes.csv \
        --out clean_ready --val 0.15 --test 0.15 --seed 42
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("split")

# EXCLUDED: leaky/confounded features (must match build_archetypes.py rationale)
#   recency_gap_days   - AUC 1.0, measured to liquidation cutoff (hard leak)
#   withdraw_count     - AUC 0.317, truncation-confounded
#   prior_liquidations - constant 0 by cutoff design
#   account_age_days   - mildly truncation-affected (positives end at liquidation,
#                        so skew younger); dropped for maximum rigor
EXCLUDE = {"user", "label", "recency_gap_days", "withdraw_count",
           "prior_liquidations", "account_age_days"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="clean_ready/wallet_features.csv")
    ap.add_argument("--archetypes", default="clean_ready/wallet_archetypes.csv")
    ap.add_argument("--out", default="clean_ready")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    feats = pd.read_csv(args.features)
    arch = pd.read_csv(args.archetypes)[["user", "archetype_id", "archetype_name"]]
    feats["user"] = feats["user"].str.lower()
    arch["user"] = arch["user"].str.lower()

    df = feats.merge(arch, on="user", how="left")
    log.info("Merged: %d wallets", len(df))

    # behavioral feature columns (exclude leaky + id/label + name)
    behavioral = [c for c in feats.columns if c not in EXCLUDE]

    # one-hot the discovered archetype (its own predictive signal)
    arch_dummies = pd.get_dummies(df["archetype_name"], prefix="arch")
    model_cols = behavioral + list(arch_dummies.columns)

    X = pd.concat([df[behavioral], arch_dummies], axis=1)
    X["user"] = df["user"].values
    X["label"] = df["label"].values

    log.info("Model features (%d): %s", len(model_cols), model_cols)

    # stratified split: carve test, then val from the remainder
    y = X["label"]
    train_val, test = train_test_split(
        X, test_size=args.test, random_state=args.seed, stratify=y)
    rel_val = args.val / (1.0 - args.test)
    train, val = train_test_split(
        train_val, test_size=rel_val, random_state=args.seed,
        stratify=train_val["label"])

    base = Path(args.out)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        d = base / name
        d.mkdir(parents=True, exist_ok=True)
        part.to_csv(d / "dataset.csv", index=False)
        pos = int(part["label"].sum())
        log.info("%-5s: %5d rows | pos=%d neg=%d (%.1f%% pos)",
                 name, len(part), pos, len(part) - pos, 100 * pos / len(part))

    # persist the exact model column list for the trainer
    (base / "model_columns.txt").write_text("\n".join(model_cols))
    log.info("Wrote splits + model_columns.txt under '%s/'", args.out)


if __name__ == "__main__":
    main()
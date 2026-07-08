"""
twin_demo.py — Task 9: the twin-wallet demonstration.

Finds pairs of wallets in the SAME behavioral archetype that receive OPPOSITE
risk predictions from the model, then contrasts their behavioral fingerprints.

The story: "Even within the same behavioral class, the model distinguishes who
is actually at risk — from behavior alone, with no health factor."

Reads:  clean_ready/wallet_risk_scores.csv, clean_ready/wallet_features.csv,
        clean_ready/wallet_archetypes.csv
Writes: clean_ready/twin_pairs.csv          (best contrasting pairs)
        clean_ready/twin_demo.png           (side-by-side chart for slides)

Usage:
    python twin_demo.py --data clean_ready --archetype "Concentrated Volatile Borrower"
    python twin_demo.py --data clean_ready          # auto-picks best pair per archetype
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

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("twin")

# behavioral features to contrast in the demo (interpretable subset)
CONTRAST = ["borrow_to_supply_ratio", "repay_discipline", "volatile_collateral_share",
            "supply_then_borrow_rate", "collateral_concentration", "borrow_count",
            "n_distinct_assets", "reborrow_speed_days"]


def load(data_dir):
    d = Path(data_dir)
    scores = pd.read_csv(d / "wallet_risk_scores.csv")
    feats = pd.read_csv(d / "wallet_features.csv")
    arch = pd.read_csv(d / "wallet_archetypes.csv")
    for df in (scores, feats, arch):
        df["user"] = df["user"].str.lower()
    df = scores.merge(feats, on="user", how="left", suffixes=("", "_f"))
    df = df.merge(arch[["user", "archetype_name"]], on="user", how="left",
                  suffixes=("", "_a"))
    # unify archetype col
    if "archetype_name_a" in df.columns:
        df["archetype_name"] = df["archetype_name"].fillna(df["archetype_name_a"])
    return df


def best_pair_in_archetype(sub):
    """Pick the highest-risk and lowest-risk wallet within an archetype,
    preferring a true-positive (label 1, high score) vs true-negative
    (label 0, low score) for a clean, honest contrast."""
    risky_pool = sub[sub["label"] == 1].sort_values("liquidation_probability",
                                                     ascending=False)
    safe_pool = sub[sub["label"] == 0].sort_values("liquidation_probability")
    if len(risky_pool) and len(safe_pool):
        return risky_pool.iloc[0], safe_pool.iloc[0]
    # fallback: extremes by score regardless of label
    s = sub.sort_values("liquidation_probability")
    return s.iloc[-1], s.iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clean_ready")
    ap.add_argument("--archetype", default=None,
                    help="restrict to one archetype (default: one pair per archetype)")
    args = ap.parse_args()

    df = load(args.data)
    archetypes = ([args.archetype] if args.archetype
                  else sorted(df["archetype_name"].dropna().unique()))

    pairs = []
    for arch in archetypes:
        sub = df[df["archetype_name"] == arch]
        if len(sub) < 2:
            continue
        risky, safe = best_pair_in_archetype(sub)
        pairs.append((arch, risky, safe))
        log.info("[%s] risky=%.2f (label %d)  vs  safe=%.2f (label %d)",
                 arch, risky["liquidation_probability"], int(risky["label"]),
                 safe["liquidation_probability"], int(safe["label"]))

    if not pairs:
        log.error("No pairs found.")
        return

    # write a tidy comparison table
    rows = []
    for arch, risky, safe in pairs:
        for role, w in [("RISKY", risky), ("SAFE", safe)]:
            row = {"archetype": arch, "role": role, "user": w["user"],
                   "liquidation_probability": round(float(w["liquidation_probability"]), 3),
                   "actual_label": int(w["label"])}
            for c in CONTRAST:
                if c in w:
                    row[c] = round(float(w[c]), 3)
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(Path(args.data) / "twin_pairs.csv", index=False)
    log.info("Wrote twin_pairs.csv")

    # chart: pick the first archetype's pair for the headline slide
    arch, risky, safe = pairs[0]
    feats_present = [c for c in CONTRAST if c in df.columns]
    rvals = [float(risky[c]) for c in feats_present]
    svals = [float(safe[c]) for c in feats_present]

    # normalize each feature to 0..1 across the population for fair visual comparison
    norm_r, norm_s = [], []
    for c in feats_present:
        lo, hi = df[c].quantile(0.05), df[c].quantile(0.95)
        rng = (hi - lo) or 1.0
        norm_r.append(np.clip((float(risky[c]) - lo) / rng, 0, 1))
        norm_s.append(np.clip((float(safe[c]) - lo) / rng, 0, 1))

    y = np.arange(len(feats_present))
    plt.figure(figsize=(9, 6))
    plt.barh(y - 0.2, norm_r, height=0.4, color="#dc2626",
             label=f"RISKY (p={risky['liquidation_probability']:.2f})")
    plt.barh(y + 0.2, norm_s, height=0.4, color="#16a34a",
             label=f"SAFE (p={safe['liquidation_probability']:.2f})")
    plt.yticks(y, feats_present)
    plt.xlabel("normalized feature value (0–1 across population)")
    plt.title(f"Twin wallets — same archetype '{arch}', opposite risk")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(args.data) / "twin_demo.png", dpi=150)
    plt.close()
    log.info("Wrote twin_demo.png")

    # print a readable contrast for the console / slide notes
    print("\n=== TWIN-WALLET CONTRAST ===")
    print(f"Archetype: {arch}\n")
    print(f"{'feature':28} {'RISKY':>12} {'SAFE':>12}")
    print("-" * 54)
    for c in feats_present:
        print(f"{c:28} {float(risky[c]):12.3f} {float(safe[c]):12.3f}")
    print(f"\n{'liquidation_probability':28} "
          f"{risky['liquidation_probability']:12.3f} {safe['liquidation_probability']:12.3f}")
    print(f"{'actual outcome':28} {'LIQUIDATED' if risky['label'] else 'safe':>12} "
          f"{'LIQUIDATED' if safe['label'] else 'safe':>12}")


if __name__ == "__main__":
    main()

"""
build_archetypes.py — Task 7: wallet archetype clustering (unsupervised).

Discovers behavioral archetypes from the Task 6 features WITHOUT using the
label, then measures each archetype's liquidation rate as a finding.

Pipeline:
  1. Load wallet_features.csv (exclude label + near-constant features).
  2. Standard-scale; optional log1p on skewed count features.
  3. Pick k via silhouette over a range.
  4. Fit final KMeans; attach archetype id per wallet.
  5. Auto-name each cluster from its standardized centroid profile.
  6. Report liquidation rate per archetype (the headline insight).

Outputs (clean_ready/):
  wallet_archetypes.csv        - user, archetype_id, archetype_name, label
  archetype_profiles.csv       - mean feature values per archetype
  archetype_liq_rates.csv      - size + liquidation rate per archetype
  archetype_silhouette.png     - k selection chart
  archetype_liq_rates.png      - liq rate per archetype chart

Usage:
    python build_archetypes.py --in clean_ready/wallet_features.csv \
        --out clean_ready --kmin 3 --kmax 8 --seed 42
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

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("archetypes")

# features to drop from clustering (label + near-constant / id-like + LEAKY)
# recency_gap_days is leaky: for positives it is measured to the liquidation
# cutoff, for safe wallets to their last action (~0), so it encodes the label.
# withdraw_count is truncation-confounded: positives' histories are cut at the
# first liquidation, so they had less time to accumulate withdrawals (AUC 0.317).
DROP = {"user", "label", "prior_liquidations", "recency_gap_days", "withdraw_count"}
# heavily skewed count/time features -> log1p before scaling
LOG_FEATURES = {"activity_count", "account_age_days", "active_days",
                "borrow_count", "supply_count", "repay_count",
                "reborrow_speed_days"}


def load_features(path):
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c not in DROP]
    X = df[feats].copy()
    for c in LOG_FEATURES:
        if c in X.columns:
            X[c] = np.log1p(X[c].clip(lower=0))
    # clip every feature at the 1st/99th percentile so a few extreme outliers
    # (e.g. bots with tens of thousands of events) don't get their own cluster
    for c in X.columns:
        lo, hi = X[c].quantile(0.01), X[c].quantile(0.99)
        if hi > lo:
            X[c] = X[c].clip(lo, hi)
    return df, X, feats


def pick_k(Xs, kmin, kmax, seed, out_dir):
    scores = {}
    # silhouette on a sample for speed if huge
    sample_idx = None
    if Xs.shape[0] > 20000:
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(Xs.shape[0], 20000, replace=False)
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(Xs)
        Xe = Xs[sample_idx] if sample_idx is not None else Xs
        le = labels[sample_idx] if sample_idx is not None else labels
        s = silhouette_score(Xe, le)
        scores[k] = s
        log.info("  k=%d  silhouette=%.4f", k, s)
    best_k = max(scores, key=scores.get)

    plt.figure()
    plt.plot(list(scores.keys()), list(scores.values()), "o-")
    plt.axvline(best_k, color="red", ls="--", alpha=0.5, label=f"best k={best_k}")
    plt.xlabel("k (clusters)"); plt.ylabel("silhouette score")
    plt.title("Cluster count selection"); plt.legend()
    plt.tight_layout(); plt.savefig(Path(out_dir) / "archetype_silhouette.png", dpi=150)
    plt.close()
    return best_k


def name_clusters(profiles_z):
    """
    Give each cluster a human name from its standardized centroid.
    profiles_z: DataFrame [cluster x feature] of z-scored means.
    """
    names = {}
    for cid, row in profiles_z.iterrows():
        lev = row.get("borrow_to_supply_ratio", 0)
        vol = row.get("volatile_collateral_share", 0)
        disc = row.get("repay_discipline", 0)
        act = row.get("activity_count", 0)
        conc = row.get("collateral_concentration", 0)
        wd = row.get("withdraw_count", 0)

        if act > 1.0 and lev > 0.3:
            name = "Active Leveraged Trader"
        elif lev > 0.5 and vol > 0.3:
            name = "Leveraged Volatile-Collateral"
        elif disc > 0.5 and vol < 0:
            name = "Conservative Diversified Holder"
        elif wd < -0.5 and lev > 0:
            name = "Set-and-Forget Borrower"
        elif act > 1.0:
            name = "Active Manager"
        elif lev < -0.3 and disc > 0:
            name = "Cautious Supplier"
        else:
            name = f"Mixed Profile {cid}"
        # de-dup names
        base = name; j = 2
        while name in names.values():
            name = f"{base} ({j})"; j += 1
        names[cid] = name
    return names


def _apply_interpreted_names(df, feats):
    """
    Assign analyst-interpreted names based on each cluster's raw mean profile,
    keyed to defining traits (robust to KMeans id relabeling across runs).

    Interpreted archetypes (from profile analysis):
      - "Concentrated Volatile Borrower": high volatile_collateral_share +
        high concentration + high supply_then_borrow_rate, short history.
      - "Active Leveraged Trader": very high activity_count + many assets +
        high borrow_to_supply_ratio.
      - "Passive Conservative Supplier": low borrow_to_supply_ratio +
        low volatile_collateral_share (deposits, rarely borrows).
    Any remaining clusters keep their auto-name.
    """
    prof = df.groupby("archetype_id")[feats].mean()
    assigned = {}

    # Active Leveraged Trader = the cluster with the highest activity_count
    if "activity_count" in prof:
        aid = prof["activity_count"].idxmax()
        assigned[aid] = "Active Leveraged Trader"

    # Passive Conservative Supplier = lowest borrow_to_supply_ratio
    if "borrow_to_supply_ratio" in prof:
        remaining = prof.drop(index=list(assigned.keys()), errors="ignore")
        if len(remaining):
            aid = remaining["borrow_to_supply_ratio"].idxmin()
            assigned[aid] = "Passive Conservative Supplier"

    # Concentrated Volatile Borrower = highest volatile_collateral_share
    if "volatile_collateral_share" in prof:
        remaining = prof.drop(index=list(assigned.keys()), errors="ignore")
        if len(remaining):
            aid = remaining["volatile_collateral_share"].idxmax()
            assigned[aid] = "Concentrated Volatile Borrower"

    # apply; leave any others with their existing auto-name
    def rename(row):
        return assigned.get(row["archetype_id"], row["archetype_name"])
    df["archetype_name"] = df.apply(rename, axis=1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="clean_ready/wallet_features.csv")
    ap.add_argument("--out", dest="out_dir", default="clean_ready")
    ap.add_argument("--kmin", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--k", type=int, default=None, help="force a specific k")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    df, X, feats = load_features(args.in_path)
    log.info("Clustering on %d wallets x %d features", len(df), len(feats))

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    k = args.k or pick_k(Xs, args.kmin, args.kmax, args.seed, args.out_dir)
    log.info("Chosen k = %d", k)

    km = KMeans(n_clusters=k, random_state=args.seed, n_init=10)
    cid = km.fit_predict(Xs)
    df["archetype_id"] = cid

    # standardized centroid profiles for naming + interpretation
    prof_z = pd.DataFrame(km.cluster_centers_, columns=feats)
    names = name_clusters(prof_z)

    # --- manual, interpreted names (override auto-names) -------------------
    # These are analyst labels derived from each cluster's behavioral profile.
    # They are keyed to the archetype's DEFINING TRAIT rather than the raw id,
    # so they stay correct even if KMeans relabels ids across runs. We map by
    # matching each cluster's dominant characteristic from its raw profile.
    df["archetype_name"] = df["archetype_id"].map(names)
    df = _apply_interpreted_names(df, feats)
    names = dict(zip(df["archetype_id"], df["archetype_name"]))

    # raw (unscaled) mean profiles for the report
    prof_raw = df.groupby("archetype_id")[feats].mean()
    prof_raw.insert(0, "archetype_name", [names[i] for i in prof_raw.index])
    prof_raw.to_csv(Path(args.out_dir) / "archetype_profiles.csv")

    # liquidation rate per archetype — the headline
    rates = df.groupby(["archetype_id"]).agg(
        archetype_name=("archetype_name", "first"),
        size=("label", "size"),
        liquidations=("label", "sum"),
    )
    rates["liq_rate"] = rates["liquidations"] / rates["size"]
    rates = rates.sort_values("liq_rate", ascending=False)
    rates.to_csv(Path(args.out_dir) / "archetype_liq_rates.csv")
    log.info("Liquidation rate per archetype:\n%s", rates.to_string())

    # chart
    plt.figure(figsize=(8, 4))
    plt.barh(rates["archetype_name"], rates["liq_rate"] * 100, color="#dc2626")
    plt.xlabel("liquidation rate (%)")
    plt.title("Liquidation rate by wallet archetype")
    plt.gca().invert_yaxis()
    plt.tight_layout(); plt.savefig(Path(args.out_dir) / "archetype_liq_rates.png", dpi=150)
    plt.close()

    out = df[["user", "archetype_id", "archetype_name", "label"]]
    out.to_csv(Path(args.out_dir) / "wallet_archetypes.csv", index=False)
    log.info("Wrote wallet_archetypes.csv, archetype_profiles.csv, "
             "archetype_liq_rates.csv (+2 charts)")


if __name__ == "__main__":
    main()
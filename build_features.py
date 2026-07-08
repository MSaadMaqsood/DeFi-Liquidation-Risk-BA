"""
build_features.py — Task 6: behavioral feature engineering (the core IP).

Turns per-wallet event timelines into ~15 behavioral features that describe
HOW a wallet behaves — signals the instantaneous health factor cannot capture.

LEAKAGE CONTROL (Option A):
  For each LIQUIDATED wallet, features are computed ONLY from events strictly
  BEFORE its first liquidation (the "cutoff"). Safe wallets use full history.
  This makes the task genuine early prediction: "given how this wallet behaved
  BEFORE trouble, could we have seen it coming?"

Features (all price-independent, from token-unit amounts):
  activity_count            - number of actions (pre-cutoff)
  account_age_days          - span from first to last action
  active_days               - distinct days with activity
  events_per_active_day     - intensity
  recency_gap_days          - time from last action to cutoff/end
  n_distinct_assets         - how many reserves touched
  collateral_concentration  - Herfindahl index of supplied value share
  volatile_collateral_share - fraction of supplied value in non-stable assets
  borrow_count / supply_count / repay_count / withdraw_count
  borrow_to_supply_ratio    - leverage appetite (borrow events / supply events)
  repay_discipline          - repays / borrows
  reborrow_speed_days       - avg days from a repay to the next borrow (impatience)
  supply_then_borrow_rate   - how often a borrow quickly follows a supply (levering up)
  prior_liquidations        - liquidations strictly before cutoff (0 for first-liq positives)

Output: clean_ready/wallet_features.csv  (user, <features>, label)

Usage:
    python build_features.py --in clean_ready/wallet_timelines.parquet \
        --out clean_ready/wallet_features.csv
"""

from __future__ import annotations
import argparse
import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("features")

DAY = 86400.0

# stablecoin symbols (lowercased) — used for volatile-collateral share
STABLES = {"usdc", "usdt", "dai", "tusd", "usdp", "gusd", "lusd", "susd",
           "frax", "usde", "pyusd", "crvusd", "gho", "usdc.e", "fdusd"}


def load(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    df["user"] = df["user"].astype(str).str.lower()
    df["event"] = df["event"].astype(str)
    df["asset_symbol"] = df["asset_symbol"].astype(str).str.lower()
    df["amount_real"] = pd.to_numeric(df["amount_real"], errors="coerce").fillna(0.0)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    return df


def apply_cutoff(df):
    """
    For liquidated wallets, keep only events strictly before their FIRST
    liquidation. Return (pre_cutoff_events, cutoff_ts_per_user).
    """
    liq = df[df["event"] == "liquidated"]
    first_liq = liq.groupby("user")["timestamp"].min().rename("cutoff_ts")

    df = df.merge(first_liq, on="user", how="left")
    # end-of-window for safe wallets = their last event ts (no cutoff)
    is_liq = df["cutoff_ts"].notna()
    # keep: safe wallets (all events) OR liquidated wallets' events before cutoff
    keep = (~is_liq) | (df["timestamp"] < df["cutoff_ts"])
    pre = df[keep].copy()
    log.info("Cutoff applied: %d events -> %d pre-cutoff events", len(df), len(pre))
    return pre, first_liq


def herfindahl(shares):
    s = shares[shares > 0]
    tot = s.sum()
    if tot <= 0:
        return 0.0
    p = s / tot
    return float((p * p).sum())


def build(df):
    labels = df.groupby("user")["label"].first()
    pre, first_liq = apply_cutoff(df)

    # reference "end" timestamp per wallet: cutoff for positives, last event for others
    last_ev = df.groupby("user")["timestamp"].max()
    end_ts = first_liq.reindex(last_ev.index).fillna(last_ev)

    g = pre.groupby("user")

    # --- basic activity ---
    feat = pd.DataFrame(index=labels.index)
    feat["activity_count"] = g.size().reindex(feat.index).fillna(0)

    first_ts = g["timestamp"].min()
    last_ts = g["timestamp"].max()
    feat["account_age_days"] = ((last_ts - first_ts) / DAY).reindex(feat.index).fillna(0)

    active_days = pre.assign(day=(pre["timestamp"] // DAY).astype("int64")) \
                     .groupby("user")["day"].nunique()
    feat["active_days"] = active_days.reindex(feat.index).fillna(0)
    feat["events_per_active_day"] = (feat["activity_count"] /
                                     feat["active_days"].replace(0, np.nan)).fillna(0)

    feat["recency_gap_days"] = ((end_ts - last_ts) / DAY).reindex(feat.index).fillna(0)

    # --- asset diversity / concentration (on SUPPLY value) ---
    feat["n_distinct_assets"] = g["asset"].nunique().reindex(feat.index).fillna(0)

    sup = pre[pre["event"] == "supply"]
    # concentration: Herfindahl of supplied value per asset
    conc = sup.groupby(["user", "asset_symbol"])["amount_real"].sum().reset_index()
    hhi = conc.groupby("user")["amount_real"].apply(herfindahl)
    feat["collateral_concentration"] = hhi.reindex(feat.index).fillna(0)

    # volatile collateral share
    sup = sup.assign(is_vol=~sup["asset_symbol"].isin(STABLES))
    vol_val = sup.assign(v=sup["amount_real"] * sup["is_vol"]).groupby("user")["v"].sum()
    tot_val = sup.groupby("user")["amount_real"].sum()
    feat["volatile_collateral_share"] = (vol_val / tot_val.replace(0, np.nan)) \
        .reindex(feat.index).fillna(0)

    # --- event-type counts ---
    ev_counts = pre.pivot_table(index="user", columns="event", values="block",
                                aggfunc="count", fill_value=0)
    for e in ["borrow", "supply", "repay", "withdraw"]:
        feat[f"{e}_count"] = ev_counts.get(e, pd.Series(0, index=feat.index)) \
            .reindex(feat.index).fillna(0)

    feat["borrow_to_supply_ratio"] = (feat["borrow_count"] /
                                      feat["supply_count"].replace(0, np.nan)).fillna(0)
    feat["repay_discipline"] = (feat["repay_count"] /
                                feat["borrow_count"].replace(0, np.nan)).fillna(0)

    # --- re-borrow speed: avg days from a repay to the NEXT borrow ---
    bors = pre[pre["event"] == "borrow"][["user", "timestamp"]].sort_values(["user", "timestamp"])
    reps = pre[pre["event"] == "repay"][["user", "timestamp"]].sort_values(["user", "timestamp"])
    reborrow = _pairwise_next(reps, bors)  # repay -> next borrow
    feat["reborrow_speed_days"] = reborrow.reindex(feat.index).fillna(
        feat["account_age_days"].max() if len(feat) else 0)

    # --- supply_then_borrow: how often a borrow follows a supply within 1 day ---
    sups = pre[pre["event"] == "supply"][["user", "timestamp"]].sort_values(["user", "timestamp"])
    stb = _within_window_rate(sups, bors, window=1 * DAY)
    feat["supply_then_borrow_rate"] = stb.reindex(feat.index).fillna(0)

    # --- prior liquidations (strictly before cutoff; 0 for first-liq positives) ---
    feat["prior_liquidations"] = 0  # by construction of Option A cutoff

    feat["label"] = labels.reindex(feat.index).astype("int8")
    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index()
    return feat


def _pairwise_next(from_ev, to_ev):
    """For each 'from' event, find the next 'to' event of same user; return
    per-user mean gap in days. Vectorized via merge_asof."""
    if from_ev.empty or to_ev.empty:
        return pd.Series(dtype=float)
    f = from_ev.rename(columns={"timestamp": "t_from"})
    t = to_ev.rename(columns={"timestamp": "t_to"})
    merged = pd.merge_asof(
        f.sort_values("t_from"), t.sort_values("t_to"),
        by="user", left_on="t_from", right_on="t_to",
        direction="forward", allow_exact_matches=False)
    merged["gap"] = (merged["t_to"] - merged["t_from"]) / DAY
    return merged.groupby("user")["gap"].mean()


def _within_window_rate(from_ev, to_ev, window):
    """Fraction of 'from' events followed by a 'to' event within `window`."""
    if from_ev.empty or to_ev.empty:
        return pd.Series(dtype=float)
    f = from_ev.rename(columns={"timestamp": "t_from"})
    t = to_ev.rename(columns={"timestamp": "t_to"})
    merged = pd.merge_asof(
        f.sort_values("t_from"), t.sort_values("t_to"),
        by="user", left_on="t_from", right_on="t_to",
        direction="forward", allow_exact_matches=False)
    merged["hit"] = ((merged["t_to"] - merged["t_from"]) <= window).astype(float)
    return merged.groupby("user")["hit"].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="clean_ready/wallet_timelines.parquet")
    ap.add_argument("--out", dest="out_path", default="clean_ready/wallet_features.csv")
    args = ap.parse_args()

    log.info("Loading timelines…")
    df = load(args.in_path)
    log.info("Events: %d | wallets: %d", len(df), df["user"].nunique())

    log.info("Building features…")
    feat = build(df)

    feat.to_csv(args.out_path, index=False)
    pos = int(feat.label.sum()); neg = len(feat) - pos
    log.info("wallet_features.csv: %d wallets | %d features | pos=%d neg=%d",
             len(feat), feat.shape[1] - 2, pos, neg)
    log.info("Feature columns: %s",
             [c for c in feat.columns if c not in ("user", "label")])
    log.info("Wrote %s", args.out_path)


if __name__ == "__main__":
    main()

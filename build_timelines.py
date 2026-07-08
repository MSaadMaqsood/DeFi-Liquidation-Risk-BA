"""
build_timelines.py — Task 5: per-wallet timeline reconstruction.

Merges all normalized events into one ordered, per-wallet action timeline,
restricted to the target wallet set (Task 4). Adds an approximate timestamp
from block number (Ethereum ~12s/block) so downstream features can measure
time in hours/days without tens of thousands of RPC calls.

Output: clean_ready/wallet_timelines.parquet  (one row per event, tidy long form)
        columns: user, block, timestamp, event, asset, asset_symbol,
                 amount_real, counterparty_role, label

Usage:
    python build_timelines.py --in clean --scope clean_ready/wallet_set.csv \
        --out clean_ready
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("timelines")

# Ethereum mainnet post-Merge ~12.06s/block. Anchor to a known (block, time).
# Block 16291127 (Aave v3 deploy) ~ 2023-01-27 15:12:11 UTC = 1674832331.
ANCHOR_BLOCK = 16291127
ANCHOR_TS = 1674832331
SECS_PER_BLOCK = 12.06


def approx_ts(block):
    return (ANCHOR_TS + (block - ANCHOR_BLOCK) * SECS_PER_BLOCK).astype("int64")


def _read(in_dir, name):
    p = Path(in_dir) / name
    if not p.exists():
        log.warning("missing %s", p)
        return pd.DataFrame()
    return pd.read_csv(p)


def normalize_events(in_dir):
    """Load each event type into a common long-form schema."""
    frames = []

    def add(df, event, owner_col, amount_col, asset_col):
        if df.empty:
            return
        sub = pd.DataFrame({
            "user": df[owner_col].astype(str).str.lower(),
            "block": pd.to_numeric(df["block"], errors="coerce"),
            "event": event,
            "asset": df[asset_col].astype(str).str.lower() if asset_col in df else None,
            "asset_symbol": df.get(asset_col + "_symbol"),
            "amount_real": pd.to_numeric(df.get(amount_col + "_real"), errors="coerce"),
        })
        frames.append(sub)

    add(_read(in_dir, "supply.csv"),   "supply",   "onBehalfOf", "amount", "reserve")
    add(_read(in_dir, "withdraw.csv"), "withdraw", "user",       "amount", "reserve")
    add(_read(in_dir, "borrow.csv"),   "borrow",   "onBehalfOf", "amount", "reserve")
    add(_read(in_dir, "repay.csv"),    "repay",    "user",       "amount", "reserve")

    # liquidations: the liquidated borrower is `user`; record debt side
    liq = _read(in_dir, "liquidations.csv")
    if not liq.empty:
        sub = pd.DataFrame({
            "user": liq["user"].astype(str).str.lower(),
            "block": pd.to_numeric(liq["block"], errors="coerce"),
            "event": "liquidated",
            "asset": liq["debtAsset"].astype(str).str.lower() if "debtAsset" in liq else None,
            "asset_symbol": liq.get("debtAsset_symbol"),
            "amount_real": pd.to_numeric(liq.get("debtToCover_real"), errors="coerce"),
        })
        frames.append(sub)

    all_ev = pd.concat(frames, ignore_index=True)
    all_ev = all_ev.dropna(subset=["user", "block"])
    all_ev["block"] = all_ev["block"].astype("int64")
    return all_ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="clean")
    ap.add_argument("--scope", default="clean_ready/wallet_set.csv")
    ap.add_argument("--out", dest="out_dir", default="clean_ready")
    args = ap.parse_args()

    scope = pd.read_csv(args.scope)
    scope["user"] = scope["user"].str.lower()
    label_map = dict(zip(scope["user"], scope["label"]))
    wanted = set(scope["user"])
    log.info("Scope: %d wallets (%d positive)", len(wanted), int(scope.label.sum()))

    log.info("Loading + merging events…")
    ev = normalize_events(args.in_dir)
    log.info("Total events loaded: %d", len(ev))

    # restrict to scoped wallets
    ev = ev[ev["user"].isin(wanted)].copy()
    log.info("Events for scoped wallets: %d", len(ev))

    # approximate timestamp + label
    ev["timestamp"] = approx_ts(ev["block"].to_numpy())
    ev["label"] = ev["user"].map(label_map).astype("int8")

    # order the timeline
    ev = ev.sort_values(["user", "block"]).reset_index(drop=True)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir) / "wallet_timelines.parquet"
    try:
        ev.to_parquet(out, index=False)
    except Exception as e:
        log.warning("parquet failed (%s); writing CSV instead", e)
        out = Path(args.out_dir) / "wallet_timelines.csv"
        ev.to_csv(out, index=False)

    # quick summary
    per_wallet = ev.groupby("user").size()
    log.info("Wrote %s", out)
    log.info("Wallets with >=1 event: %d", per_wallet.shape[0])
    log.info("Events/wallet: median=%.0f mean=%.1f max=%d",
             per_wallet.median(), per_wallet.mean(), per_wallet.max())
    log.info("Event type counts:\n%s", ev["event"].value_counts().to_string())


if __name__ == "__main__":
    main()

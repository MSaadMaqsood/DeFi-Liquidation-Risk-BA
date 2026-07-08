"""
wallet_scope.py — Task 4: build the target wallet set.

Positives = all wallets ever liquidated (from clean/liquidations.csv).
Negatives = sampled active wallets that were NEVER liquidated
            (active = has borrow/supply activity; "recently active" optional).

Reads the normalized CSVs from Task 3. Produces wallet_set.csv (user, label).

Usage:
    python wallet_scope.py --in clean --out clean_ready \
        --neg-ratio 5 --min-events 2 --seed 42

    # only keep negatives active in the last N days (optional):
    python wallet_scope.py --in clean --out clean_ready --recent-days 180
"""

from __future__ import annotations
import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("scope")

JUNK = {"0x0000000000000000000000000000000000000000",
        "0x000000000000000000000000000000000000dead"}


def _read(in_dir, name):
    p = Path(in_dir) / name
    if not p.exists():
        log.warning("missing %s", p)
        return pd.DataFrame()
    return pd.read_csv(p, dtype=str)


def owner_series(df, candidates):
    """Return the owner column (onBehalfOf preferred, else user), lowercased."""
    for c in candidates:
        if c in df.columns:
            return df[c].dropna().str.lower()
    return pd.Series(dtype=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default="clean")
    ap.add_argument("--out", dest="out_dir", default="clean_ready")
    ap.add_argument("--neg-ratio", type=float, default=5.0,
                    help="negatives per positive (e.g. 5 = 5x more safe wallets)")
    ap.add_argument("--min-events", type=int, default=2,
                    help="min borrow+supply events for a negative to count as 'active'")
    ap.add_argument("--recent-days", type=int, default=None,
                    help="optional: negatives must have activity within N days")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    supply = _read(args.in_dir, "supply.csv")
    borrow = _read(args.in_dir, "borrow.csv")
    liq = _read(args.in_dir, "liquidations.csv")

    # ---- positives: everyone ever liquidated ----
    liq_users = set(owner_series(liq, ["user"])) - JUNK
    log.info("Positives (ever liquidated): %d wallets", len(liq_users))
    if not liq_users:
        log.error("No liquidated users found — check clean/liquidations.csv")
        return

    # ---- activity universe: wallets with borrow/supply events ----
    sup_owner = owner_series(supply, ["onBehalfOf", "user"])
    bor_owner = owner_series(borrow, ["onBehalfOf", "user"])
    activity = pd.concat([sup_owner, bor_owner], ignore_index=True)

    # event counts per wallet (for the min-events "active" filter)
    counts = activity.value_counts()
    active_users = set(counts[counts >= args.min_events].index) - JUNK

    # optional recency filter
    if args.recent_days is not None:
        cutoff = int(time.time()) - args.recent_days * 86400
        # need a timestamp; if the clean files lack it, fall back to block-only
        rec = set()
        for df in (supply, borrow):
            if "timestamp" in df.columns:
                ts = pd.to_numeric(df["timestamp"], errors="coerce")
                own = owner_series(df, ["onBehalfOf", "user"])
                rec |= set(own[ts >= cutoff])
        if rec:
            active_users &= rec
            log.info("After recency filter (%d days): %d active users",
                     args.recent_days, len(active_users))
        else:
            log.warning("No timestamp column found — skipping recency filter. "
                        "(Add block->timestamp in Task 5 if needed.)")

    # ---- negatives: active AND never liquidated ----
    candidate_negatives = list(active_users - liq_users)
    log.info("Candidate negatives (active, never liquidated): %d", len(candidate_negatives))

    n_neg = int(len(liq_users) * args.neg_ratio)
    n_neg = min(n_neg, len(candidate_negatives))
    rng = np.random.default_rng(args.seed)
    if candidate_negatives:
        neg_sample = rng.choice(candidate_negatives, size=n_neg, replace=False)
    else:
        neg_sample = []
    log.info("Sampled negatives: %d (target ratio %.1fx)", len(neg_sample), args.neg_ratio)

    # ---- assemble ----
    rows = ([{"user": u, "label": 1} for u in sorted(liq_users)] +
            [{"user": u, "label": 0} for u in sorted(neg_sample)])
    ws = pd.DataFrame(rows).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.out_dir) / "wallet_set.csv"
    ws.to_csv(out, index=False)

    pos = int(ws.label.sum()); neg = len(ws) - pos
    log.info("wallet_set.csv: %d wallets | positives=%d | negatives=%d | ratio=%.1fx",
             len(ws), pos, neg, neg / max(pos, 1))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()

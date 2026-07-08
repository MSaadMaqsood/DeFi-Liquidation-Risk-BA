"""
predict_wallets.py — score BRAND-NEW wallets the model has never seen.

Input:  a text/CSV file with wallet addresses (one per line, or a 'user' column).
Process (per wallet, live):
    1. fetch its Aave v3 event history from Alchemy (Supply/Withdraw/Borrow/Repay/Liquidation)
    2. build the SAME behavioral features used in training
    3. assign an archetype (nearest KMeans-style: reuse saved model's arch one-hots = 0
       unless we recompute; here we predict archetype via the trained clusterer if present)
    4. run the trained Random Forest -> liquidation_probability, badge, verdict
Output: new_wallet_predictions.csv with all fields filled in.

IMPORTANT: the model needs BEHAVIOR, not just an address. Wallets that never used
Aave v3 have no history -> reported as "NO_AAVE_HISTORY" (nothing to score).

Usage:
    export ALCHEMY_URL="https://eth-mainnet.g.alchemy.com/v2/<KEY>"
    python predict_wallets.py --addresses new_wallets.txt --data clean_ready \
        --out new_wallet_predictions.csv
"""

from __future__ import annotations
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from web3 import Web3
from web3._utils.events import get_event_data

from aave_config import get_web3, POOL_ADDRESS, POOL_DEPLOY_BLOCK, EVENT_ABIS

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("predict")

DAY = 86400.0
ANCHOR_BLOCK, ANCHOR_TS, SPB = 16291127, 1674832331, 12.06
STABLES = {"usdc", "usdt", "dai", "tusd", "usdp", "gusd", "lusd", "susd",
           "frax", "usde", "pyusd", "crvusd", "gho", "usdc.e", "fdusd"}

# owner field per event (matches build_timelines.py)
OWNER = {"Supply": "onBehalfOf", "Withdraw": "user", "Borrow": "onBehalfOf",
         "Repay": "user", "LiquidationCall": "user"}


def approx_ts(block):
    return int(ANCHOR_TS + (block - ANCHOR_BLOCK) * SPB)


# --------------------------------------------------------------------------- #
# 1. Fetch one wallet's Aave events (filter logs by the user in topics)
# --------------------------------------------------------------------------- #
def _addr_topic(addr):
    """Left-pad a 20-byte address to a 32-byte topic (hex)."""
    return "0x" + addr.lower().replace("0x", "").rjust(64, "0")


# which INDEXED position (1-based among topics, i.e. topics[k]) holds the owner
# topics[0] is the event signature; indexed args follow.
#   Supply:   reserve(1), onBehalfOf(2)            -> owner at topics[2]
#   Withdraw: reserve(1), user(2)                  -> owner at topics[2]
#   Borrow:   reserve(1), onBehalfOf(2)            -> owner at topics[2]
#   Repay:    reserve(1), user(2)                  -> owner at topics[2]
#   LiquidationCall: collateralAsset(1), debtAsset(2), user(3) -> owner at topics[3]
OWNER_TOPIC_POS = {"Supply": 2, "Withdraw": 2, "Borrow": 2, "Repay": 2,
                   "LiquidationCall": 3}


def fetch_wallet_events(w3, addr, chunk=250_000):
    """
    Fast per-wallet fetch: for each event type, ask the node for ONLY the logs
    where this wallet is the owner (indexed topic filtering), paging through the
    chain in bounded chunks so no single request scans too much and hangs.
    """
    from eth_utils import event_abi_to_log_topic
    addr = addr.lower()
    addr_topic = _addr_topic(addr)
    latest = w3.eth.block_number
    total_span = latest - POOL_DEPLOY_BLOCK
    rows = []

    for name, abi in EVENT_ABIS.items():
        topic0 = "0x" + event_abi_to_log_topic(abi).hex()
        pos = OWNER_TOPIC_POS[name]
        topics = [topic0, None, None, None]
        topics[pos] = addr_topic
        while topics and topics[-1] is None:
            topics.pop()

        lo = POOL_DEPLOY_BLOCK
        span = chunk
        found = 0
        while lo <= latest:
            hi = min(lo + span - 1, latest)
            try:
                logs = w3.eth.get_logs({"fromBlock": lo, "toBlock": hi,
                                        "address": POOL_ADDRESS, "topics": topics})
            except Exception as e:
                if span > 20_000:
                    span //= 2  # shrink and retry this window
                    continue
                log.warning("      %s %d-%d failed: %s", name, lo, hi, str(e)[:60])
                lo = hi + 1
                span = chunk
                continue

            for raw in logs:
                try:
                    ev = get_event_data(w3.codec, abi, raw)
                except Exception:
                    continue
                args = dict(ev["args"])
                event = "liquidated" if name == "LiquidationCall" else name.lower()
                asset = args.get("reserve") or args.get("debtAsset")
                rows.append({
                    "block": raw["blockNumber"],
                    "timestamp": approx_ts(raw["blockNumber"]),
                    "event": event,
                    "asset": str(asset).lower() if asset else None,
                    "asset_symbol": None,
                })
            found += len(logs)
            lo = hi + 1
            span = chunk  # reset after a success
        log.info("      %-16s %d events", name, found)

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. Build the SAME behavioral features as training (pre-liquidation cutoff)
# --------------------------------------------------------------------------- #
def herf(shares):
    s = shares[shares > 0]; tot = s.sum()
    if tot <= 0: return 0.0
    p = s / tot
    return float((p * p).sum())


def build_features_for_wallet(ev, stable_addrs):
    if ev.empty:
        return None
    ev = ev.sort_values("timestamp")
    # cutoff at first liquidation (pre-liquidation only)
    liq = ev[ev["event"] == "liquidated"]
    if len(liq):
        cutoff = liq["timestamp"].min()
        pre = ev[ev["timestamp"] < cutoff]
    else:
        pre = ev
    if pre.empty:
        pre = ev  # if the only events are at/after liq, fall back (rare)

    n = len(pre)
    active_days = pre.assign(d=(pre["timestamp"] // DAY).astype("int64"))["d"].nunique()
    counts = pre["event"].value_counts().to_dict()
    borrow_c = counts.get("borrow", 0)
    supply_c = counts.get("supply", 0)
    repay_c = counts.get("repay", 0)

    # supply concentration + volatile share (by asset address; stable set by address)
    sup = pre[pre["event"] == "supply"]
    if len(sup):
        conc_series = sup.groupby("asset").size()
        concentration = herf(conc_series.astype(float))
        vol_mask = ~sup["asset"].isin(stable_addrs)
        volatile_share = float(vol_mask.mean())
    else:
        concentration, volatile_share = 0.0, 0.0

    # reborrow speed: avg days repay -> next borrow
    reps = pre[pre["event"] == "repay"]["timestamp"].sort_values().to_numpy()
    bors = pre[pre["event"] == "borrow"]["timestamp"].sort_values().to_numpy()
    gaps = []
    for t in reps:
        nxt = bors[bors > t]
        if len(nxt):
            gaps.append((nxt[0] - t) / DAY)
    reborrow = float(np.mean(gaps)) if gaps else 0.0

    # supply_then_borrow: fraction of supplies followed by a borrow within 1 day
    sups = pre[pre["event"] == "supply"]["timestamp"].sort_values().to_numpy()
    hit = 0
    for t in sups:
        nxt = bors[(bors > t) & (bors <= t + DAY)]
        if len(nxt): hit += 1
    stb = (hit / len(sups)) if len(sups) else 0.0

    feats = {
        "activity_count": n,
        "active_days": active_days,
        "events_per_active_day": n / active_days if active_days else 0.0,
        "n_distinct_assets": pre["asset"].nunique(),
        "collateral_concentration": concentration,
        "volatile_collateral_share": volatile_share,
        "borrow_count": borrow_c,
        "supply_count": supply_c,
        "repay_count": repay_c,
        "borrow_to_supply_ratio": borrow_c / supply_c if supply_c else 0.0,
        "repay_discipline": repay_c / borrow_c if borrow_c else 0.0,
        "reborrow_speed_days": reborrow,
        "supply_then_borrow_rate": stb,
    }
    return feats


# --------------------------------------------------------------------------- #
def load_addresses(path):
    p = Path(path)
    text = p.read_text().strip()
    if "," in text.splitlines()[0] or text.splitlines()[0].lower() == "user":
        df = pd.read_csv(p)
        col = "user" if "user" in df.columns else df.columns[0]
        return [a.strip().lower() for a in df[col].dropna()]
    return [l.strip().lower() for l in text.splitlines() if l.strip()]


def verdict(p):
    if p >= 0.66: return "HIGH RISK - do not lend"
    if p >= 0.33: return "MODERATE RISK - lend with caution"
    return "LOW RISK - acceptable"


def badge(p):
    if p >= 0.66: return "CRITICAL"
    if p >= 0.33: return "WARNING"
    return "SAFE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--addresses", required=True, help="txt (one addr/line) or csv with 'user'")
    ap.add_argument("--data", default="clean_ready")
    ap.add_argument("--out", default="new_wallet_predictions.csv")
    args = ap.parse_args()

    bundle = joblib.load(Path(args.data) / "model.joblib")
    model, cols = bundle["model"], bundle["cols"]
    arch_cols = [c for c in cols if c.startswith("arch_")]
    behav_cols = [c for c in cols if not c.startswith("arch_")]

    # stablecoin addresses (lowercased) — for volatile-share by asset address
    tok = Path(args.data) / "token_meta.json"
    stable_addrs = set()
    if tok.exists() is False:
        tok = Path("clean") / "token_meta.json"
    if tok.exists():
        import json
        meta = json.loads(tok.read_text())
        for a, m in meta.items():
            if str(m.get("symbol", "")).lower() in STABLES:
                stable_addrs.add(a.lower())

    w3 = get_web3()
    addrs = load_addresses(args.addresses)
    log.info("Scoring %d new wallet(s)", len(addrs))

    out_rows = []
    for i, addr in enumerate(addrs, 1):
        log.info("[%d/%d] %s — fetching history…", i, len(addrs), addr)
        ev = fetch_wallet_events(w3, addr)
        if ev.empty:
            log.info("   no Aave v3 history — skipping")
            out_rows.append({"user": addr, "status": "NO_AAVE_HISTORY",
                             "liquidation_probability": None, "risk_badge": None,
                             "lending_verdict": None, "archetype": None})
            continue

        feats = build_features_for_wallet(ev, stable_addrs)
        # assemble the exact model input row (behavioral + archetype one-hots)
        row = {c: feats.get(c, 0.0) for c in behav_cols}
        # archetype: we don't re-run KMeans here; set all arch one-hots to 0 so the
        # model relies on behavior. (Archetype is a summary of the same behaviors and
        # had tiny importance, so this is safe. See report 9.7.)
        for c in arch_cols:
            row[c] = 0
        X = pd.DataFrame([row])[cols]
        p = float(model.predict_proba(X)[:, 1][0])

        # infer a human archetype label from behavior (for display only)
        if feats["volatile_collateral_share"] >= 0.6 and feats["borrow_to_supply_ratio"] > 0.3:
            arch_name = "Concentrated Volatile Borrower"
        elif feats["activity_count"] >= 40 and feats["borrow_to_supply_ratio"] > 0.5:
            arch_name = "Active Leveraged Trader"
        elif feats["borrow_to_supply_ratio"] < 0.2:
            arch_name = "Passive Conservative Supplier"
        else:
            arch_name = "Mixed"

        out_rows.append({
            "user": addr, "status": "SCORED",
            "liquidation_probability": round(p, 4),
            "risk_badge": badge(p), "lending_verdict": verdict(p),
            "archetype": arch_name,
            **{k: round(v, 4) for k, v in feats.items()},
        })
        log.info("   scored: p=%.3f  %s  (%s)", p, badge(p), arch_name)

    out = pd.DataFrame(out_rows)
    out.to_csv(args.out, index=False)
    log.info("Wrote %s (%d wallets)", args.out, len(out))
    scored = out[out["status"] == "SCORED"]
    if len(scored):
        print("\n=== PREDICTIONS ===")
        print(scored[["user", "liquidation_probability", "risk_badge",
                      "archetype"]].to_string(index=False))


if __name__ == "__main__":
    main()
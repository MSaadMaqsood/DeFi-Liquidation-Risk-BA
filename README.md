# On-Chain DeFi Liquidation-Risk — Behavioral Archetype & Early-Prediction Pipeline

Predicting Aave v3 wallet liquidations from **on-chain behavior alone** — no health
factor — using engineered behavioral features, unsupervised archetype discovery, and a
Random Forest classifier.

**Core result:** behavior predicts liquidation at **0.85 ROC-AUC** without the health
factor, and three discovered wallet archetypes show a **6× spread** in liquidation rate
(3.9% → 25%).

---

## Why this project uses AI (the thesis)

Aave already computes each wallet's health factor — it *is* the liquidation signal, by
definition. A model predicting liquidation from the health factor adds nothing. The value
of ML appears only when we predict from things the health factor **cannot** show: *how a
wallet behaves* (leverage appetite, repayment discipline, re-borrowing speed, collateral
concentration). Those behavioral patterns are latent — they exist nowhere on-chain as a
stored value, and reconstructing them per wallet by hand would take hours each. This
pipeline extracts them at scale and shows they predict liquidation on their own.

---

## Pipeline overview

```
Alchemy RPC (Aave v3 Pool events)
      │  pull_events.py
      ▼
raw/ raw_*.csv                         (Supply/Withdraw/Borrow/Repay/LiquidationCall)
      │  normalize.py  (decimals + symbols, clean addresses)
      ▼
clean/ *.csv + token_meta.json
      │  wallet_scope.py   (all liquidated + sampled active-safe wallets)
      ▼
clean_ready/wallet_set.csv
      │  build_timelines.py  (merge events → per-wallet ordered timeline + approx timestamp)
      ▼
clean_ready/wallet_timelines.parquet
      │  build_features.py   (behavioral features, PRE-liquidation cutoff = no leakage)
      ▼
clean_ready/wallet_features.csv
      │  build_archetypes.py (KMeans clustering → named archetypes + liq rates)
      ▼
clean_ready/wallet_archetypes.csv (+ profiles, liq-rate chart)
      │  split_data.py  (merge features+archetypes, drop leaky cols, stratified split)
      ▼
clean_ready/{train,val,test}/dataset.csv
      │  train_classifier.py (Random Forest, behavior only, all metrics + charts)
      ▼
clean_ready/model.joblib + metrics + wallet_risk_scores.csv
      │  twin_demo.py   (same-archetype, opposite-prediction demonstration)
      ▼
clean_ready/twin_pairs.csv + twin_demo.png
      │  app.py  (Streamlit test GUI)
      ▼
interactive dashboard
```

---

## Setup

```bash
# Python 3.10+ recommended. In a virtualenv:
pip install web3 pandas numpy scikit-learn matplotlib joblib pyarrow streamlit requests

# Alchemy endpoint (PAID / PAYG needed for full history — free tier caps getLogs at 10 blocks)
export ALCHEMY_URL="https://eth-mainnet.g.alchemy.com/v2/<YOUR_KEY>"
```

---

## Files

| Script | Task | Purpose |
|---|---|---|
| `aave_config.py`      | 1 | RPC connection + Aave v3 addresses + event ABIs |
| `pull_events.py`      | 2 | Chunked historical event pull → raw CSVs |
| `normalize.py`        | 3 | Decimals scaling, token symbols, address cleaning |
| `wallet_scope.py`     | 4 | Build positive (liquidated) + sampled negative wallet set |
| `build_timelines.py`  | 5 | Merge events into per-wallet ordered timeline |
| `build_features.py`   | 6 | Behavioral feature engineering (pre-liquidation cutoff) |
| `build_archetypes.py` | 7 | KMeans archetype clustering + naming + liq rates |
| `split_data.py`       | – | Merge features+archetypes, drop leaky cols, split |
| `train_classifier.py` | 8 | Random Forest classifier + metrics + charts |
| `twin_demo.py`        | 9 | Twin-wallet demonstration |
| `app.py`              | 10 | Streamlit test GUI |
| `diagnose_leakage.py` | –  | Per-feature single-AUC leakage check (diagnostic) |
| `probe_getlogs.py`    | –  | Diagnose RPC getLogs request issues (diagnostic) |

---

## Step-by-step (full run)

### 0. Connection check
```bash
python aave_config.py
# prints chain id (should be 1), latest block, Pool address
```

### 1–2. Pull events (Task 2)

Free-tier scoped test (10-block cap) — validates the pipeline:
```bash
python pull_events.py --last 500 --chunk 10 --out raw_test
```

PAYG full history pull:
```bash
python pull_events.py --start 16291127 --end latest --chunk 5000 --out raw
# faster, larger chunks (auto-halves if a range is rejected):
python pull_events.py --start 16291127 --end latest --chunk 10000 --out raw
# add pacing if rate-limited:
python pull_events.py --start 16291127 --end latest --chunk 5000 --out raw --sleep 0.1
```
→ `raw/raw_supply.csv`, `raw_borrow.csv`, `raw_repay.csv`, `raw_withdraw.csv`, `raw_liquidationcall.csv`

### 3. Normalize (Task 3)
```bash
python normalize.py --in raw --out clean
```
→ `clean/{supply,withdraw,borrow,repay,liquidations}.csv` + `clean/token_meta.json`

### 4. Wallet scoping (Task 4)
```bash
python wallet_scope.py --in clean --out clean_ready --neg-ratio 5 --min-events 2
```
→ `clean_ready/wallet_set.csv`  (label 1 = liquidated, 0 = safe)

### 5. Timelines (Task 5)
```bash
python build_timelines.py --in clean --scope clean_ready/wallet_set.csv --out clean_ready
```
→ `clean_ready/wallet_timelines.parquet`

### 6. Behavioral features (Task 6)
```bash
python build_features.py --in clean_ready/wallet_timelines.parquet --out clean_ready/wallet_features.csv
```
→ `clean_ready/wallet_features.csv`

Optional — inspect class separation before modeling:
```bash
python diagnose_leakage.py --in clean_ready/wallet_features.csv
# flags any feature that alone predicts the label too well (leakage)
```

### 7. Archetype clustering (Task 7)
```bash
python build_archetypes.py --in clean_ready/wallet_features.csv --out clean_ready --kmin 3 --kmax 8
```
→ `clean_ready/wallet_archetypes.csv`, `archetype_profiles.csv`, `archetype_liq_rates.csv`,
   `archetype_silhouette.png`, `archetype_liq_rates.png`

### 8a. Split (merge features + archetypes, drop leaky columns)
```bash
python split_data.py --features clean_ready/wallet_features.csv \
    --archetypes clean_ready/wallet_archetypes.csv --out clean_ready
```
→ `clean_ready/{train,val,test}/dataset.csv` + `model_columns.txt`

### 8b. Train classifier (Task 8)
```bash
python train_classifier.py --data clean_ready --n-estimators 300
```
→ `clean_ready/metrics.txt`, `confusion_matrix.png`, `roc_curve.png`,
   `precision_recall_curve.png`, `feature_importance.png`, `model.joblib`,
   `wallet_risk_scores.csv`

### 9. Twin-wallet demo (Task 9)
```bash
python twin_demo.py --data clean_ready                                   # one pair per archetype
python twin_demo.py --data clean_ready --archetype "Active Leveraged Trader"   # focus one
```
→ `clean_ready/twin_pairs.csv`, `twin_demo.png`

### 10. Test GUI (Task 10)
```bash
export SUBGRAPH_URL="..."   # optional, only for live subgraph lookups
streamlit run app.py
```

---
python predict_wallets.py --addresses new_wallets.txt --data clean_ready --out new_wallet_predictions.csv

## Worked examples

### Example A — quick free-tier smoke test (no cost)
```bash
export ALCHEMY_URL="https://eth-mainnet.g.alchemy.com/v2/<KEY>"
python pull_events.py --last 500 --chunk 10 --out raw_test
python normalize.py --in raw_test --out clean_test
# confirms events decode + normalize; liquidations may be 0 in a tiny window
```

### Example B — full run, default settings
```bash
python pull_events.py --start 16291127 --end latest --chunk 5000 --out raw
python normalize.py --in raw --out clean
python wallet_scope.py --in clean --out clean_ready --neg-ratio 5 --min-events 2
python build_timelines.py --in clean --scope clean_ready/wallet_set.csv --out clean_ready
python build_features.py --in clean_ready/wallet_timelines.parquet --out clean_ready/wallet_features.csv
python build_archetypes.py --in clean_ready/wallet_features.csv --out clean_ready --kmin 3 --kmax 8
python split_data.py --features clean_ready/wallet_features.csv --archetypes clean_ready/wallet_archetypes.csv --out clean_ready
python train_classifier.py --data clean_ready --n-estimators 300
python twin_demo.py --data clean_ready
```

### Example C — harder class balance (more realistic imbalance)
```bash
# 10 safe wallets per liquidated one instead of 5
python wallet_scope.py --in clean --out clean_ready --neg-ratio 10 --min-events 2
# ... then re-run timelines → features → archetypes → split → train
```

### Example D — force a specific number of archetypes
```bash
python build_archetypes.py --in clean_ready/wallet_features.csv --out clean_ready --k 4
```

### Example E — deeper forest / limit depth
```bash
python train_classifier.py --data clean_ready --n-estimators 500 --max-depth 12
```

---

## Key parameters

| Flag | Where | Meaning |
|---|---|---|
| `--chunk`      | pull_events | blocks per RPC request (free tier max 10; PAYG 5000+) |
| `--last N`     | pull_events | pull only the last N blocks (quick test) |
| `--neg-ratio`  | wallet_scope | safe wallets sampled per liquidated wallet |
| `--min-events` | wallet_scope | min activity for a wallet to count as "active" |
| `--kmin/--kmax`| build_archetypes | silhouette search range for cluster count |
| `--k`          | build_archetypes | force a specific number of clusters |
| `--neg? val/test` | split_data | validation / test fractions (default 0.15 each) |
| `--n-estimators` | train_classifier | number of trees |

---

## Leakage controls (important for the writeup)

- **Pre-liquidation cutoff:** for liquidated wallets, features use only events *before*
  the first liquidation. No outcome information leaks into the features.
- **Dropped features** (verified via single-feature AUC in `diagnose_leakage.py`):
  - `recency_gap_days` — AUC 1.000, measured to the liquidation cutoff (hard leak)
  - `withdraw_count` — AUC 0.317, truncation-confounded
  - `account_age_days` — mildly truncation-affected; dropped after ablation showed
    AUC unchanged (0.853 → 0.852)
  - `prior_liquidations` — constant 0 by cutoff construction
- **Health factor never used** — the model predicts from behavior alone, which is the
  entire point of the project.

---

## Results (reference numbers from full run)

- Events pulled: ~4.1M | scoped events: ~2.18M
- Wallets: 69,078 (11,513 liquidated / 57,565 safe, 5× sample)
- Archetypes (k=3): Concentrated Volatile Borrower 25.0% · Active Leveraged Trader 21.8%
  · Passive Conservative Supplier 3.9% liquidation rate
- Classifier (behavior only): **ROC-AUC 0.85** (val ≈ test, no overfitting),
  recall ~0.60, precision ~0.52, AP ~0.52 (≈3× the 0.167 base rate)
- Top behavioral drivers: borrow_to_supply_ratio, repay_discipline, borrow_count,
  supply_then_borrow_rate

*(Your exact numbers will vary with the pull window and sampling seed.)*

---

## Troubleshooting

- **`400 Bad Request` on getLogs / "10 block range"** — you're on the free tier. Use
  `--chunk 10` for a scoped test, or upgrade to PAYG for the full pull. Run
  `python probe_getlogs.py` to diagnose request-format issues.
- **Empty liquidations in a small window** — liquidations are rare; small block ranges
  may contain none. Use the full history for the real dataset.
- **A feature shows AUC ≈ 1.0 in `diagnose_leakage.py`** — it's leaking; add it to the
  `EXCLUDE` set in `split_data.py` (and `DROP` in `build_archetypes.py`).
- **parquet errors** — `pip install pyarrow`, or the scripts fall back to CSV.

---

## Notes

- Prices are **not** used in this version (v1). Many behavioral features are
  price-independent by design (ratios, counts, timing). A v2 could add USD position
  size and market-reaction features via the Aave oracle at historical blocks.
- Block→timestamp uses a ~12.06s/block approximation (accurate to seconds; behavioral
  features are measured in days).

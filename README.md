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
      │  build_timelines.py  (merge events → per-wallet timeline + approx timestamp)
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
      │  predict_wallets.py (score brand-new wallets live from the chain)
      │  app.py  (Streamlit dashboard)
      ▼
interactive dashboard
```

---

## Setup

### 1. Install dependencies

```bash
python -m venv myproject
source myproject/bin/activate        # Windows: myproject\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your Alchemy endpoint (.env)

Create a file named `.env` in the project root:

```dotenv
ALCHEMY_URL=https://eth-mainnet.g.alchemy.com/v2/YOUR_KEY_HERE
```

The scripts load this automatically (via `python-dotenv` in `aave_config.py`).
Surrounding quotes/spaces are handled, but the clean form above is preferred.

> **Note:** The full historical event pull needs Alchemy **Pay-As-You-Go** — the free
> tier caps `eth_getLogs` at a 10-block range. Compute-unit usage for the whole pull is
> small (~0.2M of the 30M monthly allowance); the cost is essentially the PAYG base.

### 3. Keep secrets out of git

Make sure `.env` is git-ignored (add a `.gitignore` with at least):

```gitignore
.env
myproject/
__pycache__/
raw/
clean/
clean_ready/
*.joblib
```

---

## requirements.txt

```
web3
python-dotenv
pandas
numpy
scikit-learn
matplotlib
joblib
pyarrow
streamlit
plotly
requests
```

---

## Files

| Script | Task | Purpose |
|---|---|---|
| `aave_config.py`      | 1 | RPC connection (loads `.env`) + Aave v3 addresses + event ABIs |
| `pull_events.py`      | 2 | Chunked historical event pull → raw CSVs |
| `normalize.py`        | 3 | Decimals scaling, token symbols, address cleaning |
| `wallet_scope.py`     | 4 | Build positive (liquidated) + sampled negative wallet set |
| `build_timelines.py`  | 5 | Merge events into per-wallet ordered timeline |
| `build_features.py`   | 6 | Behavioral feature engineering (pre-liquidation cutoff) |
| `build_archetypes.py` | 7 | KMeans archetype clustering + naming + liq rates |
| `split_data.py`       | – | Merge features+archetypes, drop leaky cols, split |
| `train_classifier.py` | 8 | Random Forest classifier + metrics + charts |
| `twin_demo.py`        | 9 | Twin-wallet demonstration |
| `app.py`              | 10 | Streamlit dashboard |
| `predict_wallets.py`  | +  | Score brand-new wallets live (fetch → features → predict) |
| `diagnose_leakage.py` | dx | Per-feature single-AUC leakage check |
| `probe_getlogs.py`    | dx | Diagnose RPC getLogs request issues |
| `probe_range.py`      | dx | Find the safe getLogs block-range size for your endpoint |

---

## Step-by-step (full run)

```bash
# 0. connection check
python aave_config.py                 # prints chain id (1), latest block

# 1–2. pull events (PAYG)
python pull_events.py --start 16291127 --end latest --chunk 5000 --out raw

# 3. normalize
python normalize.py --in raw --out clean

# 4. wallet scoping
python wallet_scope.py --in clean --out clean_ready --neg-ratio 5 --min-events 2

# 5. timelines
python build_timelines.py --in clean --scope clean_ready/wallet_set.csv --out clean_ready

# 6. behavioral features
python build_features.py --in clean_ready/wallet_timelines.parquet --out clean_ready/wallet_features.csv

# (optional) leakage check
python diagnose_leakage.py --in clean_ready/wallet_features.csv

# 7. archetypes
python build_archetypes.py --in clean_ready/wallet_features.csv --out clean_ready --kmin 3 --kmax 8

# 8a. split   8b. train
python split_data.py --features clean_ready/wallet_features.csv --archetypes clean_ready/wallet_archetypes.csv --out clean_ready
python train_classifier.py --data clean_ready --n-estimators 300

# 9. twin demo
python twin_demo.py --data clean_ready

# 10. dashboard
streamlit run app.py
```

---

## Scoring brand-new wallets (live)

`predict_wallets.py` takes wallets the model has **never seen**, fetches each one's Aave
history live, computes the same behavioral features, and predicts everything.

```bash
# addresses file: one address per line (or a CSV with a 'user' column)
python predict_wallets.py --addresses new_wallets.txt --data clean_ready \
    --out new_wallet_predictions.csv
```

Output columns: `user, status, liquidation_probability, risk_badge, lending_verdict,
archetype` + the computed features. Wallets that never used Aave v3 are reported as
`NO_AAVE_HISTORY` (there is no behavior to score).

Per-wallet fetching scans years of blocks in chunks, so allow ~20–60s per wallet. For a
demo, pre-run it and save the CSV. If it is slow, run `probe_range.py` to size the chunk
for your endpoint.

---

## Worked examples

**A — free-tier smoke test (no cost):**
```bash
python pull_events.py --last 500 --chunk 10 --out raw_test
python normalize.py --in raw_test --out clean_test
```

**B — harder class balance (10 safe per liquidated):**
```bash
python wallet_scope.py --in clean --out clean_ready --neg-ratio 10 --min-events 2
# then re-run timelines → features → archetypes → split → train
```

**C — force a specific number of archetypes:**
```bash
python build_archetypes.py --in clean_ready/wallet_features.csv --out clean_ready --k 4
```

**D — deeper / limited forest:**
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
| `--n-estimators` | train_classifier | number of trees |

---

## Leakage controls (methodology highlight)

- **Pre-liquidation cutoff:** for liquidated wallets, features use only events *before*
  the first liquidation — no outcome leakage.
- **Dropped features** (verified via single-feature AUC in `diagnose_leakage.py`):
  - `recency_gap_days` — AUC 1.000, measured to the liquidation cutoff (hard leak)
  - `withdraw_count` — AUC 0.317, truncation-confounded
  - `account_age_days` — dropped after ablation showed AUC unchanged (0.853 → 0.852)
  - `prior_liquidations` — constant 0 by cutoff construction
- **Health factor never used** — the model predicts from behavior alone.

---

## Results (full-run reference)

- Events: ~4.1M pulled · ~2.18M scoped
- Wallets: 69,078 (11,513 liquidated / 57,565 safe, 5× sample)
- Archetypes (k=3): Concentrated Volatile Borrower 25.0% · Active Leveraged Trader 21.8%
  · Passive Conservative Supplier 3.9% liquidation rate
- Classifier (behavior only): **ROC-AUC 0.85** (val ≈ test), recall ~0.60,
  precision ~0.52, AP ~0.52 (≈3× the 0.167 base rate)
- Top behavioral drivers: borrow_to_supply_ratio, repay_discipline, borrow_count,
  supply_then_borrow_rate

*(Your exact numbers vary with the pull window and sampling seed.)*

---

## Troubleshooting

- **`400 Bad Request` / "10 block range"** — free tier. Use `--chunk 10` for a scoped
  test, or PAYG for the full pull. Run `python probe_getlogs.py` to diagnose.
- **getLogs hangs on a huge range** — the block range is too large for the endpoint. The
  scripts page in bounded chunks; run `probe_range.py` to find the safe size.
- **`.env` not picked up** — ensure `python-dotenv` is installed (`pip install -r
  requirements.txt`) and `.env` is in the directory you run from. `aave_config.py` loads
  it automatically.
- **Empty liquidations in a small window** — liquidations are rare; use full history.
- **A feature shows AUC ≈ 1.0 in diagnostics** — it's leaking; add it to `EXCLUDE` in
  `split_data.py` and `DROP` in `build_archetypes.py`.
- **parquet errors** — `pip install pyarrow`, or the scripts fall back to CSV.

---

## Notes

- Prices are **not** used in this version (v1). Many behavioral features are
  price-independent by design (ratios, counts, timing). A v2 could add USD position
  size and market-reaction features via the Aave oracle at historical blocks.
- Block→timestamp uses a ~12.06s/block approximation (accurate to seconds; behavioral
  features are measured in days).
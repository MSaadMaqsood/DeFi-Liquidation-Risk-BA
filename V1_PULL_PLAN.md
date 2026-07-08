# V1 Pull Plan — Behavioral Archetype + Early-Prediction Pipeline

**Thesis:** Two wallets, identical current health factor — one safe, one a time bomb.
Aave can't tell them apart. Our model can, by reading *behavior* not just *position*.
That difference is invisible on-chain and impossible without AI.

**v1 scope:** price-independent behavioral features only. Prices deferred to v2.

**Decided parameters**
- RPC: Alchemy paid v2 (archive access) ✓
- Prices: OUT for v1 (price-independent features), IN for v2 (on-chain oracle at event blocks)
- Wallets: all ever-liquidated + sampled active never-liquidated
- Pull strategy: pull ALL Aave v3 Ethereum events, filter to wallet set after (simpler, complete)
- Protocol/chain: Aave v3 · Ethereum mainnet

---

## Architecture (v1)

```
Alchemy RPC (archive)
     │  eth_getLogs, chunked by block range, decoded via ABI
     ▼
raw event CSVs:  borrows / supplies / repays / withdraws / liquidations
     │  decimals-scaled (token amounts -> real units)
     ▼
per-wallet event timeline  (reconstruct each wallet's action history)
     │
     ▼
behavioral feature table  (~15 price-independent features / wallet)
     │
     ├──► Model A: clustering (KMeans/HDBSCAN) -> archetype label per wallet
     │
     └──► Model B: RandomForest -> liquidation probability
              (features = behavioral + archetype)
     ▼
analysis + dashboard + app
   - liquidation rate per archetype (headline)
   - twin-wallet demo (same HF, different verdict)
```

---

## TASK BREAKDOWN

### TASK 1 — RPC setup & event discovery
**Goal:** confirmed Alchemy connection + correct Aave contract/event signatures.
1. Store Alchemy URL in env var `ALCHEMY_URL` (never hardcode key).
2. Confirm archive access (query an old block's logs successfully).
3. Get Aave v3 Ethereum **Pool** contract address (the emitter of Borrow/Supply/Repay/Withdraw/LiquidationCall).
4. Get the Pool ABI (event signatures) — needed to decode logs.
5. Compute event topic0 hashes (keccak of event signatures) for filtering.
6. Determine block range: Aave v3 Ethereum deployment block → latest.
**Done when:** a single `eth_getLogs` call returns decoded events for one recent block range.

### TASK 2 — Chunked historical event pull
**Goal:** all raw events over full history, saved as CSVs.
1. Implement block-range chunking loop (e.g. 2k–10k blocks/call; tune to Alchemy limits).
2. For each event type (Borrow, Supply, Repay, Withdraw, LiquidationCall):
   - fetch logs across all chunks
   - decode via ABI (user/onBehalfOf, reserve asset, amount, block, tx hash, timestamp)
3. Handle pagination limits + retries/backoff on rate limits.
4. Resolve block → timestamp (batch call, cache; avoid per-log lookups).
5. Save raw CSVs: `raw_borrows.csv`, `raw_supplies.csv`, `raw_repays.csv`, `raw_withdraws.csv`, `raw_liquidations.csv`.
6. Log counts per event type.
**Done when:** 5 raw event CSVs exist covering the full block range.

### TASK 3 — Decimals & normalization
**Goal:** human-readable amounts + clean addresses.
1. Collect unique reserve (token) addresses across all events.
2. Fetch each token's `decimals` + `symbol` (one `eth_call` per token, cached).
3. Scale every raw amount: `amount / 10**decimals`.
4. Lowercase all addresses; drop burn/null (`0x000…000`, `0x000…dead`).
5. Coerce types; drop malformed rows.
**Done when:** all event CSVs have real-unit amounts + token symbols.

### TASK 4 — Wallet scoping
**Goal:** the target wallet set (positives + sampled negatives).
1. Positives = all unique users in `raw_liquidations.csv` (ever liquidated).
2. Active-wallet universe = unique users across borrow/supply events.
3. Negatives = sample from (universe − positives), filtered to *active* (has events in recent window).
4. Choose negative sample size (e.g. 5–10× positives for a workable imbalance).
5. Save `wallet_set.csv` (user, label: liquidated 0/1).
**Done when:** wallet_set.csv with both classes; ratio logged.

### TASK 5 — Per-wallet timeline reconstruction
**Goal:** each wallet's ordered action history.
1. Concatenate all events, tag with type, sort by (user, timestamp).
2. For each wallet build a running position state:
   - collateral per asset (supplies − withdraws)
   - debt per asset (borrows − repays)
   - action sequence with timestamps
3. Persist intermediate `wallet_timelines.parquet` (or per-wallet groups).
**Done when:** can print any wallet's full ordered action history.

### TASK 6 — Behavioral feature engineering (CORE / the IP)
**Goal:** ~15 price-independent features per wallet.
Leverage behavior:
- avg borrow-to-collateral ratio (token terms)
- max leverage reached
- re-borrow speed (avg time repay → next borrow)
Risk-taking:
- edge-riding count (times entered danger zone then recovered)
- avg health-factor proxy maintained (from position ratios)
- % of active time in danger zone
Collateral strategy:
- collateral concentration (Herfindahl on token amounts)
- number of distinct assets used
Activity rhythm:
- transaction frequency
- account age / tenure
- recency of last action (dormancy)
Response to stress:
- add-collateral-under-stress event count
- repayment discipline (repay events / borrow events)
History:
- prior liquidation count
**Done when:** `wallet_features.csv` (user, ~15 features, label).

### TASK 7 — Model A: archetype clustering (unsupervised)
**Goal:** discover + name wallet archetypes.
1. Scale features (StandardScaler).
2. Fit KMeans (try k=3–6; silhouette to pick) and/or HDBSCAN.
3. Profile each cluster from centroids → assign human names
   (e.g. "Conservative Holder", "Leveraged Degen", "Active Manager", "Dormant").
4. Attach `archetype` label to each wallet.
5. Compute **liquidation rate per archetype** (headline insight).
6. Save `wallet_archetypes.csv` + cluster-profile chart.
**Done when:** every wallet has an archetype; per-archetype liq rate table produced.

### TASK 8 — Model B: early-prediction classifier (supervised)
**Goal:** liquidation probability from behavior (+ archetype).
1. Features = behavioral + one-hot archetype. **Exclude** current health factor
   (so the model must use behavior, not the tautological signal).
2. Stratified train/val/test split.
3. RandomForest (class_weight='balanced'); optionally XGBoost compare.
4. Evaluate: accuracy/precision/recall/F1/AUC, confusion matrix, ROC.
5. **Feature importance** — prove behavioral features carry signal.
6. Save model + all charts.
**Done when:** trained model + metrics + charts; behavioral features show real importance.

### TASK 9 — The twin-wallet demonstration
**Goal:** the "impossible without AI" centerpiece.
1. Find pairs of wallets with near-identical current health factor but opposite predictions.
2. Contrast their behavioral fingerprints + archetypes.
3. Build the comparison view (side-by-side).
**Done when:** at least one compelling twin pair identified + visualized.

### TASK 10 — Dashboard + app integration
**Goal:** surface archetypes + behavioral risk.
1. Protocol view: archetype distribution, liq rate per archetype.
2. Wallet view: fingerprint, archetype, behavioral risk score, verdict.
3. Twin-wallet comparison panel.
4. Update Streamlit test app to the behavioral schema.
**Done when:** dashboard + app show behavioral risk end-to-end.

---

## Deliverables (v1)
- Raw event CSVs (5) + decimals-normalized versions
- wallet_set.csv, wallet_features.csv, wallet_archetypes.csv
- Model A (clustering) + profile charts
- Model B (classifier) + metrics/charts
- Twin-wallet demo
- Updated dashboard + app

## Key numbers to log
- Events pulled per type: `____`
- Liquidated wallets (positives): `____`  · Sampled negatives: `____`
- Archetypes found (k): `____`
- Liq rate per archetype: `____`
- Model B: acc `__` precision `__` recall `__` F1 `__` AUC `__`
- Top behavioral feature: `____`

## Critical path
```
T1 → T2 → T3 → T4 → T5 → T6 ┬→ T7 (archetypes) ┐
                            └→ T8 (classifier) ─┼→ T9 (twin demo) → T10 (dashboard)
```
T2 (the big pull) is the long pole — start it early, let it run.

## v2 (later) — price layer
- Pull Aave oracle `getAssetPrice(asset)` at each event's block (archive).
- Add: USD position size, reaction-to-crash, true historical health factor.
- Measure lift vs v1 (report as a result).

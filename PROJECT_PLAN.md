# DeFi Liquidation-Risk — Project Plan (updated to reflect final build)

**Topic:** On-Chain DeFi Liquidation-Risk — Behavioral Archetypes & Early Prediction
**Course:** Business Analytics (comprehensive group project)
**Scope:** Aave v3 · Ethereum mainnet · liquidation risk
**Stack:** Python (web3, pandas, scikit-learn) · Alchemy RPC · Streamlit / Tableau

> This document was updated mid-project. The original plan used a pre-built risk
> subgraph and predicted liquidation from the health factor. We pivoted to a raw
> on-chain behavioral approach because the health-factor model had no real AI value
> (it restated a metric Aave already computes). The pivot is recorded in section 2.

---

## 1. Final thesis (what the project actually argues)

Aave already computes each wallet's **health factor** — by definition the liquidation
signal. Predicting liquidation from it adds nothing an analyst couldn't read directly.
Real AI value appears only when we predict from **behavior** — how a wallet acts over
time (leverage appetite, repayment discipline, re-borrowing speed, collateral
concentration). These patterns exist nowhere on-chain as a stored value and would take
hours per wallet to assess by hand. We extract them at scale and show they predict
liquidation on their own — **with the health factor deliberately excluded.**

Two-part proof:
1. **Unsupervised** — behavioral clustering reveals archetypes with a 6× spread in
   liquidation rate (3.9% → 25%), discovered without the label.
2. **Supervised** — a Random Forest predicts liquidation at **0.85 ROC-AUC** from
   behavior alone, no health factor.

---

## 2. Key pivots & decisions (the project's real history)

| Decision | Why |
|---|---|
| **Subgraph → raw on-chain (RPC)** | The risk subgraph pre-computed health factors; a model on those just restated Aave's own metric. Raw events let us engineer behavior the health factor can't show. |
| **Free tier → Alchemy PAYG** | Free `eth_getLogs` caps at a 10-block range — unusable for full history. PAYG allows 5000+ block chunks. Cost was ~$49 base (CU usage negligible). |
| **Prices out for v1** | Most behavioral features are price-independent (ratios, counts, timing). Dropping prices removed the biggest source of complexity/bugs with little signal loss. |
| **Pre-liquidation cutoff (Option A)** | Features for liquidated wallets use only events *before* the first liquidation → genuine early prediction, no leakage. |
| **Dropped `recency_gap_days`** | Single-feature AUC = 1.0 → hard leak (measured to the liquidation cutoff). |
| **Dropped `withdraw_count`, `account_age_days`** | Truncation-confounded; ablation showed AUC unchanged (0.853 → 0.852) without them. |
| **Health factor excluded entirely** | The whole point — behavior must carry the signal, not the tautological metric. |

---

## 3. Architecture (as built)

```
Alchemy RPC ──pull_events.py──► raw/ raw_*.csv  (5 event types, full history)
     │ normalize.py (decimals, symbols, clean)
     ▼
clean/ *.csv ──wallet_scope.py──► clean_ready/wallet_set.csv (pos + sampled neg)
     │ build_timelines.py (merge → ordered per-wallet timeline, approx timestamp)
     ▼
wallet_timelines.parquet ──build_features.py──► wallet_features.csv
     │   (behavioral features, PRE-liquidation cutoff = no leakage)
     ├──build_archetypes.py──► wallet_archetypes.csv (KMeans, named, liq rates)
     │
     └──split_data.py──► train/val/test  ──train_classifier.py──► model + metrics
                                                     │
                                                     ├─ wallet_risk_scores.csv
                                                     ├─ twin_demo.py → twin_pairs + chart
                                                     └─ app.py (Streamlit GUI)
```

---

## 4. Task status

| Task | Script | Status | Output |
|---|---|---|---|
| 1 RPC setup | aave_config.py | ✅ | connection + ABIs verified vs Etherscan |
| 2 Event pull | pull_events.py | ✅ | ~4.1M events, full history |
| 3 Normalize | normalize.py | ✅ | decimals + symbols + clean addresses |
| 4 Wallet scope | wallet_scope.py | ✅ | 11,513 pos / 57,565 neg |
| 5 Timelines | build_timelines.py | ✅ | 2.18M scoped events, median 8/wallet |
| 6 Features | build_features.py | ✅ | 17 behavioral features, leak-free |
| 7 Archetypes | build_archetypes.py | ✅ | 3 named archetypes, 6× liq-rate spread |
| 8 Classifier | split_data.py + train_classifier.py | ✅ | 0.85 AUC, behavior only |
| 9 Twin demo | twin_demo.py | ✅ | contrasting-pair slide material |
| 10 Dashboard | app.py + Tableau | ⏳ | GUI built; Tableau integration pending |

---

## 5. Results (full-run reference)

- Events: ~4.1M pulled · ~2.18M scoped
- Wallets: 69,078 (11,513 liquidated / 57,565 safe, 5× sample)
- **Archetypes (k=3, silhouette-selected):**
  - Concentrated Volatile Borrower — 25.0% liquidation rate
  - Active Leveraged Trader — 21.8%
  - Passive Conservative Supplier — 3.9%
- **Classifier (behavior only, no health factor):** ROC-AUC **0.852** (val ≈ test),
  recall ~0.60, precision ~0.52, AP ~0.52 (≈3× the 0.167 base rate)
- Top drivers: borrow_to_supply_ratio, repay_discipline, borrow_count, supply_then_borrow_rate

---

## 6. Leakage controls (methodology highlight for the report)

- Pre-liquidation cutoff on all positive-class features (no outcome leakage).
- Single-feature AUC screen (`diagnose_leakage.py`) to detect leaks.
- Removed: recency_gap_days (AUC 1.0), withdraw_count (0.317), account_age_days
  (ablation-confirmed harmless), prior_liquidations (constant by design).
- Health factor never used.
- Result verified stable across val/test (no overfitting).

---

## 7. Remaining work

- **Task 10 — dashboard:** finish Tableau views (archetype distribution + liq rate,
  per-wallet fingerprint + risk score, twin-wallet panel). Streamlit GUI already built.
- **Report:** problem → data → behavioral features → archetypes → model → leakage
  handling → findings → limitations → conclusion. Embed the archetype liq-rate chart,
  confusion matrix, ROC, feature importance, twin-demo chart.
- **Presentation:** lead with the twin-wallet slide and the archetype spread.
- **Honest limitations to state:** subgraph→onchain scope, price-independent v1,
  approximate block timestamps, truncation caveats (documented and mitigated).

---

## 8. v2 ideas (future work, optional)

- Add price-dependent features (USD position size, reaction-to-crash) via the Aave
  oracle at historical blocks (archive access already available on PAYG).
- Fixed observation-window design (e.g. first 30 days) to fully remove truncation
  effects.
- Compare Random Forest vs gradient boosting (XGBoost) and report lift.

---

## 9. One-line pitch

*"We predict Aave wallet liquidations from on-chain behavior alone — no health factor —
using engineered behavioral features, unsupervised archetype discovery (6× liquidation-
rate spread), and a Random Forest reaching 0.85 AUC, demonstrating that how a wallet
behaves predicts its risk independently of the metric the protocol already publishes."*

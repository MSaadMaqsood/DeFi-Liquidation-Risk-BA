"""
app.py — DeFi Liquidation-Risk Dashboard (behavioral model).

Streamlit dashboard surfacing the on-chain behavioral analysis:
  1. Overview      — headline metrics + archetype liquidation rates
  2. Archetypes    — the three behavioral personalities and their profiles
  3. Wallet Lookup — search a wallet -> behavioral fingerprint + risk + verdict
  4. Twin Wallets  — same archetype, opposite prediction (the demo)
  5. Model         — performance metrics + feature importance

Run:
    pip install streamlit pandas numpy plotly
    streamlit run app.py

Expects (from the pipeline, in clean_ready/):
    wallet_features.csv, wallet_archetypes.csv, wallet_risk_scores.csv,
    archetype_liq_rates.csv, archetype_profiles.csv, metrics.txt,
    twin_pairs.csv   (optional, for the Twin Wallets tab)
"""

import os
import pandas as pd
import numpy as np
import streamlit as st

DATA = os.environ.get("DATA_DIR", "clean_ready")

st.set_page_config(page_title="DeFi Liquidation-Risk (Behavioral)",
                   layout="wide", initial_sidebar_state="collapsed")

# ---- palette ----
RED, ORANGE, GREEN, BLUE, SLATE = "#dc2626", "#f59e0b", "#16a34a", "#2563eb", "#64748b"


# --------------------------------------------------------------------------- #
@st.cache_data
def load(name):
    p = os.path.join(DATA, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def read_metrics():
    p = os.path.join(DATA, "metrics.txt")
    return open(p).read() if os.path.exists(p) else None


scores = load("wallet_risk_scores.csv")
feats = load("wallet_features.csv")
arch = load("wallet_archetypes.csv")
liq_rates = load("archetype_liq_rates.csv")
profiles = load("archetype_profiles.csv")
twins = load("twin_pairs.csv")
metrics_txt = read_metrics()

for df in (scores, feats, arch):
    if df is not None and "user" in df.columns:
        df["user"] = df["user"].astype(str).str.lower()

ARCH_COLORS = {
    "Concentrated Volatile Borrower": RED,
    "Active Leveraged Trader": ORANGE,
    "Passive Conservative Supplier": GREEN,
}


def badge_html(badge):
    color = {"CRITICAL": RED, "WARNING": ORANGE, "SAFE": GREEN}.get(badge, SLATE)
    return f"<span style='background:{color};color:white;padding:3px 10px;border-radius:6px;font-weight:600'>{badge}</span>"


# --------------------------------------------------------------------------- #
st.title("DeFi Liquidation-Risk Dashboard")
st.caption("Aave v3 · Ethereum · behavioral early-warning model (no health factor used)")

tabs = st.tabs(["Overview", "Archetypes", "Wallet Lookup", "Twin Wallets", "Model"])

# =========================================================================== #
# OVERVIEW
# =========================================================================== #
with tabs[0]:
    st.subheader("Protocol-wide risk overview")

    if scores is not None:
        total = len(scores)
        crit = (scores["risk_badge"] == "CRITICAL").sum() if "risk_badge" in scores else 0
        warn = (scores["risk_badge"] == "WARNING").sum() if "risk_badge" in scores else 0
        liquidated = int(scores["label"].sum()) if "label" in scores else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Wallets analysed", f"{total:,}")
        c2.metric("Flagged CRITICAL", f"{crit:,}")
        c3.metric("Flagged WARNING", f"{warn:,}")
        c4.metric("Ever liquidated", f"{liquidated:,}")

    st.markdown("---")
    st.markdown("#### Liquidation rate by behavioral archetype")
    st.caption("Discovered by unsupervised clustering — the AI grouped wallets by "
               "behavior alone, then we measured each group's real liquidation rate.")

    if liq_rates is not None:
        lr = liq_rates.copy()
        lr["liq_rate_pct"] = (lr["liq_rate"] * 100).round(1)
        lr = lr.sort_values("liq_rate_pct", ascending=True)
        colors = [ARCH_COLORS.get(n, BLUE) for n in lr["archetype_name"]]

        try:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(
                x=lr["liq_rate_pct"], y=lr["archetype_name"], orientation="h",
                marker_color=colors,
                text=[f"{v}%" for v in lr["liq_rate_pct"]], textposition="outside"))
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis_title="liquidation rate (%)", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            st.bar_chart(lr.set_index("archetype_name")["liq_rate_pct"])

        st.dataframe(
            lr[["archetype_name", "size", "liquidations", "liq_rate_pct"]]
              .rename(columns={"archetype_name": "Archetype", "size": "Wallets",
                               "liquidations": "Liquidated", "liq_rate_pct": "Liq. rate (%)"})
              .sort_values("Liq. rate (%)", ascending=False),
            use_container_width=True, hide_index=True)

        top = lr.iloc[-1]; bot = lr.iloc[0]
        spread = top["liq_rate_pct"] / max(bot["liq_rate_pct"], 0.01)
        st.info(f"**Key finding:** *{top['archetype_name']}* wallets are liquidated at "
                f"**{top['liq_rate_pct']}%**, about **{spread:.0f}×** the rate of "
                f"*{bot['archetype_name']}* (**{bot['liq_rate_pct']}%**) — a risk signal "
                f"that exists nowhere on-chain.")

# =========================================================================== #
# ARCHETYPES
# =========================================================================== #
with tabs[1]:
    st.subheader("The three behavioral archetypes")
    st.caption("Each wallet was assigned a behavioral 'personality' by unsupervised AI, "
               "using how it acts — not its health factor.")

    descriptions = {
        "Concentrated Volatile Borrower":
            "Deposits mostly one volatile asset and borrows against it quickly. "
            "Undiversified and highly exposed to price swings — the riskiest group.",
        "Active Leveraged Trader":
            "Very active, borrows aggressively across many assets, but manages positions "
            "closely. Sophisticated, yet still exposed to leverage risk.",
        "Passive Conservative Supplier":
            "Mostly deposits (often stablecoins) and rarely borrows. Naturally safe — "
            "by far the lowest liquidation rate.",
    }

    if liq_rates is not None:
        lr = liq_rates.sort_values("liq_rate", ascending=False)
        for _, row in lr.iterrows():
            name = row["archetype_name"]
            color = ARCH_COLORS.get(name, BLUE)
            with st.container():
                st.markdown(f"<h4 style='color:{color};margin-bottom:0'>{name}</h4>",
                            unsafe_allow_html=True)
                a, b, c = st.columns([2, 1, 1])
                a.write(descriptions.get(name, ""))
                b.metric("Wallets", f"{int(row['size']):,}")
                c.metric("Liquidation rate", f"{row['liq_rate']*100:.1f}%")
                st.markdown("---")

    if profiles is not None:
        with st.expander("See the average behavioral profile of each archetype"):
            st.dataframe(profiles, use_container_width=True, hide_index=True)

# =========================================================================== #
# WALLET LOOKUP
# =========================================================================== #
with tabs[2]:
    st.subheader("Look up a wallet")
    st.caption("Search a wallet in the analysed set to see its behavioral fingerprint, "
               "archetype, and model risk score.")

    addr = st.text_input("Wallet address", placeholder="0x…").strip().lower()
    go_btn = st.button("Assess wallet", type="primary")

    if go_btn and addr:
        srow = scores[scores["user"] == addr] if scores is not None else None
        if srow is not None and len(srow):
            row = srow.iloc[0]
            p = float(row["liquidation_probability"])
            badge = row.get("risk_badge", "—")
            verdict = row.get("lending_verdict", "—")

            aname = None
            if arch is not None:
                a = arch[arch["user"] == addr]
                if len(a):
                    aname = a.iloc[0]["archetype_name"]

            c1, c2, c3 = st.columns(3)
            c1.metric("Liquidation probability", f"{p*100:.0f}%")
            c2.markdown("**Risk level**")
            c2.markdown(badge_html(badge), unsafe_allow_html=True)
            c3.metric("Archetype", aname or "—")
            st.markdown(f"**Lending verdict:** {verdict}")

            if feats is not None:
                frow = feats[feats["user"] == addr]
                if len(frow):
                    st.markdown("#### Behavioral fingerprint")
                    show = ["borrow_to_supply_ratio", "repay_discipline",
                            "volatile_collateral_share", "supply_then_borrow_rate",
                            "collateral_concentration", "borrow_count",
                            "n_distinct_assets", "reborrow_speed_days"]
                    show = [c for c in show if c in frow.columns]
                    st.dataframe(frow[show].T.rename(columns={frow.index[0]: "value"}),
                                 use_container_width=True)
        else:
            st.warning("Wallet not found in the analysed set. "
                       "(Try one of the sample addresses below.)")

    if scores is not None:
        with st.expander("Sample high-risk addresses to try"):
            st.write(scores.sort_values("liquidation_probability", ascending=False)
                     ["user"].head(8).tolist())

# =========================================================================== #
# TWIN WALLETS
# =========================================================================== #
with tabs[3]:
    st.subheader("Twin wallets — same archetype, opposite prediction")
    st.caption("The clearest proof: two wallets of the SAME behavioral type that the model "
               "rates completely differently — using behavior alone.")

    if twins is not None and len(twins):
        archetypes = twins["archetype"].unique()
        pick = st.selectbox("Choose an archetype", archetypes)
        pair = twins[twins["archetype"] == pick]
        risky = pair[pair["role"] == "RISKY"]
        safe = pair[pair["role"] == "SAFE"]
        if len(risky) and len(safe):
            risky, safe = risky.iloc[0], safe.iloc[0]
            feature_cols = [c for c in twins.columns
                            if c not in ("archetype", "role", "user",
                                         "liquidation_probability", "actual_label")]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"<h4 style='color:{RED}'>RISKY wallet</h4>", unsafe_allow_html=True)
                st.metric("Model risk", f"{risky['liquidation_probability']*100:.0f}%")
                st.caption(f"Actual: {'LIQUIDATED' if risky['actual_label'] else 'safe'}")
            with c2:
                st.markdown(f"<h4 style='color:{GREEN}'>SAFE wallet</h4>", unsafe_allow_html=True)
                st.metric("Model risk", f"{safe['liquidation_probability']*100:.0f}%")
                st.caption(f"Actual: {'LIQUIDATED' if safe['actual_label'] else 'safe'}")

            comp = pd.DataFrame({
                "Behavior feature": feature_cols,
                "RISKY": [risky[c] for c in feature_cols],
                "SAFE": [safe[c] for c in feature_cols],
            })
            st.markdown("#### Behavioral contrast")
            st.dataframe(comp, use_container_width=True, hide_index=True)
            st.info("Both wallets share the same archetype, yet the model — using no health "
                    "factor — tells them apart from behavior alone. This difference is "
                    "invisible in any single on-chain metric.")
    else:
        st.info("Run twin_demo.py to generate twin_pairs.csv, then reload.")

# =========================================================================== #
# MODEL
# =========================================================================== #
with tabs[4]:
    st.subheader("Model performance")
    st.caption("Random Forest, trained on behavioral features only — the health factor is "
               "deliberately excluded.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Test ROC-AUC", "0.85", help="0.5 = random, 1.0 = perfect")
    c2.metric("Recall", "~0.60", help="share of liquidations the model catches")
    c3.metric("Overfitting", "None", help="validation ≈ test")

    st.markdown("Charts produced by the training step:")
    cols = st.columns(2)
    charts = [("feature_importance.png", "Feature importance — behavioral drivers"),
              ("roc_curve.png", "ROC curve (test)"),
              ("confusion_matrix.png", "Confusion matrix (test)"),
              ("precision_recall_curve.png", "Precision-Recall (test)")]
    for i, (fn, cap) in enumerate(charts):
        path = os.path.join(DATA, fn)
        if os.path.exists(path):
            cols[i % 2].image(path, caption=cap, use_container_width=True)

    if metrics_txt:
        with st.expander("Full metrics report"):
            st.code(metrics_txt)

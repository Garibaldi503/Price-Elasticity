# AI Price Elasticity Insights — Clean Streamlit App (2025-08-19)
# -----------------------------------------------------------------------------------
# Features
# - Log–log OLS per product with robust (HC1) SEs
# - PED, 95% CI (low/high), CPED, YED, fit notes, class (Elastic/Inelastic/Unitary)
# - Promo flag & month seasonality dummies (toggleable)
# - Simulation and target-driven price suggestion
# - One-click profit-optimal price (Lerner rule; needs cost & |PED|>1)
# - Built-in demo data or CSV upload; fully branded (Dark Navy/Gold)
#
# How to run
#   pip install streamlit pandas numpy statsmodels plotly
#   streamlit run ai_ped_clean.py
#
# CSV columns (case-insensitive):
#   Required: product_id, date, price, quantity/qty/sales_units
#   Optional: competitor_price, income_index, cost, promo_flag
# -----------------------------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from dataclasses import dataclass
from datetime import datetime

DARK_NAVY = "#0b1f3a"
DARK_GOLD = "#b28b00"

st.set_page_config(page_title="AI Price Elasticity Insights", page_icon="📉", layout="wide")

# ---------- UI Theming ----------
st.markdown(f"""
    <style>
        .main {{ background-color: #ffffff; }}
        h1, h2, h3, h4 {{ color: {DARK_NAVY}; }}
        .stButton>button {{
            background:{DARK_NAVY}; color:white; border-radius:12px; padding:0.6rem 1rem; border:0;
        }}
        .stDownloadButton>button {{
            background:{DARK_GOLD}; color:black; border-radius:12px; padding:0.6rem 1rem; border:0;
        }}
        .metric-card {{
            border:1px solid #eaeaea; border-radius:16px; padding:14px; background:#fafafa;
        }}
        .brand-accent {{ color: {DARK_GOLD}; font-weight:600; }}
        .note {{ color:#555; font-size:0.9rem; }}
    </style>
""", unsafe_allow_html=True)

st.title("📉 AI Price Elasticity Insights")
st.caption("Clean build — robust, branded, and ready for your data.")

# ---------- Helpers ----------
def _coalesce_columns(df, candidates, new_name):
    for c in candidates:
        if c in df.columns:
            return df.rename(columns={c:new_name})
    return df

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = _coalesce_columns(df, ["quantity","qty","sales_units","units"], "quantity")
    df = _coalesce_columns(df, ["product_id","sku","item","product"], "product_id")
    df = _coalesce_columns(df, ["date","transaction_date","day"], "date")
    df = _coalesce_columns(df, ["price","unit_price","sell_price"], "price")
    df = _coalesce_columns(df, ["competitor_price","comp_price","rival_price"], "competitor_price")
    df = _coalesce_columns(df, ["income_index","income","yed_index"], "income_index")
    df = _coalesce_columns(df, ["promo_flag","promo","promotion","on_promo"], "promo_flag")
    df = _coalesce_columns(df, ["cost","unit_cost","cogs_unit"], "cost")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["month"] = df["date"].dt.month

    if "promo_flag" in df.columns:
        df["promo_flag"] = pd.to_numeric(df["promo_flag"], errors="coerce").fillna(0).astype(int)

    # numeric coercion for potential numeric columns
    for col in ["price","quantity","competitor_price","income_index","cost"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def _demo_data(n_products=6, n_weeks=52, seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2024-01-01", periods=n_weeks, freq="W")
    rows = []
    for p in range(n_products):
        base_price = rng.uniform(15, 120)
        true_elast = -rng.uniform(0.2, 2.5)
        cost = base_price * rng.uniform(0.4, 0.75)
        comp_prem = rng.normal(1.0, 0.05, size=n_weeks)
        income_idx = np.linspace(95, 105, n_weeks) + rng.normal(0, 1.2, n_weeks)
        for i, d in enumerate(weeks):
            price = base_price * (1 + rng.normal(0, 0.08))
            comp_price = price * comp_prem[i]
            promo = rng.choice([0,1], p=[0.8, 0.2])
            q0 = 200 * (p+1)**-0.3
            qty = np.exp(np.log(q0) + true_elast*np.log(max(price, 1e-6))
                         + 0.15*np.log(max(comp_price, 1e-6))
                         + 0.20*np.log(max(income_idx[i], 1e-6))
                         - 0.10*promo
                         + rng.normal(0, 0.25))
            rows.append(dict(product_id=f"SKU-{p+1}", date=d, price=round(price,2),
                             competitor_price=round(comp_price,2), income_index=round(income_idx[i],2),
                             promo_flag=promo, quantity=float(qty), cost=round(cost,2)))
    return pd.DataFrame(rows)

@dataclass
class ElasticityResult:
    product_id: str
    n_obs: int
    ped: float
    ped_low: float
    ped_high: float
    cped: float|None
    yed: float|None
    r2: float
    se_ped: float
    note: str

def _build_X(g: pd.DataFrame, include_promo: bool, include_month: bool) -> pd.DataFrame:
    X = {
        "ln_price": np.log(pd.to_numeric(g["price"], errors="coerce").clip(lower=1e-6))
    }
    if "competitor_price" in g.columns:
        X["ln_comp"] = np.log(pd.to_numeric(g["competitor_price"], errors="coerce").clip(lower=1e-6))
    if "income_index" in g.columns:
        X["ln_income"] = np.log(pd.to_numeric(g["income_index"], errors="coerce").clip(lower=1e-6))
    if include_promo and "promo_flag" in g.columns:
        X["promo"] = pd.to_numeric(g["promo_flag"], errors="coerce").fillna(0).astype(float)

    X = pd.DataFrame(X, index=g.index)

    if include_month and "month" in g.columns:
        month_dums = pd.get_dummies(g["month"], prefix="m", drop_first=True, dtype=float)
        X = pd.concat([X, month_dums], axis=1)

    X = sm.add_constant(X, has_constant="add")
    X = X.apply(pd.to_numeric, errors="coerce")
    return X

def estimate_elasticities(df: pd.DataFrame, include_promo: bool, include_month: bool) -> pd.DataFrame:
    out_rows = []

    for pid, g in df.groupby("product_id"):
        g = g.dropna(subset=["price", "quantity"])
        if len(g) < 12:
            out_rows.append(dict(
                product_id=pid, n_obs=len(g), ped=np.nan, ped_low=np.nan, ped_high=np.nan,
                cped=np.nan, yed=np.nan, r2=np.nan, se_ped=np.nan, note="too few obs"
            ))
            continue

        X = _build_X(g, include_promo, include_month)
        y = np.log(pd.to_numeric(g["quantity"], errors="coerce").clip(lower=1e-6))

        # Clean rows: drop NaNs and infs across X and y
        X = X.replace([np.inf, -np.inf], np.nan)
        y = y.replace([np.inf, -np.inf], np.nan)
        mask = y.notna() & ~X.isna().any(axis=1)
        Xc = X.loc[mask].astype(float)
        yc = y.loc[mask].astype(float)

        # Need enough rows to estimate parameters
        if len(yc) < (Xc.shape[1] + 1):
            out_rows.append(dict(
                product_id=pid, n_obs=len(yc), ped=np.nan, ped_low=np.nan, ped_high=np.nan,
                cped=np.nan, yed=np.nan, r2=np.nan, se_ped=np.nan, note="insufficient clean rows"
            ))
            continue

        model = sm.OLS(yc, Xc, missing="drop").fit(cov_type="HC1")
        ped = model.params.get("ln_price", np.nan)
        se_ped = model.bse.get("ln_price", np.nan)
        if pd.notna(ped) and pd.notna(se_ped):
            z = 1.96
            ped_low, ped_high = ped - z*se_ped, ped + z*se_ped
        else:
            ped_low = ped_high = np.nan

        cped = model.params.get("ln_comp", np.nan) if "ln_comp" in model.params.index else np.nan
        yed  = model.params.get("ln_income", np.nan) if "ln_income" in model.params.index else np.nan
        note = "ok" if model.rsquared >= 0.25 else "low fit"

        out_rows.append(dict(
            product_id=pid, n_obs=len(yc), ped=float(ped) if pd.notna(ped) else np.nan,
            ped_low=float(ped_low) if pd.notna(ped_low) else np.nan,
            ped_high=float(ped_high) if pd.notna(ped_high) else np.nan,
            cped=float(cped) if pd.notna(cped) else np.nan,
            yed=float(yed) if pd.notna(yed) else np.nan,
            r2=float(model.rsquared) if pd.notna(model.rsquared) else np.nan,
            se_ped=float(se_ped) if pd.notna(se_ped) else np.nan,
            note=note
        ))

    out = pd.DataFrame(out_rows)

    def classify(x):
        if pd.isna(x): return "unknown"
        ax = abs(x)
        if ax < 0.9: return "Inelastic"
        if ax > 1.1: return "Elastic"
        return "Unitary"

    if not out.empty:
        out["PED_Class"] = out["ped"].apply(classify)
    else:
        out = pd.DataFrame(columns=[
            "product_id","n_obs","ped","ped_low","ped_high","cped","yed","r2","se_ped","note","PED_Class"
        ])
    return out

def simulate_demand(q0, ped, price, new_price):
    if any(pd.isna([q0, ped, price, new_price])) or price <= 0 or new_price <= 0:
        return np.nan
    return q0 * (new_price/price)**ped

def optimal_price_profit(cost, ped):
    """Lerner rule: (p - c)/p = -1/e  =>  p* = c * e/(e + 1)   valid if ped < -1 and cost not NaN."""
    if pd.isna(cost) or pd.isna(ped) or ped >= -1:
        return np.nan
    return cost * (ped / (ped + 1.0))

def suggest_price_for_target(target, metric, price, qty, cost, ped):
    """Grid search for target revenue or gross profit. Target=0 => maximize."""
    if any(pd.isna([price, qty, ped])) or price<=0 or qty<=0:
        return np.nan
    p0, Q0, e = price, qty, ped
    if metric == "Revenue":
        grid = np.linspace(0.5*p0, 1.5*p0, 401)
        R = grid * Q0 * (grid/p0)**e
        idx = (np.abs(R - target)).argmin() if target>0 else R.argmax()
        return float(grid[idx])
    elif metric == "Gross Profit":
        if pd.isna(cost):
            return np.nan
        grid = np.linspace(max(0.5*p0, cost*1.01), 2.0*p0, 601)
        Q = Q0 * (grid/p0)**e
        GP = (grid - cost) * Q
        idx = (np.abs(GP - target)).argmin() if target>0 else GP.argmax()
        return float(grid[idx])
    return np.nan

# ---------- Data In ----------
st.sidebar.header("1) Load Your Data")
up = st.sidebar.file_uploader("Upload CSV (or use demo data)", type=["csv"])
raw = pd.read_csv(up) if up else _demo_data()

df = _standardize_columns(raw).dropna(subset=["product_id","date","price","quantity"]).sort_values(["product_id","date"])

# ---------- Model Controls ----------
st.sidebar.header("2) Model Controls")
include_promo = st.sidebar.checkbox("Include promo flag (if present)", value=True)
include_month = st.sidebar.checkbox("Include month seasonality dummies", value=True)

# Optional live data hook
st.sidebar.header("3) (Optional) Live Data Hook")
live_path = st.sidebar.text_input("Local/network CSV path", value="")
if live_path.strip():
    try:
        live_df = pd.read_csv(live_path.strip())
        df = _standardize_columns(live_df).dropna(subset=["product_id","date","price","quantity"]).sort_values(["product_id","date"])
        st.sidebar.success("Loaded live data from path.")
    except Exception as e:
        st.sidebar.error(f"Could not load from path: {e}")

# Date filter
min_d, max_d = df["date"].min(), df["date"].max()
sd, ed = st.sidebar.date_input("Filter Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
mask = (df["date"]>=pd.to_datetime(sd)) & (df["date"]<=pd.to_datetime(ed))
df = df.loc[mask].copy()

# ---------- Elasticity ----------
with st.spinner("Estimating elasticities (robust SEs)..."):
    results = estimate_elasticities(df, include_promo=include_promo, include_month=include_month)

st.subheader("Elasticity Summary (95% CI)")
st.dataframe(results.round(3), use_container_width=True)

# KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Products", int(results["product_id"].nunique()) if not results.empty else 0)
    st.markdown("</div>", unsafe_allow_html=True)
with col2:
    pct_ok = (results["note"]=="ok").mean()*100 if not results.empty else 0
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("% Models OK", f"{pct_ok:0.1f}%")
    st.markdown("</div>", unsafe_allow_html=True)
with col3:
    med_abs = results["ped"].abs().median() if not results.empty else np.nan
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Median |PED|", f"{med_abs:0.2f}" if pd.notna(med_abs) else "—")
    st.markdown("</div>", unsafe_allow_html=True)
with col4:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.metric("Low-Fit Models", int((results["note"]=="low fit").sum()) if not results.empty else 0)
    st.markdown("</div>", unsafe_allow_html=True)

# Distribution plot
fig = px.histogram(results, x="ped", nbins=30, title="Distribution of PED", labels={"ped":"PED"})
st.plotly_chart(fig, use_container_width=True)

# ---------- Product Explorer ----------
st.subheader("Product Explorer, Confidence Ribbon & Simulation")
pid = st.selectbox("Choose a product", sorted(df["product_id"].unique()))
g = df[df["product_id"]==pid].copy().sort_values("date")
gg = g.dropna(subset=["price","quantity"]).copy()

c1, c2 = st.columns([1,1])
with c1:
    st.write("Price & Quantity over Time")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=g["date"], y=g["price"], mode="lines+markers", name="Price"))
    fig1.add_trace(go.Scatter(x=g["date"], y=g["quantity"], mode="lines+markers", name="Quantity", yaxis="y2"))
    fig1.update_layout(yaxis=dict(title="Price"),
                       yaxis2=dict(title="Quantity", overlaying="y", side="right"),
                       legend=dict(orientation="h"))
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    st.write("Log-Log Demand Fit with 95% CI")
    if len(gg) >= 3:
        # Fit product-level model with same controls to draw ribbon
        Xp = _build_X(gg, include_promo, include_month)
        yp = np.log(pd.to_numeric(gg["quantity"], errors="coerce").clip(lower=1e-6))
        Xp = Xp.replace([np.inf, -np.inf], np.nan)
        yp = yp.replace([np.inf, -np.inf], np.nan)
        m_mask = yp.notna() & ~Xp.isna().any(axis=1)
        Xp2 = Xp.loc[m_mask].astype(float)
        yp2 = yp.loc[m_mask].astype(float)

        if len(yp2) > (Xp2.shape[1] + 1):
            m = sm.OLS(yp2, Xp2, missing="drop").fit(cov_type="HC1")

            # --- Build prediction grid aligned to Xp2 columns (no scalar-DF issue) ---
            lnP = np.linspace(np.log(gg["price"].min()*0.9), np.log(gg["price"].max()*1.1), 100)
            n = len(lnP)
            base_cols = Xp2.columns.tolist()
            Xgrid = pd.DataFrame(0.0, index=np.arange(n), columns=base_cols)

            if "const" in base_cols:
                Xgrid["const"] = 1.0
            if "ln_price" in base_cols:
                Xgrid["ln_price"] = lnP
            if "ln_comp" in base_cols and "competitor_price" in gg.columns:
                Xgrid["ln_comp"] = np.log(np.nanmean(gg["competitor_price"].clip(lower=1e-6)))
            if "ln_income" in base_cols and "income_index" in gg.columns:
                Xgrid["ln_income"] = np.log(np.nanmean(gg["income_index"].clip(lower=1e-6)))
            if "promo" in base_cols and "promo_flag" in gg.columns:
                Xgrid["promo"] = float(gg["promo_flag"].mean())

            Xgrid = Xgrid.astype(float)

            pred = m.get_prediction(Xgrid)
            ci = pred.conf_int(alpha=0.05)
            lnQ_hat = pred.predicted_mean

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=np.log(gg["price"]), y=np.log(gg["quantity"]),
                                      mode="markers", name="Data"))
            fig2.add_trace(go.Scatter(x=lnP, y=lnQ_hat, mode="lines", name="Fit"))
            fig2.add_trace(go.Scatter(x=lnP, y=ci[:, 0], mode="lines",
                                      name="95% CI (low)", line=dict(dash="dot")))
            fig2.add_trace(go.Scatter(x=lnP, y=ci[:, 1], mode="lines",
                                      name="95% CI (high)", line=dict(dash="dot")))
            fig2.update_layout(xaxis_title="ln(Price)", yaxis_title="ln(Quantity)",
                               legend=dict(orientation="h"))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Not enough clean rows to draw CI ribbon.")
    else:
        st.info("Not enough points for scatter/trendline.")

# Current levels
last = g.iloc[-1]
base_price = float(last["price"])
base_qty = float(last["quantity"])
unit_cost = float(last["cost"]) if "cost" in g.columns else np.nan

# Product-level PED
row = results[results["product_id"]==pid]
ped_val = float(row["ped"].iloc[0]) if not row.empty and pd.notna(row["ped"].iloc[0]) else np.nan

# Simulation
st.markdown("##### Simulation")
c3, c4, c5 = st.columns([1,1,1])
with c3:
    new_price = st.number_input("New Price", value=round(base_price,2), min_value=0.01, step=0.10)
with c4:
    est_qty = simulate_demand(base_qty, ped_val, base_price, new_price)
    st.metric("Estimated Qty", f"{est_qty:,.0f}" if pd.notna(est_qty) else "—")
with c5:
    rev = new_price * est_qty if pd.notna(est_qty) else np.nan
    gp = (new_price - unit_cost) * est_qty if (pd.notna(est_qty) and pd.notna(unit_cost)) else np.nan
    st.metric("Est. Revenue", f"R {rev:,.0f}" if pd.notna(rev) else "—")
    st.metric("Est. Gross Profit", f"R {gp:,.0f}" if pd.notna(gp) else "—")

# One-click optimal price (closed form)
st.markdown("##### One-Click Optimal Price (Profit, Closed Form)")
colp1, colp2, colp3 = st.columns(3)
with colp1:
    st.write("Cost per unit"); st.metric("Cost", f"R {unit_cost:,.2f}" if pd.notna(unit_cost) else "—")
with colp2:
    st.write("Current PED"); st.metric("PED", f"{ped_val:0.3f}" if pd.notna(ped_val) else "—")
with colp3:
    p_star = optimal_price_profit(unit_cost, ped_val)
    st.write("Optimal Price (Lerner)"); st.metric("p*", f"R {p_star:,.2f}" if pd.notna(p_star) else "—")

# Target-driven suggestion
st.markdown("##### Price Suggestion (Target-driven Grid)")
target_metric = st.selectbox("Target metric", ["Revenue","Gross Profit"])
target_value = st.number_input(f"Target {target_metric} (0 = maximize)", value=0.0, step=100.0)
suggested = suggest_price_for_target(target_value, target_metric, base_price, base_qty, unit_cost, ped_val)
st.write(f"**Suggested Price (grid):** {('R ' + str(round(suggested,2))) if pd.notna(suggested) else '—'}")

# ---------- Downloads ----------
st.subheader("Export")
res_csv = results.to_csv(index=False).encode("utf-8")
st.download_button("Download Elasticity Table (CSV)", data=res_csv, file_name="elasticity_results.csv")

if st.button("Prepare Cleaned Input for Download"):
    st.session_state["_dl"] = df.to_csv(index=False)
if "_dl" in st.session_state:
    st.download_button("Save cleaned_input.csv", data=st.session_state["_dl"], file_name="cleaned_input.csv")

st.caption("Tip: Toggle promo & month seasonality if you see 'low fit', or add more controls.")
st.markdown(f"<small>© {datetime.now().year} AI Price Elasticity Insights</small>", unsafe_allow_html=True)

"""SmartStock dashboard for Ayman Grocers (real data).

    streamlit run app/ayman_dashboard.py

Reads the outputs of scripts/clean_ayman.py, scripts/obj1_seasons.py and scripts/obj2_items.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
PROC = ROOT / "data" / "processed" / "ayman"
O1 = ROOT / "outputs" / "ayman" / "obj1"
O2 = ROOT / "outputs" / "ayman" / "obj2"
GREEN, ORANGE, GREY, BLUE = "#2E7D4B", "#D9572B", "#8A958D", "#2B6CB0"
RUNS = {"After expansion (Sep 2025 to Nov 2026)": "B_after_expansion", "All data (Nov 2024 to Nov 2026)": "A_all"}
FEATURE_NAMES = {
    "lag0": "Sales this week", "lag1": "Sales 1 week ago", "lag2": "Sales 2 weeks ago", "lag3": "Sales 3 weeks ago",
    "rm4": "Average of last 4 weeks", "rm8": "Average of last 8 weeks", "rm13": "Average of last 13 weeks",
    "rs8": "Variability (8 weeks)", "nz8": "Share of weeks with sales (8w)", "nz13": "Share of weeks with sales (13w)",
    "age": "Weeks since first sale", "since_sale": "Weeks since last sale", "expmean": "Long-run average",
    "price": "Price", "price_rel": "Price vs usual", "item": "The item itself", "weekofyear": "Week of year",
    "month": "Month", "holidays": "Public holidays in week", "payday_days": "Pay-day days in week",
    "school_days": "School-holiday days", "ramadan_days": "Ramadan days", "fest_in_week": "Festival this week",
    "pre_fest_week": "Festival in the next 2 weeks", "weeks_to_fest": "Weeks to next festival",
    "after_expansion": "After expansion", "lag52_target": "Same week last year",
    "rel_lag0": "This week vs usual level", "rel_lag1": "1 week ago vs usual level", "rel_lag2": "2 weeks ago vs usual level",
    "rel_lag3": "3 weeks ago vs usual level", "rel_rm4": "4-week average vs usual level", "rel_rm8": "8-week average vs usual level",
    "rel_lag52_target": "Last year vs usual level",
}

st.set_page_config(page_title="SmartStock - Ayman Grocers", layout="wide")


@st.cache_data
def _read_csv(path, mtime, **kw):
    return pd.read_csv(path, **kw)


def load_csv(path, **kw):
    """Read a results file; the cache refreshes whenever the file changes."""
    path = Path(path)
    return _read_csv(str(path), path.stat().st_mtime, **kw) if path.exists() else None


@st.cache_resource(show_spinner=False)
def _lstm(run, mtime):
    import sales_forecast as sf
    return sf.load_or_train(run)


def lstm_bundle(run):
    """The final LSTM for daily store sales (trained once, then loaded from disk)."""
    return _lstm(run, (PROC / f"daily_store_{run}.csv").stat().st_mtime)


def need(df, what):
    if df is None:
        st.warning(f"{what} not found yet. Run ayman_run_all.bat first.")
        st.stop()
    return df


st.sidebar.title("SmartStock")
st.sidebar.caption("Ayman Grocers · sales seasons and demand forecasts")
st.sidebar.caption("CDS590 practicum project by Tumayhi Ahmed · Universiti Sains Malaysia")
page = st.sidebar.radio("Page", ["Overview", "Sales forecast", "Item forecast", "Sales seasons", "Weekly order", "Model accuracy"])
run_label = st.sidebar.selectbox("Data used", list(RUNS))
run = RUNS[run_label]
items = need(load_csv(PROC / "items.csv", dtype={"item_key": str, "item_code": str}), "Item list")
names = items.set_index("item_key").item_name

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Ayman Grocers at a glance")
    d = need(load_csv(PROC / f"daily_store_{run}.csv", parse_dates=["date"]), "Daily sales")
    o = d[d.open == 1]
    c = st.columns(4)
    c[0].metric("Sales", f"RM {o.sales_rm.sum():,.0f}")
    c[1].metric("Receipts", f"{o.receipts.sum():,.0f}")
    c[2].metric("Average day", f"RM {o.sales_rm.mean():,.0f}")
    w = need(load_csv(PROC / f"weekly_items_{run}.csv.gz", parse_dates=["week"], dtype={"item_key": str}), "Weekly items")
    c[3].metric("Items sold", f"{w[w.units > 0].item_key.nunique():,}")
    wk = d.set_index("date").sales_rm.resample("W-SUN").sum().reset_index()
    chart = alt.Chart(wk).mark_line(color=GREEN, strokeWidth=2).encode(
        x=alt.X("date:T", title=None), y=alt.Y("sales_rm:Q", title="Sales per week (RM)"),
        tooltip=[alt.Tooltip("date:T", title="Week ending"), alt.Tooltip("sales_rm:Q", format=",.0f", title="RM")])
    if run == "A_all":
        rule = alt.Chart(pd.DataFrame({"x": [pd.Timestamp("2025-09-15")]})).mark_rule(color=ORANGE, strokeDash=[5, 4]).encode(x="x:T")
        chart = chart + rule
    st.altair_chart(chart.properties(height=320), width="stretch")
    top = w.groupby("item_key").sales_rm.sum().sort_values(ascending=False).head(15).reset_index()
    top["item"] = top.item_key.map(names)
    st.subheader("Top 15 items by sales value")
    st.altair_chart(alt.Chart(top).mark_bar(color=GREEN).encode(
        x=alt.X("sales_rm:Q", title="Sales (RM)"), y=alt.Y("item:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        tooltip=["item", alt.Tooltip("sales_rm:Q", format=",.0f")]).properties(height=400), width="stretch")

# ------------------------------------------------------------------ Sales forecast (daily store sales, LSTM)
elif page == "Sales forecast":
    import sales_forecast as sf

    st.title("Forecast the store's daily sales")
    st.caption("Pick the dates you want. The forecast uses the LSTM from Objective 1 (Experiment E3): it reads the last "
               "28 days of sales and the calendar of the coming days (public holidays, festivals, pay-day, school holidays, "
               "Ramadan, day of the week).")
    fc_runs = {"All data (Nov 2024 to Nov 2026)": "A_all", "After expansion (Sep 2025 to Nov 2026)": "B_after_expansion"}
    fc_label = st.radio("Train the LSTM on", list(fc_runs), horizontal=True,
                        help="The LSTM was the most accurate model when trained on all the data (WAPE 12.7%). "
                             "Trained only on the period after the expansion it was weaker (19.2%); SARIMAX was best there.")
    frun = fc_runs[fc_label]
    hist = sf.history(frun)
    first = (hist.date.max() + pd.Timedelta(days=1)).date()
    last_allowed = pd.Timestamp("2027-12-31").date()
    c1, c2 = st.columns(2)
    d_from = c1.date_input("From", value=first, min_value=first, max_value=last_allowed, format="DD/MM/YYYY")
    d_to = c2.date_input("To", value=first + pd.Timedelta(days=13), min_value=first, max_value=last_allowed, format="DD/MM/YYYY")
    if d_to < d_from:
        st.error("'To' must be on or after 'From'.")
        st.stop()

    with st.spinner("Loading the LSTM (the first time it is trained on all the data, about half a minute)..."):
        bundle = lstm_bundle(frun)

    # calendar of the chosen dates, editable for what-if questions
    cal = sf.calendar()
    sel = cal[(cal.date >= pd.Timestamp(d_from)) & (cal.date <= pd.Timestamp(d_to))].copy()
    edit = pd.DataFrame({"date": sel.date.dt.date, "Day": sel.date.dt.strftime("%a"),
                         "Public holiday": sel.holiday.astype(bool), "Week before a festival": sel.pre_festival.astype(bool),
                         "Festival": sel.festival_period.astype(bool), "Pay-day window": sel.payday_window.astype(bool),
                         "School holiday": sel.school_holiday.astype(bool), "Ramadan": sel.ramadan.astype(bool),
                         "Note": sel.note})
    with st.expander("Calendar for these dates (tick or untick to ask 'what if')"):
        edited = st.data_editor(edit, hide_index=True, width="stretch", disabled=["date", "Day", "Note"],
                                key=f"cal_{frun}_{d_from}_{d_to}")
    names_map = {"Public holiday": "holiday", "Week before a festival": "pre_festival", "Festival": "festival_period",
                 "Pay-day window": "payday_window", "School holiday": "school_holiday", "Ramadan": "ramadan"}
    flags = edited.rename(columns=names_map)[["date"] + list(names_map.values())].copy()
    flags["date"] = pd.to_datetime(flags.date)
    flags[list(names_map.values())] = flags[list(names_map.values())].astype(int)

    fc = sf.forecast(frun, bundle, pd.Timestamp(d_to), flags)
    win = fc[fc.date >= pd.Timestamp(d_from)]
    m = st.columns(4)
    m[0].metric("Total for the period", f"RM {win.forecast.sum():,.0f}")
    m[1].metric("Average day", f"RM {win.forecast.mean():,.0f}")
    top = win.loc[win.forecast.idxmax()]
    m[2].metric("Busiest day", f"{top.date:%a %d %b}", f"RM {top.forecast:,.0f}", delta_color="off")
    m[3].metric("Days ahead of the data", f"{(pd.Timestamp(d_to) - hist.date.max()).days}")

    recent = hist[hist.date >= hist.date.max() - pd.Timedelta(days=55)][["date", "y_raw"]].rename(columns={"y_raw": "sales"})
    base = alt.Chart(recent).mark_line(color="black").encode(
        x=alt.X("date:T", title=None), y=alt.Y("sales:Q", title="Sales per day (RM)"),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("sales:Q", format=",.0f", title="Actual RM")])
    bandc = alt.Chart(fc).mark_area(color=BLUE, opacity=0.15).encode(x="date:T", y="low80:Q", y2="high80:Q")
    line = alt.Chart(fc).mark_line(color=BLUE, strokeDash=[5, 3]).encode(x="date:T", y="forecast:Q")
    pts = alt.Chart(win).mark_point(color=BLUE, filled=True, size=45).encode(
        x="date:T", y="forecast:Q",
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("forecast:Q", format=",.0f", title="Forecast RM"),
                 alt.Tooltip("low80:Q", format=",.0f", title="Low"), alt.Tooltip("high80:Q", format=",.0f", title="High"), "note"])
    st.altair_chart(alt.layer(bandc, base, line, pts).properties(height=340), width="stretch")
    st.caption("Black = actual sales in the last 8 weeks of data. Blue = LSTM forecast (dots = your dates) with an 80% range "
               "taken from its back-test errors; the range widens for dates more than 28 days ahead, because those are "
               "forecast from earlier forecasts.")
    tbl = pd.DataFrame({"Date": win.date.dt.strftime("%a %d %b %Y"), "Forecast (RM)": win.forecast.round(0),
                        "Likely range (80%)": win.low80.round(0).astype(int).map("{:,}".format) + " to " + win.high80.round(0).astype(int).map("{:,}".format),
                        "Calendar": win.note})
    st.dataframe(tbl, hide_index=True, width="stretch")
    st.download_button("Download these forecasts (CSV)", win[["date", "forecast", "low80", "high80", "note"]].to_csv(index=False),
                       file_name=f"sales_forecast_{d_from}_{d_to}.csv", mime="text/csv")

    st.divider()
    st.header("How accurate are the models? (daily store sales)")
    st.caption("Back-test: each model forecast 28 days ahead from 4 starting points, covering 27 Jul to 15 Nov 2026. "
               "WAPE = total error as % of total sales (lower is better). DM p = Diebold-Mariano test against the seasonal "
               "naive benchmark (below 0.05 = really better).")
    rows = []
    for lab, r in [("All data", "A_all"), ("After expansion", "B_after_expansion")]:
        M1 = load_csv(O1 / r / "model_comparison.csv")
        if M1 is not None:
            rows.append(M1.assign(run=lab))
    if rows:
        A = pd.concat(rows)
        st.altair_chart(alt.Chart(A).mark_bar().encode(
            y=alt.Y("model:N", title=None, sort=["LSTM", "SARIMAX", "Prophet", "MSTL + ETS", "Seasonal naive"]),
            x=alt.X("WAPE:Q", title="WAPE (%)"), color=alt.Color("run:N", title="Trained on", scale=alt.Scale(domain=["All data", "After expansion"], range=[GREEN, GREY])),
            yOffset="run:N", tooltip=["run", "model", alt.Tooltip("WAPE:Q", format=".1f")]).properties(height=280), width="stretch")
        show = A[["run", "model", "WAPE", "MASE", "MAE", "RMSE", "bias_pct", "DM_p_value"]].rename(columns={
            "run": "Trained on", "model": "Model", "WAPE": "WAPE (%)", "MAE": "MAE (RM)", "RMSE": "RMSE (RM)",
            "bias_pct": "Bias (%)", "DM_p_value": "DM p"})
        show["DM p"] = show["DM p"].map(lambda v: "–" if pd.isna(v) else ("< 0.001" if v < 0.001 else f"{v:.3f}"))
        st.dataframe(show.round({"WAPE (%)": 1, "MASE": 2, "MAE (RM)": 0, "RMSE (RM)": 0, "Bias (%)": 1}), hide_index=True, width="stretch")
    P = load_csv(O1 / frun / "forecasts_backtest.csv", parse_dates=["date", "origin"])
    if P is not None:
        st.subheader("Last back-test window: every model against the actual sales")
        lastw = P[P.origin == P.origin.max()]
        st.altair_chart(alt.Chart(lastw).mark_line().encode(
            x=alt.X("date:T", title=None), y=alt.Y("forecast:Q", title="Sales (RM)"), color=alt.Color("model:N", title="Model"))
            + alt.Chart(lastw.drop_duplicates("date")).mark_line(color="black", strokeWidth=2.5).encode(x="date:T", y="actual:Q"),
            width="stretch")
        st.caption("Black = actual sales.")

# ------------------------------------------------------------------ Sales seasons
elif page == "Sales seasons":
    st.title("When are the busy and quiet seasons?")
    dec = need(load_csv(O1 / run / "decomposition.csv", parse_dates=["date"]), "Objective 1 results")
    seasons = load_csv(O1 / run / "seasons_detected.csv", parse_dates=["start", "end"])
    fw = load_csv(O1 / run / "festival_windows.csv")
    e2 = load_csv(O1 / run / "e2_mann_whitney.csv")
    dec["pct"] = (dec.ratio - 1) * 100
    base = alt.Chart(dec).mark_line(color=GREY, strokeWidth=1).encode(
        x=alt.X("date:T", title=None), y=alt.Y("pct:Q", title="Sales vs normal (%)"),
        tooltip=[alt.Tooltip("date:T"), alt.Tooltip("pct:Q", format="+.0f", title="% vs normal")])
    layers = [base]
    if seasons is not None and len(seasons):
        s2 = seasons.assign(end2=seasons.end + pd.Timedelta(days=1))
        layers.insert(0, alt.Chart(s2).mark_rect(opacity=0.3).encode(
            x="start:T", x2="end2:T", color=alt.Color("season:N", scale=alt.Scale(domain=["busy", "quiet"], range=[ORANGE, BLUE]), title="Season"),
            tooltip=["season", alt.Tooltip("start:T"), alt.Tooltip("end:T"), alt.Tooltip("effect_pct:Q", format="+.0f"), "festival"]))
    st.altair_chart(alt.layer(*layers).properties(height=320), width="stretch")
    st.caption("Daily sales after removing the trend and the weekly pattern (MSTL). Shaded = seasons found by PELT "
               "(at least 10% above or below normal for 3 or more days).")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Seasons found")
        if seasons is not None and len(seasons):
            t = seasons.assign(Start=seasons.start.dt.strftime("%d %b %Y"), End=seasons.end.dt.strftime("%d %b %Y"),
                               Effect=seasons.effect_pct.map(lambda v: f"{v:+.0f}%"))
            st.dataframe(t[["season", "Start", "End", "days", "Effect", "festival"]].rename(columns={"season": "Season", "days": "Days", "festival": "Festival"}),
                         hide_index=True, width="stretch")
        else:
            st.info("No season met the 10% / 3-day rule.")
    with c2:
        st.subheader("Weekly pattern")
        wd = dec.assign(dow=dec.date.dt.day_name().str[:3]).groupby("dow").weekly.mean()
        wd = ((wd / wd.mean() - 1) * 100).reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).reset_index()
        st.altair_chart(alt.Chart(wd).mark_bar().encode(
            x=alt.X("dow:N", sort=None, title=None), y=alt.Y("weekly:Q", title="% vs average day"),
            color=alt.condition("datum.weekly > 0", alt.value(ORANGE), alt.value(GREEN))).properties(height=250), width="stretch")
    if fw is not None and len(fw):
        st.subheader("Around each festival")
        st.dataframe(fw.rename(columns={"festival": "Festival", "week_before_pct": "Week before (%)", "festival_days_pct": "Festival days (%)",
                                        "week_after_pct": "Week after (%)"}).round(1), hide_index=True, width="stretch")
    if e2 is not None:
        st.subheader("Pay-day, school holidays and Ramadan (Mann-Whitney U test)")
        st.dataframe(e2.rename(columns={"test": "Period", "median_effect_pct": "Effect (%)", "p_value": "p-value",
                                        "significant_5pct": "Significant"}).round(3)[["Period", "days", "Effect (%)", "p-value", "Significant"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ Weekly order
elif page == "Weekly order":
    F = need(load_csv(O2 / run / "forecast_next_4_weeks.csv", parse_dates=["week"], dtype={"item_key": str}), "Forecasts")
    nxt = F[F.h == 1].copy()
    st.title(f"Week starting Monday {nxt.week.iloc[0]:%d %B %Y}")
    w = load_csv(PROC / f"weekly_items_{run}.csv.gz", parse_dates=["week"], dtype={"item_key": str})
    val = w.groupby("item_key").sales_rm.sum()
    nxt["sales_value"] = nxt.item_key.map(val).fillna(0)
    nxt["change_pct"] = np.where(nxt.avg_last_8w > 0, (nxt.forecast / nxt.avg_last_8w - 1) * 100, np.nan)
    slow = nxt.avg_last_8w.fillna(0) < 2
    nxt["action"] = np.select([slow, nxt.change_pct >= 15, nxt.change_pct <= -15],
                              ["slow mover", "order more", "order less"], "as usual")
    c = st.columns(4)
    c[0].metric("Items forecast", f"{len(nxt):,}")
    c[1].metric("Order more", f"{(nxt.action == 'order more').sum():,}")
    c[2].metric("Order less", f"{(nxt.action == 'order less').sum():,}")
    c[3].metric("Slow movers (under 2 a week)", f"{(nxt.action == 'slow mover').sum():,}")
    q = st.text_input("Search an item")
    n = st.slider("Show the top items by sales value", 10, 300, 40, 10)
    t = nxt.sort_values("sales_value", ascending=False)
    if q:
        t = t[t.item_name.str.contains(q, case=False, na=False)]
    t = t.head(n)
    show = pd.DataFrame({"Item": t.item_name, "Unit": t.unit, "Last week": t.last_week_units.round(1),
                         "Average (8 weeks)": t.avg_last_8w.round(1), "Forecast": t.forecast.round(1),
                         "Likely range (80%)": np.floor(t.low80).astype(int).astype(str) + " to " + np.ceil(t.high80).astype(int).astype(str),
                         "Change vs average": t.change_pct.map(lambda v: "" if pd.isna(v) else f"{v:+.0f}%"),
                         "Suggested action": t.action})
    st.dataframe(show, hide_index=True, width="stretch", height=560)
    st.caption("Forecast from the best model in the back-test. The range comes from the model's errors in the last 16 weeks. "
               "'Order more / less' = forecast at least 15% above / below the 8-week average; items selling under 2 a week are "
               "marked slow movers, because for them the forecast is the typical week, which is often zero.")

# ------------------------------------------------------------------ Item forecast
elif page == "Item forecast":
    import sales_forecast as sf
    F = need(load_csv(O2 / run / "forecast_next_4_weeks.csv", parse_dates=["week"], dtype={"item_key": str}), "Forecasts")
    w = load_csv(PROC / f"weekly_items_{run}.csv.gz", parse_dates=["week"], dtype={"item_key": str})
    val = w.groupby("item_key").sales_rm.sum().sort_values(ascending=False)
    opts = [k for k in val.index if k in set(F.item_key)]
    st.title("How much will I sell?")
    first_wk, last_ml = F.week.min(), F.week.max()
    c0, c1 = st.columns([2, 1])
    key = c0.selectbox("Item", opts, format_func=lambda k: f"{names.get(k, k)}  ({k})")
    pick = c1.date_input("Week (pick any day in it)", value=first_wk.date(), min_value=first_wk.date(),
                         max_value=pd.Timestamp("2027-12-31").date(), format="DD/MM/YYYY")
    wk = pd.Timestamp(pick) - pd.Timedelta(days=pd.Timestamp(pick).dayofweek)   # Monday of that week
    wk_end = wk + pd.Timedelta(days=6)
    unit = items.set_index("item_key").unit.get(key, "units")
    h = w[w.item_key == key][["week", "units"]].assign(kind="actual")
    f = F[F.item_key == key]
    summ = json.loads((O2 / "summary.json").read_text()) if (O2 / "summary.json").exists() else {}
    best = summ.get(run, {}).get("best_model", "LightGBM")
    weeks_ahead = (wk - first_wk).days // 7 + 1
    if wk <= last_ml:
        r = f[f.week == wk].iloc[0]
        fc, lo, hi = float(r.forecast), float(r.low80), float(r.high80)
        method = (f"Forecast by the item model ({best}), {weeks_ahead} week{'s' if weeks_ahead > 1 else ''} after the "
                  f"last week of data. This is the tested forecast (Objective 2).")
        rough = False
    else:
        with st.spinner("Forecasting store sales for that week..."):
            store = sf.forecast("A_all", lstm_bundle("A_all"), wk_end)
        store_wk = float(store[(store.date >= wk) & (store.date <= wk_end)].forecast.sum())
        d = load_csv(PROC / f"daily_store_{run}.csv", parse_dates=["date"])
        store_ref = float(d[d.date > d.date.max() - pd.Timedelta(days=56)].sales_rm.sum())
        item_ref = float(h[h.week > h.week.max() - pd.Timedelta(weeks=8)].units.sum())
        fc = item_ref / store_ref * store_wk if store_ref > 0 else 0.0
        # range: the item's own spread of weekly sales over the last 26 weeks, scaled to that week's store sales
        recent = h[h.week > h.week.max() - pd.Timedelta(weeks=26)].units
        scale = store_wk / (store_ref / 8) if store_ref > 0 else 1.0
        lo, hi = float(recent.quantile(0.10)) * scale, float(recent.quantile(0.90)) * scale
        method = (f"Rough estimate, {weeks_ahead} weeks after the last week of data: the store's sales for that week "
                  f"forecast by the LSTM (RM {store_wk:,.0f}), times this item's share of store sales in the last 8 weeks. "
                  "The range is the spread of this item's weekly sales over the last 26 weeks, scaled the same way. The item models "
                  "only forecast up to 4 weeks ahead, so this estimate has not been tested; treat it as a guide.")
        rough = True
    lo, hi = min(lo, fc), max(hi, fc)
    fmt = (lambda v: f"{v:,.1f}") if fc < 10 else (lambda v: f"{v:,.0f}")
    st.subheader(f"{names.get(key, key)}  ·  week of {wk:%a %d %b} to {wk_end:%a %d %b %Y}")
    m = st.columns(4)
    m[0].metric("Expected to sell" + (" (rough)" if rough else ""), f"{fmt(fc)} {unit}")
    m[1].metric("Likely range (80%)", f"{np.floor(lo):,.0f} to {np.ceil(hi):,.0f}")
    avg8 = h[h.week > h.week.max() - pd.Timedelta(weeks=8)].units.mean() if len(h) else np.nan
    m[2].metric("Average week (last 8 weeks)", "-" if pd.isna(avg8) else f"{avg8:,.1f}")
    ly = h[h.week == wk - pd.Timedelta(weeks=52)]
    m[3].metric("Same week last year", f"{ly.units.iloc[0]:,.1f}" if len(ly) else "no data")
    if not rough:
        st.info(method)
    st.caption(f"Sales data up to {h.week.max() + pd.Timedelta(days=6):%d %b %Y}.")

    st.divider()
    st.subheader("Sales history and the next 4 weeks")
    bt = load_csv(O2 / run / "forecasts_backtest.csv.gz", parse_dates=["week"], dtype={"item_key": str})
    b = bt[(bt.item_key == key) & (bt.model == best) & (bt.h == 1)][["week", "forecast"]] if bt is not None else pd.DataFrame()
    line = alt.Chart(h).mark_line(color="black").encode(x=alt.X("week:T", title=None), y=alt.Y("units:Q", title=f"Weekly sales ({unit})"))
    band = alt.Chart(f).mark_area(color=BLUE, opacity=0.2).encode(x="week:T", y="low80:Q", y2="high80:Q")
    fl = alt.Chart(f).mark_line(color=BLUE, strokeDash=[5, 3], point=True).encode(x="week:T", y="forecast:Q")
    layers = [band, line, fl]
    if not rough:
        layers.append(alt.Chart(pd.DataFrame({"week": [wk], "v": [fc]})).mark_point(
            color=BLUE, size=160, shape="diamond", filled=True).encode(x="week:T", y="v:Q"))
    if len(b):
        layers.append(alt.Chart(b).mark_line(color=ORANGE, opacity=0.8).encode(x="week:T", y="forecast:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=330), width="stretch")
    st.caption(f"Black = actual sales. Orange = {best} one-week-ahead forecasts in the back-test. Blue = next 4 weeks with the 80% range. Diamond = the week you picked.")
    sh = load_csv(O2 / run / "shap_next_week.csv.gz", dtype={"item_key": str})
    if sh is not None and key in set(sh.item_key):
        r = sh[sh.item_key == key].iloc[0].drop([c for c in ["item_key", "model"] if c in sh.columns])
        basev = float(r.pop("base"))
        lvl = float(r.pop("level")) if "level" in r.index else 1.0
        r = r.astype(float) * lvl
        r = r[r.abs() > 1e-6].sort_values(key=np.abs, ascending=False).head(8)
        st.subheader("Why next week's forecast? (SHAP)")
        st.caption(f"The model starts from a typical value of {basev * lvl:,.1f} {unit} for this item; each bar shows how many "
                   f"{unit} a factor adds (blue) or removes (orange).")
        df = pd.DataFrame({"factor": [FEATURE_NAMES.get(k, k) for k in r.index], "effect": r.values})
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("effect:Q", title=f"Effect ({unit})"), y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.condition("datum.effect > 0", alt.value(BLUE), alt.value(ORANGE))).properties(height=260), width="stretch")

# ------------------------------------------------------------------ Model accuracy
else:
    st.title("How accurate are the models?")
    t1, t2 = st.tabs(["Objective 2: item forecasts", "Objective 1: daily store sales"])
    with t1:
        M = need(load_csv(O2 / run / "model_comparison.csv"), "Objective 2 results")
        st.dataframe(M[["model", "WAPE", "MASE", "MAE", "RMSE", "bias_pct"]].rename(columns={"model": "Model", "WAPE": "WAPE (%)", "bias_pct": "Bias (%)"}).round(3),
                     hide_index=True, width="stretch")
        st.caption("Last 16 weeks, every item, 1 to 4 weeks ahead. WAPE = total error as % of total sales; MASE < 1 beats the naive forecast.")
        bh = load_csv(O2 / run / "by_horizon.csv")
        st.altair_chart(alt.Chart(bh).mark_line(point=True).encode(
            x=alt.X("h:O", title="Weeks ahead"), y=alt.Y("WAPE:Q", title="WAPE (%)"), color=alt.Color("model:N", title="Model")).properties(height=300), width="stretch")
        bc = load_csv(O2 / run / "by_demand_class.csv")
        st.subheader("By demand type")
        st.dataframe(bc.pivot(index="demand_class", columns="model", values="MASE").round(3), width="stretch")
        e6 = load_csv(O2 / run / "e6_season_features.csv")
        if e6 is not None:
            st.subheader("E7: do the festival features help?")
            st.dataframe(e6.round(3), hide_index=True, width="stretch")
    with t2:
        M1 = load_csv(O1 / run / "model_comparison.csv")
        if M1 is not None:
            st.dataframe(M1.round(3), hide_index=True, width="stretch")
            st.caption("Daily store sales, 4 windows of 28 days. DM = Diebold-Mariano test against seasonal naive.")
        P = load_csv(O1 / run / "forecasts_backtest.csv", parse_dates=["date", "origin"])
        if P is not None:
            last = P[P.origin == P.origin.max()]
            st.altair_chart(alt.Chart(last).mark_line().encode(
                x=alt.X("date:T", title=None), y=alt.Y("forecast:Q", title="Sales (RM)"), color=alt.Color("model:N", title="Model")).properties(height=300)
                + alt.Chart(last.drop_duplicates("date")).mark_line(color="black", strokeWidth=2).encode(x="date:T", y="actual:Q"), width="stretch")

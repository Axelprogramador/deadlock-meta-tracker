"""Deadlock hero stats dashboard."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "hero_daily.parquet"
RANK_ORDER = ["low", "mid", "high", "ascendant", "eternus"]
RANK_LABELS = {
    "low": "Initiate-Sentinel",
    "mid": "Mystic-Emissary",
    "high": "Oracle-Phantom",
    "ascendant": "Ascendant",
    "eternus": "Eternus",
}
RESET_DATE = pd.Timestamp("2026-11-05")  # season reset detected in the rank-share data ||Para detectar resets de rango

st.set_page_config(page_title="Deadlock hero stats", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_FILE)


def add_stats(df: pd.DataFrame, z: float = 1.96) -> pd.DataFrame:
    """Win rate from summed wins/matches, plus a normal-approximation margin of error."""
    df = df.copy()
    df["win_rate"] = df["wins"] / df["matches"]
    df["moe"] = z * np.sqrt(df["win_rate"] * (1 - df["win_rate"]) / df["matches"])
    return df


data = load_data()
min_day, max_day = data["date"].min().date(), data["date"].max().date()

# ---- Sidebar filters || Filtros ----
st.sidebar.header("Filters")
groups = st.sidebar.multiselect(
    "Rank groups",
    RANK_ORDER,
    default=RANK_ORDER,
    format_func=lambda g: f"{g} ({RANK_LABELS[g]})",
)
date_range = st.sidebar.date_input(
    "Date range", value=(min_day, max_day), min_value=min_day, max_value=max_day
)
min_matches = st.sidebar.number_input("Minimum matches", 0, 1_000_000, 300, step=100)

if not groups:
    st.warning("Select at least one rank group.")
    st.stop()
if len(date_range) != 2:
    st.info("Pick an end date.")
    st.stop()

start, end = (pd.Timestamp(d) for d in date_range)
filtered = data[data["rank_group"].isin(groups) & data["date"].between(start, end)]

st.title("Deadlock hero stats")
st.caption("Ranked matches. Source: community Deadlock API (not affiliated with Valve).")
if start < RESET_DATE < end:
    st.info(
        "This range crosses the season reset (Nov 5-6). Rank groups hold a different "
        "share of players before and after it, so compare with care."
    )

tab_tier, tab_hero, tab_ranks = st.tabs(["Tier list", "Hero history", "Rank comparison"])

# ---- Tab 1: all heroes for the selected ranks and dates || Pestaña 1: todos los heroes para los rangos y fechas seleccionados ----
with tab_tier:
    tier = add_stats(filtered.groupby("hero", as_index=False)[["wins", "matches"]].sum())
    tier["pick_share"] = tier["matches"] / tier["matches"].sum() * 100
    tier = tier[tier["matches"] >= min_matches].sort_values("win_rate", ascending=False)

    st.dataframe(
        pd.DataFrame(
            {
                "Hero": tier["hero"],
                "Win rate (%)": (tier["win_rate"] * 100).round(2),
                "± (pts)": (tier["moe"] * 100).round(2),
                "Matches": tier["matches"],
                "Pick share (%)": tier["pick_share"].round(2),
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption("± is the 95% margin of error from sample size only. Pick share = share of all picks in the filter.")

# ---- Tab 2: one hero by rank group || Pestaña 2: 1 heroe, agrupado por rango ----
with tab_hero:
    col1, col2 = st.columns(2)
    hero = col1.selectbox("Hero", sorted(data["hero"].unique()))
    window = col2.radio("Window", [1, 7, 14], index=1, horizontal=True, format_func=lambda d: f"{d} day(s)")

    h = filtered[filtered["hero"] == hero].copy()
    origin = data["date"].min()
    h["window_start"] = origin + pd.to_timedelta((h["date"] - origin).dt.days // window * window, unit="D")

    w = add_stats(h.groupby(["rank_group", "window_start"], as_index=False)[["wins", "matches"]].sum())
    w = w[w["matches"] >= min_matches]

    if w.empty:
        st.info("No window reaches the minimum number of matches. Lower the minimum or widen the range.")
    else:
        w["win_rate_pct"] = w["win_rate"] * 100
        w["low"] = (w["win_rate"] - w["moe"]) * 100
        w["high"] = (w["win_rate"] + w["moe"]) * 100

        base = alt.Chart(w).encode(
            x=alt.X("window_start:T", title="Window start"),
            color=alt.Color("rank_group:N", sort=RANK_ORDER, title="Rank group"),
        )
        y_scale = alt.Scale(zero=False)
        band = base.mark_area(opacity=0.15).encode(
            y=alt.Y("low:Q", title="Win rate (%)", scale=y_scale), y2="high:Q"
        )
        line = base.mark_line(point=True).encode(
            y=alt.Y("win_rate_pct:Q", title="Win rate (%)", scale=y_scale),
            tooltip=["rank_group", "window_start", "matches", alt.Tooltip("win_rate_pct:Q", format=".2f")],
        )
        reset = (
            alt.Chart(pd.DataFrame({"date": [RESET_DATE]}))
            .mark_rule(color="red", strokeDash=[4, 4])
            .encode(x="date:T")
        )
        st.altair_chart(band + line + reset, use_container_width=True)
        st.caption("Shaded band = 95% margin of error. Red line = season reset.")

# ---- Tab 3: win rate of each hero in each rank group || Pestaña 3: winrate de cada heroe en cada rango----
with tab_ranks:
    by_group = add_stats(filtered.groupby(["hero", "rank_group"], as_index=False)[["wins", "matches"]].sum())
    by_group = by_group[by_group["matches"] >= min_matches]

    table = by_group.pivot(index="hero", columns="rank_group", values="win_rate").mul(100).round(2)
    table = table.reindex(columns=[g for g in RANK_ORDER if g in table.columns])

    if len(groups) >= 2:
        c1, c2 = st.columns(2)
        g_from = c1.selectbox("Compare from", groups, index=0)
        g_to = c2.selectbox("to", groups, index=len(groups) - 1)
        if g_from in table and g_to in table:
            table[f"{g_to} - {g_from} (pts)"] = (table[g_to] - table[g_from]).round(2)
            table = table.sort_values(f"{g_to} - {g_from} (pts)", ascending=False)

    st.dataframe(table, use_container_width=True)
    st.caption("Win rate (%) per rank group. Empty cells: fewer matches than the minimum.")
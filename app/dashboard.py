"""Deadlock hero stats dashboard."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "processed" / "hero_daily.parquet"
HEROES_FILE = DATA_FILE.with_name("heroes.parquet")
RANK_ORDER = ["low", "mid", "high", "ascendant", "eternus"]
RANK_LABELS = {
    "low": "Initiate-Sentinel",
    "mid": "Mystic-Emissary",
    "high": "Oracle-Phantom",
    "ascendant": "Ascendant",
    "eternus": "Eternus",
}
RESET_DATE = pd.Timestamp("2026-11-05")  # season reset detected in the rank-share data || Reset de rango en esta fecha
RANK_COLORS = {
    "low": "#719C47",        # Sentinel
    "mid": "#B47FEB",        # Emissary
    "high": "#955138",       # Oracle
    "ascendant": "#C39751",
    "eternus": "#5CE9A9",
}
RANK_EMOJI = { 
    "low": "🟩", 
    "mid": "🟪", 
    "high": "🟫", 
    "ascendant": "🟧", 
    "eternus": "🟦"
    }


st.set_page_config(page_title="Deadlock hero stats", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_FILE)

@st.cache_data
def load_heroes() -> pd.Series:
    # Hero name -> portrait URL || Nombre del héroe -> URL del retrato
    return pd.read_parquet(HEROES_FILE).set_index("hero")["icon_url"]

def add_stats(df: pd.DataFrame, z: float = 1.96) -> pd.DataFrame:
    """Win rate from summed wins/matches, plus a normal-approximation margin of error."""
    df = df.copy()
    df["win_rate"] = df["wins"] / df["matches"]
    df["moe"] = z * np.sqrt(df["win_rate"] * (1 - df["win_rate"]) / df["matches"])
    return df


data = load_data()
icons = load_heroes()
min_day, max_day = data["date"].min().date(), data["date"].max().date()

# ---- Sidebar filters || Filtros ----
st.sidebar.header("Filters")

# Dropdown with one checkbox per rank group || Desplegable con una casilla por grupo de rango
groups = []
with st.sidebar.expander("Rank groups", expanded=True):
    for g in RANK_ORDER:
        if st.checkbox(f"{RANK_EMOJI[g]} {RANK_LABELS[g]}", value=True, key=f"rank_{g}"):
            groups.append(g)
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
st.caption(
    f"Ranked matches, {min_day} to {max_day} (UTC). "
    "Source: community Deadlock API (not affiliated with Valve)."
)
# Warn visitors when the data is old || Avisa a los visitantes cuando los datos son viejos
days_old = (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - data["date"].max()).days
if days_old > 3:
    st.warning(f"The latest data is {days_old} days old. || Los últimos datos tienen {days_old} días.")

if start < RESET_DATE < end:
    st.info(
        "This range crosses the season reset (Nov 5-6). Rank groups hold a different "
        "share of players before and after it, so compare with care."
    )

tab_tier, tab_hero, tab_ranks, tab_notes = st.tabs(
    ["Tier list", "Hero history", "Rank comparison", "Notes"]
)

# ---- Tab 1: all heroes for the selected ranks and dates || Pestaña 1: todos los heroes para los rangos y fechas seleccionados ----
with tab_tier:
    tier = add_stats(filtered.groupby("hero", as_index=False)[["wins", "matches"]].sum())
    tier["pick_share"] = tier["matches"] / tier["matches"].sum() * 100
    tier = tier[tier["matches"] >= min_matches].sort_values("win_rate", ascending=False)

    # color scale centered on 50% (the 45-55 range is my choice) || Escala de color centrada en 50 % (el rango 45-55 es una elección mía)
    tier_table = pd.DataFrame(
        {
            "Icon": tier["hero"].map(icons),
            "Hero": tier["hero"],
            "Win rate (%)": tier["win_rate"] * 100,
            "Matches": tier["matches"],
            "Pick share (%)": tier["pick_share"],
        }
    )
    styled = tier_table.style.background_gradient(
        cmap="RdYlGn", subset=["Win rate (%)"], vmin=45, vmax=55
    ).format(
        {"Win rate (%)": "{:.2f}", "Matches": "{:,.0f}", "Pick share (%)": "{:.2f}"}
    )
    st.dataframe(
        styled,
        hide_index=True,
        use_container_width=True,
        row_height=48,
        column_config={"Icon": st.column_config.ImageColumn("", width="small")},
    )

# ---- Tab 2: one hero by rank group || Pestaña 2: 1 heroe, agrupado por rango ----
with tab_hero:
    col_icon, col1, col2 = st.columns([0.6, 6, 4], gap="small", vertical_alignment="bottom")
    hero = col1.selectbox("Hero", sorted(data["hero"].unique()))
    window = col2.radio("Window", [1, 7, 14], index=1, horizontal=True, format_func=lambda d: f"{d} day(s)")

    if pd.notna(icons.get(hero)):
        col_icon.image(icons[hero], width=72)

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

        # Number each run of consecutive windows, so the line breaks where windows were dropped || Numera cada tramo de ventanas consecutivas, para que la línea se corte donde se descartaron ventanas
        w = w.sort_values(["rank_group", "window_start"])
        new_run = w.groupby("rank_group")["window_start"].diff().ne(pd.Timedelta(days=window))
        w["run"] = new_run.cumsum()

        base = alt.Chart(w).encode(
            x=alt.X("window_start:T", title="Window start"),
            color=alt.Color(
                "rank_group:N",
                sort=RANK_ORDER,
                title="Rank group",
                scale=alt.Scale(domain=RANK_ORDER, range=[RANK_COLORS[g] for g in RANK_ORDER]),
            ),
        )
        y_scale = alt.Scale(zero=False)
        # Vertical error bars instead of a band: a band would join windows that have no data || Barras de error verticales en vez de una banda: la banda uniría ventanas sin datos
        band = base.mark_rule(opacity=0.5).encode(
            y=alt.Y("low:Q", title="Win rate (%)", scale=y_scale), y2="high:Q"
        )
        line = base.mark_line(point=True).encode(
            y=alt.Y("win_rate_pct:Q", title="Win rate (%)", scale=y_scale),
            detail="run:N",
            tooltip=["rank_group", "window_start", "matches", alt.Tooltip("win_rate_pct:Q", format=".2f")],
        )
        reset = (
            alt.Chart(pd.DataFrame({"date": [RESET_DATE]}))
            .mark_rule(color="red", strokeDash=[4, 4])
            .encode(x="date:T")
        )
        chart = band + line
        if start <= RESET_DATE <= end:
            chart = chart + reset
        st.altair_chart(chart, use_container_width=True)
        st.caption("Vertical bars = 95% margin of error. Red line = season reset.")
        # Tell which selected groups have no window above the minimum || Indica qué grupos seleccionados no tienen ninguna ventana por encima del mínimo
        hidden = [g for g in groups if g not in set(w["rank_group"])]
        if hidden:
            st.caption(
                f"Not enough matches to show: {', '.join(hidden)}. "
                "Lower the minimum, widen the date range or use a longer window. "
                "|| No hay partidas suficientes para mostrar: "
                f"{', '.join(hidden)}. Baja el mínimo, amplía el rango de fechas o usa una ventana más larga."
            )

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


with tab_notes:
    st.markdown(Path(__file__).with_name("notes.md").read_text(encoding="utf-8"))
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
PROVISIONAL_DAYS = 14  # must equal to REFETCH_DAYS in update_daily.py || matener igual que REFETCH_DAYS en update_daily.py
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
    "eternus": "🟦",
}

# Every text the visitor sees lives here, one entry per language || Todos los textos que ve el visitante viven aquí, una entrada por idioma
TEXT = {
    "en": {
        "filters": "Filters",
        "rank_groups": "Rank groups",
        "date_range": "Date range",
        "min_matches": "Minimum matches",
        "pick_group": "Select at least one rank group.",
        "pick_end": "Pick an end date.",
        "title": "Deadlock hero stats",
        "caption": "Ranked matches, {start} to {end} (UTC). Source: community Deadlock API (not affiliated with Valve).",
        "old_data": "The latest data is {days} days old.",
        "reset_notice": (
            "This range crosses the season reset (Nov 5-6). Rank groups hold a different "
            "share of players before and after it, so compare with care."
        ),
        "tab_tier": "Tier list",
        "tab_hero": "Hero history",
        "tab_ranks": "Rank comparison",
        "tab_notes": "Notes",
        "col_hero": "Hero",
        "col_win_rate": "Win rate (%)",
        "col_matches": "Matches",
        "col_pick": "Pick share (%)",
        "window": "Window",
        "days": "{n} day(s)",
        "no_window": "No window reaches the minimum number of matches. Lower the minimum or widen the range.",
        "window_start": "Window start",
        "win_rate_axis": "Win rate (%)",
        "rank_group": "Rank group",
        "chart_caption": "Vertical bars = 95% margin of error. Red line = season reset.",
        "not_enough": (
            "Not enough matches to show: {groups}. "
            "Lower the minimum, widen the date range or use a longer window."
        ),
        "compare_from": "Compare from",
        "compare_to": "to",
        "provisional": "The last {days} days (since {since}) are provisional: the API keeps adding matches afterwards, especially from lower ranks.",
    },
    "es": {
        "filters": "Filtros",
        "rank_groups": "Grupos de rango",
        "date_range": "Rango de fechas",
        "min_matches": "Mínimo de partidas",
        "pick_group": "Selecciona al menos un grupo de rango.",
        "pick_end": "Elige una fecha final.",
        "title": "Estadísticas de héroes de Deadlock",
        "caption": "Partidas clasificatorias, del {start} al {end} (UTC). Fuente: API comunitaria Deadlock API (no afiliada con Valve).",
        "old_data": "Los últimos datos tienen {days} días.",
        "reset_notice": (
            "Este rango cruza el reset de temporada (5-6 de noviembre). Los grupos de rango "
            "tienen una proporción distinta de jugadores antes y después, así que compara con cuidado."
        ),
        "tab_tier": "Tier list",
        "tab_hero": "Historial del héroe",
        "tab_ranks": "Comparación por rango",
        "tab_notes": "Notas",
        "col_hero": "Héroe",
        "col_win_rate": "Win rate (%)",
        "col_matches": "Partidas",
        "col_pick": "Cuota de elección (%)",
        "window": "Ventana",
        "days": "{n} día(s)",
        "no_window": "Ninguna ventana llega al mínimo de partidas. Baja el mínimo o amplía el rango.",
        "window_start": "Inicio de ventana",
        "win_rate_axis": "Win rate (%)",
        "rank_group": "Grupo de rango",
        "chart_caption": "Barras verticales = margen de error del 95 %. Línea roja = reset de temporada.",
        "not_enough": (
            "No hay partidas suficientes para mostrar: {groups}. "
            "Baja el mínimo, amplía el rango de fechas o usa una ventana más larga."
        ),
        "compare_from": "Comparar desde",
        "compare_to": "hasta",
        "provisional": "Los últimos {days} días (desde el {since}) son provisionales: la API sigue añadiendo partidas después, sobre todo de rangos bajos.",
    },
}

st.set_page_config(page_title="Deadlock hero stats", layout="wide")

# Language selector, first thing in the sidebar. Its label is fixed so it never resets || Selector de idioma, lo primero de la barra lateral. Su etiqueta es fija para que nunca se reinicie
lang = st.sidebar.radio(
    "Language / Idioma",
    ["en", "es"],
    format_func=lambda c: {"en": "English", "es": "Español"}[c],
    horizontal=True,
    key="lang",
)


def t(key: str, **kwargs) -> str:
    """Text in the selected language || Texto en el idioma elegido."""
    return TEXT[lang][key].format(**kwargs)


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
st.sidebar.header(t("filters"))

# Dropdown with one checkbox per rank group || Desplegable con una casilla por grupo de rango
groups = []
with st.sidebar.expander(t("rank_groups"), expanded=True):
    for g in RANK_ORDER:
        if st.checkbox(f"{RANK_EMOJI[g]} {RANK_LABELS[g]}", value=True, key=f"rank_{g}"):
            groups.append(g)
date_range = st.sidebar.date_input(
    t("date_range"), value=(min_day, max_day), min_value=min_day, max_value=max_day, key="date_range"
)
min_matches = st.sidebar.number_input(t("min_matches"), 0, 1_000_000, 300, step=100, key="min_matches")

if not groups:
    st.warning(t("pick_group"))
    st.stop()
if len(date_range) != 2:
    st.info(t("pick_end"))
    st.stop()

start, end = (pd.Timestamp(d) for d in date_range)
filtered = data[data["rank_group"].isin(groups) & data["date"].between(start, end)]

st.title(t("title"))
st.caption(t("caption", start=min_day, end=max_day))
# Warn visitors when the data is old || Avisa a los visitantes cuando los datos son viejos
days_old = (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - data["date"].max()).days
if days_old > 3:
    st.warning(t("old_data", days=days_old))

if start < RESET_DATE < end:
    st.info(t("reset_notice"))
    
# Last days are still being completed by the API || La API aún está completando los últimos días
provisional_start = pd.Timestamp(max_day) - pd.Timedelta(days=PROVISIONAL_DAYS - 1)
if end >= provisional_start:
    st.caption(t("provisional", days=PROVISIONAL_DAYS, since=provisional_start.date()))

tab_tier, tab_hero, tab_ranks, tab_notes = st.tabs(
    [t("tab_tier"), t("tab_hero"), t("tab_ranks"), t("tab_notes")]
)

# ---- Tab 1: all heroes for the selected ranks and dates || Pestaña 1: todos los heroes para los rangos y fechas seleccionados ----
with tab_tier:
    tier = add_stats(filtered.groupby("hero", as_index=False)[["wins", "matches"]].sum())
    tier["pick_share"] = tier["matches"] / tier["matches"].sum() * 100
    tier = tier[tier["matches"] >= min_matches].sort_values("win_rate", ascending=False)

    c_win, c_matches, c_pick = t("col_win_rate"), t("col_matches"), t("col_pick")

    tier_table = pd.DataFrame(
        {
            "Icon": tier["hero"].map(icons),
            t("col_hero"): tier["hero"],
            c_win: tier["win_rate"] * 100,
            c_matches: tier["matches"],
            c_pick: tier["pick_share"],
        }
    )
    styled = tier_table.style.background_gradient(
        cmap="RdYlGn", subset=[c_win], vmin=45, vmax=55
    ).format(
        {c_win: "{:.2f}", c_matches: "{:,.0f}", c_pick: "{:.2f}"}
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
    hero = col1.selectbox(t("col_hero"), sorted(data["hero"].unique()), key="hero")
    window = col2.radio(
        t("window"), [1, 7, 14], index=1, horizontal=True,
        format_func=lambda d: t("days", n=d), key="window",
    )

    if pd.notna(icons.get(hero)):
        col_icon.image(icons[hero], width=72)

    h = filtered[filtered["hero"] == hero].copy()
    origin = data["date"].min()
    h["window_start"] = origin + pd.to_timedelta((h["date"] - origin).dt.days // window * window, unit="D")

    w = add_stats(h.groupby(["rank_group", "window_start"], as_index=False)[["wins", "matches"]].sum())
    w = w[w["matches"] >= min_matches]

    if w.empty:
        st.info(t("no_window"))
    else:
        w["win_rate_pct"] = w["win_rate"] * 100
        w["low"] = (w["win_rate"] - w["moe"]) * 100
        w["high"] = (w["win_rate"] + w["moe"]) * 100

        w = w.sort_values(["rank_group", "window_start"])
        new_run = w.groupby("rank_group")["window_start"].diff().ne(pd.Timedelta(days=window))
        w["run"] = new_run.cumsum()

        rank_scale = alt.Scale(domain=RANK_ORDER, range=[RANK_COLORS[g] for g in RANK_ORDER])
        base = alt.Chart(w).encode(
            x=alt.X("window_start:T", title=t("window_start")),
            color=alt.Color("rank_group:N", sort=RANK_ORDER, title=t("rank_group"), scale=rank_scale),
        )
        y_scale = alt.Scale(zero=False)
        # The bars get no legend of their own, so their faded symbol does not cover the line one || Las barras no tienen leyenda propia, para que su símbolo apagado no tape el de la línea
        band = base.mark_rule(opacity=0.5).encode(
            y=alt.Y("low:Q", title=t("win_rate_axis"), scale=y_scale),
            y2="high:Q",
            color=alt.Color("rank_group:N", sort=RANK_ORDER, scale=rank_scale, legend=None),
        )
        line = base.mark_line(point=True).encode(
            y=alt.Y("win_rate_pct:Q", title=t("win_rate_axis"), scale=y_scale),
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
        st.caption(t("chart_caption"))

        # Tell which selected groups have no window above the minimum || Indica que grupos seleccionados no tienen ventana por encima del mínimo
        hidden = [g for g in groups if g not in set(w["rank_group"])]
        if hidden:
            st.caption(t("not_enough", groups=", ".join(hidden)))

# ---- Tab 3: win rate of each hero in each rank group || Pestaña 3: winrate de cada heroe en cada rango----
with tab_ranks:
    by_group = add_stats(filtered.groupby(["hero", "rank_group"], as_index=False)[["wins", "matches"]].sum())
    by_group = by_group[by_group["matches"] >= min_matches]

    table = by_group.pivot(index="hero", columns="rank_group", values="win_rate").mul(100).round(2)
    table = table.reindex(columns=[g for g in RANK_ORDER if g in table.columns])
    table.index.name = t("col_hero")

    if len(groups) >= 2:
        c1, c2 = st.columns(2)
        g_from = c1.selectbox(t("compare_from"), groups, index=0, key="g_from")
        g_to = c2.selectbox(t("compare_to"), groups, index=len(groups) - 1, key="g_to")
        if g_from in table and g_to in table:
            table[f"{g_to} - {g_from} (pts)"] = (table[g_to] - table[g_from]).round(2)
            table = table.sort_values(f"{g_to} - {g_from} (pts)", ascending=False)

    st.dataframe(table, use_container_width=True)

# ---- Tab 4: notes, one file per language || Pestaña 4: notas, un arcivo por idioma ----
with tab_notes:
    notes_file = Path(__file__).with_name(f"notes.{lang}.md")
    if not notes_file.exists():
        notes_file = Path(__file__).with_name("notes.md")  
    st.markdown(notes_file.read_text(encoding="utf-8"))
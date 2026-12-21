"""Update the processed dataset with the latest days. || Actualiza el dataset procesado con los últimos días."""

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# Reuses the download logic of the historical script || Reutiliza la lógica de descarga del script histórico
from hero_stats import BASE_URL, PAUSE_BETWEEN_REQUESTS, RANK_GROUPS, fetch_chunk

ROOT_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DATA_FILE = PROCESSED_DIR / "hero_daily.parquet"
HEROES_FILE = PROCESSED_DIR / "heroes.parquet"

# Days fetched again each run, the API may still be completing the latest ones || Días que se vuelven a pedir cada vez, la API puede estar completando los últimos
REFETCH_DAYS = 14


def main() -> None:
    if not DATA_FILE.exists():
        raise SystemExit("hero_daily.parquet not found. Run src/process/build_dataset.py first.")
    old = pd.read_parquet(DATA_FILE)

    # Midnight UTC, the current day is never included because it is incomplete || Medianoche UTC, nunca se incluye el día actual porque está incompleto
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    last_day = old["date"].max().to_pydatetime().replace(tzinfo=timezone.utc)
    start = last_day - timedelta(days=REFETCH_DAYS - 1)
    if start >= today:
        print("Nothing to update.")
        return

    start_ts, end_ts = int(start.timestamp()), int(today.timestamp())
    frames = []
    for group, (min_badge, max_badge) in RANK_GROUPS.items():
        print(f"[{group}] {start:%Y-%m-%d} -> {today:%Y-%m-%d}")
        df = fetch_chunk(start_ts, end_ts - 1, min_badge, max_badge)
        if not df.empty:
            df = df[(df["bucket"] >= start_ts) & (df["bucket"] < end_ts)]
            frames.append(df.assign(rank_group=group))
        time.sleep(PAUSE_BETWEEN_REQUESTS)
    if not frames:
        raise SystemExit("The API returned no data.")

    new = pd.concat(frames, ignore_index=True)
    new["date"] = pd.to_datetime(new["bucket"], unit="s")

    # Hero catalog: names and portraits, so new heroes are picked up || Catálogo de héroes: nombres y retratos, para que entren los héroes nuevos
    heroes = requests.get(
        f"{BASE_URL}/v1/assets/heroes", params={"only_active": "true"}, timeout=30
    ).json()
    names = {h["id"]: h["name"] for h in heroes}
    icons = {h["id"]: (h.get("images") or {}).get("icon_image_small") for h in heroes}
    new["hero"] = new["hero_id"].map(names)
    assert new["hero"].notna().all(), "Some hero ids have no name in the catalog"
    pd.DataFrame(
        {"hero_id": list(names), "hero": list(names.values()), "icon_url": [icons[i] for i in names]}
    ).to_parquet(HEROES_FILE, index=False)

    new = new[["date", "rank_group", "hero_id", "hero", "wins", "matches"]]

    # Matches per day, before and after, to see if the API completed those days || Partidas por día, antes y después, para ver si la API completó esos días
    cutoff = pd.Timestamp(start.replace(tzinfo=None))
    before = old[old["date"] >= cutoff].groupby("date")["matches"].sum()
    after = new.groupby("date")["matches"].sum()
    print(pd.DataFrame({"before": before, "after": after}).to_string())

    out = pd.concat([old[old["date"] < cutoff], new], ignore_index=True)
    out = out.sort_values(["date", "rank_group", "hero_id"])
    assert not out.duplicated(["rank_group", "hero_id", "date"]).any(), "Duplicate rows found"
    out.to_parquet(DATA_FILE, index=False)
    print(f"{len(out)} rows, {out['date'].min().date()} to {out['date'].max().date()}")


if __name__ == "__main__":
    main()
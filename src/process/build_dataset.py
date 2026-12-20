"""Merge raw hero stats into one compact file for the dashboard // Une estadísticas en un único archivo compacto para dashboard."""

from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.deadlock-api.com"
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw" / "hero_stats_daily"
OUT_FILE = ROOT_DIR / "data" / "processed" / "hero_daily.parquet"


def main() -> None:
    # Find all raw files, one folder per rank group // Busca todos los archivos en bruto, una carpeta por grupo de rango
    files = sorted(RAW_DIR.glob("rank_group=*/*.parquet"))
    if not files:
        raise SystemExit(f"No raw files found in {RAW_DIR}. Run the ingestion script first.")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df["bucket"], unit="s")

    # Fail if duplicates // Falla si uplicados
    assert not df.duplicated(["rank_group", "hero_id", "bucket"]).any(), "Duplicate rows found"

    # winrates are tied to ID, not hero name || porcentaje de victorias estan vinculadas a id y no nombre
    heroes = requests.get(
        f"{BASE_URL}/v1/assets/heroes", params={"only_active": "true"}, timeout=30
    ).json()
    names = {h["id"]: h["name"] for h in heroes}
    
    # link to the portratis || enlace a los retratos
    icons = {h["id"]: (h.get("images") or {}).get("icon_image_small") for h in heroes}
    heroes_out = pd.DataFrame(
        {
            "hero_id": list(names),
            "hero": list(names.values()),
            "icon_url": [icons[i] for i in names],
        }
    )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    heroes_out.to_parquet(OUT_FILE.with_name("heroes.parquet"), index=False)
    df["hero"] = df["hero_id"].map(names)
    assert df["hero"].notna().all(), "Some hero ids have no name in the catalog"

    out = df[["date", "rank_group", "hero_id", "hero", "wins", "matches"]].sort_values(
        ["date", "rank_group", "hero_id"]
    )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_FILE, index=False)
    print(f"{len(out)} rows, {out['date'].min().date()} to {out['date'].max().date()} -> {OUT_FILE}")


if __name__ == "__main__":
    main()
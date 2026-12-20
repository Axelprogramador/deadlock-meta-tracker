"""historical Deadlock hero stats from the Deadlock API, grouped by day // Historial de datos sobre las estadisticas de los heroes, sacados de Deadlock API y agrupados por dia """

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://api.deadlock-api.com"
ENDPOINT = f"{BASE_URL}/v1/analytics/hero-stats"

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT_DIR / "data" / "raw" / "hero_stats_daily"

TOTAL_DAYS = 84          # 12 weeks
CHUNK_DAYS = 14
MATCH_MODE = "ranked"
PAUSE_BETWEEN_REQUESTS = 2  # seconds
MAX_RETRIES = 5

# Groups depending on rank
RANK_GROUPS = {
    "low": (0, 49),          # Initiate - Sentinel (tiers 1-4)
    "mid": (50, 79),         # Mystic - Emissary (tiers 5-7)
    "high": (80, 99),        # Oracle - Phantom (tiers 8-9)
    "ascendant": (100, 109), # Ascendant (tier 10)
    "eternus": (110, 116),   # Eternus (tier 11)
}


def fetch_chunk(min_ts: int, max_ts: int, min_badge: int, max_badge: int) -> pd.DataFrame:
    """Fetch one time chunk for one rank group, retrying on rate limits and server errors."""
    params = {
        "bucket": "start_time_day",
        "match_mode": MATCH_MODE,
        "min_unix_timestamp": min_ts,
        "max_unix_timestamp": max_ts,
        "min_average_badge": min_badge,
        "max_average_badge": max_badge,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(ENDPOINT, params=params, timeout=120)
        except requests.RequestException as exc:
            wait = 2 ** attempt
            print(f"  Network error ({exc}). Retry {attempt} in {wait}s")
            time.sleep(wait)
            continue

        if response.status_code == 429 or response.status_code >= 500:
            try:
                wait = float(response.headers.get("Retry-After", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            print(f"  Got {response.status_code}. Retry {attempt} in {wait}s")
            time.sleep(wait)
            continue

        response.raise_for_status()  # 400 and similar: our fault, retrying won't help
        print(f"  Bytes read: {response.headers.get('X-CH-Read-Compressed-Bytes')}")
        return pd.DataFrame(response.json())

    raise RuntimeError("Could not download the chunk after several retries")


def main() -> None:
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

    for group, (min_badge, max_badge) in RANK_GROUPS.items():
        group_dir = OUTPUT_DIR / f"rank_group={group}"
        group_dir.mkdir(parents=True, exist_ok=True)
        chunk_start = today - timedelta(days=TOTAL_DAYS)

        while chunk_start < today:
            chunk_end = min(chunk_start + timedelta(days=CHUNK_DAYS), today)
            out_file = group_dir / f"hero_stats_{chunk_start:%Y-%m-%d}_{chunk_end:%Y-%m-%d}.parquet"

            if out_file.exists():
                print(f"[{group}] {out_file.name} already exists, skipping")
            else:
                print(f"[{group}] Downloading {chunk_start:%Y-%m-%d} -> {chunk_end:%Y-%m-%d}")
                start_ts = int(chunk_start.timestamp())
                end_ts = int(chunk_end.timestamp())
                df = fetch_chunk(start_ts, end_ts - 1, min_badge, max_badge)

                before = len(df)
                if not df.empty:
                    df = df[(df["bucket"] >= start_ts) & (df["bucket"] < end_ts)]
                    if before != len(df):
                        print(f"  Dropped {before - len(df)} rows outside the chunk range")

                if df.empty:
                    print("  Warning: chunk has no data, not saved")
                else:
                    dates = pd.to_datetime(df["bucket"], unit="s")
                    print(f"  {df.shape[0]} rows, bucket from {dates.min()} to {dates.max()}")
                    df = df.assign(
                        rank_group=group,
                        min_average_badge=min_badge,
                        max_average_badge=max_badge,
                        match_mode=MATCH_MODE,
                        downloaded_at=datetime.now(timezone.utc).isoformat(),
                    )
                    df.to_parquet(out_file, index=False)
                time.sleep(PAUSE_BETWEEN_REQUESTS)

            chunk_start = chunk_end


if __name__ == "__main__":
    main()
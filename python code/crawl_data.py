import json
import time
import datetime as dt
from pathlib import Path
from typing import List, Dict, Any

import requests
import pandas as pd
from dateutil import tz

APPLE_RSS_URL = "https://rss.applemarketingtools.com/api/v2/vn/music/most-played/100/songs.json"

# Thư mục lưu
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_PROCESSED / "apple_music_vn_charts.csv"

def now_local_iso():
    tz_vn = tz.gettz("Asia/Ho_Chi_Minh")
    return dt.datetime.now(tz=tz_vn).date().isoformat()

def fetch_json_with_retry(url: str, max_retries: int = 3, sleep_sec: int = 2) -> Dict[str, Any]:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; DataScienceCrawler/1.0)"
    }
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            last_err = e
            time.sleep(sleep_sec)
    raise RuntimeError(f"Fetch failed after {max_retries} attempts: {last_err}")

def normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    genre_name = None
    genres = item.get("genres") or []
    if isinstance(genres, list) and len(genres) > 0:
        genre_name = genres[0].get("name")

    return {
        "song_id": item.get("id"),
        "song_name": item.get("name"),
        "artist_name": item.get("artistName"),
        "release_date": item.get("releaseDate"),
        "url": item.get("url"),
        "genre": genre_name
    }

def build_dataframe(feed_json: Dict[str, Any], snapshot_date: str) -> pd.DataFrame:
    results = (feed_json.get("feed") or {}).get("results") or []
    rows = []
    for rank, it in enumerate(results, start=1):
        base = normalize_item(it)
        base["rank"] = rank
        base["snapshot_date"] = snapshot_date
        rows.append(base)
    return pd.DataFrame(rows, columns=[
        "snapshot_date", "rank", "song_id", "song_name",
        "artist_name", "release_date", "url", "genre"
    ])

def save_raw_json(feed_json: Dict[str, Any], snapshot_date: str) -> Path:
    out = DATA_RAW / f"apple_music_vn_{snapshot_date}.json"
    with out.open("w", encoding="utf-8") as f:
        json.dump(feed_json, f, ensure_ascii=False, indent=2)
    return out

def append_dedup_csv(df_new: pd.DataFrame, csv_path: Path) -> None:
    key_cols = ["snapshot_date", "rank", "song_id"]
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        merged = pd.concat([df_old, df_new], ignore_index=True)
        merged = merged.drop_duplicates(subset=key_cols, keep="first")
        merged.to_csv(csv_path, index=False)
    else:
        df_new.to_csv(csv_path, index=False)

def main():
    snapshot_date = now_local_iso()
    print(f"[i] Snapshot date (VN): {snapshot_date}")
    feed = fetch_json_with_retry(APPLE_RSS_URL)
    raw_path = save_raw_json(feed, snapshot_date)
    print(f"[i] Saved raw JSON -> {raw_path}")

    df = build_dataframe(feed, snapshot_date)
    print(f"[i] Rows fetched: {len(df)}")

    append_dedup_csv(df, CSV_PATH)
    print(f"[i] Updated CSV -> {CSV_PATH}")

    print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    main()

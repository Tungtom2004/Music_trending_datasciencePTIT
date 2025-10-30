import pandas as pd
from pathlib import Path

CSV_IN = "apple_music_vn_charts.csv"
CSV_OUT ="apple_music_vn_charts_clean.csv"

def preprocess():
    # 1. Load
    df = pd.read_csv(CSV_IN)

    # 2. Chuẩn hoá kiểu dữ liệu
    df["rank"] = df["rank"].astype(int)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")

    # 3. Xử lý thiếu
    df["genre"] = df["genre"].fillna("Unknown")

    # 4. Tạo đặc trưng mới
    # độ dài tiêu đề bài hát
    df["title_length"] = df["song_name"].astype(str).str.len()

    # số ngày kể từ ngày phát hành
    df["days_since_release"] = (df["snapshot_date"] - df["release_date"]).dt.days

    # điểm xếp hạng (rank thấp = điểm cao)
    df["rank_score"] = 101 - df["rank"]

    # đếm số bài mỗi nghệ sĩ có trong cùng snapshot
    df["artist_song_count"] = df.groupby(["snapshot_date","artist_name"])["song_id"].transform("nunique")

    # 5. Lưu file mới
    df.to_csv(CSV_OUT, index=False)
    print(f"[i] Saved cleaned file -> {CSV_OUT}")
    print(df.head().to_string(index=False))

if __name__ == "__main__":
    preprocess()

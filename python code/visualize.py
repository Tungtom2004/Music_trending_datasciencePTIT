import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.express as px
import json
import plotly.graph_objects as go
from scipy.stats import linregress
import textwrap
from wordcloud import WordCloud
import re
from collections import Counter

VI_STOP = {
    "the","and","or","of","to","in","for","on","with","a","an",
    "is","are","be","my","your","mot","nhung","cac","va","hoac","la","thi","luc","khi","da",
    "dang","se","nay","kia","do","trong","voi","cho","tu","den","nhu","ve","cua","ma","hay",
    "thoi","di","oi","ft","feat","featuring","x","&", "em", "anh", "co", "ko", "khong",
    "duoc", "cung", "vi", "sao", "truoc", "sau", "tai", "vi", "lam", "rat", "hon", "qua",
    "toi", "ra", "nhin", "nhu", "minh", "de", "luon", "van", "biet", "nay", "het", "can",
    "original", "soundtrack", "remix", "version"
}
CSV_CLEAN = "apple_music_vn_charts_clean.csv"
ASSETS = Path("assets")
ASSETS.mkdir(parents=True, exist_ok=True)

def load_data():
    df = pd.read_csv(CSV_CLEAN)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df["snapshot_date_norm"] = df["snapshot_date"].dt.normalize()
    return df

def save_fig(path):
    plt.savefig(ASSETS / path, dpi=180, bbox_inches="tight")
    plt.close()

def export_stats_json(df):
    latest = df[df["snapshot_date"]==df["snapshot_date"].max()]
    stats = {
        "latest_date": str(df["snapshot_date"].max().date()),
        "num_songs": int(latest["song_id"].nunique()) if "song_id" in latest else int(latest.shape[0]),
        "num_artists": int(latest["artist_name"].nunique()),
        "num_genres": int(latest["genre"].nunique())
    }
    with open(ASSETS/"stats.json","w",encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[i] Đã xuất: {ASSETS/'stats.json'}")


def line_rank_history(df, out_html=ASSETS/"interactive_line_rank_history.html"):

    dff = df.copy()
    top_songs = (dff.groupby("song_name")["snapshot_date_norm"]
                   .nunique().sort_values(ascending=False).head(20).index.tolist())
    plot = dff[dff["song_name"].isin(top_songs)].sort_values(["song_name","snapshot_date_norm"])

    fig = px.line(
        plot, x="snapshot_date_norm", y="rank", color="song_name",
        hover_data={"artist_name":True, "genre":True, "rank_score":True, "rank":True, "snapshot_date": False},
        markers=True,
        title="Lịch sử Xếp hạng (Top 20 bài trụ hạng lâu nhất)"
    )
    fig.update_yaxes(autorange="reversed", title="Rank (1 tốt nhất)")
    fig.update_xaxes(title="Ngày Snapshot")
    
    artists = plot["artist_name"].dropna().unique().tolist()
    buttons = []
    songs = plot["song_name"].dropna().unique().tolist()
    for artist in ["(Tất cả)"] + sorted(artists):
        visible = []
        for s in songs:
            song_artist = plot.loc[plot["song_name"]==s, "artist_name"].iloc[0]
            visible.append(True if artist=="(Tất cả)" or song_artist==artist else False)
        buttons.append(dict(label=artist, method="update", args=[{"visible":visible}]))
    
    fig.update_layout(
        updatemenus=[dict(
            type="dropdown", x=0.01, xanchor="left", y=1.15, yanchor="top",
            buttons=buttons, bgcolor="white"
        )],
        legend_title_text="Bài hát (Click để ẩn/hiện)",
        legend_orientation="v",
        legend_yanchor="top", legend_y=1.0,
        legend_xanchor="left", legend_x=1.01,
        margin=dict(t=120, l=40, r=300, b=80) 
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def bar_top_artists_latest(df, top_n=15, out_html=ASSETS/"interactive_bar_top_artists_latest.html"):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"]==latest_date].copy()
    songs_by_artist = (latest.groupby("artist_name")
                           .apply(lambda g: "<br>".join(f"• {n} — Rank {r}" for n,r in g.sort_values("rank")[["song_name","rank"]].values[:10]))
                           .rename("hover_songs"))
    agg = (latest.groupby("artist_name")
           .agg(songs_in_chart=("song_id","nunique"), avg_rank=("rank","mean"), total_score=("rank_score","sum"))
           .sort_values(["songs_in_chart","total_score"], ascending=[False,False])
           .head(top_n).reset_index().merge(songs_by_artist, on="artist_name", how="left"))
           
    fig = px.bar(agg, x="artist_name", y="songs_in_chart", text="songs_in_chart",
                 title=f"Top nghệ sĩ (snapshot {latest_date.date()}) — số bài trong Top 100", hover_data={"avg_rank":":.1f","total_score":True})
    fig.update_traces(hovertemplate="<b>%{x}</b><br>Số bài trong chart: %{y}<br>Rank trung bình: %{customdata[0]:.1f}<br>Tổng Rank Score: %{customdata[1]}<br><br><b>Bài tiêu biểu:</b><br>%{customdata[2]}<extra></extra>",
                      customdata=agg[["avg_rank","total_score","hover_songs"]].values)
    fig.update_layout(xaxis_title="Nghệ sĩ", yaxis_title="Số bài trong Top 100", xaxis_tickangle=30, margin=dict(t=80,l=20,r=20,b=80))
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def sunburst_genre_artist_song(df, out_html=ASSETS/"interactive_sunburst_genre_artist_song.html"):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    latest["genre"] = latest["genre"].fillna("Unknown")
    latest["artist_name"] = latest["artist_name"].fillna("Unknown")
    latest["song_name"] = latest["song_name"].fillna("Unknown")
    latest["value"] = latest["rank_score"]

    fig = px.sunburst(
        latest, path=["genre","artist_name","song_name"], values="value", color="genre",
        title=f"Thị phần: Thể loại ➔ Nghệ sĩ ➔ Bài hát<br><sup>(Dữ liệu ngày {latest_date.date()})</sup>"
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>Tổng Rank Score: %{value}<br>Tỉ lệ (so với cha): %{percentParent:.1%}<extra></extra>"
    )
    fig.update_layout(margin=dict(t=80,l=20,r=20,b=20))
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def heatmap_correlation(df, out_html=ASSETS/"interactive_heatmap_correlation.html"):
    corr = df[["title_length","days_since_release","rank_score","artist_song_count"]].corr().round(3)
    
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            zmin=-1, zmax=1, colorscale="YlGnBu",
            text=corr.values,
            texttemplate="%{text:.2f}", 
            textfont={"color":"black"}, 
            hovertemplate="X: %{x}<br>Y: %{y}<br>Tương quan (r): %{z}<extra></extra>"
        )
    )
    fig.update_layout(
        title="Biểu đồ nhiệt: Các yếu tố tương quan thế nào?",
        width=720, height=600, margin=dict(t=60,l=40,r=20,b=40)
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def plotly_scatter_trends(df, out_html_days=ASSETS/"interactive_scatter_days.html", out_html_title=ASSETS/"interactive_scatter_title.html"):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].dropna(subset=["days_since_release","rank_score","title_length"]).copy()

    fig_days = px.scatter(
        latest, x="days_since_release", y="rank_score",
        trendline="ols", 
        color="genre", 
        title=f"Bài hát release lâu hay bài hát mới release có điểm cao hơn? (ngày {latest_date.date()})",
        hover_data=["song_name", "artist_name"]
    )
    fig_days.update_layout(xaxis_title="Số ngày từ khi phát hành", yaxis_title="Rank Score (cao = tốt)")
    fig_days.write_html(out_html_days, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html_days}")
    
    fig_title = px.scatter(
        latest, x="title_length", y="rank_score",
        trendline="ols",
        color="genre",
        title=f"Tiêu đề dài hay ngắn có điểm cao hơn? (ngày {latest_date.date()})",
        hover_data=["song_name", "artist_name"]
    )
    fig_title.update_layout(xaxis_title="Độ dài tiêu đề (số ký tự)", yaxis_title="Rank Score (cao = tốt)")
    fig_title.write_html(out_html_title, include_plotlyjs="cdn")
    print(f"[i) Đã xuất: {out_html_title}")

def plotly_treemap_genres(df, out_html=ASSETS/"interactive_treemap_genres.html"):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    scores = latest.groupby("genre")["rank_score"].sum().sort_values(ascending=False).reset_index()
    
    fig = px.treemap(
        scores,
        path=[px.Constant("Tất cả"), "genre"],
        values="rank_score",
        title=f"Thị phần thể loại (tính theo Rank Score, ngày {latest_date.date()})",
        color="genre",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_traces(
        hovertemplate="<b>%{label}</b><br>Tổng Rank Score: %{value}<br>Tỉ lệ: %{percentRoot:.1%}<extra></extra>"
    )
    fig.update_layout(margin=dict(t=50,l=25,r=25,b=25))
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def plotly_bar_genre_share(df, top_g=7, out_html=ASSETS/"interactive_bar_genre_share.html"):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    scores = latest.groupby("genre")["rank_score"].sum().reset_index()
    
    top_genres = scores.sort_values("rank_score", ascending=False).head(top_g)["genre"]
    scores.loc[~scores["genre"].isin(top_genres), "genre"] = "Others"
    
    pv = scores.groupby("genre")["rank_score"].sum().reset_index()
    
    total_score = pv["rank_score"].sum()
    pv["percentage"] = pv["rank_score"] / total_score
    
    pv = pv.sort_values("rank_score", ascending=False)

    fig = px.bar(
        pv, 
        x="genre", 
        y="percentage",
        title=f"Thị phần thể loại (ngày {latest_date.date()})",
        color="genre", # Dùng màu cho đẹp
        text=pv["percentage"].apply(lambda x: f"{x:.1%}") 
    )
    
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>Tổng Rank Score: %{customdata[0]}<br>Tỉ lệ: %{y:.1%}<extra></extra>",
        customdata=pv[["rank_score"]].values
    )
    fig.update_layout(
        yaxis_title="Tỉ trọng (%)", 
        yaxis_tickformat=".0%",
        xaxis_title="Thể loại",
        margin=dict(t=80, l=40, r=40, b=40)
    )
    fig.write_html(out_html, include_plotlyjs="cdn")
    print(f"[i] Đã xuất: {out_html}")

def hist_days_since_release(df):
    series = df["days_since_release"].dropna()
    fig = plt.figure(); ax = fig.gca()
    n, bins, patches = ax.hist(series, bins=20, color=plt.cm.viridis(0.65), edgecolor="white", label="Số bài theo độ tuổi (ngày)")
    ax.set_title("Bài hát release lâu hay bài hát mới release trụ hạng tốt hơn?") 
    ax.set_xlabel("Số ngày từ khi phát hành")
    ax.set_ylabel("Số bài trong Top 100")
    mean_v, med_v = series.mean(), series.median()
    ax.axvline(mean_v, linestyle="--", linewidth=2, color=plt.cm.viridis(0.95), label=f"Trung bình ≈ {mean_v:.0f} ngày")
    ax.axvline(med_v,  linestyle="-.", linewidth=2, color=plt.cm.viridis(0.25), label=f"Trung vị ≈ {med_v:.0f} ngày")
    ax.legend(loc="upper right")
    save_fig("hist_days_since_release.png")
    print("[i] Đã xuất: hist_days_since_release.png")

def boxplot_rank_by_genre(df):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    top_genres = latest["genre"].value_counts().head(7).index.tolist()
    data = [latest.loc[latest["genre"] == g, "rank"].values for g in top_genres]
    fig = plt.figure(); ax = fig.gca()
    bp = ax.boxplot(data, patch_artist=True, labels=top_genres, showfliers=True)
    cmap = plt.cm.Set2
    for i, box in enumerate(bp["boxes"]):
        box.set(facecolor=cmap((i+1)/max(8, len(top_genres)+1)), edgecolor="black", linewidth=1.2)
    for median in bp["medians"]: median.set(color="black", linewidth=2)
    ax.set_title(f"Phân bố thứ hạng (Rank) theo thể loại (ngày {latest_date.date()})")
    ax.set_xlabel("Thể loại"); ax.set_ylabel("Thứ hạng (1 là tốt nhất)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_fig("boxplot_rank_by_genre.png")
    print("[i] Đã xuất: boxplot_rank_by_genre.png")

def violin_rankscore_by_artist_bucket(df):
    latest_date = df["snapshot_date"].max()
    latest = df[df["snapshot_date"] == latest_date].copy()
    counts = latest.groupby("artist_name")["song_id"].nunique()
    def bucketize(c): return "1 bài" if c<=1 else ("2 bài" if c==2 else "3+ bài")
    latest = latest.merge(counts.map(bucketize).rename("artist_song_bucket"), left_on="artist_name", right_index=True)
    order = ["1 bài","2 bài","3+ bài"]
    data = [latest.loc[latest["artist_song_bucket"] == b, "rank_score"].values for b in order]
    fig = plt.figure(); ax = fig.gca()
    parts = ax.violinplot(data, positions=np.arange(1, len(order)+1), showmeans=True, showmedians=True, showextrema=True)
    cmap = plt.cm.Pastel1
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor(cmap((i+1)/max(8, len(order)+1))); body.set_edgecolor("black"); body.set_alpha(.95)
    ax.set_xticks(np.arange(1, len(order)+1)); ax.set_xticklabels(order)
    ax.set_title(f"Nghệ sĩ có nhiều bài hit: Điểm (Score) có cao hơn không?")
    ax.set_xlabel("Số bài của nghệ sĩ trong Top 100"); ax.set_ylabel("Rank Score (cao = tốt)")
    save_fig("violin_rankscore_by_artist_bucket.png")
    print("[i] Đã xuất: violin_rankscore_by_artist_bucket.png")

def _tokens_titles(lst):
    toks=[]; 
    for t in lst:
        if not isinstance(t,str): continue
        s=t.lower(); s=re.sub(r"\([^)]*\)|\[[^]]*\]"," ",s); s=re.sub(r"[\/_.,!?;:|\-]+"," ",s)
        for w in s.split():
            if len(w)>1 and w not in VI_STOP: toks.append(w)
    return toks

def wordcloud_titles(df):
    latest=df[df["snapshot_date"]==df["snapshot_date"].max()]
    tokens=_tokens_titles(latest["song_name"].astype(str).tolist()); freq=Counter(tokens)
    wc=WordCloud(width=1200,height=700,background_color="white",max_words=200,collocations=False,colormap="tab10").generate_from_frequencies(freq)
    plt.figure(figsize=(12,7)); plt.imshow(wc); plt.axis("off"); plt.title("Tên bài"); save_fig("wordcloud_song_titles.png")
    print("[i] Đã xuất: wordcloud_song_titles.png")

def wordcloud_artists(df):
    latest=df[df["snapshot_date"]==df["snapshot_date"].max()]
    def split(a): 
        parts=re.split(r"\s+(?:ft\.?|feat\.?|featuring|x|&|,)\s+", str(a), flags=re.IGNORECASE); 
        return [p.strip() for p in parts if p.strip()]
    
    c=Counter()
    for a in latest["artist_name"].astype(str): 
        for p in split(a): c[p]+=1
    wc=WordCloud(width=1200,height=700,background_color="white",max_words=150,collocations=False,colormap="Set2").generate_from_frequencies({k.replace(" ","\u00A0"):v for k,v in c.items()})
    plt.figure(figsize=(12,7)); plt.imshow(wc); plt.axis("off"); plt.title("Nghệ sĩ"); save_fig("wordcloud_artists.png")
    print("[i] Đã xuất: wordcloud_artists.png")

def main():
    print("Loading data...")
    df = load_data()
    export_stats_json(df)
    
    print("\n--- Generating INTERACTIVE charts (Plotly) ---")
    line_rank_history(df)
    bar_top_artists_latest(df)
    sunburst_genre_artist_song(df)
    heatmap_correlation(df)
    plotly_scatter_trends(df)  
    plotly_treemap_genres(df)
    plotly_bar_genre_share(df)
    
    print("\n--- Generating STATIC charts (Matplotlib) ---")
    hist_days_since_release(df)
    boxplot_rank_by_genre(df)
    violin_rankscore_by_artist_bucket(df)
    wordcloud_titles(df)
    wordcloud_artists(df)

    print("\nAll visualizations generated!")

if __name__ == "__main__":
    main()
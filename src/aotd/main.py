import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


histogram = ["Mode","Release Date", "Duration (ms)", "Popularity", "Danceability", "Energy", "Loudness","Speechiness", "Acousticness", "Instrumentalness", "Liveness", "Valence", "Tempo"]
line_y = ["Popularity", "Energy"]
pie = ["Genres", "Explicit", "Key", "Mode", "Time Signature"]
top_n = ["Genres", "Album Name", "Artist Name(s)", "Record Label"]
multi_valued = ["Genres", "Artist Name(s)"] 

def make_histogram(df, col, bins=30, clip_pct=None, to_minutes=True, log_x=False):
    data = df[[col]].dropna().copy()
    label = col

    if to_minutes and "ms" in col.lower():
        data[col] = data[col] / 60000
        label = col.replace("(ms)", "(min)")
        data = data.rename(columns={col: label})

    if clip_pct:
        upper = data[label].quantile(clip_pct)
        n_cut = (data[label] > upper).sum()
        data = data[data[label] <= upper]
        title = f"Distribution of {label} (top {n_cut} outliers hidden)"
    else:
        title = f"Distribution of {label}"

    return px.histogram(data, x=label, nbins=bins, title=title, log_x=log_x)

def make_line(df, x_col, y_col, freq="ME", window=3, show_raw=True):
    data = df[[x_col, y_col]].dropna().set_index(x_col).sort_index()
    bucketed = data[y_col].resample(freq).mean()
    smoothed = bucketed.rolling(window, min_periods=1, center=True).mean()

    fig = go.Figure()
    if show_raw:
        fig.add_trace(go.Scatter(
            x=data.index, y=data[y_col], mode="markers",
            name="Individual tracks",
            marker=dict(size=3, opacity=0.2),
        ))
    fig.add_trace(go.Scatter(
        x=smoothed.index, y=smoothed.values, mode="lines",
        name=f"Smoothed ({freq}, {window}-period)",
        line=dict(width=3),
    ))
    fig.update_layout(
        title=f"{y_col} over {x_col}",
        xaxis_title=x_col, yaxis_title=y_col,
        legend=dict(orientation="h", y=-0.2),
    )
    return fig

def make_pie(df, col, top_n=12):
    counts = df[col].value_counts()
    if len(counts) > top_n:  # collapse the long tail so the pie stays readable
        counts = pd.concat([counts.head(top_n), pd.Series({"Other": counts.iloc[top_n:].sum()})])
    return px.pie(names=counts.index, values=counts.values, title=f"{col} breakdown")

def make_top_n_bar(df, col, n=10, value_col=None, agg="sum"):
    if value_col is None:
        data = df[col].value_counts().head(n).rename_axis(col).reset_index(name="count")
        x, title = "count", f"Top {n} {col} by count"
    else:
        data = (df.groupby(col)[value_col].agg(agg)
                  .nlargest(n).reset_index())
        x, title = value_col, f"Top {n} {col} by {agg} of {value_col}"

    fig = px.bar(data, x=x, y=col, orientation="h", title=title, text=x)
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_traces(textposition="outside")
    return fig

def flatten_column(df, col, sep=",", lowercase=True):
    """One row per item in a delimited column; other columns are repeated."""
    out = df.copy()
    out[col] = out[col].fillna("").astype(str).str.split(sep)
    out = out.explode(col)
    out[col] = out[col].str.strip()
    if lowercase:
        out[col] = out[col].str.lower()
    out = out[out[col] != ""]
    return out.reset_index(drop=True)

def album_lengths(df, min_tracks=1, by=("Album Name", "Artist Name(s)"), verbose=True):
    stats = (df.groupby(list(by))["Duration (ms)"]
               .agg(["sum", "count"])
               .reset_index())
    stats["Album Length (min)"] = stats["sum"] / 60000
    stats = stats.rename(columns={"count": "Tracks"}).drop(columns="sum")
    stats = stats[stats["Tracks"] >= min_tracks].reset_index(drop=True)

    if verbose:
        print(f"Albums counted: {len(stats)} (min {min_tracks} tracks)")
        print(f"Average album length: {stats['Album Length (min)'].mean():.1f} min")
        print(f"Median album length:  {stats['Album Length (min)'].median():.1f} min")
    return stats

def build_dashboard(df, out="dashboard.html", extra_figs=None):
    flat = {c: flatten_column(df, c) for c in multi_valued if c in df.columns}
    src = lambda col: flat.get(col, df)

    figs = []
    for col in histogram:
        if col in df.columns:
            figs.append(make_histogram(df, col))
    if "Added At" in df.columns:
        for col in line_y:
            if col in df.columns:
                figs.append(make_line(df, "Added At", col))
    for col in pie:
        if col in df.columns:
            figs.append(make_pie(src(col), col))
    for col in top_n:
        if col in df.columns:
            figs.append(make_top_n_bar(src(col), col, n=10))
    if extra_figs:
        figs.extend(extra_figs)
    figs.append(make_histogram(df, "Duration (ms)", clip_pct=.995))

    html = ["<html><head><meta charset='utf-8'><title>Dashboard</title>",
            "<style>body{font-family:sans-serif;margin:0;padding:16px}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px}"
            ".card{border:1px solid #ddd;border-radius:8px;padding:8px}</style></head><body>",
            "<h1>Data Dashboard</h1><div class='grid'>"]
    for i, fig in enumerate(figs):
        inner = fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        html.append(f"<div class='card'>{inner}</div>")
    html.append("</div></body></html>")

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(html))
    print(f"Wrote {out} with {len(figs)} charts")

def main():
    df = pd.read_csv("aotd.csv")
    for c in ["Added At", "Release Date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed")

    albums = album_lengths(df, min_tracks=4)          # prints avg/median
    album_fig = make_histogram(albums, "Album Length (min)", clip_pct=.995)
    build_dashboard(df, extra_figs=[album_fig])


if __name__ == "__main__":
    main()
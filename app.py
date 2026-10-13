import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Vibe & Mood Playlist Organizer", page_icon="🎧", layout="wide", initial_sidebar_state="collapsed")

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]

# Target "vibe" profiles (raw feature values). Only the listed features are compared.
VIBES = {
    "🌙 Late Night Study":   dict(energy=0.25, danceability=0.40, acousticness=0.70, valence=0.30, instrumentalness=0.60, speechiness=0.04, tempo=90,  loudness=-15),
    "🏋️ High Energy Workout": dict(energy=0.90, danceability=0.70, acousticness=0.05, valence=0.60, tempo=140, loudness=-5),
    "🌆 Chill Evening":      dict(energy=0.35, danceability=0.55, acousticness=0.60, valence=0.50, tempo=100, loudness=-11),
    "🕺 Party / Dance":      dict(energy=0.85, danceability=0.85, valence=0.80, acousticness=0.05, tempo=124, loudness=-5),
    "😢 Sad & Melancholy":   dict(energy=0.30, danceability=0.40, valence=0.15, acousticness=0.60, tempo=95, loudness=-10),
    "😄 Happy Feel-Good":    dict(energy=0.70, danceability=0.72, valence=0.85, tempo=118, loudness=-6),
    "🎯 Deep Focus (Instrumental)": dict(instrumentalness=0.80, energy=0.35, speechiness=0.04, valence=0.25, tempo=95, loudness=-16),
    "🚗 Road Trip":          dict(energy=0.75, danceability=0.55, valence=0.62, acousticness=0.15, tempo=125, loudness=-6),
}

# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_csv(dataset):
    df = pd.read_csv(dataset)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    return df

def prepare(df):
    if "track_genre" not in df.columns:
        df["track_genre"] = "unknown"
    if "track_name" not in df.columns and "name" in df.columns:
        df = df.rename(columns={"name": "track_name"})
    if "artists" not in df.columns and "artist_name" in df.columns:
        df = df.rename(columns={"artist_name": "artists"})
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        st.error(f"Dataset is missing audio-feature columns: {missing}")
        st.stop()
    df = df.dropna(subset=FEATURES + ["track_name"]).drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
    return df

# ------------------------------------------------------------------ model
@st.cache_data(show_spinner="Finding vibes in the music...")
def run_kmeans(df, k, seed=42):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[FEATURES])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    return X, km.labels_, km.cluster_centers_, scaler.mean_, scaler.scale_

@st.cache_data(show_spinner="Computing elbow / silhouette curve...")
def k_curve(df, k_range=(3, 4, 5, 6, 7, 8, 10, 12, 14), seed=42):
    X = StandardScaler().fit_transform(df[FEATURES])
    idx = np.random.default_rng(seed).choice(len(X), size=min(5000, len(X)), replace=False)
    out = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X)
        out.append((k, km.inertia_, silhouette_score(X[idx], km.labels_[idx])))
    return pd.DataFrame(out, columns=["k", "inertia", "silhouette"]).set_index("k")

def vibe_vector(vibe, mean, scale):
    """Convert a vibe profile to scaled space; returns (vector, mask of used features)."""
    vec, mask = np.zeros(len(FEATURES)), np.zeros(len(FEATURES), dtype=bool)
    for i, f in enumerate(FEATURES):
        if f in VIBES[vibe]:
            vec[i] = (VIBES[vibe][f] - mean[i]) / scale[i]
            mask[i] = True
    return vec, mask

def best_cluster_for_vibe(vibe, centers, mean, scale):
    vec, mask = vibe_vector(vibe, mean, scale)
    d = np.linalg.norm(centers[:, mask] - vec[mask], axis=1)
    return int(d.argmin()), d

def describe_cluster(center_raw):
    c = dict(zip(FEATURES, center_raw))
    tags = []
    tags.append("high energy" if c["energy"] > 0.7 else "low energy" if c["energy"] < 0.4 else "mid energy")
    tags.append("danceable" if c["danceability"] > 0.68 else "less danceable" if c["danceability"] < 0.45 else "")
    tags.append("happy" if c["valence"] > 0.65 else "moody" if c["valence"] < 0.35 else "")
    tags.append("acoustic" if c["acousticness"] > 0.55 else "")
    tags.append("instrumental" if c["instrumentalness"] > 0.5 else "")
    tags.append("speech-heavy" if c["speechiness"] > 0.2 else "")
    return ", ".join(t for t in tags if t)

# ------------------------------------------------------------------ developer options (hidden from users)
# Normal users see no sidebar. For your demo/viva, open the app with  ?dev=1  at the end of the URL
# (e.g. http://localhost:8501/?dev=1) to reveal the K slider, curve and CSV upload.
DEV_MODE = st.query_params.get("dev") == "1"
up, k, show_curve = None, 10, False
if DEV_MODE:
    with st.sidebar:
        st.header("⚙️ Developer options")
        up = st.file_uploader("Upload Spotify CSV (optional)", type="csv", key="upload")
        k = st.slider("Number of clusters (K)", 3, 20, 10, key="k_slider")
        show_curve = st.checkbox("Show elbow / silhouette curve", key="show_curve")

# ------------------------------------------------------------------ load data
if up is not None:
    raw = load_csv(up)
elif os.path.exists("dataset.csv"):
    raw = load_csv("dataset.csv")
elif os.path.exists("sample_dataset.csv"):
    raw = load_csv("sample_dataset.csv")
    st.warning("Using SYNTHETIC sample data. Add the real dataset.csv for real songs.")
else:
    st.error("No dataset found. Add dataset.csv next to app.py.")
    st.stop()
df = prepare(raw)

X, labels, centers, mean, scale = run_kmeans(df, k)
df = df.assign(cluster=labels)
centers_raw = centers * scale + mean

# ------------------------------------------------------------------ main page
st.title("🎧 Vibe & Mood Playlist Organizer")
st.caption("Pick a mood + genres and get a custom playlist.")

if show_curve:
    st.subheader("Choosing K")
    curve = k_curve(df)
    c1, c2 = st.columns(2)
    c1.write("Elbow (inertia, lower is tighter)"); c1.line_chart(curve["inertia"])
    c2.write("Silhouette (higher is better)"); c2.line_chart(curve["silhouette"])

st.header("Build your playlist")
col1, col2 = st.columns([1, 2])
with col1:
    vibe = st.selectbox("Target vibe", list(VIBES.keys()))
    all_genres = sorted(df["track_genre"].unique())
    pick_all = st.checkbox("Use ALL genres", value=True)
    genres = all_genres if pick_all else st.multiselect("Genres", all_genres, default=all_genres[:3])
    n = st.slider("Playlist length", 10, 100, 25, step=5)
    diversity = st.checkbox("Max 2 songs per artist", value=True)
    min_pop = st.slider("Minimum popularity", 0, 100, 0) if "popularity" in df.columns else 0

cid, dists = best_cluster_for_vibe(vibe, centers, mean, scale)
pool = df[(df["cluster"] == cid) & (df["track_genre"].isin(genres))]
if "popularity" in df.columns:
    pool = pool[pool["popularity"] >= min_pop]

# rank by closeness to the vibe profile inside the matched cluster
vec, mask = vibe_vector(vibe, mean, scale)
pool = pool.assign(match=np.linalg.norm(X[pool.index][:, mask] - vec[mask], axis=1))
pool = pool.sort_values("match")
if diversity and "artists" in pool.columns:
    pool = pool.groupby("artists", sort=False).head(2).sort_values("match")
playlist = pool.head(n)

with col2:
    st.subheader(vibe)
    st.write(f"**Sound of this playlist:** {describe_cluster(centers_raw[cid])}")
    st.write(f"{len(pool):,} matching tracks found")
    if playlist.empty:
        st.warning("No tracks match. Try more genres or a lower popularity.")
    else:
        if len(playlist) < n:
            st.info(f"Only {len(playlist)} tracks available for this mix.")
        show_cols = [c for c in ["track_name", "artists"] if c in playlist.columns]
        shown = playlist[show_cols].reset_index(drop=True)
        shown.index = shown.index + 1                      # number the songs from 1
        shown = shown.rename(columns={"track_name": "Track", "artists": "Artist"})
        st.dataframe(shown, width='stretch', height=420)
        st.download_button("⬇️ Download playlist (CSV)", shown.to_csv(index_label="No"),
                           file_name="my_vibe_playlist.csv", mime="text/csv")
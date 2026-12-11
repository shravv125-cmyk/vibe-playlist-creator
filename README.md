# 🎧 Vibe & Mood Playlist Organizer (LatentSound)

A mood-based playlist generator that uses **unsupervised machine learning (K-Means clustering)** on Spotify audio features. Pick a vibe, choose your genres, and get a custom playlist you can download as a CSV, all through a clean Streamlit interface.

---

## ✨ Features

- **Mood-based playlists:** choose from 8 hand-crafted vibes (Late Night Study, High Energy Workout, Chill Evening, Party / Dance, Sad & Melancholy, Happy Feel-Good, Deep Focus, Road Trip)
- **K-Means clustering** on 9 Spotify audio features to discover natural "sound groups" in the music
- **Smart vibe matching:** each vibe is converted into the scaled feature space and matched to the nearest cluster centroid
- **Closeness ranking:** songs inside the matched cluster are ranked by distance to the vibe profile
- **Filters:** genre selection (or all genres), playlist length (10 to 100), minimum popularity, and a "max 2 songs per artist" diversity option
- **Human-readable cluster descriptions:** e.g. *"low energy, acoustic, instrumental"*
- **Export:** download the playlist as a CSV
- **Hidden developer mode** (`?dev=1`) with a K slider, elbow/silhouette curves, and custom CSV upload

---

## 🧠 How It Works

```
Spotify CSV ──► Clean & dedupe ──► StandardScaler ──► K-Means (K=10)
                                                          │
Selected vibe ──► Target feature profile ──► Scale ──► Nearest centroid
                                                          │
                      Filter by genre / popularity ◄──────┘
                                  │
                  Rank by distance to vibe profile
                                  │
                 Artist diversity cap ──► Final playlist
```

1. **Preprocessing:** drops rows with missing features or track names and removes duplicate `track_name` + `artists` pairs.
2. **Scaling:** the 9 audio features are standardized with `StandardScaler` so no single feature (like tempo) dominates.
3. **Clustering:** K-Means (`n_init=10`, `random_state=42`) groups tracks into 10 clusters by default.
4. **Vibe profiles:** each mood is a dictionary of target values for a subset of features (for example, *Workout* = high energy, high danceability, fast tempo, loud). Only the listed features are compared.
5. **Matching:** the vibe is scaled with the same mean and standard deviation, and the cluster whose centroid is nearest (Euclidean distance on the used features) is selected.
6. **Ranking:** tracks in that cluster are sorted by closeness to the vibe, then optionally capped at 2 songs per artist.

### Audio features used

`danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| UI | Streamlit |
| ML | scikit-learn (KMeans, StandardScaler, silhouette_score) |
| Data | pandas, NumPy |

---

## 📁 Project Structure

```
LatentSound/
├── app.py               # Streamlit app (data, model, UI)
├── dataset.csv          # Spotify tracks dataset (not included, see below)
├── sample_dataset.csv   # Optional synthetic fallback data
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
streamlit
pandas
numpy
scikit-learn
```

### 4. Add the dataset

Download a Spotify tracks dataset from Kaggle (e.g. the **Spotify Tracks Dataset** with a `track_genre` column), rename it to `dataset.csv`, and place it next to `app.py`.

Required columns:

- `track_name` (or `name`)
- `artists` (or `artist_name`)
- all 9 audio features listed above

Optional columns: `track_genre`, `popularity`

> If `dataset.csv` is missing, the app falls back to `sample_dataset.csv` (synthetic data) and shows a warning.

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## 🔧 Developer Mode

Add `?dev=1` to the URL to reveal the sidebar:

```
http://localhost:8501/?dev=1
```

It lets you:

- Upload your own Spotify CSV
- Change the number of clusters (K, from 3 to 20)
- View the **elbow (inertia)** and **silhouette** curves to evaluate cluster quality

---

## 📊 Model Evaluation

- **Silhouette score:** ~0.185 on a 5,000-song sample at K=10. Music audio features overlap heavily, so clusters are soft rather than sharply separated, which is expected for this kind of data.
- **Elbow curve:** available in developer mode for K values from 3 to 14.

---

## 🎯 Usage

1. Select a **Target vibe**.
2. Choose **all genres** or pick specific ones.
3. Set the **playlist length** and optional **minimum popularity**.
4. Toggle **Max 2 songs per artist** for more variety.
5. Browse the generated playlist and click **Download playlist (CSV)**.

---

## 🔮 Future Improvements

- Spotify API integration to export playlists directly to a user's account
- Custom vibe builder with feature sliders
- PCA / t-SNE visualization of the clusters
- Alternative clustering methods (Gaussian Mixture, DBSCAN) for comparison
- Audio previews and album art in the results table

---
## 📸 Screenshots
Home & playlist builder
<img width="1917" height="908" alt="image" src="https://github.com/user-attachments/assets/6901da4d-ddf2-4ce5-8e33-b994440b759c" />

---

B.Tech CSE (AI/ML & Generative AI), DES Pune University

⭐ If you found this project useful, consider giving it a star!

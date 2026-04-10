"""
BLI Project - Streamlit Demo App
==================================
Bathroom Line Index (BLI) Predictor

WHAT THIS APP DOES:
    Given an artist and their setlist, predicts which songs are most likely
    to cause audience members to leave for a bathroom break.

HOW IT WORKS:
    1. User selects an artist and inputs a setlist (or uses the auto-generated one)
    2. App looks up each song's audio features from data/merged_features.csv
    3. Loads the trained Random Forest model from model/model.pkl
    4. Predicts BLI risk (0=low, 1=high) and probability for each song
    5. Displays results ranked from highest to lowest BLI risk

MODEL:
    - Random Forest Classifier trained on Spotify audio features
    - Target: setlist_freq == 0 -> high BLI risk (song rarely played live)
    - Cross-validated accuracy: ~83%, ROC AUC: ~0.86
    - Features: danceability, energy, loudness, speechiness, acousticness,
                instrumentalness, liveness, valence, tempo, key, mode, popularity

DATA SOURCES:
    - Audio features: maharshipandya/spotify-tracks-dataset (Hugging Face)
    - Setlist frequency: Setlist.fm API via setlist_collector.py

USAGE:
    streamlit run app.py

REQUIREMENTS:
    pip install streamlit pandas scikit-learn plotly
"""

import os
import pickle
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

MODEL_PATH  = "model/model.pkl"
DATA_PATH   = "data/merged_features.csv"

# These must match exactly what was used in train.py
FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "key",
    "mode",
    "popularity",
]

# Artists available in our dataset
AVAILABLE_ARTISTS = [
    "Bruno Mars",
    "Emperor",
    "Foo Fighters",
    "Gorillaz",
    "Iron Maiden",
    "Justice",
    "Rush",
    "Taylor Swift",
]

# Color scheme for BLI risk levels
COLOR_LOW    = "#2ecc71"   # green  - safe, audience stays
COLOR_MEDIUM = "#f39c12"   # orange - moderate risk
COLOR_HIGH   = "#e74c3c"   # red    - high BLI risk, audience may leave


# ---------------------------------------------------------------------------
# DATA + MODEL LOADING
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """
    Load the trained Random Forest model from disk.
    @st.cache_resource means this only runs once per session -- not on every
    page interaction. The model stays in memory.
    """
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at {MODEL_PATH}. Run train.py first.")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    """
    Load the merged features dataset from disk.
    @st.cache_data means the CSV is only read once per session.
    """
    if not os.path.exists(DATA_PATH):
        st.error(f"Data not found at {DATA_PATH}. Run the collectors and merge first.")
        st.stop()
    df = pd.read_csv(DATA_PATH)
    df["song_name"] = df["song_name"].str.lower().str.strip()
    return df


def get_artist_songs(df: pd.DataFrame, artist: str) -> pd.DataFrame:
    """Return all songs for a given artist from the feature dataset."""
    return df[df["artist"] == artist].copy()


def predict_bli(model, df_songs: pd.DataFrame) -> pd.DataFrame:
    """
    Run BLI predictions for a set of songs.

    Returns the input DataFrame with two new columns:
      - bli_prob  : probability of high BLI risk (0.0 to 1.0)
      - bli_label : predicted class (0=low risk, 1=high risk)

    The model predicts probability using predict_proba(), which gives
    a more nuanced score than just the binary 0/1 prediction.
    """
    # Fill any missing feature values with 0 (shouldn't happen with clean data)
    X = df_songs[FEATURE_COLS].fillna(0)

    # predict_proba returns [[prob_class_0, prob_class_1], ...]
    # We take column index 1 which is the probability of HIGH BLI risk
    df_songs = df_songs.copy()
    df_songs["bli_prob"]  = model.predict_proba(X)[:, 1]
    df_songs["bli_label"] = model.predict(X)

    # Round for display
    df_songs["bli_prob"] = df_songs["bli_prob"].round(3)

    # Sort by BLI probability descending (highest risk first)
    df_songs = df_songs.sort_values("bli_prob", ascending=False).reset_index(drop=True)

    return df_songs


def risk_color(prob: float) -> str:
    """Return a color string based on BLI probability."""
    if prob >= 0.7:
        return COLOR_HIGH
    elif prob >= 0.4:
        return COLOR_MEDIUM
    else:
        return COLOR_LOW


def risk_label(prob: float) -> str:
    """Return a human-readable risk label based on BLI probability."""
    if prob >= 0.7:
        return "HIGH"
    elif prob >= 0.4:
        return "MEDIUM"
    else:
        return "LOW"


# ---------------------------------------------------------------------------
# APP LAYOUT
# ---------------------------------------------------------------------------

def main():
    # --- Page config ---
    st.set_page_config(
        page_title="BLI - Bathroom Line Index",
        page_icon="🚽",
        layout="wide",
    )

    # --- Load model and data ---
    model = load_model()
    df    = load_data()

    # --- Header ---
    st.title("🚽 Bathroom Line Index (BLI)")
    st.markdown(
        """
        **Which songs in a concert setlist are most likely to send the audience to the bathroom?**

        The BLI model uses Spotify audio features and historical setlist data to predict
        which songs carry the highest risk of audience bathroom breaks.

        > A high BLI score means the song is rarely played live and has audio
        > characteristics associated with lower audience engagement.
        """
    )
    st.divider()

    # --- Sidebar controls ---
    st.sidebar.header("Controls")
    st.sidebar.markdown("Select an artist and customize the setlist below.")

    artist = st.sidebar.selectbox(
        "Select Artist",
        options=AVAILABLE_ARTISTS,
        index=0,
    )

    # Get all songs for the selected artist
    artist_songs = get_artist_songs(df, artist)

    if artist_songs.empty:
        st.warning(f"No data found for {artist}.")
        return

    # --- Setlist input ---
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Setlist**")
    st.sidebar.markdown("Edit the setlist below (one song per line).")

    # Default setlist = all songs for the artist sorted by popularity
    default_setlist = "\n".join(
        artist_songs.sort_values("popularity", ascending=False)["song_name"].tolist()
    )

    setlist_input = st.sidebar.text_area(
        "Songs (one per line)",
        value=default_setlist,
        height=300,
    )

    # Parse the setlist input
    input_songs = [s.strip().lower() for s in setlist_input.strip().split("\n") if s.strip()]

    # Filter artist_songs to only those in the input setlist
    setlist_df = artist_songs[artist_songs["song_name"].isin(input_songs)].copy()

    if setlist_df.empty:
        st.warning("None of the entered songs were found in the dataset. Check spelling.")
        return

    not_found = set(input_songs) - set(setlist_df["song_name"].tolist())
    if not_found:
        st.sidebar.warning(f"Not found in dataset: {', '.join(not_found)}")

    # --- Run predictions ---
    results = predict_bli(model, setlist_df)

    # --- Main panel: results ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"BLI Predictions for {artist}")
        st.markdown(f"Showing {len(results)} songs from your setlist, ranked by BLI risk.")

        # Build display table
        display_df = results[["song_name", "bli_prob", "setlist_freq", "popularity"]].copy()
        display_df.columns = ["Song", "BLI Risk Score", "Setlist Freq", "Popularity"]
        display_df["Risk Level"] = display_df["BLI Risk Score"].apply(risk_label)
        display_df["Song"] = display_df["Song"].str.title()
        display_df["BLI Risk Score"] = display_df["BLI Risk Score"].apply(lambda x: f"{x:.1%}")
        display_df["Setlist Freq"] = display_df["Setlist Freq"].apply(lambda x: f"{x:.2f}")

        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Summary")
        high   = (results["bli_prob"] >= 0.7).sum()
        medium = ((results["bli_prob"] >= 0.4) & (results["bli_prob"] < 0.7)).sum()
        low    = (results["bli_prob"] < 0.4).sum()

        st.metric("High Risk Songs",   high,   delta=None)
        st.metric("Medium Risk Songs", medium, delta=None)
        st.metric("Low Risk Songs",    low,    delta=None)

        st.markdown("---")
        st.markdown("**Worst BLI Offender:**")
        worst = results.iloc[0]
        st.markdown(f"### {worst['song_name'].title()}")
        st.markdown(f"BLI Score: **{worst['bli_prob']:.1%}**")

    st.divider()

    # --- Bar chart: BLI scores ---
    st.subheader("BLI Risk by Song")
    fig = px.bar(
        results,
        x="song_name",
        y="bli_prob",
        color="bli_prob",
        color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
        range_color=[0, 1],
        labels={"song_name": "Song", "bli_prob": "BLI Risk Score"},
        title=f"BLI Risk Scores - {artist}",
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        showlegend=False,
        yaxis_range=[0, 1],
        yaxis_tickformat=".0%",
    )
    fig.add_hline(y=0.7, line_dash="dash", line_color=COLOR_HIGH,
                  annotation_text="High Risk Threshold")
    fig.add_hline(y=0.4, line_dash="dash", line_color=COLOR_MEDIUM,
                  annotation_text="Medium Risk Threshold")
    st.plotly_chart(fig, use_container_width=True)

    # --- Feature breakdown for top BLI song ---
    st.subheader("Audio Feature Breakdown - Highest BLI Song")
    st.markdown(
        f"Radar chart showing the audio profile of **{worst['song_name'].title()}**, "
        f"the song with the highest predicted BLI risk."
    )

    radar_features = [
        "danceability", "energy", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence"
    ]
    radar_vals = [float(worst[f]) for f in radar_features]

    fig2 = go.Figure(go.Scatterpolar(
        r=radar_vals + [radar_vals[0]],
        theta=radar_features + [radar_features[0]],
        fill="toself",
        line_color=COLOR_HIGH,
    ))
    fig2.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
    )
    st.plotly_chart(fig2, use_container_width=True)

    # --- Footer ---
    st.divider()
    st.caption(
        "BLI Project | Data: Hugging Face spotify-tracks-dataset + Setlist.fm | "
        "Model: Random Forest (CV Accuracy: ~83%, ROC AUC: ~0.86)"
    )


if __name__ == "__main__":
    main()

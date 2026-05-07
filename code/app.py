"""
BLI Project - Streamlit Demo App
==================================
Bathroom Line Index (BLI) Predictor
 CSC 4641 001 Term Spring 2026 NLP CONCERT ENGAGEMENT PREDICTOR SYSTEM
 J.Jones T.Kettner
 MSOE
 Professor Jones

WHAT THIS APP DOES:
    Given an artist and their setlist, predicts which songs are most likely
    to cause audience members to leave for a bathroom break.

HOW IT WORKS:
    1. User selects an artist and inputs a setlist (or uses the auto-generated one)
    2. App looks up each song's audio features + Reddit sentiment from merged_features.csv
    3. Loads the trained Random Forest model from model/model.pkl
    4. Predicts BLI risk (0=low, 1=high) and probability for each song
    5. Displays results ranked from highest to lowest BLI risk

MODEL:
    - Random Forest Classifier trained on Spotify audio features + TextBlob NLP sentiment
    - Target: setlist_freq == 0 -> high BLI risk (song rarely played live)
    - Audio features (12): danceability, energy, loudness, speechiness, acousticness,
                           instrumentalness, liveness, valence, tempo, key, mode, popularity
    - NLP features (5):    sentiment_mean, subjectivity_mean, mention_count,
                           positive_ratio, negative_ratio

NLP COMPONENT:
    Reddit comments from artist subreddits processed by reddit_processor.py
    using TextBlob sentiment analysis. TextBlob adds subjectivity scoring --
    measuring how opinionated fan comments are, not just positive/negative.

DATA SOURCES:
    - Audio features: maharshipandya/spotify-tracks-dataset (Hugging Face)
    - Setlist frequency: Setlist.fm API via setlist_collector.py
    - Reddit sentiment: TextBlob analysis of artist subreddit comments

USAGE:
    streamlit run app.py

REQUIREMENTS:
    pip install streamlit pandas scikit-learn plotly textblob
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

MODEL_PATH = "model/model.pkl"
DATA_PATH  = "data/merged_features.csv"

# Must match FEATURE_COLS in train.py exactly
FEATURE_COLS = [
    # Audio features (12)
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "key", "mode",
    "popularity",
    # TextBlob NLP features (5)
    "sentiment_mean",
    "subjectivity_mean",
    "mention_count",
    "positive_ratio",
    "negative_ratio",
]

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

COLOR_LOW    = "#2ecc71"
COLOR_MEDIUM = "#f39c12"
COLOR_HIGH   = "#e74c3c"


# ---------------------------------------------------------------------------
# DATA + MODEL LOADING
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """
    Load trained Random Forest model from disk.
    Cached so it only loads once per session.
    """
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model not found at {MODEL_PATH}. Run train.py first.")
        st.stop()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    """
    Load merged features dataset from disk.
    Cached so CSV only reads once per session.
    """
    if not os.path.exists(DATA_PATH):
        st.error(f"Data not found at {DATA_PATH}.")
        st.stop()
    df = pd.read_csv(DATA_PATH)
    df["song_name"] = df["song_name"].str.lower().str.strip()
    return df


def get_artist_songs(df: pd.DataFrame, artist: str) -> pd.DataFrame:
    return df[df["artist"] == artist].copy()


def predict_bli(model, df_songs: pd.DataFrame) -> pd.DataFrame:
    """
    Run BLI predictions for a set of songs.
    Uses predict_proba() for continuous risk score rather than binary prediction.
    """
    X = df_songs[FEATURE_COLS].fillna(0)
    df_songs = df_songs.copy()
    df_songs["bli_prob"]  = model.predict_proba(X)[:, 1].round(3)
    df_songs["bli_label"] = model.predict(X)
    df_songs = df_songs.sort_values("bli_prob", ascending=False).reset_index(drop=True)
    return df_songs


def risk_label(prob: float) -> str:
    if prob >= 0.7:   return "HIGH"
    elif prob >= 0.4: return "MEDIUM"
    else:             return "LOW"


def sentiment_label(score: float) -> str:
    if score >= 0.3:    return "Very Positive"
    elif score >= 0.05: return "Positive"
    elif score <= -0.3: return "Very Negative"
    elif score <= -0.05: return "Negative"
    else:               return "Neutral"


def subjectivity_label(score: float) -> str:
    if score >= 0.7:    return "Very Opinionated"
    elif score >= 0.4:  return "Opinionated"
    elif score >= 0.2:  return "Somewhat Objective"
    else:               return "Objective/Factual"


# ---------------------------------------------------------------------------
# APP
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="BLI - Bathroom Line Index",
        page_icon="🚽",
        layout="wide",
    )

    model = load_model()
    df    = load_data()

    # --- Header ---
    st.title("🚽 Bathroom Line Index (BLI)")
    st.markdown(
        """
        **When does a crowd disengage?**

        The BLI model combines Spotify audio features with Reddit fan sentiment
        (TextBlob NLP) and Setlist.fm play frequency to predict which songs in a
        concert setlist carry the highest bathroom break risk.

        > A high BLI score = song rarely played live + low fan sentiment
        > + low mention count in concert discussions.
        """
    )
    st.divider()

    # --- Sidebar ---
    st.sidebar.header("Controls")
    artist = st.sidebar.selectbox("Select Artist", options=AVAILABLE_ARTISTS, index=0)

    artist_songs = get_artist_songs(df, artist)
    if artist_songs.empty:
        st.warning(f"No data found for {artist}.")
        return

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Setlist** (one song per line)")

    default_setlist = "\n".join(
        artist_songs.sort_values("popularity", ascending=False)["song_name"].tolist()
    )
    setlist_input = st.sidebar.text_area("Songs", value=default_setlist, height=300)

    input_songs = [s.strip().lower() for s in setlist_input.strip().split("\n") if s.strip()]
    setlist_df  = artist_songs[artist_songs["song_name"].isin(input_songs)].copy()

    if setlist_df.empty:
        st.warning("None of the entered songs were found in the dataset.")
        return

    not_found = set(input_songs) - set(setlist_df["song_name"].tolist())
    if not_found:
        st.sidebar.warning(f"Not found: {', '.join(not_found)}")

    results = predict_bli(model, setlist_df)
    worst   = results.iloc[0]

    # --- Results table ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"BLI Predictions for {artist}")

        display_df = results[[
            "song_name", "bli_prob", "setlist_freq",
            "popularity", "sentiment_mean", "subjectivity_mean", "mention_count"
        ]].copy()

        display_df.columns = [
            "Song", "BLI Risk", "Setlist Freq",
            "Popularity", "Sentiment", "Subjectivity", "Mentions"
        ]
        display_df["Risk Level"]   = display_df["BLI Risk"].apply(risk_label)
        display_df["Sent. Label"]  = display_df["Sentiment"].apply(sentiment_label)
        display_df["Subj. Label"]  = display_df["Subjectivity"].apply(subjectivity_label)
        display_df["Song"]         = display_df["Song"].str.title()
        display_df["BLI Risk"]     = display_df["BLI Risk"].apply(lambda x: f"{x:.1%}")
        display_df["Setlist Freq"] = display_df["Setlist Freq"].apply(lambda x: f"{x:.2f}")
        display_df["Sentiment"]    = display_df["Sentiment"].apply(lambda x: f"{x:+.3f}")
        display_df["Subjectivity"] = display_df["Subjectivity"].apply(lambda x: f"{x:.3f}")
        display_df["Mentions"]     = display_df["Mentions"].astype(int)

        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Summary")
        high   = (results["bli_prob"] >= 0.7).sum()
        medium = ((results["bli_prob"] >= 0.4) & (results["bli_prob"] < 0.7)).sum()
        low    = (results["bli_prob"] < 0.4).sum()
        st.metric("High Risk Songs",   high)
        st.metric("Medium Risk Songs", medium)
        st.metric("Low Risk Songs",    low)
        st.markdown("---")
        st.markdown("**Worst BLI Offender:**")
        st.markdown(f"### {worst['song_name'].title()}")
        st.markdown(f"BLI Score: **{worst['bli_prob']:.1%}**")
        st.markdown(f"Sentiment: **{worst['sentiment_mean']:+.3f}** ({sentiment_label(worst['sentiment_mean'])})")
        st.markdown(f"Subjectivity: **{worst['subjectivity_mean']:.3f}** ({subjectivity_label(worst['subjectivity_mean'])})")
        st.markdown(f"Reddit Mentions: **{int(worst['mention_count'])}**")

    st.divider()

    # --- BLI bar chart ---
    st.subheader("BLI Risk by Song")
    fig = px.bar(
        results, x="song_name", y="bli_prob",
        color="bli_prob",
        color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
        range_color=[0, 1],
        labels={"song_name": "Song", "bli_prob": "BLI Risk Score"},
        title=f"BLI Risk Scores - {artist}",
    )
    fig.update_layout(xaxis_tickangle=-45, showlegend=False,
                      yaxis_range=[0, 1], yaxis_tickformat=".0%")
    fig.add_hline(y=0.7, line_dash="dash", line_color=COLOR_HIGH,
                  annotation_text="High Risk Threshold")
    fig.add_hline(y=0.4, line_dash="dash", line_color=COLOR_MEDIUM,
                  annotation_text="Medium Risk Threshold")
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --- Reddit NLP Panel ---
    st.subheader("💬 Reddit Fan Sentiment (TextBlob NLP)")
    st.markdown(
        """
        TextBlob sentiment analysis of fan comments from artist subreddits.
        Unlike VADER, TextBlob adds **subjectivity scoring** — measuring how opinionated
        comments are. Highly opinionated fan comments are stronger BLI signal than
        neutral factual mentions.

        > **Sentiment:** -1.0 (negative) to +1.0 (positive)
        > **Subjectivity:** 0.0 (objective/factual) to 1.0 (very opinionated)
        """
    )

    nlp_col1, nlp_col2 = st.columns(2)

    with nlp_col1:
        # Sentiment vs BLI scatter
        fig3 = px.scatter(
            results,
            x="sentiment_mean", y="bli_prob",
            size="mention_count",
            color="bli_prob",
            color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
            range_color=[0, 1],
            hover_name=results["song_name"].str.title(),
            hover_data={
                "sentiment_mean":    ":.3f",
                "subjectivity_mean": ":.3f",
                "bli_prob":          ":.1%",
                "mention_count":     True,
            },
            labels={
                "sentiment_mean": "Reddit Sentiment (TextBlob)",
                "bli_prob":       "BLI Risk Score",
                "mention_count":  "Mentions",
            },
            title="Reddit Sentiment vs BLI Risk",
        )
        fig3.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig3, use_container_width=True)

    with nlp_col2:
        # Subjectivity vs sentiment scatter
        fig4 = px.scatter(
            results,
            x="subjectivity_mean", y="sentiment_mean",
            size="mention_count",
            color="bli_prob",
            color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
            range_color=[0, 1],
            hover_name=results["song_name"].str.title(),
            labels={
                "subjectivity_mean": "Subjectivity (how opinionated)",
                "sentiment_mean":    "Sentiment",
                "mention_count":     "Mentions",
            },
            title="Subjectivity vs Sentiment (colored by BLI risk)",
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # --- Audio radar for worst BLI song ---
    st.subheader("Audio Feature Breakdown - Highest BLI Song")
    st.markdown(
        f"Radar chart showing the audio profile of **{worst['song_name'].title()}**"
    )
    radar_features = [
        "danceability", "energy", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence"
    ]
    radar_vals = [float(worst[f]) for f in radar_features]
    fig5 = go.Figure(go.Scatterpolar(
        r=radar_vals + [radar_vals[0]],
        theta=radar_features + [radar_features[0]],
        fill="toself", line_color=COLOR_HIGH,
    ))
    fig5.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.divider()
    st.caption(
        "BLI Project | Audio: Hugging Face spotify-tracks-dataset + Setlist.fm | "
        "NLP: TextBlob sentiment on Reddit concert discussions | "
        "Model: Random Forest (CV F1: ~89%, ROC AUC: ~0.94)"
    )


if __name__ == "__main__":
    main()

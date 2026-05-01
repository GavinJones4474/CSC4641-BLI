# BLI Project — Tools, Techniques, and Algorithms

## Overview

The Bathroom Line Index (BLI) is an NLP and machine learning pipeline designed to predict audience disengagement during live concerts by ranking songs in a setlist by their likelihood of triggering a bathroom break. The system integrates three independent data sources — Spotify audio features, Setlist.fm play frequency data, and Reddit fan sentiment — into a unified feature set that feeds a Random Forest classifier. The result is a continuous BLI risk score per song, served through an interactive Streamlit web application.

---

## 1. Data Collection

### 1.1 Setlist.fm REST API

Used to collect live concert setlist data for 10 target artists. For each artist, the MusicBrainz ID (mbid) is resolved via the artist search endpoint, then up to 20 recent setlists are fetched and parsed. Song play counts are normalized within each artist to a [0,1] frequency score.

**Why chosen:** Setlist.fm is the most comprehensive crowd-sourced concert database available. The mbid lookup prevents artist name collision — searching "Rush" without mbid resolution returns unrelated artists. Normalization within artist accounts for catalog size differences between artists.

**Pseudocode:**
```
FOR each artist in ARTISTS:
    mbid = search_setlistfm(artist_name)    // exact name match
    setlists = fetch_setlists(mbid, limit=20)
    song_counts = count_appearances(setlists)
    normalized_freq = song_counts / max(song_counts)
    SAVE to setlist_features.csv
```

---

### 1.2 Hugging Face Dataset (Spotify Audio Features)

Used as a substitute for the Spotify Web API, which deprecated the `/v1/audio-features` endpoint for new developer accounts in November 2024. The dataset (`maharshipandya/spotify-tracks-dataset`) contains 114,000 pre-collected tracks with identical audio features.

**Why chosen:** The Spotify audio features endpoint was the intended data source. The Hugging Face dataset contains identical features collected prior to the deprecation, making it a valid and reproducible substitute. Using a publicly hosted dataset also removes API credential requirements for anyone reproducing the work.

**Features collected:**
- `danceability` — suitability for dancing (0–1)
- `energy` — intensity and activity (0–1)
- `valence` — musical positiveness (0–1)
- `acousticness` — confidence of being acoustic (0–1)
- `instrumentalness` — predicts no vocals (0–1)
- `liveness` — presence of live audience (0–1)
- `speechiness` — presence of spoken words (0–1)
- `loudness` — overall loudness in dB, normalized to (0–1)
- `tempo` — BPM, normalized to (0–1)
- `key` — musical key 0–11, normalized to (0–1)
- `mode` — major (1) or minor (0)
- `popularity` — Spotify streaming popularity score (0–1)

**Pseudocode:**
```
dataset = load_dataset("maharshipandya/spotify-tracks-dataset")
FOR each artist in ARTISTS:
    tracks = filter(dataset, artist_name contains artist)
    SAVE audio features to spotify_features.csv
```

---

### 1.3 Reddit PRAW Scraper

Scrapes artist-specific subreddits for concert discussion posts and comments using a custom Python script (`reddit_scraper_gj.py`). Posts are filtered by live music keywords before collection. Comments are stripped of PII (author, timestamp) before storage.

**Why chosen:** Reddit contains rich fan language about concert experiences — direct mentions of specific songs in live contexts, emotional reactions, and engagement signals that structured data sources cannot capture. No API key is required beyond basic Reddit credentials. Rate limiting with exponential backoff prevents IP banning.

**Pseudocode:**
```
FOR each artist, subreddit in SUBREDDITS:
    FOR each query in SEARCH_QUERIES:
        posts = search_subreddit(subreddit, query)
        FOR each post that contains LIVE_KEYWORDS:
            comments = fetch_comments(post_id, limit=20)
            SAVE stripped comments to reddit_live_music.json
```

**Data collected:** 9 artists, 993 posts, 7,719 comments

---

## 2. NLP Component

### 2.1 TextBlob Sentiment Analysis

Processes Reddit comments to extract per-song sentiment scores. For each song, all comments mentioning the song name are identified via case-insensitive substring matching. TextBlob computes polarity (−1.0 to +1.0) and subjectivity (0.0 to 1.0) for each comment. Scores are aggregated across all mentions to produce per-song NLP features.

**Why TextBlob over VADER:**

VADER is a lexicon-based tool that matches individual words to pre-assigned sentiment scores. It does not understand context or negation well — "I can't believe they didn't play Everlong" would score negatively despite expressing strong desire to hear the song live. TextBlob uses a Naive Bayes classifier trained on movie reviews, providing better contextual understanding. Critically, TextBlob adds subjectivity scoring, which VADER lacks entirely. Highly opinionated fan comments about a song in concert context are stronger BLI signal than neutral factual mentions — a distinction VADER cannot make.

In testing, switching from VADER to TextBlob improved F1 from 82.1% to 89.1% and reduced score variance from ±7.1% to ±3.7%, confirming the upgrade was meaningful.

**TextBlob scores:**
- `polarity` : −1.0 (most negative) to +1.0 (most positive)
- `subjectivity` : 0.0 (objective/factual) to 1.0 (very opinionated)

**Pseudocode:**
```
FOR each song in merged_features:
    mentions = [c for c in artist_comments if song_name in c.lower()]
    FOR each mention:
        polarity     = TextBlob(mention).sentiment.polarity
        subjectivity = TextBlob(mention).sentiment.subjectivity
    sentiment_mean    = mean(polarities)
    subjectivity_mean = mean(subjectivities)
    positive_ratio    = count(polarity > 0.05) / total_mentions
    negative_ratio    = count(polarity < -0.05) / total_mentions
    SAVE to reddit_features.csv
```

**NLP features produced per song:**

| Feature | Description |
|---|---|
| `sentiment_mean` | Average polarity across all mentions |
| `subjectivity_mean` | Average subjectivity across all mentions |
| `mention_count` | Number of comments mentioning this song |
| `positive_ratio` | Fraction of mentions with polarity > 0.05 |
| `negative_ratio` | Fraction of mentions with polarity < −0.05 |

---

## 3. Feature Engineering and Merge Strategy

### 3.1 Left Join Merge

All three data sources are joined on `song_name` (lowercase normalized) and `artist` using a pandas left join, keeping all 144 Spotify songs as the base. Songs without setlist data receive `setlist_freq = 0`. Songs without Reddit data receive neutral sentiment defaults of 0.0.

**Why left join over inner join:** An inner join on all three sources reduced the dataset to only 34 songs — too few for reliable model training. The left join preserves all 144 songs while treating absence of setlist evidence as a meaningful signal. A song with no recorded setlist appearances is unlikely to be played live, which maps directly to high BLI risk.

### 3.2 Label Definition

```python
bli_label = 1 if setlist_freq == 0 else 0
# 1 = high BLI risk  (never played live)
# 0 = low BLI risk   (confirmed live song)
```

**Why binary classification over regression:** The setlist frequency signal is sparse — most songs are either confirmed live songs or completely absent. A regression target would imply fine-grained distinctions between frequency values that a 20-setlist sample size cannot reliably support.

**Label distribution:**
- High BLI risk (label = 1): 110 songs (76%)
- Low BLI risk  (label = 0): 34 songs (24%)

### 3.3 Final Feature Set (17 features)

```
Audio (12):  danceability, energy, loudness, speechiness, acousticness,
             instrumentalness, liveness, valence, tempo, key, mode, popularity

NLP   (5):   sentiment_mean, subjectivity_mean, mention_count,
             positive_ratio, negative_ratio
```

---

## 4. Machine Learning Algorithm

### 4.1 Random Forest Classifier

An ensemble method that builds multiple decorrelated decision trees and aggregates their predictions via majority vote. Each tree is trained on a random bootstrap sample of the data with a random subset of features considered at each split (sqrt of total features by default).

**Why Random Forest:**
- Handles small datasets well — 144 songs is insufficient for deep neural networks but suitable for tree-based methods
- Robust to imbalanced classes when combined with `class_weight="balanced"`, which inversely weights classes by frequency
- Produces feature importance rankings as a byproduct of training, providing interpretability
- No feature scaling required — tree splits are threshold-based, not distance-based
- Resistant to overfitting through ensemble averaging and controlled tree depth

**Hyperparameters:**

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 100 | Sufficient for stable ensemble on small data |
| `max_depth` | 5 | Shallow trees prevent overfitting on 144 samples |
| `min_samples_leaf` | 3 | Prevents single-sample leaves |
| `class_weight` | balanced | Compensates for 110/34 class imbalance |
| `random_state` | 42 | Fixed seed ensures reproducibility |

**Pseudocode:**
```
FOR i in range(100):  // build 100 trees
    bootstrap_sample = random_sample_with_replacement(X, y)
    tree[i] = build_decision_tree(
        bootstrap_sample,
        max_depth=5,
        min_samples_leaf=3,
        feature_subset=sqrt(n_features)
    )

PREDICT(song):
    votes = [tree[i].predict(song) for i in range(100)]
    return majority_vote(votes)       // binary label 0 or 1
    return mean(probability(votes))   // continuous BLI risk score
```

**Feature importances (post-training):**

| Feature | Importance | Type |
|---|---|---|
| mention_count | 25.8% | NLP |
| sentiment_mean | 23.5% | NLP |
| positive_ratio | 16.9% | NLP |
| negative_ratio | 8.6% | NLP |
| popularity | 4.7% | Audio |
| energy | 4.1% | Audio |
| instrumentalness | 3.6% | Audio |
| remaining 9 features | 12.8% | Audio |

NLP features account for 74.8% of total model importance, confirming that Reddit sentiment is the dominant predictive signal.

---

## 5. Evaluation Method

### 5.1 5-Fold Stratified Cross-Validation

The dataset is split into 5 equal folds, preserving the class distribution (110/34 ratio) in each fold. The model trains on 4 folds and tests on the held-out fold, rotating 5 times so every song is tested exactly once.

**Why stratified:** Random splits risk placing all low-risk songs in one fold, making that fold's evaluation unreliable. Stratification guarantees each fold reflects the true class imbalance.

**Why 5-fold over 10-fold:** With 144 songs, 10-fold produces test sets of ~14 songs containing as few as 3 low-risk examples — too few for statistically reliable per-fold F1 computation. 5-fold produces test sets of ~29 songs with ~7 low-risk examples, providing more stable fold-level estimates.

**Why F1 over accuracy:** Accuracy is misleading on imbalanced data. A naive classifier predicting "high risk" for every song would achieve 76% accuracy (110/144) without learning anything. F1 (weighted) balances precision and recall across both classes, penalizing models that ignore the minority class.

**Results:**

| Metric | Score | Variance |
|---|---|---|
| Accuracy | 88.9% | ±3.4% |
| F1 (weighted) | 89.1% | ±3.7% |
| ROC AUC | 94.5% | ±4.9% |

**Improvement over VADER baseline:**

| Metric | VADER | TextBlob | Delta |
|---|---|---|---|
| Accuracy | 82.7% | 88.9% | +6.2% |
| F1 | 82.1% | 89.1% | +7.0% |
| ROC AUC | 86.3% | 94.5% | +8.2% |

---

## 6. Deployment

### 6.1 Streamlit Web Application

The trained model is serialized as a binary pickle file (`model.pkl`) and loaded at runtime by the Streamlit app (`app.py`). The app accepts artist and setlist inputs, runs `predict_proba()` to generate continuous BLI risk scores, and renders interactive Plotly visualizations.

**Visualizations:**
- Results table — songs ranked by BLI risk with sentiment and mention count columns
- BLI bar chart — risk scores per song with HIGH/MEDIUM/LOW threshold lines
- Reddit sentiment scatter — polarity vs BLI risk, bubble size = mention count
- Subjectivity scatter — how opinionated comments are vs sentiment
- Audio radar chart — feature profile of the highest BLI risk song

**Why Streamlit:** Streamlit converts Python scripts directly into interactive web applications without requiring HTML, CSS, or JavaScript. The entire frontend is maintained as pure Python, consistent with the team's skill set. `@st.cache_resource` and `@st.cache_data` decorators prevent model and data reloading on each user interaction.

---

## 7. Summary Table

| Component | Tool | Why Chosen |
|---|---|---|
| Audio features | Hugging Face dataset | Spotify API deprecated Nov 2024 |
| Setlist data | Setlist.fm REST API | Most comprehensive live concert database |
| Fan sentiment collection | Reddit PRAW | Direct fan language in concert contexts |
| NLP processing | TextBlob | Adds subjectivity scoring over VADER |
| Merge strategy | pandas left join | Preserves all 144 songs, treats absence as signal |
| Classifier | Random Forest | Small dataset, imbalanced classes, interpretable |
| Evaluation | 5-fold stratified CV | Honest estimate, preserves class ratio per fold |
| Deployment | Streamlit + Plotly | Pure Python, no frontend skills required |

---

*BLI Project — NLP/ML Prototype*
*Stack: Python · scikit-learn · TextBlob · Streamlit · Plotly · Setlist.fm API · Hugging Face*

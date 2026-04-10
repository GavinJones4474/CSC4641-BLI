
# BLI Project - Bathroom Line Index
## Prototype Demo Instructions

---

## What This Is
The Bathroom Line Index (BLI) predicts which songs in a concert setlist are most
likely to cause audience members to disengage with live performance aka leave for a bathroom break, grab a beer or check the merch booth.

It uses Spotify audio features (danceability, energy, valence, etc.) and historical
setlist data from Setlist.fm to train a Random Forest classifier. The result is an
interactive web app where you select an artist and see their songs ranked by BLI risk.

---

## Assumptions
- Python 3.x is installed on your machine
- Internet connection is available (first run only, to install packages)
- Windows OS (run.bat is a Windows batch file)

---

## Quickstart - How to Run the Prototype

### Option A: Double-click (easiest)
1. Unzip the submission folder
2. Open the `code\` folder
3. Double-click **run.bat**
4. A browser tab opens automatically at http://localhost:8501

### Option B: Command line
1. Open Command Prompt or Anaconda Prompt
2. Navigate to the `code\` folder:
   ```
   cd path\to\code
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Run the app:
   ```
   python -m streamlit run app.py
   ```
5. Open http://localhost:8501 in your browser

**Note:** If `python` is not recognized, use the full Anaconda path:
```
C:\Users\yourname\anaconda3\python.exe -m streamlit run app.py
```

---

## How to Feed Test Data Into the System

The system accepts test data in two ways:

### Method 1: Use the built-in artist selector (recommended)
1. Open the app
2. Use the **dropdown** in the left sidebar to select an artist
3. The app automatically loads that artist's songs as the test setlist
4. Results appear immediately

### Method 2: Paste a custom setlist
1. Open the app
2. Select an artist from the dropdown
3. In the **Songs** text box on the left sidebar, delete the existing songs
4. Type or paste your own setlist, one song per line, for example:
   ```
   everlong
   best of you
   learn to fly
   times like these
   all my life
   ```
5. Songs must match names in the dataset (lowercase, no punctuation differences)
6. Songs not found in the dataset will be flagged with a warning

### Test Data Included
The file `data/merged_features.csv` is the full training and test dataset.
It contains 144 songs across 8 artists with all audio features and BLI labels.
Cross-validation results are in `model/cv_results.csv`.

---

## How to Interpret the Output

### BLI Risk Score
Each song receives a BLI score from 0.0 to 1.0:

| Score Range | Risk Level | Meaning                                          |
|-------------|------------|--------------------------------------------------|
| 0.0 - 0.4   | LOW        | Song is likely to be played live, audience stays |
| 0.4 - 0.7   | MEDIUM     | Moderate bathroom break risk                     |
| 0.7 - 1.0   | HIGH       | Song rarely played live, audience likely to leave|

### Output Panels
- **Results table** - all songs ranked highest to lowest BLI risk
- **Summary panel** - count of high/medium/low risk songs, worst offender
- **Bar chart** - visual BLI scores for all songs with risk thresholds marked
- **Radar chart** - audio feature profile of the highest risk song

### What HIGH BLI Risk Means
A high BLI score means the model predicts this song:
- Is rarely or never played in live setlists (setlist_freq = 0)
- Has audio characteristics associated with lower live performance likelihood
  (e.g. high acousticness, low energy, high instrumentalness)

---

## Available Artists
The current prototype includes data for:
- Bruno Mars
- Emperor
- Foo Fighters
- Gorillaz
- Iron Maiden
- Justice
- Rush
- Taylor Swift

Note: Bloc Party and Magic Sword are not yet in the dataset due to data
availability limitations. They will be added in a future iteration.

---

## Model Performance
The Random Forest model was evaluated using 5-fold stratified cross-validation:

| Metric         | Score           |
|----------------|-----------------|
| Accuracy       | 82.7% +/- 7.8%  |
| F1 (weighted)  | 82.1% +/- 7.1%  |
| ROC AUC        | 86.3% +/- 8.2%  |

- Training set size: 144 songs across 8 artists
- Cross-validation folds: 5 (stratified to preserve class balance)
- Full CV results per fold: see `model/cv_results.csv`
- Feature importances: see `model/feature_importance.csv`

Features used: danceability, energy, loudness, speechiness, acousticness,
instrumentalness, liveness, valence, tempo, key, mode, popularity

---

## How to Rebuild the Model from Scratch (optional)

The model is pre-built and included as `model/model.pkl` -- you do not need
to retrain it to run the demo. If you want to retrain:

1. Open Command Prompt from the `code\` folder
2. Run:
   ```
   python train.py
   ```
3. This overwrites `model/model.pkl` with a freshly trained model
4. Restart the app to pick up the new model

---

## Submission Contents

```
code\
    run.bat                       Launch script (double-click to run)
    app.py                        Streamlit web app
    train.py                      Model training script
    setlist_collector.py          Setlist.fm data collection script
    requirements.txt              Python dependencies
    README.md                     This file
    .env.template                 API key template (safe to share)
    data\
        merged_features.csv       Training data (Spotify + Setlist joined)
        spotify_features.csv      Raw Spotify audio features
        setlist_features.csv      Raw setlist frequency data
    model\
        model.pkl                 Trained Random Forest model (binary)
        cv_results.csv            Cross-validation scores per fold
        feature_importance.csv    Feature importance rankings
```

---

## Data Sources
- **Audio features**: maharshipandya/spotify-tracks-dataset (Hugging Face)
  114,000 pre-collected Spotify tracks. No API key required.
  https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset

- **Setlist frequency**: Setlist.fm API via setlist_collector.py
  Fetches recent setlists per artist, computes normalized play frequency.

---

## Troubleshooting

**App opens but shows no data**
Make sure you are running from inside the `code\` folder, not a parent folder.

**Model not found error**
Run `python train.py` first to regenerate `model/model.pkl`.

**Songs not found warning**
Song names must be lowercase and match the dataset exactly.
Check spelling against the auto-populated setlist for that artist.

---

## Team
- Data collection: Spotify (Hugging Face), Setlist.fm API
- Reddit sentiment data: Gavin (PRAW pipeline - to be integrated)
- Model: Random Forest via scikit-learn
- App: Streamlit + Plotly
BLI.MD
Displaying BLI.MD.

# BLI Project - Bathroom Line Index
## Prototype Demo Instructions

---

## What This Is
The Bathroom Line Index (BLI) predicts which songs in a concert setlist are most
likely to cause audience members to leave for a bathroom break.

It uses Spotify audio features (danceability, energy, valence, etc.) and historical
setlist data from Setlist.fm to train a Random Forest classifier. The result is an
interactive web app where you can select an artist and see their songs ranked by
BLI risk.

---

## What You Need Before Starting

1. **Windows machine with Anaconda installed**
   Download from: https://www.anaconda.com/download

2. **The project folder**
   Everything should be in one folder, for example:
   ```
   C:\Users\lazer\BLI_project\
   ```
   The folder must contain:
   ```
   BLI_project\
       app.py
       train.py
       setlist_collector.py
       lastfm_collector.py
       data\
           merged_features.csv
           spotify_features.csv
           setlist_features.csv
       model\
           model.pkl
           cv_results.csv
           feature_importance.csv
   ```

---

## Step 1 - Open Anaconda Prompt

Do NOT use regular Command Prompt or PowerShell.
Open **Anaconda Prompt** from the Start Menu.

---

## Step 2 - Navigate to the Project Folder

In Anaconda Prompt, type:
```
cd C:\Users\lazer\BLI_project
```
Press Enter.

---

## Step 3 - Install Dependencies

Run this once. It installs everything the app needs:
```
pip install streamlit plotly scikit-learn pandas
```
Wait for it to finish.

---

## Step 4 - Run the App

```
python -m streamlit run app.py
```

A browser tab will open automatically at http://localhost:8501

If the browser does not open, copy and paste that URL manually.

---

## Step 5 - Using the App

1. Use the **dropdown** on the left sidebar to select an artist
2. The setlist auto-populates with all known songs for that artist
3. Edit the setlist manually if you want to test specific songs
4. Songs are ranked by BLI risk score (highest risk at the top)
5. The bar chart shows risk scores for all songs
6. The radar chart shows the audio profile of the highest risk song

**Risk levels:**
- GREEN  = Low BLI risk  (song likely to be played, audience stays)
- ORANGE = Medium BLI risk
- RED    = High BLI risk (song rarely played live, audience may leave)

---

## Step 6 - Stopping the App

Go back to Anaconda Prompt and press **Ctrl + C** to stop the server.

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

Note: Bloc Party and Magic Sword are not yet in the dataset. They will be
added once Last.fm API access is approved.

---

## Model Performance
The Random Forest model was evaluated using 5-fold stratified cross-validation:

| Metric         | Score         |
|----------------|---------------|
| Accuracy       | 82.7% +/- 7.8% |
| F1 (weighted)  | 82.1% +/- 7.1% |
| ROC AUC        | 86.3% +/- 8.2% |

Training set size: 144 songs across 8 artists
Features used: danceability, energy, loudness, speechiness, acousticness,
               instrumentalness, liveness, valence, tempo, key, mode, popularity

---

## Data Sources
- **Audio features**: maharshipandya/spotify-tracks-dataset (Hugging Face)
  114,000 pre-collected Spotify tracks. No API key required.
  https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset

- **Setlist frequency**: Setlist.fm API via setlist_collector.py
  Fetches recent setlists per artist and computes normalized play frequency.
  Requires SETLISTFM_API_KEY in .env file.

---

## How to Rebuild the Model from Scratch

If you want to retrain the model (not required to run the demo):

1. Make sure data/merged_features.csv exists
2. In Anaconda Prompt from the project folder, run:
   ```
   python train.py
   ```
3. This overwrites model/model.pkl with a freshly trained model
4. Restart the app to pick up the new model

---

## Project Files Explained

| File                    | Purpose                                          |
|-------------------------|--------------------------------------------------|
| app.py                  | Streamlit web app -- run this for the demo       |
| train.py                | Trains the Random Forest model, saves model.pkl  |
| setlist_collector.py    | Fetches setlist data from Setlist.fm API         |
| lastfm_collector.py     | Fetches audio features from Last.fm API          |
| data/merged_features.csv| Training-ready dataset (Spotify + Setlist joined)|
| data/spotify_features.csv| Audio features from Hugging Face dataset        |
| data/setlist_features.csv| Setlist frequency data from Setlist.fm          |
| model/model.pkl         | Trained Random Forest model (binary file)        |
| model/cv_results.csv    | Cross-validation scores per fold                 |
| model/feature_importance.csv | Feature importance rankings from the model |

---

## Troubleshooting

**'streamlit' is not recognized**
Use the full Anaconda path:
```
C:\Users\lazer\anaconda3\python.exe -m streamlit run app.py
```

**App opens but shows no data**
Make sure you are running from inside the BLI_project folder.
Check with:
```
cd C:\Users\lazer\BLI_project
```
Then run the app again.

**Model not found error**
Run train.py first:
```
python train.py
```

---

## Team
- Data collection: Spotify (Hugging Face), Setlist.fm API
- Reddit sentiment data: Gavin (PRAW pipeline -- to be integrated)
- Model: Random Forest via scikit-learn
- App: Streamlit + Plotly

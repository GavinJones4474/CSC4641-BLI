"""
BLI Project - Spotify Audio Feature Collector
=============================================
Collects audio features for all songs by the target artist list.
Output: data/spotify_features.csv

Usage:
    python spotify_collector.py

Requirements:
    pip install requests python-dotenv pandas
"""

import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

ARTISTS = [
    "Gorillaz",
    "Bloc Party",
    "Foo Fighters",
    "Rush",
    "Taylor Swift",
    "Bruno Mars",
    "Emperor",
    "Iron Maiden",
    "Magic Sword",
    "Justice",
]

AUDIO_FEATURE_COLS = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
    "key",
    "mode",
]

OUTPUT_PATH = "data/spotify_features.csv"
MAX_ALBUMS_PER_ARTIST = 10
TRACKS_PER_ALBUM_LIMIT = 50
FEATURES_BATCH_SIZE = 50
REQUEST_DELAY = 0.2


# ---------------------------------------------------------------------------
# CLIENT
# ---------------------------------------------------------------------------

class SimpleSpotify:
    """Lightweight Spotify client using requests only - no spotipy dependency."""

    def __init__(self, token: str):
        self.headers = {"Authorization": f"Bearer {token}"}

    def search(self, q: str, type: str, limit: int) -> dict:
        r = requests.get(
            "https://api.spotify.com/v1/search",
            headers=self.headers,
            params={"q": q, "type": type, "limit": limit},
        )
        r.raise_for_status()
        return r.json()

    def artist_albums(self, artist_id: str, include_groups: str, limit: int, offset: int) -> dict:
        r = requests.get(
            f"https://api.spotify.com/v1/artists/{artist_id}/albums",
            headers=self.headers,
            params={"include_groups": include_groups, "limit": limit, "offset": offset, "market": "US"},
        )
        r.raise_for_status()
        return r.json()

    def album_tracks(self, album_id: str, limit: int) -> dict:
        r = requests.get(
            f"https://api.spotify.com/v1/albums/{album_id}/tracks",
            headers=self.headers,
            params={"limit": limit},
        )
        r.raise_for_status()
        return r.json()

    def audio_features(self, track_ids: list) -> list:
        r = requests.get(
            "https://api.spotify.com/v1/audio-features",
            headers=self.headers,
            params={"ids": ",".join(track_ids)},
        )
        r.raise_for_status()
        return r.json().get("audio_features", [])


def get_client() -> SimpleSpotify:
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise EnvironmentError(
            "Missing SPOTIFY_CLIENT_ID or SPOTIFY_CLIENT_SECRET. "
            "Add them to a .env file in the project root."
        )

    auth_response = requests.post(
        "https://accounts.spotify.com/api/token",
        data={"grant_type": "client_credentials"},
        auth=(client_id, client_secret),
    )
    auth_response.raise_for_status()
    token = auth_response.json()["access_token"]
    return SimpleSpotify(token)


# ---------------------------------------------------------------------------
# COLLECTION HELPERS
# ---------------------------------------------------------------------------

def get_artist_id(sp: SimpleSpotify, artist_name: str) -> str | None:
    """Return the Spotify artist ID for the best-matching artist name."""
    results = sp.search(q=f"artist:{artist_name}", type="artist", limit=1)
    items = results["artists"]["items"]
    if not items:
        print(f"  [WARN] Artist not found on Spotify: {artist_name}")
        return None
    artist = items[0]
    print(f"  Matched: {artist['name']} (id={artist['id']})")
    return artist["id"]


def get_album_ids(sp: SimpleSpotify, artist_id: str) -> list:
    """Return album IDs for an artist (studio albums + singles, deduped by name)."""
    album_ids = []
    seen_names = set()
    offset = 0

    while len(album_ids) < MAX_ALBUMS_PER_ARTIST:
        batch = sp.artist_albums(
            artist_id,
            include_groups="album,single",
            limit=5,
            offset=offset,
        )
        items = batch.get("items", [])
        if not items:
            break

        for album in items:
            name_key = album["name"].lower().strip()
            if name_key not in seen_names:
                seen_names.add(name_key)
                album_ids.append(album["id"])
            if len(album_ids) >= MAX_ALBUMS_PER_ARTIST:
                break

        offset += 20
        time.sleep(REQUEST_DELAY)

    return album_ids


def get_track_ids_from_albums(sp: SimpleSpotify, album_ids: list, artist_name: str) -> list:
    """Return list of {track_id, song_name, artist} dicts from a list of album IDs."""
    tracks = []
    seen_track_names = set()

    for album_id in album_ids:
        results = sp.album_tracks(album_id, limit=TRACKS_PER_ALBUM_LIMIT)
        for item in results.get("items", []):
            name_key = item["name"].lower().strip()
            if name_key not in seen_track_names:
                seen_track_names.add(name_key)
                tracks.append({
                    "track_id": item["id"],
                    "song_name": item["name"],
                    "artist": artist_name,
                })
        time.sleep(REQUEST_DELAY)

    return tracks


def get_audio_features(sp: SimpleSpotify, track_records: list) -> pd.DataFrame:
    """Fetch audio features for a list of track records in batches."""
    rows = []
    ids = [t["track_id"] for t in track_records]
    id_to_meta = {t["track_id"]: t for t in track_records}

    for i in range(0, len(ids), FEATURES_BATCH_SIZE):
        batch_ids = ids[i: i + FEATURES_BATCH_SIZE]
        features = sp.audio_features(batch_ids)

        for feat in features:
            if feat is None:
                continue
            track_id = feat["id"]
            meta = id_to_meta.get(track_id, {})
            row = {
                "song_name": meta.get("song_name", ""),
                "artist": meta.get("artist", ""),
            }
            for col in AUDIO_FEATURE_COLS:
                row[col] = feat.get(col)
            rows.append(row)

        time.sleep(REQUEST_DELAY)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# NORMALIZATION
# ---------------------------------------------------------------------------

NORMALIZE_MINMAX = {
    "loudness": (-60.0, 0.0),
    "tempo":    (0.0, 250.0),
    "key":      (0.0, 11.0),
}


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize selected audio features to [0, 1] range."""
    df = df.copy()
    for col, (min_val, max_val) in NORMALIZE_MINMAX.items():
        if col in df.columns:
            df[col] = (df[col] - min_val) / (max_val - min_val)
            df[col] = df[col].clip(0.0, 1.0)
    return df


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def collect_all_artists(artists: list) -> pd.DataFrame:
    sp = get_client()
    all_frames = []

    for artist_name in artists:
        print(f"\n[{artist_name}]")

        artist_id = get_artist_id(sp, artist_name)
        if not artist_id:
            continue

        album_ids = get_album_ids(sp, artist_id)
        print(f"  Albums collected: {len(album_ids)}")

        track_records = get_track_ids_from_albums(sp, album_ids, artist_name)
        print(f"  Tracks collected: {len(track_records)}")

        if not track_records:
            print(f"  [WARN] No tracks found for {artist_name}, skipping.")
            continue

        features_df = get_audio_features(sp, track_records)
        print(f"  Features fetched: {len(features_df)} tracks")

        all_frames.append(features_df)

    if not all_frames:
        raise RuntimeError("No data collected -- check your API credentials and artist list.")

    combined = pd.concat(all_frames, ignore_index=True)
    combined = normalize_features(combined)
    combined.dropna(subset=AUDIO_FEATURE_COLS, inplace=True)
    combined.drop_duplicates(subset=["song_name", "artist"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    return combined


def main():
    os.makedirs("data", exist_ok=True)
    print("=== BLI Spotify Collector ===")
    print(f"Target artists: {ARTISTS}\n")

    df = collect_all_artists(ARTISTS)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(df)} tracks to {OUTPUT_PATH}")
    print(df.head(5).to_string())


if __name__ == "__main__":
    main()

import os
import time
from collections import defaultdict
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

ARTISTS = [
    "Gorillaz", "Bloc Party", "Foo Fighters", "Rush", "Taylor Swift",
    "Bruno Mars", "Emperor", "Iron Maiden", "Magic Sword", "Justice",
]

OUTPUT_PATH = "data/setlist_features.csv"
SETLIST_FM_BASE = "https://api.setlist.fm/rest/1.0"
SETLISTS_PER_ARTIST = 20
REQUEST_DELAY = 1.0

def get_headers():
    api_key = os.getenv("SETLISTFM_API_KEY")
    if not api_key:
        raise EnvironmentError("Missing SETLISTFM_API_KEY.")
    return {"x-api-key": api_key, "Accept": "application/json"}

def api_get(endpoint, params, headers):
    url = f"{SETLIST_FM_BASE}/{endpoint}"
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 429:
            print("  [WARN] Rate limited -- sleeping 10s")
            time.sleep(10)
            return api_get(endpoint, params, headers)
        else:
            print(f"  [ERROR] HTTP {resp.status_code}")
            return None
    except requests.RequestException as e:
        print(f"  [ERROR] {e}")
        return None

MBID_OVERRIDES = {
    "Rush":       "534ee493-bfac-4575-a44a-0ae41e2c3fe4",
    "Bruno Mars": "afb680f2-b6eb-4cd7-a70b-a63b25c763d5",
    "Emperor":    "d9951785-7906-4daf-9a60-21753bf64aa9",
    "Justice":    "860b2707-6153-4e3a-aa57-74d2b42c55b5",
}

def search_artist_mbid(artist_name, headers):
    if artist_name in MBID_OVERRIDES:
        mbid = MBID_OVERRIDES[artist_name]
        print(f"  Using hardcoded mbid for {artist_name}: {mbid}")
        return mbid
    data = api_get("search/artists", {"artistName": artist_name, "p": 1}, headers)
    if not data:
        return None
    artists = data.get("artist", [])
    if not artists:
        return None
    target = artist_name.lower().strip()
    best = next((a for a in artists if a.get("name", "").lower().strip() == target), artists[0])
    print(f"  Matched: {best.get('name')} (mbid={best.get('mbid')})")
    return best.get("mbid")

def fetch_setlists(mbid, headers, n_setlists):
    setlists = []
    page = 1
    while len(setlists) < n_setlists:
        data = api_get(f"artist/{mbid}/setlists", {"p": page}, headers)
        if not data:
            break
        batch = data.get("setlist", [])
        if not batch:
            break
        setlists.extend(batch)
        time.sleep(REQUEST_DELAY)
        if len(setlists) >= int(data.get("total", 0)):
            break
        page += 1
    return setlists[:n_setlists]

def extract_song_counts(setlists):
    counts = defaultdict(int)
    for setlist in setlists:
        for s in setlist.get("sets", {}).get("set", []):
            for song in s.get("song", []):
                name = song.get("name", "").strip()
                if name:
                    counts[name.lower()] += 1
    return dict(counts)

def normalize_counts(counts):
    if not counts:
        return {}
    max_count = max(counts.values())
    return {k: round(v / max_count, 4) for k, v in counts.items()}

def collect_all_artists(artists):
    headers = get_headers()
    rows = []
    for artist_name in artists:
        print(f"\n[{artist_name}]")
        mbid = search_artist_mbid(artist_name, headers)
        if not mbid:
            continue
        time.sleep(REQUEST_DELAY)
        setlists = fetch_setlists(mbid, headers, SETLISTS_PER_ARTIST)
        print(f"  Setlists fetched: {len(setlists)}")
        if not setlists:
            print(f"  [WARN] No setlists for {artist_name}")
            continue
        raw_counts = extract_song_counts(setlists)
        print(f"  Unique songs: {len(raw_counts)}")
        normalized = normalize_counts(raw_counts)
        for song, freq in normalized.items():
            rows.append({"song_name": song, "artist": artist_name,
                         "setlist_freq": freq, "raw_play_count": raw_counts[song],
                         "setlists_analyzed": len(setlists)})
    if not rows:
        raise RuntimeError("No data collected -- check API key.")
    df = pd.DataFrame(rows)
    df.sort_values(["artist", "setlist_freq"], ascending=[True, False], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def main():
    os.makedirs("data", exist_ok=True)
    print("=== BLI Setlist.fm Collector ===")
    df = collect_all_artists(ARTISTS)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(df)} records to {OUTPUT_PATH}")
    print(df.head(10).to_string())

if __name__ == "__main__":
    main()

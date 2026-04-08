import requests
import json
import time
import random

# -------------------------------------------------------------------
# Subreddits to scrape (artist -> subreddit name)
# -------------------------------------------------------------------
SUBREDDITS = {
    "Gorillaz":     "gorillaz",
    "Bloc Party":   "BlocParty",
    "Foo Fighters": "Foofighters",
    "Rush":         "rush",
    "Taylor Swift": "TaylorSwift",
    "Bruno Mars":   "BrunoMars",
    "Magic Sword":  "MagicSword",
    "Justice":      "JusticeMusic",
    "Ihsahn":       "Ihsahn",
}

# -------------------------------------------------------------------
# Keywords to filter relevant posts
# -------------------------------------------------------------------
LIVE_KEYWORDS = [
    # Live performance
    "live", "concert", "setlist", "set list", "tour", "show", "performance",
    # Crowd
    "crowd", "audience", "sing along", "singalong", "mosh", "pit",
    # Song engagement
    "best live", "always plays", "never plays", "opener", "closer", "encore",
    "opening song", "closing song",
    # Sentiment
    "banger", "slaps", "goes off", "hit different", "underrated",
    "fan favorite", "crowd favorite", "highlight",
    # Set discussion
    "they played", "hoping for", "want them to play", "dream setlist",
    "surprised me", "unexpected", "deep cut",
]

SEARCH_QUERIES = [
    "live concert",
    "setlist",
    "tour show",
    "best live song",
    "encore",
    "dream setlist",
    "live performance",
    "crowd reaction",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; music-research-bot/1.0; contact: youremail@example.com)"
}

POSTS_PER_QUERY = 25
COMMENT_LIMIT   = 20
REQUEST_DELAY   = 2.0  # base seconds between requests


def is_relevant(text: str) -> bool:
    """Return True if text contains at least one live-music keyword."""
    lowered = text.lower()
    return any(keyword in lowered for keyword in LIVE_KEYWORDS)


def strip_pii(data: dict) -> dict:
    """Drop author and timestamp fields before storing."""
    return {k: v for k, v in data.items() if k not in ("author", "created_utc")}


def fetch_json(url: str, retries: int = 4) -> dict | None:
    """Fetch a Reddit JSON endpoint with exponential backoff on 429s."""
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
            if response.status_code == 429:
                wait = 2 ** attempt * 5  # 5, 10, 20, 40 seconds
                print(f"  Rate limited. Waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"  ERROR fetching {url}: {e}")
            return None
    print(f"  Gave up after {retries} retries: {url}")
    return None


def get_comments(subreddit: str, post_id: str) -> list[dict]:
    """Fetch top-level comments for a post."""
    url = f"https://www.reddit.com/r/{subreddit}/comments/{post_id}.json?limit={COMMENT_LIMIT}"
    data = fetch_json(url)
    if not data or len(data) < 2:
        return []

    comments = []
    for item in data[1]["data"]["children"]:
        if item["kind"] != "t1":
            continue
        comment = item["data"]
        body = comment.get("body", "")
        score = comment.get("score", 0)

        if body and body != "[deleted]" and body != "[removed]":
            comments.append(strip_pii({
                "body":  body,
                "score": score,
            }))

    time.sleep(REQUEST_DELAY + random.uniform(0.5, 1.5))
    return comments[:COMMENT_LIMIT]


def search_subreddit(subreddit: str, query: str) -> list[dict]:
    """Search a subreddit for a query using Reddit's JSON search API."""
    url = (
        f"https://www.reddit.com/r/{subreddit}/search.json"
        f"?q={requests.utils.quote(query)}&restrict_sr=1&sort=relevance&limit={POSTS_PER_QUERY}"
    )
    data = fetch_json(url)
    if not data:
        return []

    posts = []
    for item in data["data"]["children"]:
        if item["kind"] != "t3":
            continue
        post = item["data"]

        title   = post.get("title", "")
        body    = post.get("selftext", "")
        score   = post.get("score", 0)
        post_id = post.get("id", "")
        num_comments = post.get("num_comments", 0)
        post_url = post.get("url", "")

        combined = f"{title} {body}"
        if not is_relevant(combined):
            continue

        posts.append({
            "post_id":      post_id,
            "title":        title,
            "body":         body,
            "score":        score,
            "num_comments": num_comments,
            "url":          post_url,
        })

    time.sleep(REQUEST_DELAY + random.uniform(0.5, 1.5))
    return posts


def scrape_subreddit(artist: str, subreddit: str) -> dict:
    """Scrape one subreddit across all search queries and fetch comments."""
    print(f"\n--- Scraping r/{subreddit} ({artist}) ---")

    seen_post_ids = set()
    posts_data = []

    for query in SEARCH_QUERIES:
        print(f"  Searching: '{query}'")
        results = search_subreddit(subreddit, query)

        for post in results:
            if post["post_id"] in seen_post_ids:
                continue
            seen_post_ids.add(post["post_id"])

            # Fetch comments for this post
            comments = get_comments(subreddit, post["post_id"])
            post["comments"] = comments

            # Strip PII from post before storing
            posts_data.append(strip_pii(post))

    print(f"  Found {len(posts_data)} relevant posts")
    print(f"  Pausing before next subreddit...")
    time.sleep(5)
    return {
        "artist":        artist,
        "subreddit":     subreddit,
        "posts_scraped": len(posts_data),
        "posts":         posts_data,
    }


def save_data(data: list[dict], filename: str = "reddit_live_music.json") -> None:
    """Save all scraped data to a JSON file."""
    if not data:
        print("No data to save.")
        return
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\nData saved to: {filename}")
    except Exception as e:
        print(f"ERROR saving data: {e}")


def main() -> None:
    all_data = []
    total_posts = 0

    for artist, subreddit in SUBREDDITS.items():
        result = scrape_subreddit(artist, subreddit)
        all_data.append(result)
        total_posts += result["posts_scraped"]

    print(f"\n=== Complete: {total_posts} relevant posts across {len(SUBREDDITS)} subreddits ===")
    save_data(all_data)


if __name__ == "__main__":
    main()
import praw
import json
import time

# -------------------------------------------------------------------
# Reddit API credentials -- I just set this up in case we get access in time but as of now it doesnt so much due to lack of credentials
# https://www.reddit.com/prefs/apps
# -------------------------------------------------------------------
REDDIT_CLIENT_ID = "CLIENT_ID"
REDDIT_CLIENT_SECRET = "CLIENT_SECRET"
REDDIT_USER_AGENT = "live-music-scraper/1.0 by USERNAME"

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
# Keywords to search for in post titles
# -------------------------------------------------------------------
SEARCH_QUERIES = [
    "live concert",
    "setlist",
    "tour show",
    "best live song",
    "crowd reaction",
    "encore",
    "dream setlist",
    "live performance",
]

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

POSTS_PER_QUERY = 25   # number of posts to fetch per search query
COMMENT_LIMIT   = 20   # top-level comments to retain per post
REQUEST_DELAY   = 0.5  # seconds between requests (PRAW auto-throttles too)


def is_relevant(text: str) -> bool:
    """Return True if the text contains at least one live-music keyword."""
    lowered = text.lower()
    return any(keyword in lowered for keyword in LIVE_KEYWORDS)


def strip_pii(post_or_comment: dict) -> dict:
    """Drop author and timestamp fields before storing."""
    return {k: v for k, v in post_or_comment.items() if k not in ("author", "created_utc")}


def scrape_subreddit(reddit: praw.Reddit, artist: str, subreddit_name: str) -> dict:
    """Scrape one subreddit for relevant posts and their top comments."""
    print(f"\n--- Scraping r/{subreddit_name} ({artist}) ---")

    subreddit = reddit.subreddit(subreddit_name)
    seen_post_ids = set()
    posts_data = []

    for query in SEARCH_QUERIES:
        print(f"  Searching: '{query}'")
        try:
            results = subreddit.search(query, sort="relevance", limit=POSTS_PER_QUERY)

            for post in results:
                if post.id in seen_post_ids:
                    continue
                seen_post_ids.add(post.id)

                # Only keep posts that are actually relevant
                combined_text = f"{post.title} {post.selftext}"
                if not is_relevant(combined_text):
                    continue

                # Collect top-level comments
                post.comments.replace_more(limit=0)  # skip "load more" stubs
                comments = []
                for comment in post.comments[:COMMENT_LIMIT]:
                    if not hasattr(comment, "body"):
                        continue
                    comment_entry = strip_pii({
                        "body":  comment.body,
                        "score": comment.score,
                    })
                    comments.append(comment_entry)

                post_entry = strip_pii({
                    "post_id":    post.id,
                    "title":      post.title,
                    "body":       post.selftext,
                    "score":      post.score,
                    "num_comments": post.num_comments,
                    "url":        post.url,
                    "comments":   comments,
                })
                posts_data.append(post_entry)
                time.sleep(REQUEST_DELAY)

        except Exception as e:
            print(f"  ERROR searching '{query}' in r/{subreddit_name}: {e}")

    print(f"  Found {len(posts_data)} relevant posts")

    return {
        "artist":         artist,
        "subreddit":      subreddit_name,
        "posts_scraped":  len(posts_data),
        "posts":          posts_data,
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
    # Initialise PRAW (read-only — no login needed for public subreddits)
    reddit = praw.Reddit(
        client_id=REDDIT_CLIENT_ID,
        client_secret=REDDIT_CLIENT_SECRET,
        user_agent=REDDIT_USER_AGENT,
    )
    reddit.read_only = True

    all_data = []
    total_posts = 0

    for artist, subreddit_name in SUBREDDITS.items():
        result = scrape_subreddit(reddit, artist, subreddit_name)
        all_data.append(result)
        total_posts += result["posts_scraped"]

    print(f"\n=== Complete: {total_posts} relevant posts across {len(SUBREDDITS)} subreddits ===")
    save_data(all_data)


if __name__ == "__main__":
    main()
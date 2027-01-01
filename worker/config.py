import os

RSS_SOURCES = [
    "https://news.google.com/rss",
    "https://www.theguardian.com/world/rss",
    "https://feeds.npr.org/1001/rss.xml",
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://rss.politico.com/politics-news.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://theintercept.com/feed/?rss",
    "https://www.propublica.org/feeds/propublica/main",
    # Global
    "https://rss.dw.com/rdf/rss-en-all",
    "https://feeds.skynews.com/feeds/rss/world.xml",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

STRIP_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term",
    "fbclid", "gclid", "_ga", "mc_cid", "mc_eid", "ref", "source", "via",
}

MIN_WORD_COUNT = 120
MAX_FEED_FAILURES = 3

# Cost controls. 10 feeds x 3 articles x 12 runs a day is at most ~10,800 summaries a month.
MAX_NEW_PER_FEED = int(os.getenv("MAX_NEW_PER_FEED", "3"))
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL", "gemini-3.5-flash-lite")

# Embeddings from different models can't be compared, so changing EMBEDDING_MODEL means
# new articles stop matching older stories. Stored as vector(1536).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2")
EMBEDDING_DIMENSIONS = 1536

# Free-tier pacing: one summary every 5 seconds is 12 a minute.
AI_MIN_INTERVAL_SECONDS = float(os.getenv("AI_MIN_INTERVAL_SECONDS", "5"))

DB_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

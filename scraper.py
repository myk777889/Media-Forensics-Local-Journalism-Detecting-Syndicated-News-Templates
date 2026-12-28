"""Live-web ingestion: Google News RSS discovery and article text extraction."""

import urllib.parse

import feedparser
import requests
from bs4 import BeautifulSoup

USER_AGENT = "Mozilla/5.0 (compatible; PinkSlimeForensics/1.0; research)"
TIMEOUT_SECONDS = 10
MIN_ARTICLE_WORDS = 80
BOILERPLATE_TAGS = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "figure"]


def build_news_rss_url(query, hl="en-IN", gl="IN"):
    encoded = urllib.parse.quote_plus(query)
    return f"https://news.google.com/rss/search?q={encoded}&hl={hl}&gl={gl}&ceid={gl}:en"


def extract_text_from_html(html):
    """Return the paragraph text of an article page, without navigation or scripts."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()
    container = soup.find("article") or soup
    paragraphs = [p.get_text(" ", strip=True) for p in container.find_all("p")]
    return "\n".join(p for p in paragraphs if len(p.split()) >= 5)


def scrape_article_from_url(url):
    """Fetch one article page and return its body text.

    Raises requests.RequestException on network errors and ValueError when the
    page has too little article text to compare.
    """
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    text = extract_text_from_html(response.text)
    if len(text.split()) < MIN_ARTICLE_WORDS:
        raise ValueError(f"too little article text found at {url}")
    return text


def fetch_live_rss_articles(query, max_articles=12):
    """Discover recent articles for ``query`` and return one per outlet.

    One article per outlet keeps every comparison cross-outlet. Pages that fail
    to load are skipped; an unreachable feed returns an empty list.
    """
    try:
        response = requests.get(
            build_news_rss_url(query), headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_SECONDS
        )
        response.raise_for_status()
    except requests.RequestException:
        return []

    feed = feedparser.parse(response.content)
    articles, seen_outlets = [], set()
    for entry in feed.entries:
        if len(articles) >= max_articles:
            break
        outlet = (entry.get("source") or {}).get("title") or ""
        if not outlet or outlet in seen_outlets:
            continue
        try:
            text = scrape_article_from_url(entry.link)
        except (requests.RequestException, ValueError):
            continue
        seen_outlets.add(outlet)
        articles.append({
            "outlet": outlet,
            "title": entry.get("title", ""),
            "url": entry.link,
            "text": text,
        })
    return articles

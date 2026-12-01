"""
Display-Only Market News & Sentiment Module.
Fetches BTC/crypto headlines from NewsAPI and Alpha Vantage, and optionally
summarizes sentiment via local Ollama LLM (llama3.2:1b).

Strictly informational — does NOT modify or gate any trading signals.
"""

import logging
import os
import time
from typing import Any, Dict, List

import requests

logger = logging.getLogger("NewsSentiment")


class NewsSentimentService:
    """Cached BTC news + sentiment fetcher (15-minute TTL)."""

    def __init__(self, cache_ttl_sec: int = 900):
        self.cache_ttl_sec = cache_ttl_sec
        self._cache: Dict[str, Any] = {}
        self._last_fetch_ts: int = 0

    def _fetch_newsapi(self, api_key: str) -> List[Dict[str, str]]:
        if not api_key:
            return []
        try:
            r = requests.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": "Bitcoin OR BTC",
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 5,
                    "apiKey": api_key,
                },
                timeout=8,
            )
            if r.status_code == 200:
                articles = r.json().get("articles", [])
                return [
                    {
                        "source": (a.get("source") or {}).get("name", "NewsAPI"),
                        "title": a.get("title", ""),
                        "url": a.get("url", ""),
                        "published_at": a.get("publishedAt", ""),
                        "sentiment": "",
                    }
                    for a in articles
                    if a.get("title")
                ]
        except Exception as e:
            logger.debug(f"NewsAPI fetch error: {e}")
        return []

    def _fetch_alpha_vantage(self, api_key: str) -> List[Dict[str, str]]:
        if not api_key:
            return []
        try:
            r = requests.get(
                "https://www.alphavantage.co/query",
                params={
                    "function": "NEWS_SENTIMENT",
                    "tickers": "CRYPTO:BTC",
                    "limit": 5,
                    "apikey": api_key,
                },
                timeout=8,
            )
            if r.status_code == 200:
                feed = r.json().get("feed", [])
                return [
                    {
                        "source": item.get("source", "AlphaVantage"),
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "published_at": item.get("time_published", ""),
                        "sentiment": item.get("overall_sentiment_label", ""),
                    }
                    for item in feed
                    if item.get("title")
                ]
        except Exception as e:
            logger.debug(f"AlphaVantage fetch error: {e}")
        return []

    def _summarize_with_ollama(self, headlines: List[Dict[str, str]]) -> Dict[str, Any]:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
        timeout = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
        if not headlines:
            return {"used": False, "summary": ""}

        titles = "\n".join(f"- {h['title']}" for h in headlines[:6])
        prompt = (
            "You are a concise crypto market analyst. Based only on these BTC headlines, "
            "reply in 2 short sentences: first state overall sentiment (BULLISH, BEARISH, or NEUTRAL), "
            "then summarize the main theme.\n\n" + titles
        )
        try:
            r = requests.post(
                f"{base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=min(timeout, 12),
            )
            if r.status_code == 200:
                text = (r.json().get("response") or "").strip()
                if text:
                    return {"used": True, "summary": text}
        except Exception as e:
            logger.debug(f"Ollama unavailable: {e}")
        return {"used": False, "summary": ""}

    def _fallback_sentiment(self, headlines: List[Dict[str, str]]) -> str:
        labels = [h.get("sentiment", "").lower() for h in headlines if h.get("sentiment")]
        bull = sum("bull" in x for x in labels)
        bear = sum("bear" in x for x in labels)
        if bull > bear:
            return "BULLISH"
        if bear > bull:
            return "BEARISH"
        return "NEUTRAL"

    def get_news_and_sentiment(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = int(time.time())
        if not force_refresh and self._cache and (now - self._last_fetch_ts) < self.cache_ttl_sec:
            return self._cache

        newsapi_key = os.getenv("NEWSAPI_KEY", "")
        av_key = os.getenv("ALPHA_VANTAGE_API_KEY", "")

        av_items = self._fetch_alpha_vantage(av_key)
        na_items = self._fetch_newsapi(newsapi_key)
        headlines = (av_items[:4] + na_items[:4])[:8]

        ollama_res = self._summarize_with_ollama(headlines)
        sentiment = self._fallback_sentiment(headlines)
        if ollama_res["used"]:
            upper = ollama_res["summary"].upper()
            if "BULLISH" in upper:
                sentiment = "BULLISH"
            elif "BEARISH" in upper:
                sentiment = "BEARISH"
            elif "NEUTRAL" in upper:
                sentiment = "NEUTRAL"

        summary = ollama_res["summary"] or (
            f"Aggregated {len(headlines)} recent BTC headlines (display only)."
            if headlines
            else "No headlines fetched yet."
        )

        self._cache = {
            "sentiment": sentiment,
            "summary": summary,
            "ollama_used": ollama_res["used"],
            "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
            "headlines": headlines,
            "updated_at": now,
        }
        self._last_fetch_ts = now
        return self._cache

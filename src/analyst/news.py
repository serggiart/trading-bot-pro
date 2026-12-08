"""Multi-source news aggregation and deduplication across Finnhub and Alpaca News."""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import finnhub
import requests
from alpaca.data.historical import NewsClient
from alpaca.data.requests import NewsRequest

from src.analyst.models import (
    NY_TIMEZONE,
    NewsItem,
    SecFilingEvent,
    normalize_ny_datetime,
)

logger = logging.getLogger(__name__)

_MACRO_POLITICAL_SOCIAL_KEYWORDS: tuple[str, ...] = (
    "tariff",
    "tariffs",
    "white house",
    "congress",
    "senate",
    "president",
    "election",
    "geopolit",
    "sanction",
    "export control",
    "china",
    "taiwan",
    "middle east",
    "oil",
    "opec",
    "fed",
    "fomc",
    "powell",
    "interest rate",
    "inflation",
    "cpi",
    "treasury",
    "antitrust",
    "doj",
    "ftc",
    "fda",
    "sec",
    "regulation",
    "regulatory",
    "subsidy",
    "defense",
    "pentagon",
    "boycott",
    "strike",
    "union",
    "consumer sentiment",
    "consumer spending",
    "social",
    "viral",
    "layoff",
    "tax",
)


def _normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("symbol must be a non-empty string")
    return cleaned


def _normalize_headline(headline: str) -> str:
    return re.sub(r"\s+", " ", headline.strip().lower())


def _normalize_url(url: str | None) -> str:
    if not url:
        return ""
    return url.strip().rstrip("/").lower()


_SEC_STRUCTURAL_RED_FLAG_ITEMS: frozenset[str] = frozenset(
    {"4.02", "1.03", "3.01", "2.06", "4.01"}
)
_SEC_MATERIAL_EVENT_ITEMS: frozenset[str] = frozenset({"5.02", "8.01"})

_SOURCE_SYNDICATION_RE = re.compile(r"\s+via\s+.+$", re.IGNORECASE)
_SOURCE_REGION_SUFFIX_RE = re.compile(
    r"\s+(?:uk|us|usa|canada|europe|asia|india|australia|singapore|international)$",
    re.IGNORECASE,
)


def normalize_source_name(source: str) -> str:
    """Canonicalize syndicated/regional news outlet names (e.g. 'Benzinga via Yahoo' -> 'benzinga')."""
    cleaned = re.sub(r"\s+", " ", str(source or "").strip())
    if not cleaned:
        return ""
    cleaned = _SOURCE_SYNDICATION_RE.sub("", cleaned).strip()
    cleaned = _SOURCE_REGION_SUFFIX_RE.sub("", cleaned).strip()
    lowered = cleaned.lower()
    if lowered.startswith("yahoo finance"):
        return "yahoo finance"
    if lowered.startswith("reuters"):
        return "reuters"
    if lowered.startswith("bloomberg"):
        return "bloomberg"
    if lowered.startswith("cnbc"):
        return "cnbc"
    if lowered.startswith("benzinga"):
        return "benzinga"
    if lowered.startswith("marketwatch"):
        return "marketwatch"
    if lowered.startswith("seeking alpha"):
        return "seeking alpha"
    if lowered.startswith("the wall street journal") or lowered == "wsj":
        return "wall street journal"
    return lowered


def _read_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _extract_alpaca_articles(response: Any) -> list[Any]:
    """Extract article payloads from Alpaca NewsSet, raw dicts, or test doubles."""
    if response is None:
        return []
    if isinstance(response, list):
        return response
    if isinstance(response, dict):
        if "news" in response and isinstance(response["news"], list):
            return response["news"]
        articles: list[Any] = []
        for value in response.values():
            if isinstance(value, list):
                articles.extend(value)
        return articles

    data = getattr(response, "data", None)
    if isinstance(data, dict):
        if "news" in data and isinstance(data["news"], list):
            return data["news"]
        articles = []
        for value in data.values():
            if isinstance(value, list):
                articles.extend(value)
        return articles

    news_attr = getattr(response, "news", None)
    if isinstance(news_attr, list):
        return news_attr
    return []


class NewsAggregator:
    """Collects, normalizes, and deduplicates ticker news from Finnhub and Alpaca."""

    def __init__(
        self,
        finnhub_client: Any | None = None,
        news_client: Any | None = None,
        finnhub_api_key: str | None = None,
        alpaca_api_key: str | None = None,
        alpaca_secret_key: str | None = None,
        http_get: Callable[..., Any] | None = None,
        sec_user_agent: str | None = None,
    ) -> None:
        """Initialize the aggregator with optional injected clients or environment keys."""
        if finnhub_client is not None:
            self.finnhub_client = finnhub_client
        else:
            resolved_finnhub_key = finnhub_api_key or os.getenv("FINNHUB_API_KEY")
            self.finnhub_client = (
                finnhub.Client(api_key=resolved_finnhub_key)
                if resolved_finnhub_key
                else None
            )

        if news_client is not None:
            self.news_client = news_client
        else:
            resolved_alpaca_key = alpaca_api_key or os.getenv("ALPACA_API_KEY")
            resolved_alpaca_secret = alpaca_secret_key or os.getenv("ALPACA_SECRET_KEY")
            self.news_client = (
                NewsClient(api_key=resolved_alpaca_key, secret_key=resolved_alpaca_secret)
                if resolved_alpaca_key and resolved_alpaca_secret
                else None
            )
        self._http_get = http_get or requests.get
        self._sec_user_agent = (
            sec_user_agent
            or os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
            or "TradingBotPro/1.0 (contact@local)"
        )
        self._macro_cache_ts: datetime | None = None
        self._macro_cache_items: list[NewsItem] = []
        self._rss_cache: dict[tuple[str, int], tuple[datetime, list[NewsItem]]] = {}
        self._cik_map_ts: datetime | None = None
        self._cik_map: dict[str, str] = {}
        self._sec_cache: dict[str, tuple[datetime, list[SecFilingEvent]]] = {}

    def fetch_finnhub_news(
        self,
        symbol: str,
        start_ny: datetime,
        end_ny: datetime,
    ) -> list[NewsItem]:
        """Fetch and normalize company news from Finnhub."""
        if self.finnhub_client is None:
            return []

        normalized_symbol = _normalize_symbol(symbol)
        raw_items = self.finnhub_client.company_news(
            normalized_symbol,
            _from=start_ny.date().isoformat(),
            to=end_ny.date().isoformat(),
        )
        if not raw_items:
            return []

        items: list[NewsItem] = []
        for entry in raw_items:
            headline = str(_read_attr_or_key(entry, "headline", "") or "").strip()
            if not headline:
                continue
            source = str(_read_attr_or_key(entry, "source", "") or "finnhub").strip() or "finnhub"
            summary = str(_read_attr_or_key(entry, "summary", "") or "").strip()
            url = str(_read_attr_or_key(entry, "url", "") or "").strip()
            raw_dt = _read_attr_or_key(entry, "datetime", None)
            items.append(
                NewsItem(
                    headline=headline,
                    summary=summary,
                    source=source,
                    url=url,
                    published_at=normalize_ny_datetime(raw_dt),
                    provider="finnhub",
                )
            )
        return items

    def fetch_alpaca_news(
        self,
        symbol: str,
        start_ny: datetime,
        end_ny: datetime,
    ) -> list[NewsItem]:
        """Fetch and normalize symbol news from Alpaca News API."""
        if self.news_client is None:
            return []

        normalized_symbol = _normalize_symbol(symbol)
        request = NewsRequest(
            symbols=normalized_symbol,
            start=start_ny,
            end=end_ny,
        )
        response = self.news_client.get_news(request)
        articles = _extract_alpaca_articles(response)

        items: list[NewsItem] = []
        for article in articles:
            headline = str(_read_attr_or_key(article, "headline", "") or "").strip()
            if not headline:
                continue
            source = str(_read_attr_or_key(article, "source", "") or "alpaca").strip() or "alpaca"
            summary = str(_read_attr_or_key(article, "summary", "") or "").strip()
            url = str(_read_attr_or_key(article, "url", "") or "").strip()
            raw_dt = _read_attr_or_key(article, "created_at", None) or _read_attr_or_key(
                article, "updated_at", None
            )
            items.append(
                NewsItem(
                    headline=headline,
                    summary=summary,
                    source=source,
                    url=url,
                    published_at=normalize_ny_datetime(raw_dt),
                    provider="alpaca",
                )
            )
        return items

    @staticmethod
    def deduplicate(items: Iterable[NewsItem]) -> list[NewsItem]:
        """Deduplicate news items by normalized URL and headline, keeping earliest source."""
        seen_urls: set[str] = set()
        seen_headlines: set[str] = set()
        unique_items: list[NewsItem] = []

        # Process oldest-first so the original breaking article is preserved, then return newest-first.
        chronological = sorted(items, key=lambda item: item.published_at)
        for item in chronological:
            norm_url = _normalize_url(item.url)
            norm_headline = _normalize_headline(item.headline)

            if norm_url and norm_url in seen_urls:
                continue
            if norm_headline and norm_headline in seen_headlines:
                continue

            if norm_url:
                seen_urls.add(norm_url)
            if norm_headline:
                seen_headlines.add(norm_headline)
            unique_items.append(item)

        unique_items.sort(key=lambda item: item.published_at, reverse=True)
        return unique_items

    @staticmethod
    def distinct_sources(items: Sequence[NewsItem]) -> list[str]:
        """Return a sorted, syndication-normalized deduplicated list of news sources."""
        canonical: dict[str, str] = {}
        for item in items:
            cleaned = item.source.strip()
            if not cleaned:
                continue
            key = normalize_source_name(cleaned) or cleaned.lower()
            if key not in canonical:
                canonical[key] = cleaned
        return sorted(canonical.values(), key=str.lower)

    def fetch_google_news_rss(
        self,
        symbol: str,
        lookback_days: int = 1,
        as_of: datetime | None = None,
        company_name: str | None = None,
        cache_ttl_minutes: float = 15.0,
        timeout: float = 8.0,
    ) -> list[NewsItem]:
        """Fetch $0 public Google News RSS articles using stdlib XML with silent fallback."""
        normalized_symbol = _normalize_symbol(symbol)
        days = max(1, int(lookback_days))
        now_ny = normalize_ny_datetime(as_of) if as_of is not None else datetime.now(NY_TIMEZONE)
        cache_key = (normalized_symbol, days)
        cached = self._rss_cache.get(cache_key)
        if cached is not None and (now_ny - cached[0]).total_seconds() < cache_ttl_minutes * 60.0:
            return list(cached[1])

        query = (
            f'"{normalized_symbol}" stock OR "{company_name.strip()}" when:{days}d'
            if company_name and company_name.strip()
            else f"{normalized_symbol} stock when:{days}d"
        )
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        try:
            response = self._http_get(
                url,
                headers={"User-Agent": self._sec_user_agent},
                timeout=timeout,
            )
            if hasattr(response, "raise_for_status"):
                response.raise_for_status()
            raw_xml = getattr(response, "text", None) or getattr(response, "content", "")
            if isinstance(raw_xml, bytes):
                raw_xml = raw_xml.decode("utf-8", errors="replace")
            if not raw_xml or not str(raw_xml).strip():
                return []
            root = ET.fromstring(str(raw_xml))
        except Exception as exc:
            logger.debug("Google News RSS fetch skipped for %s: %s", normalized_symbol, exc)
            return []

        items: list[NewsItem] = []
        for elem in root.findall(".//item"):
            raw_title = (elem.findtext("title") or "").strip()
            if not raw_title:
                continue
            source_elem = elem.find("source")
            source_text = (source_elem.text or "").strip() if source_elem is not None else ""
            headline = raw_title
            if not source_text and " - " in raw_title:
                parts = raw_title.rsplit(" - ", 1)
                headline = parts[0].strip() or raw_title
                source_text = parts[1].strip()
            elif source_text and raw_title.endswith(f" - {source_text}"):
                headline = raw_title[: -len(f" - {source_text}")].strip() or raw_title
            source_text = source_text or "google_rss"

            link = (elem.findtext("link") or "").strip()
            pub_raw = (elem.findtext("pubDate") or "").strip()
            try:
                pub_dt = parsedate_to_datetime(pub_raw) if pub_raw else now_ny
            except Exception:
                pub_dt = now_ny
            items.append(
                NewsItem(
                    headline=headline,
                    summary="",
                    source=source_text,
                    url=link,
                    published_at=normalize_ny_datetime(pub_dt),
                    provider="google_rss",
                )
            )

        deduped = self.deduplicate(items)
        self._rss_cache[cache_key] = (now_ny, deduped)
        return list(deduped)

    def _resolve_sec_cik(
        self,
        symbol: str,
        now_ny: datetime,
        timeout: float = 8.0,
    ) -> str | None:
        """Resolve a ticker to its 10-digit zero-padded SEC EDGAR CIK with 7-day caching."""
        norm = _normalize_symbol(symbol)
        if (
            self._cik_map_ts is None
            or (now_ny - self._cik_map_ts).total_seconds() >= 7 * 86400.0
            or not self._cik_map
        ):
            try:
                resp = self._http_get(
                    "https://www.sec.gov/files/company_tickers.json",
                    headers={"User-Agent": self._sec_user_agent},
                    timeout=timeout,
                )
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()
                payload = resp.json()
                mapping: dict[str, str] = {}
                records = payload.values() if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
                for entry in records:
                    if not isinstance(entry, dict):
                        continue
                    tkr = str(entry.get("ticker", "") or "").strip().upper()
                    cik_raw = entry.get("cik_str", entry.get("cik"))
                    if tkr and cik_raw is not None:
                        mapping[tkr] = f"{int(cik_raw):010d}"
                if mapping:
                    self._cik_map = mapping
                    self._cik_map_ts = now_ny
            except Exception as exc:
                logger.debug("SEC EDGAR CIK map fetch skipped: %s", exc)
                return self._cik_map.get(norm)
        return self._cik_map.get(norm)

    def fetch_sec_8k_events(
        self,
        symbol: str,
        lookback_days: int = 7,
        as_of: datetime | None = None,
        cache_ttl_minutes: float = 30.0,
        timeout: float = 8.0,
    ) -> list[SecFilingEvent]:
        """Fetch recent SEC EDGAR 8-K / 8-K/A filings ($0 official API) with item red-flag tagging."""
        normalized_symbol = _normalize_symbol(symbol)
        now_ny = normalize_ny_datetime(as_of) if as_of is not None else datetime.now(NY_TIMEZONE)
        cached = self._sec_cache.get(normalized_symbol)
        if cached is not None and (now_ny - cached[0]).total_seconds() < cache_ttl_minutes * 60.0:
            return list(cached[1])

        cik10 = self._resolve_sec_cik(normalized_symbol, now_ny=now_ny, timeout=timeout)
        if not cik10:
            return []

        url = f"https://data.sec.gov/submissions/CIK{cik10}.json"
        try:
            resp = self._http_get(
                url,
                headers={"User-Agent": self._sec_user_agent},
                timeout=timeout,
            )
            if hasattr(resp, "raise_for_status"):
                resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.debug("SEC EDGAR submissions fetch skipped for %s: %s", normalized_symbol, exc)
            return []

        recent = (
            payload.get("filings", {}).get("recent", {})
            if isinstance(payload, dict)
            else {}
        )
        forms = recent.get("form", []) if isinstance(recent, dict) else []
        dates = recent.get("filingDate", []) if isinstance(recent, dict) else []
        items_list = recent.get("items", []) if isinstance(recent, dict) else []
        accessions = recent.get("accessionNumber", []) if isinstance(recent, dict) else []

        cutoff_date = now_ny.date() - timedelta(days=max(1, int(lookback_days)))
        events: list[SecFilingEvent] = []
        cik_num = str(int(cik10))
        for idx in range(min(len(forms), len(dates))):
            form = str(forms[idx] or "").strip().upper()
            if form not in {"8-K", "8-K/A"}:
                continue
            fdate_str = str(dates[idx] or "").strip()[:10]
            try:
                fdate = date.fromisoformat(fdate_str)
            except ValueError:
                continue
            if fdate < cutoff_date or fdate > now_ny.date():
                continue

            raw_items = items_list[idx] if idx < len(items_list) else []
            if isinstance(raw_items, str):
                parsed_items = [tok.strip() for tok in raw_items.split(",") if tok.strip()]
            elif isinstance(raw_items, list):
                parsed_items = [str(tok).strip() for tok in raw_items if str(tok).strip()]
            else:
                parsed_items = []

            accession = str(accessions[idx] or "").strip() if idx < len(accessions) else ""
            acc_nodash = accession.replace("-", "")
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/{cik_num}/{acc_nodash}/"
                if acc_nodash
                else ""
            )
            item_set = set(parsed_items)
            events.append(
                SecFilingEvent(
                    symbol=normalized_symbol,
                    form=form,
                    filing_date=fdate_str,
                    accession_number=accession,
                    items=parsed_items,
                    is_structural_red_flag=bool(item_set & _SEC_STRUCTURAL_RED_FLAG_ITEMS),
                    is_material_event=bool(item_set & _SEC_MATERIAL_EVENT_ITEMS),
                    url=filing_url,
                )
            )

        self._sec_cache[normalized_symbol] = (now_ny, events)
        return list(events)

    def fetch_news(
        self,
        symbol: str,
        lookback_hours: int = 48,
        as_of: datetime | None = None,
    ) -> list[NewsItem]:
        """Aggregate, normalize, and deduplicate news from Finnhub and Alpaca."""
        if lookback_hours <= 0:
            raise ValueError("lookback_hours must be positive")

        normalized_symbol = _normalize_symbol(symbol)
        end_ny = normalize_ny_datetime(as_of) if as_of is not None else datetime.now(NY_TIMEZONE)
        start_ny = end_ny - timedelta(hours=lookback_hours)

        collected: list[NewsItem] = []
        for provider_name, fetcher in (
            ("finnhub", self.fetch_finnhub_news),
            ("alpaca", self.fetch_alpaca_news),
        ):
            try:
                collected.extend(fetcher(normalized_symbol, start_ny, end_ny))
            except Exception as exc:
                logger.warning(
                    "Failed fetching %s news for %s: %s",
                    provider_name,
                    normalized_symbol,
                    exc,
                )

        return self.deduplicate(collected)

    def fetch_macro_context_news(
        self,
        max_items: int = 5,
        as_of: datetime | None = None,
        cache_ttl_minutes: float = 30.0,
    ) -> list[NewsItem]:
        """Fetch and filter macro, political, regulatory, geopolitical, and social-trend news."""
        if max_items <= 0 or self.finnhub_client is None:
            return []
        general_fn = getattr(self.finnhub_client, "general_news", None)
        if not callable(general_fn):
            return []

        now_ny = normalize_ny_datetime(as_of) if as_of is not None else datetime.now(NY_TIMEZONE)
        if (
            self._macro_cache_ts is not None
            and (now_ny - self._macro_cache_ts).total_seconds() < cache_ttl_minutes * 60.0
        ):
            return list(self._macro_cache_items[:max_items])

        try:
            raw_articles = general_fn("general", min_id=0)
        except Exception as exc:
            logger.debug("Macro general_news fetch skipped: %s", exc)
            return []

        if not isinstance(raw_articles, list):
            return []

        matched: list[NewsItem] = []
        for entry in raw_articles:
            if not isinstance(entry, dict):
                continue
            headline = str(entry.get("headline") or "").strip()
            if not headline:
                continue
            summary = str(entry.get("summary") or "").strip()
            combined_lower = f"{headline} {summary}".lower()
            if not any(kw in combined_lower for kw in _MACRO_POLITICAL_SOCIAL_KEYWORDS):
                continue
            source = str(entry.get("source") or "finnhub").strip() or "finnhub"
            url = str(entry.get("url") or "").strip()
            raw_dt = entry.get("datetime")
            matched.append(
                NewsItem(
                    headline=headline,
                    summary=summary,
                    source=source,
                    url=url,
                    published_at=normalize_ny_datetime(raw_dt),
                    provider="finnhub",
                )
            )

        deduped = self.deduplicate(matched)
        self._macro_cache_ts = now_ny
        self._macro_cache_items = deduped
        return list(deduped[:max_items])

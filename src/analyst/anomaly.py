"""Deterministic ($0, no-LLM) social/media velocity and SEC 8-K anomaly detector."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta

from src.analyst.models import (
    NY_TIMEZONE,
    NewsItem,
    SecFilingEvent,
    SocialAnomalyMetrics,
    normalize_ny_datetime,
)
from src.analyst.news import normalize_source_name

_NEGATIVE_CRISIS_KEYWORDS: tuple[str, ...] = (
    "scandal",
    "fraud",
    "sec probe",
    "sec investigation",
    "doj",
    "indict",
    "lawsuit",
    "class action",
    "subpoena",
    "whistleblower",
    "resigns",
    "resignation",
    "ousted",
    "fired",
    "ceo",
    "cfo",
    "outage",
    "breach",
    "hack",
    "recall",
    "crash",
    "plunge",
    "plunges",
    "tumbles",
    "slumps",
    "sell-off",
    "selloff",
    "bankruptcy",
    "insolvency",
    "delisting",
    "restatement",
    "non-reliance",
    "impairment",
    "downgrade",
    "short seller",
    "short-seller",
    "boycott",
    "antitrust",
    "ban",
    "warning",
    "guidance cut",
    "cuts guidance",
    "misses",
    "crisis",
)

_POSITIVE_REBOUND_KEYWORDS: tuple[str, ...] = (
    "overreaction",
    "buying opportunity",
    "upgrade",
    "defends",
    "rebound",
    "recovery",
    "patch",
    "fix",
    "resolved",
    "reaffirms",
    "buy the dip",
    "beats",
    "rally",
    "surges",
)


def _headline_has_any(item: NewsItem, keywords: tuple[str, ...]) -> bool:
    text = f"{item.headline} {item.summary}".lower()
    return any(kw in text for kw in keywords)


def compute_social_anomaly_metrics(
    symbol: str,
    recent_items: Sequence[NewsItem],
    baseline_items_14d: Sequence[NewsItem] | None = None,
    sec_events: Sequence[SecFilingEvent] = (),
    as_of: datetime | None = None,
) -> SocialAnomalyMetrics:
    """Compute deterministic news-velocity, source-burst, polarization, and SEC 8-K flags.

    Channel A uses Alpaca (or supplied 14d baseline items) to avoid Finnhub's 250-item cap.
    Channel B measures intraday 1h/6h arrival-rate bursts against the prior 6h-48h rate.
    """
    norm_symbol = symbol.strip().upper()
    if not norm_symbol:
        raise ValueError("symbol must be a non-empty string")

    now_ny = normalize_ny_datetime(as_of) if as_of is not None else datetime.now(NY_TIMEZONE)
    cutoff_24h = now_ny - timedelta(hours=24)
    cutoff_6h = now_ny - timedelta(hours=6)
    cutoff_1h = now_ny - timedelta(hours=1)
    cutoff_48h = now_ny - timedelta(hours=48)

    items_24h = [
        item for item in recent_items if cutoff_24h <= normalize_ny_datetime(item.published_at) <= now_ny
    ]
    count_24h = len(items_24h)

    # Channel A: 14-day daily baseline (prefer explicit baseline_items_14d or Alpaca items)
    baseline_pool = (
        list(baseline_items_14d)
        if baseline_items_14d is not None
        else [item for item in recent_items if item.provider == "alpaca"]
    )
    day_counts: dict[str, int] = defaultdict(int)
    day_sources: dict[str, set[str]] = defaultdict(set)
    cutoff_14d = now_ny - timedelta(days=14)
    today_key = now_ny.date().isoformat()
    for item in baseline_pool:
        ts = normalize_ny_datetime(item.published_at)
        if cutoff_14d <= ts < cutoff_24h:
            dkey = ts.date().isoformat()
            if dkey != today_key:
                day_counts[dkey] += 1
                src_key = normalize_source_name(item.source)
                if src_key:
                    day_sources[dkey].add(src_key)

    # Build a 13-day prior window (days with 0 articles contribute 0.0 to mean/std)
    prior_days = [
        (now_ny.date() - timedelta(days=d)).isoformat() for d in range(1, 14)
    ]
    daily_series = [float(day_counts.get(d, 0)) for d in prior_days]
    if any(v > 0.0 for v in daily_series):
        baseline_mean_14d = sum(daily_series) / len(daily_series)
        variance = sum((v - baseline_mean_14d) ** 2 for v in daily_series) / len(daily_series)
        baseline_std_14d = math.sqrt(variance)
        # When computing Channel A ratio against an Alpaca baseline, compare apples-to-apples if
        # recent_items includes Finnhub/RSS, or use count_24h if baseline is combined.
        alpaca_24h = sum(1 for item in items_24h if item.provider == "alpaca")
        channel_a_count = (
            alpaca_24h
            if (baseline_items_14d is None and alpaca_24h > 0)
            else count_24h
        )
        velocity_ratio_24h = channel_a_count / max(baseline_mean_14d, 1.0)
        velocity_zscore = (channel_a_count - baseline_mean_14d) / max(baseline_std_14d, 1.0)
    else:
        baseline_mean_14d = 0.0
        baseline_std_14d = 0.0
        velocity_ratio_24h = 0.0
        velocity_zscore = 0.0

    # Channel B: Intraday arrival-rate burst (immune to Finnhub 250-article cap)
    count_6h = sum(
        1 for item in recent_items if cutoff_6h <= normalize_ny_datetime(item.published_at) <= now_ny
    )
    count_1h = sum(
        1 for item in recent_items if cutoff_1h <= normalize_ny_datetime(item.published_at) <= now_ny
    )
    prior_42h_count = sum(
        1
        for item in recent_items
        if cutoff_48h <= normalize_ny_datetime(item.published_at) < cutoff_6h
    )
    prior_rate_per_hour = prior_42h_count / 42.0
    rate_6h_per_hour = count_6h / 6.0
    burst_ratio_6h = (
        rate_6h_per_hour / max(prior_rate_per_hour, 1.0 / 6.0) if count_6h > 0 else 0.0
    )
    burst_ratio_1h = (
        float(count_1h) / max(prior_rate_per_hour, 0.5) if count_1h > 0 else 0.0
    )

    news_velocity_spike = (count_24h >= 5) and (
        velocity_ratio_24h >= 3.0 or velocity_zscore >= 2.5 or burst_ratio_6h >= 3.0
    )

    # Source burst (normalized against syndication)
    sources_24h = {
        normalize_source_name(item.source)
        for item in items_24h
        if normalize_source_name(item.source)
    }
    distinct_sources_24h = len(sources_24h)
    avg_prior_sources = (
        sum(len(day_sources.get(d, set())) for d in prior_days) / len(prior_days)
        if day_sources
        else 1.0
    )
    source_burst_ratio = distinct_sources_24h / max(avg_prior_sources, 1.0)

    # Headline lexical negativity & polarization
    neg_count = sum(1 for item in items_24h if _headline_has_any(item, _NEGATIVE_CRISIS_KEYWORDS))
    pos_count = sum(1 for item in items_24h if _headline_has_any(item, _POSITIVE_REBOUND_KEYWORDS))
    negative_headline_ratio = (neg_count / count_24h) if count_24h > 0 else 0.0
    has_polarization = count_24h >= 4 and neg_count >= 2 and pos_count >= 1

    # SEC EDGAR 8-K flags
    sec_8k_structural_red_flag = any(ev.is_structural_red_flag for ev in sec_events)
    sec_8k_material_flag = any(ev.is_material_event for ev in sec_events)
    sec_8k_items = sorted({code for ev in sec_events for code in ev.items})

    return SocialAnomalyMetrics(
        symbol=norm_symbol,
        count_24h=count_24h,
        baseline_mean_14d=round(baseline_mean_14d, 4),
        baseline_std_14d=round(baseline_std_14d, 4),
        velocity_ratio_24h=round(velocity_ratio_24h, 4),
        velocity_zscore=round(velocity_zscore, 4),
        burst_ratio_6h=round(burst_ratio_6h, 4),
        burst_ratio_1h=round(burst_ratio_1h, 4),
        news_velocity_spike=news_velocity_spike,
        distinct_sources_24h=distinct_sources_24h,
        source_burst_ratio=round(source_burst_ratio, 4),
        negative_headline_ratio=round(negative_headline_ratio, 4),
        has_polarization=has_polarization,
        sec_8k_structural_red_flag=sec_8k_structural_red_flag,
        sec_8k_material_flag=sec_8k_material_flag,
        sec_8k_items=sec_8k_items,
    )

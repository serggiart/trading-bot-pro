"""Deterministic unit tests for $0 social anomaly detection, SEC 8-K, and Gemini shock taxonomy."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.analyst import (
    NY_TIMEZONE,
    GeminiAnalyst,
    NewsAggregator,
    NewsItem,
    SecFilingEvent,
    ShockClassificationReport,
    compute_social_anomaly_metrics,
    evaluate_shock_report_gates,
    normalize_source_name,
)


def _make_item(
    headline: str,
    source: str,
    published_at: datetime,
    provider: str = "finnhub",
) -> NewsItem:
    return NewsItem(
        headline=headline,
        summary="",
        source=source,
        url=f"https://example.com/{abs(hash((headline, source, published_at.isoformat())))}",
        published_at=published_at,
        provider=provider,  # type: ignore[arg-type]
    )


def test_normalize_source_name_deduplicates_syndicated_and_regional_outlets() -> None:
    assert normalize_source_name("Benzinga via Yahoo Finance") == "benzinga"
    assert normalize_source_name("Yahoo Finance UK") == "yahoo finance"
    assert normalize_source_name("Yahoo Finance Canada") == "yahoo finance"
    assert normalize_source_name("Reuters International") == "reuters"
    assert normalize_source_name("WSJ") == "wall street journal"

    now_ny = datetime(2026, 11, 20, 12, 0, tzinfo=NY_TIMEZONE)
    items = [
        _make_item("NVDA headline 1", "Yahoo Finance UK", now_ny),
        _make_item("NVDA headline 2", "Yahoo Finance Canada", now_ny),
        _make_item("NVDA headline 3", "Benzinga via Yahoo", now_ny),
        _make_item("NVDA headline 4", "Benzinga", now_ny),
        _make_item("NVDA headline 5", "Reuters", now_ny),
    ]
    distinct = NewsAggregator.distinct_sources(items)
    assert len(distinct) == 3


def test_fetch_google_news_rss_and_sec_8k_events_with_mocks() -> None:
    now_ny = datetime(2026, 11, 20, 14, 0, tzinfo=NY_TIMEZONE)
    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>NVDA faces viral CEO controversy - Reuters</title>
        <link>https://reuters.com/nvda-1</link>
        <pubDate>Fri, 20 Nov 2026 17:30:00 GMT</pubDate>
        <source url="https://reuters.com">Reuters</source>
      </item>
      <item>
        <title>Analysts call NVDA drop an overreaction - CNBC</title>
        <link>https://cnbc.com/nvda-2</link>
        <pubDate>Fri, 20 Nov 2026 18:00:00 GMT</pubDate>
        <source url="https://cnbc.com">CNBC</source>
      </item>
    </channel></rss>"""

    def _mock_http_get(url: str, **kwargs):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if "news.google.com/rss" in url:
            resp.text = sample_rss
        elif "company_tickers.json" in url:
            resp.json.return_value = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA"}}
        elif "CIK0001045810.json" in url:
            resp.json.return_value = {
                "filings": {
                    "recent": {
                        "form": ["8-K", "10-Q", "8-K/A"],
                        "filingDate": ["2026-11-19", "2026-11-15", "2026-11-18"],
                        "items": [["5.02", "8.01"], [], ["4.02"]],
                        "accessionNumber": ["0001045810-26-000111", "0001045810-26-000100", "0001045810-26-000109"],
                    }
                }
            }
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        return resp

    agg = NewsAggregator(http_get=_mock_http_get, finnhub_client=None, news_client=None)
    rss_items = agg.fetch_google_news_rss("NVDA", lookback_days=1, as_of=now_ny)
    assert len(rss_items) == 2
    assert all(it.provider == "google_rss" for it in rss_items)
    assert {it.source for it in rss_items} == {"Reuters", "CNBC"}

    sec_events = agg.fetch_sec_8k_events("NVDA", lookback_days=7, as_of=now_ny)
    assert len(sec_events) == 2
    assert any(ev.is_material_event and "5.02" in ev.items for ev in sec_events)
    assert any(ev.is_structural_red_flag and "4.02" in ev.items for ev in sec_events)


def test_compute_social_anomaly_metrics_detects_velocity_spike_and_polarization() -> None:
    now_ny = datetime(2026, 11, 20, 15, 0, tzinfo=NY_TIMEZONE)
    # 14d baseline: 1 Alpaca article every 2 days (~0.5/day)
    baseline = [
        _make_item(f"Routine update {d}", "Benzinga", now_ny - timedelta(days=d), provider="alpaca")
        for d in range(2, 14, 2)
    ]
    # Burst in last 6h: 8 articles across 5 independent sources with crisis + overreaction headlines
    recent = [
        _make_item("NVDA CEO scandal sparks sell-off", "Reuters", now_ny - timedelta(minutes=20)),
        _make_item("NVDA plunges on viral crisis", "Bloomberg", now_ny - timedelta(minutes=40)),
        _make_item("DOJ probe fears hit NVDA", "CNBC", now_ny - timedelta(hours=1)),
        _make_item("Wall Street calls NVDA drop an overreaction", "MarketWatch", now_ny - timedelta(hours=2)),
        _make_item("NVDA outage sparks downgrade", "Seeking Alpha", now_ny - timedelta(hours=3)),
        _make_item("NVDA selloff accelerates", "Reuters", now_ny - timedelta(hours=4)),
        _make_item("NVDA buying opportunity after slump", "Benzinga", now_ny - timedelta(hours=5), provider="alpaca"),
        _make_item("NVDA tumbles on headline shock", "CNBC", now_ny - timedelta(hours=5, minutes=30), provider="alpaca"),
    ]
    metrics = compute_social_anomaly_metrics(
        symbol="NVDA",
        recent_items=recent,
        baseline_items_14d=baseline,
        as_of=now_ny,
    )
    assert metrics.count_24h == 8
    assert metrics.news_velocity_spike is True
    assert metrics.burst_ratio_6h >= 3.0
    assert metrics.distinct_sources_24h == 6
    assert metrics.negative_headline_ratio >= 0.5
    assert metrics.has_polarization is True


def test_gemini_evaluate_shock_sec_8k_override_and_transient_approval() -> None:
    now_ny = datetime(2026, 11, 20, 15, 0, tzinfo=NY_TIMEZONE)
    news = [
        _make_item("CEO controversy hits stock", "Reuters", now_ny - timedelta(minutes=15)),
        _make_item("PR crisis sparks selloff", "Bloomberg", now_ny - timedelta(minutes=30)),
        _make_item("Core demand intact despite scandal", "CNBC", now_ny - timedelta(minutes=45)),
        _make_item("Analysts see overreaction", "WSJ", now_ny - timedelta(hours=1)),
    ]

    # Case 1: SEC 8-K Item 4.02 overrides LLM deterministically -> STRUCTURAL_IMPAIRMENT + defensive exit
    mock_genai = MagicMock()
    analyst = GeminiAnalyst(client=mock_genai)
    sec_402 = [
        SecFilingEvent(
            symbol="NVDA",
            form="8-K",
            filing_date="2026-11-20",
            items=["4.02"],
            is_structural_red_flag=True,
            is_material_event=False,
        )
    ]
    res_override = analyst.evaluate_shock(
        symbol="NVDA",
        news_items=news,
        sec_events=sec_402,
        as_of=now_ny,
        log_to_audit=False,
    )
    assert res_override.sec_override_applied is True
    assert res_override.report.event_classification == "STRUCTURAL_IMPAIRMENT"
    assert res_override.report.fundamentals_intact is False
    assert res_override.approved_shock_reversal is False
    assert res_override.defensive_exit_triggered is True
    mock_genai.models.generate_content.assert_not_called()

    # Case 2: Clean TRANSIENT_SOCIAL_SHOCK with negative sentiment (-0.75) -> APPROVED for shock_reversal
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        parsed=ShockClassificationReport(
            ticker="NVDA",
            event_classification="TRANSIENT_SOCIAL_SHOCK",
            catalyst_category="ceo_exec_scandal",
            sentiment_score=-0.75,
            confidence_score=0.85,
            independent_sources_count=4,
            fundamentals_intact=True,
            is_contagion_or_systemic=False,
            manipulation_risk=False,
            rationale="PR controversy with intact core AI chip demand.",
        )
    )
    res_transient = analyst.evaluate_shock(
        symbol="NVDA",
        news_items=news,
        sec_events=[],
        as_of=now_ny,
        log_to_audit=False,
    )
    assert res_transient.sec_override_applied is False
    assert res_transient.approved_shock_reversal is True
    assert res_transient.defensive_exit_triggered is False
    assert res_transient.rejection_reasons == []

    # Case 3: evaluate_shock_report_gates rejects systemic contagion
    bad_report = res_transient.report.model_copy(update={"is_contagion_or_systemic": True})
    approved, rej, def_trig, _ = evaluate_shock_report_gates(bad_report, res_transient.anomaly_metrics)
    assert approved is False
    assert def_trig is False
    assert any("systemic" in r for r in rej)


def test_evaluate_shock_preclose_deterministic_short_circuit(tmp_path) -> None:
    from unittest.mock import MagicMock
    from src.analyst.client import GeminiAnalyst
    from src.storage import TradingAuditStore

    now_ny = datetime(2026, 12, 17, 15, 52, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "shock_skip.db")
    mock_genai = MagicMock()
    analyst = GeminiAnalyst(client=mock_genai, audit_store=store, api_key="test-key")

    calm_news = [
        NewsItem(
            headline="Company announces routine conference appearance",
            summary="No material news.",
            source="Reuters",
            published_at=now_ny - timedelta(hours=2),
            provider="finnhub",
        )
    ]
    # 1) require_velocity_spike=True with no spike -> 0 Gemini calls!
    res_no_spike = analyst.evaluate_shock(
        symbol="AMD",
        news_items=calm_news,
        sec_events=[],
        as_of=now_ny,
        log_to_audit=True,
        require_velocity_spike=True,
    )
    assert res_no_spike.report.event_classification == "NO_SHOCK_OR_NOISE"
    assert res_no_spike.signal_id is None
    mock_genai.models.generate_content.assert_not_called()

    # 2) skip_if_non_negative_and_calm=True with purely bullish spike -> 0 Gemini calls!
    bullish_spike = [
        NewsItem(
            headline=f"AMD surges to record high after AI chip demand #{i}",
            summary="Strong growth across all segments.",
            source=f"Source{i}",
            published_at=now_ny - timedelta(minutes=i + 1),
            provider="finnhub",
        )
        for i in range(12)
    ]
    res_bull = analyst.evaluate_shock(
        symbol="AMD",
        news_items=bullish_spike,
        sec_events=[],
        as_of=now_ny,
        log_to_audit=True,
        require_velocity_spike=True,
        skip_if_non_negative_and_calm=True,
    )
    assert res_bull.report.event_classification == "NO_SHOCK_OR_NOISE"
    mock_genai.models.generate_content.assert_not_called()

    # 3) SEC 8-K structural red flag ALWAYS overrides even with require_velocity_spike=True!
    red_flag = SecFilingEvent(
        symbol="AMD",
        form="8-K",
        filing_date="2026-12-17",
        items=["4.02"],
        is_structural_red_flag=True,
        is_material_event=True,
    )
    res_sec = analyst.evaluate_shock(
        symbol="AMD",
        news_items=calm_news,
        sec_events=[red_flag],
        as_of=now_ny,
        log_to_audit=False,
        require_velocity_spike=True,
        skip_if_non_negative_and_calm=True,
    )
    assert res_sec.sec_override_applied is True
    assert res_sec.defensive_exit_triggered is True
    mock_genai.models.generate_content.assert_not_called()
    store.close()

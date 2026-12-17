"""Gemini AI Analyst client with strict deterministic gating and SQLite audit logging."""

from __future__ import annotations

import logging
import math
import os
import ssl
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.analyst.anomaly import compute_social_anomaly_metrics
from src.analyst.models import (
    AnalystConfig,
    AnalystEvaluationResult,
    AnalystReport,
    NewsItem,
    SecFilingEvent,
    ShockClassificationReport,
    ShockEvaluationResult,
    SocialAnomalyMetrics,
)
from src.analyst.news import NewsAggregator
from src.storage import TradingAuditStore

logger = logging.getLogger(__name__)
_RETRYABLE_MODEL_STATUS_CODES = frozenset({404, 429, 500, 503, 504})


def compute_relative_volume(current_volume: float, avg_volume_20d: float) -> float:
    """Compute current_volume / avg_volume_20d safely, returning 0.0 for invalid/<=0 inputs."""
    cur = float(current_volume)
    avg = float(avg_volume_20d)
    if not (math.isfinite(cur) and math.isfinite(avg)):
        return 0.0
    if cur <= 0.0 or avg <= 0.0:
        return 0.0
    return cur / avg


def map_sentiment_label(sentiment_score: float) -> Literal["bullish", "bearish", "neutral"]:
    """Map continuous sentiment score in [-1.0, 1.0] to a discrete SQLite audit label."""
    if sentiment_score > 0.10:
        return "bullish"
    if sentiment_score < -0.10:
        return "bearish"
    return "neutral"


def evaluate_report_gates(
    report: AnalystReport,
    relative_volume: float,
    config: AnalystConfig,
) -> list[str]:
    """Apply deterministic anti-desinformation and risk gates to an AI AnalystReport."""
    reasons: list[str] = []
    if report.sentiment_score < config.min_sentiment_score:
        reasons.append(
            f"sentiment_score {report.sentiment_score:.2f} < {config.min_sentiment_score:.2f} (non-bullish sentiment)"
        )
    if report.confidence_score < config.min_confidence:
        reasons.append(
            f"confidence_score {report.confidence_score:.2f} < {config.min_confidence:.2f}"
        )
    if report.independent_sources_count < config.min_independent_sources:
        reasons.append(
            f"independent_sources_count {report.independent_sources_count} < "
            f"{config.min_independent_sources}"
        )
    if not report.volume_confirmed:
        reasons.append("volume_confirmed is False")
    if relative_volume < config.min_relative_volume:
        reasons.append(
            f"relative_volume {relative_volume:.2f} < {config.min_relative_volume:.2f} "
            "(price-volume divergence)"
        )
    if report.manipulation_risk:
        reasons.append("manipulation_risk flagged True")
    return reasons


def evaluate_shock_report_gates(
    report: ShockClassificationReport,
    anomaly_metrics: SocialAnomalyMetrics,
    *,
    min_confidence: float = 0.75,
    min_offensive_sources: int = 3,
    min_defensive_sources: int = 2,
) -> tuple[bool, list[str], bool, list[str]]:
    """Apply deterministic offensive (shock_reversal) & defensive exit gates to a shock report.

    Does NOT apply ``min_sentiment_score >= -0.10`` because social shocks are negative by definition.
    Returns ``(approved_shock_reversal, rejection_reasons, defensive_exit_triggered, defensive_reasons)``.
    """
    rejection_reasons: list[str] = []
    if anomaly_metrics.sec_8k_structural_red_flag:
        rejection_reasons.append(
            f"SEC 8-K structural red flag detected (items: {', '.join(anomaly_metrics.sec_8k_items)})"
        )
    if report.event_classification != "TRANSIENT_SOCIAL_SHOCK":
        rejection_reasons.append(
            f"event_classification is {report.event_classification} (must be TRANSIENT_SOCIAL_SHOCK)"
        )
    if not report.fundamentals_intact:
        rejection_reasons.append("fundamentals_intact is False")
    if report.is_contagion_or_systemic:
        rejection_reasons.append("is_contagion_or_systemic is True")
    if report.manipulation_risk:
        rejection_reasons.append("manipulation_risk flagged True")
    if report.confidence_score < min_confidence:
        rejection_reasons.append(
            f"confidence_score {report.confidence_score:.2f} < {min_confidence:.2f}"
        )
    if report.independent_sources_count < min_offensive_sources:
        rejection_reasons.append(
            f"independent_sources_count {report.independent_sources_count} < {min_offensive_sources}"
        )

    defensive_reasons: list[str] = []
    if anomaly_metrics.sec_8k_structural_red_flag:
        defensive_reasons.append(
            f"Deterministic SEC 8-K structural red flag ({', '.join(anomaly_metrics.sec_8k_items)})"
        )
    elif (
        report.event_classification == "STRUCTURAL_IMPAIRMENT"
        and report.confidence_score >= min_confidence
        and report.independent_sources_count >= min_defensive_sources
    ):
        defensive_reasons.append(
            f"Confirmed STRUCTURAL_IMPAIRMENT (confidence={report.confidence_score:.2f}, "
            f"sources={report.independent_sources_count}, category={report.catalyst_category})"
        )

    return (
        len(rejection_reasons) == 0,
        rejection_reasons,
        len(defensive_reasons) > 0,
        defensive_reasons,
    )


def _select_prompt_articles(
    news_items: Sequence[NewsItem],
    max_articles: int,
) -> list[NewsItem]:
    """Select up to `max_articles` newest items while preserving distinct source coverage."""
    if not news_items or max_articles <= 0:
        return []
    ordered = sorted(news_items, key=lambda item: item.published_at, reverse=True)
    if len(ordered) <= max_articles:
        return ordered

    selected: list[NewsItem] = []
    selected_indices: set[int] = set()
    seen_sources: set[str] = set()

    # Pass 1: guarantee at least the newest article from each distinct source
    for idx, item in enumerate(ordered):
        source_key = item.source.strip().lower()
        if source_key not in seen_sources:
            seen_sources.add(source_key)
            selected.append(item)
            selected_indices.add(idx)
            if len(selected) >= max_articles:
                return selected

    # Pass 2: fill remaining budget with the freshest remaining articles
    for idx, item in enumerate(ordered):
        if idx not in selected_indices:
            selected.append(item)
            if len(selected) >= max_articles:
                break
    return selected


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to `max_chars` characters."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 3].rstrip()}..."


def _build_analysis_prompt(
    symbol: str,
    current_volume: float,
    avg_volume_20d: float,
    relative_volume: float,
    news_items: Sequence[NewsItem],
    sources: Sequence[str],
    config: AnalystConfig,
    macro_news_items: Sequence[NewsItem] = (),
) -> str:
    """Build a concise, deterministic prompt for Gemini structured evaluation."""
    prompt_items = _select_prompt_articles(news_items, config.max_prompt_articles)
    if prompt_items:
        formatted_articles = "\n".join(
            (
                f"- [{item.published_at.isoformat()}] ({item.provider}/{item.source}) "
                f"{item.headline}"
                + (
                    f" — {_truncate_text(item.summary, config.max_summary_chars)}"
                    if item.summary
                    else ""
                )
            )
            for item in prompt_items
        )
    else:
        formatted_articles = "- No recent news articles found in the lookback window."

    macro_section = ""
    if macro_news_items:
        formatted_macro = "\n".join(
            (
                f"- [{item.published_at.isoformat()}] ({item.source}) {item.headline}"
                + (
                    f" — {_truncate_text(item.summary, 160)}"
                    if item.summary
                    else ""
                )
            )
            for item in list(macro_news_items)[:5]
        )
        macro_section = (
            f"Macro, Political, Regulatory & Social Context (General Market Feed):\n"
            f"{formatted_macro}\n\n"
        )

    sources_summary = ", ".join(sources) if sources else "None"
    return (
        f"Evaluate equity ticker {symbol} for trading signal quality and disinformation risk.\n"
        f"Market Volume Metrics:\n"
        f"- Current Volume: {current_volume:,.0f}\n"
        f"- 20-Day Average Volume: {avg_volume_20d:,.0f}\n"
        f"- Relative Volume: {relative_volume:.2f}x "
        f"(institutional confirmation threshold: {config.min_relative_volume:.2f}x)\n"
        f"- Total Deduplicated Articles: {len(news_items)} (showing {len(prompt_items)} most recent)\n"
        f"- Distinct Sources ({len(sources)}): {sources_summary}\n\n"
        f"Recent News (America/New_York):\n"
        f"{formatted_articles}\n\n"
        f"{macro_section}"
        f"Instructions (Skeptical Institutional Risk Committee):\n"
        f"1. Act as a skeptical institutional risk committee: penalize generic PR fluff, "
        f"conflicting headlines, or already priced-in hype (< 0.70 confidence_score).\n"
        f"2. Evaluate political, geopolitical, tariff, regulatory (Fed, DOJ, FTC, FDA, SEC), "
        f"and social/consumer-trend impacts on {symbol} and its sector; penalize active political "
        f"or social headwinds (< 0.70) and reward confirmed policy/social tailwinds.\n"
        f"3. Score sentiment_score in [-1.0, 1.0] and confidence_score in [0.0, 1.0]; "
        f"reserve confidence_score >= 0.70 strictly for concrete, multi-source institutional catalysts.\n"
        f"4. Count independent_sources_count strictly as distinct non-syndicated sources.\n"
        f"5. Set volume_confirmed=true only if relative volume supports institutional participation.\n"
        f"6. Set manipulation_risk=true if there are signs of rumor, pump-and-dump, or "
        f"uncorroborated hype.\n"
        f"7. Provide a concise rationale."
    )


def _parse_analyst_report(response: Any) -> AnalystReport:
    """Extract and validate AnalystReport from a google-genai GenerateContentResponse."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, AnalystReport):
        return parsed
    if isinstance(parsed, dict):
        return AnalystReport.model_validate(parsed)

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return AnalystReport.model_validate_json(text)

    raise ValueError("Gemini response did not contain a parseable AnalystReport")


def _parse_shock_report(response: Any) -> ShockClassificationReport:
    """Extract and validate ShockClassificationReport from a google-genai response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, ShockClassificationReport):
        return parsed
    if isinstance(parsed, dict):
        return ShockClassificationReport.model_validate(parsed)

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return ShockClassificationReport.model_validate_json(text)

    raise ValueError("Gemini response did not contain a parseable ShockClassificationReport")


def _build_shock_analysis_prompt(
    symbol: str,
    news_items: Sequence[NewsItem],
    sources: Sequence[str],
    anomaly_metrics: SocialAnomalyMetrics,
    sec_events: Sequence[SecFilingEvent],
    config: AnalystConfig,
) -> str:
    """Build a conservative prompt classifying a social/corporate shock event."""
    prompt_items = _select_prompt_articles(news_items, config.max_prompt_articles)
    formatted_articles = (
        "\n".join(
            f"- [{item.published_at.isoformat()}] ({item.provider}/{item.source}) {item.headline}"
            + (
                f" — {_truncate_text(item.summary, config.max_summary_chars)}"
                if item.summary
                else ""
            )
            for item in prompt_items
        )
        if prompt_items
        else "- No recent news articles found."
    )
    sec_section = (
        "\n".join(
            f"- [{ev.filing_date}] {ev.form} items={ev.items} "
            f"(structural_red_flag={ev.is_structural_red_flag})"
            for ev in sec_events
        )
        if sec_events
        else "- None in last 7 days."
    )
    sources_summary = ", ".join(sources) if sources else "None"
    return (
        f"Classify the corporate/social shock event affecting equity ticker {symbol}.\n"
        f"Social Velocity & Anomaly Metrics:\n"
        f"- 24h Articles: {anomaly_metrics.count_24h} | 14d Baseline Mean: {anomaly_metrics.baseline_mean_14d:.2f}\n"
        f"- Velocity Ratio 24h: {anomaly_metrics.velocity_ratio_24h:.2f}x | Z-Score: {anomaly_metrics.velocity_zscore:.2f}\n"
        f"- 6h Burst Ratio: {anomaly_metrics.burst_ratio_6h:.2f}x | 1h Burst Ratio: {anomaly_metrics.burst_ratio_1h:.2f}x\n"
        f"- Distinct Normalized Sources (24h): {anomaly_metrics.distinct_sources_24h} ({sources_summary})\n"
        f"- Negative Headline Ratio: {anomaly_metrics.negative_headline_ratio:.2%}\n\n"
        f"Recent SEC EDGAR 8-K Filings (7d):\n{sec_section}\n\n"
        f"Recent News (America/New_York):\n{formatted_articles}\n\n"
        f"Strict Conservative Risk-Committee Classification Rules:\n"
        f"1. Classify as TRANSIENT_SOCIAL_SHOCK ONLY if: (a) trigger is reputational/PR crisis, "
        f"executive scandal/comment without accounting fraud, contained operational outage, or "
        f"viral competitor fear; (b) core cash flow, customer demand, and solvency remain intact; "
        f"(c) corroborated by >=3 independent non-syndicated sources.\n"
        f"2. Classify as STRUCTURAL_IMPAIRMENT (default when uncertain) if: formal SEC/DOJ fraud "
        f"probe, financial restatement, insolvency/liquidity crisis, loss of >20% core revenue, "
        f"regulatory ban of core product, or severe structural guidance collapse.\n"
        f"3. Classify as MACRO_SYSTEMIC_SHOCK if driven by broad macro/tariffs/rates/geopolitics.\n"
        f"4. Classify as NO_SHOCK_OR_NOISE if routine chatter or uncorroborated rumor.\n"
        f"5. CONSERVATIVE BIAS: When ambiguous between transient and structural damage, ALWAYS "
        f"classify as STRUCTURAL_IMPAIRMENT or NO_SHOCK_OR_NOISE.\n"
        f"6. Provide a concise rationale."
    )


class GeminiAnalyst:
    """Probabilistic AI news/volume analyst wrapped in strict deterministic gates."""

    @staticmethod
    def _create_tls_context() -> ssl.SSLContext:
        """Build a verified TLS context preferring certifi's CA bundle."""
        try:
            import certifi

            cafile = certifi.where()
            if cafile and os.path.exists(cafile):
                return ssl.create_default_context(cafile=cafile)
        except Exception:
            pass
        return ssl.create_default_context()

    @staticmethod
    def _build_default_genai_client(
        api_key: str | None,
        config: AnalystConfig,
    ) -> Any:
        """Build a google.genai.Client with certifi TLS and optional IPv4 transport."""
        kwargs: dict[str, Any] = {}
        if api_key:
            kwargs["api_key"] = api_key
        tls_context = GeminiAnalyst._create_tls_context()
        if config.force_ipv4:
            read_timeout = max(config.request_timeout_ms / 1000.0, 5.0)
            http_client = httpx.Client(
                verify=tls_context,
                transport=httpx.HTTPTransport(local_address="0.0.0.0", verify=tls_context),
                timeout=httpx.Timeout(
                    connect=5.0,
                    read=read_timeout,
                    write=10.0,
                    pool=5.0,
                ),
            )
            kwargs["http_options"] = types.HttpOptions(httpx_client=http_client)
        else:
            http_client = httpx.Client(verify=tls_context)
            kwargs["http_options"] = types.HttpOptions(httpx_client=http_client)
        return genai.Client(**kwargs)

    def __init__(
        self,
        audit_store: TradingAuditStore | None = None,
        news_aggregator: NewsAggregator | None = None,
        client: Any | None = None,
        config: AnalystConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        """Initialize GeminiAnalyst with injectable store, news aggregator, and GenAI client."""
        self._audit_store = audit_store
        self.news_aggregator = news_aggregator or NewsAggregator()
        self.config = config or AnalystConfig()
        self._api_key = api_key
        self._model_cooldowns: dict[str, float] = {}

        if client is not None:
            self._client: Any | None = client
        else:
            resolved_key = api_key or os.getenv("GEMINI_API_KEY")
            self._client = (
                self._build_default_genai_client(resolved_key, self.config)
                if resolved_key
                else None
            )

    @property
    def audit_store(self) -> TradingAuditStore:
        """Return the configured TradingAuditStore, initializing lazily if omitted."""
        if self._audit_store is None:
            self._audit_store = TradingAuditStore()
        return self._audit_store

    def _get_client(self) -> Any:
        """Return injected or lazily constructed google.genai.Client."""
        if self._client is None:
            resolved_key = self._api_key or os.getenv("GEMINI_API_KEY")
            self._client = self._build_default_genai_client(resolved_key, self.config)
        return self._client

    def _ordered_candidate_models(self) -> list[str]:
        """Return configured models with currently cooled-down models deprioritized."""
        configured = list(
            dict.fromkeys([self.config.model_name, *self.config.fallback_models])
        )
        now = time.monotonic()
        healthy: list[str] = []
        cooled_down: list[str] = []
        for model_id in configured:
            until = self._model_cooldowns.get(model_id, 0.0)
            if until > now:
                cooled_down.append(model_id)
            else:
                self._model_cooldowns.pop(model_id, None)
                healthy.append(model_id)
        return healthy + cooled_down

    def _mark_model_cooldown(self, model_id: str) -> None:
        """Temporarily deprioritize a model that returned a transient failure/timeout."""
        if self.config.model_cooldown_seconds > 0.0:
            self._model_cooldowns[model_id] = (
                time.monotonic() + self.config.model_cooldown_seconds
            )

    def evaluate(
        self,
        symbol: str,
        current_volume: float,
        avg_volume_20d: float,
        news_items: Sequence[NewsItem] | None = None,
        as_of: datetime | None = None,
    ) -> AnalystEvaluationResult:
        """Analyze recent news + relative volume via Gemini, gate deterministically, and log."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")

        relative_volume = compute_relative_volume(current_volume, avg_volume_20d)
        if news_items is None:
            items = self.news_aggregator.fetch_news(
                normalized_symbol,
                lookback_hours=self.config.lookback_hours,
                as_of=as_of,
            )
        else:
            items = NewsAggregator.deduplicate(news_items)

        sources = NewsAggregator.distinct_sources(items)
        macro_items: Sequence[NewsItem] = ()
        fetch_macro_fn = getattr(self.news_aggregator, "fetch_macro_context_news", None)
        if callable(fetch_macro_fn):
            try:
                fetched_macro = fetch_macro_fn(as_of=as_of)
                if isinstance(fetched_macro, list):
                    macro_items = fetched_macro
            except Exception:
                macro_items = ()
        prompt = _build_analysis_prompt(
            symbol=normalized_symbol,
            current_volume=float(current_volume),
            avg_volume_20d=float(avg_volume_20d),
            relative_volume=relative_volume,
            news_items=items,
            sources=sources,
            config=self.config,
            macro_news_items=macro_items,
        )

        client = self._get_client()
        gen_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AnalystReport,
            temperature=0.1,
            http_options=types.HttpOptions(
                timeout=self.config.request_timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=self.config.retry_attempts),
            ),
        )
        candidate_models = self._ordered_candidate_models()
        response: Any = None
        last_exc: Exception | None = None
        for idx, model_id in enumerate(candidate_models):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=gen_config,
                )
                self._model_cooldowns.pop(model_id, None)
                break
            except genai_errors.APIError as exc:
                status_code = getattr(exc, "code", None)
                if status_code in _RETRYABLE_MODEL_STATUS_CODES:
                    self._mark_model_cooldown(model_id)
                    if idx < len(candidate_models) - 1:
                        logger.warning(
                            "Gemini model %s returned %s; falling back to %s",
                            model_id,
                            status_code,
                            candidate_models[idx + 1],
                        )
                        if type(client) is genai.Client and status_code in {429, 500, 503, 504}:
                            time.sleep(0.75 * (idx + 1))
                        last_exc = exc
                        continue
                raise
            except (httpx.TimeoutException, TimeoutError) as exc:
                self._mark_model_cooldown(model_id)
                if idx < len(candidate_models) - 1:
                    logger.warning(
                        "Gemini model %s timed out (%s); falling back to %s",
                        model_id,
                        type(exc).__name__,
                        candidate_models[idx + 1],
                    )
                    last_exc = exc
                    continue
                raise
        if response is None and last_exc is not None:
            raise last_exc
        report = _parse_analyst_report(response)

        rejection_reasons = evaluate_report_gates(
            report=report,
            relative_volume=relative_volume,
            config=self.config,
        )
        approved = len(rejection_reasons) == 0

        signal_id = self.audit_store.log_ai_signal(
            symbol=normalized_symbol,
            sentiment=map_sentiment_label(report.sentiment_score),
            confidence_score=report.confidence_score,
            consensus_count=report.independent_sources_count,
            sources=sources,
            rationale=report.rationale,
            passed_threshold=approved,
        )

        return AnalystEvaluationResult(
            ticker=normalized_symbol,
            approved=approved,
            rejection_reasons=rejection_reasons,
            report=report,
            relative_volume=relative_volume,
            news_count=len(items),
            sources=sources,
            signal_id=signal_id,
        )

    def evaluate_shock(
        self,
        symbol: str,
        news_items: Sequence[NewsItem] | None = None,
        baseline_items_14d: Sequence[NewsItem] | None = None,
        sec_events: Sequence[SecFilingEvent] | None = None,
        as_of: datetime | None = None,
        log_to_audit: bool = True,
        require_velocity_spike: bool = False,
        skip_if_non_negative_and_calm: bool = False,
    ) -> ShockEvaluationResult:
        """Classify a social/corporate shock event via Gemini with deterministic SEC 8-K override."""
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must be a non-empty string")

        if news_items is None:
            collected = self.news_aggregator.fetch_news(
                normalized_symbol,
                lookback_hours=self.config.lookback_hours,
                as_of=as_of,
            )
            if hasattr(self.news_aggregator, "fetch_google_news_rss"):
                collected.extend(
                    self.news_aggregator.fetch_google_news_rss(
                        normalized_symbol,
                        lookback_days=1,
                        as_of=as_of,
                    )
                )
            items = NewsAggregator.deduplicate(collected)
        else:
            items = NewsAggregator.deduplicate(news_items)

        if sec_events is None:
            resolved_sec = (
                self.news_aggregator.fetch_sec_8k_events(normalized_symbol, as_of=as_of)
                if hasattr(self.news_aggregator, "fetch_sec_8k_events")
                else []
            )
        else:
            resolved_sec = list(sec_events)

        sources = NewsAggregator.distinct_sources(items)
        anomaly_metrics = compute_social_anomaly_metrics(
            symbol=normalized_symbol,
            recent_items=items,
            baseline_items_14d=baseline_items_14d,
            sec_events=resolved_sec,
            as_of=as_of,
        )

        # Deterministic pre-filter for pre-close Trigger C: avoid wasting LLM calls
        # when there is no news velocity spike or headlines are overwhelmingly non-negative.
        if not anomaly_metrics.sec_8k_structural_red_flag and (
            (require_velocity_spike and not anomaly_metrics.news_velocity_spike)
            or (skip_if_non_negative_and_calm and anomaly_metrics.negative_headline_ratio < 0.15)
        ):
            skip_reason = (
                "No news velocity spike (deterministic pre-close skip)"
                if (require_velocity_spike and not anomaly_metrics.news_velocity_spike)
                else f"Low negative headline ratio {anomaly_metrics.negative_headline_ratio:.2f} < 0.15 (deterministic pre-close skip)"
            )
            return ShockEvaluationResult(
                ticker=normalized_symbol,
                approved_shock_reversal=False,
                defensive_exit_triggered=False,
                rejection_reasons=[skip_reason],
                defensive_reasons=[],
                report=ShockClassificationReport(
                    ticker=normalized_symbol,
                    event_classification="NO_SHOCK_OR_NOISE",
                    catalyst_category="noise",
                    sentiment_score=0.0,
                    confidence_score=0.0,
                    independent_sources_count=len(sources),
                    fundamentals_intact=True,
                    is_contagion_or_systemic=False,
                    manipulation_risk=False,
                    rationale=skip_reason,
                ),
                anomaly_metrics=anomaly_metrics,
                sec_override_applied=False,
                news_count=len(items),
                sources=sources,
                signal_id=None,
            )

        # Deterministic SEC 8-K structural override short-circuits LLM optimism
        if anomaly_metrics.sec_8k_structural_red_flag:
            report = ShockClassificationReport(
                ticker=normalized_symbol,
                event_classification="STRUCTURAL_IMPAIRMENT",
                catalyst_category="accounting_fraud_insolvency",
                sentiment_score=-0.95,
                confidence_score=1.0,
                independent_sources_count=max(len(sources), 1),
                fundamentals_intact=False,
                is_contagion_or_systemic=False,
                manipulation_risk=False,
                rationale=(
                    f"Deterministic SEC EDGAR 8-K structural red flag override "
                    f"(items: {', '.join(anomaly_metrics.sec_8k_items)})."
                ),
            )
            sec_override = True
        else:
            prompt = _build_shock_analysis_prompt(
                symbol=normalized_symbol,
                news_items=items,
                sources=sources,
                anomaly_metrics=anomaly_metrics,
                sec_events=resolved_sec,
                config=self.config,
            )
            client = self._get_client()
            gen_config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ShockClassificationReport,
                temperature=0.05,
                http_options=types.HttpOptions(
                    timeout=self.config.request_timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=self.config.retry_attempts),
                ),
            )
            candidate_models = self._ordered_candidate_models()
            response: Any = None
            last_exc: Exception | None = None
            for idx, model_id in enumerate(candidate_models):
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=prompt,
                        config=gen_config,
                    )
                    self._model_cooldowns.pop(model_id, None)
                    break
                except genai_errors.APIError as exc:
                    status_code = getattr(exc, "code", None)
                    if status_code in _RETRYABLE_MODEL_STATUS_CODES:
                        self._mark_model_cooldown(model_id)
                        if idx < len(candidate_models) - 1:
                            last_exc = exc
                            continue
                    raise
                except (httpx.TimeoutException, TimeoutError) as exc:
                    self._mark_model_cooldown(model_id)
                    if idx < len(candidate_models) - 1:
                        last_exc = exc
                        continue
                    raise
            if response is None and last_exc is not None:
                raise last_exc
            report = _parse_shock_report(response)
            sec_override = False

        approved_reversal, rej_reasons, def_exit, def_reasons = evaluate_shock_report_gates(
            report=report,
            anomaly_metrics=anomaly_metrics,
        )

        signal_id: int | None = None
        if log_to_audit and self._audit_store is not None:
            signal_id = self._audit_store.log_ai_signal(
                symbol=normalized_symbol,
                sentiment=map_sentiment_label(report.sentiment_score),
                confidence_score=report.confidence_score,
                consensus_count=report.independent_sources_count,
                sources=sources,
                rationale=f"[{report.event_classification}] {report.rationale}",
                passed_threshold=approved_reversal,
            )

        return ShockEvaluationResult(
            ticker=normalized_symbol,
            approved_shock_reversal=approved_reversal,
            defensive_exit_triggered=def_exit,
            rejection_reasons=rej_reasons,
            defensive_reasons=def_reasons,
            report=report,
            anomaly_metrics=anomaly_metrics,
            sec_override_applied=sec_override,
            news_count=len(items),
            sources=sources,
            signal_id=signal_id,
        )

"""AI Analyst: multi-source news sentiment and consensus scoring."""

from src.analyst.anomaly import compute_social_anomaly_metrics
from src.analyst.client import (
    GeminiAnalyst,
    compute_relative_volume,
    evaluate_report_gates,
    evaluate_shock_report_gates,
    map_sentiment_label,
)
from src.analyst.models import (
    NY_TIMEZONE,
    AnalystConfig,
    AnalystEvaluationResult,
    AnalystReport,
    CatalystCategory,
    EventClassification,
    NewsItem,
    SecFilingEvent,
    ShockClassificationReport,
    ShockEvaluationResult,
    SocialAnomalyMetrics,
    normalize_ny_datetime,
)
from src.analyst.news import NewsAggregator, normalize_source_name

__all__ = [
    "NY_TIMEZONE",
    "AnalystConfig",
    "AnalystEvaluationResult",
    "AnalystReport",
    "CatalystCategory",
    "EventClassification",
    "NewsItem",
    "SecFilingEvent",
    "ShockClassificationReport",
    "ShockEvaluationResult",
    "SocialAnomalyMetrics",
    "NewsAggregator",
    "GeminiAnalyst",
    "compute_relative_volume",
    "compute_social_anomaly_metrics",
    "evaluate_report_gates",
    "evaluate_shock_report_gates",
    "map_sentiment_label",
    "normalize_ny_datetime",
    "normalize_source_name",
]

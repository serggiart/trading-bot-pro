"""Deterministic data models and timezone helpers for the Risk Guardian."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Mapping, Sequence
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")


def normalize_to_ny(dt: datetime) -> datetime:
    """Normalize a datetime to America/New_York timezone.

    Naive datetimes are interpreted as America/New_York wall time.
    Aware datetimes are converted to America/New_York.
    """
    if dt.tzinfo is None:
        return dt.replace(tzinfo=NY_TZ)
    return dt.astimezone(NY_TZ)


@dataclass(frozen=True, slots=True)
class GuardianConfig:
    """Deterministic risk parameters for RiskGuardian."""

    max_vix: float = 30.0
    max_correlation: float = 0.75
    blackout_hours: float = 24.0
    max_daily_drawdown_pct: float = 0.03
    risk_per_trade_pct: float = 0.01
    atr_multiplier: float = 2.0
    kelly_fraction: float = 0.25
    max_asset_exposure_pct: float = 0.20
    max_sector_exposure_pct: float = 0.35
    use_kelly_cap: bool = True
    max_stop_loss_pct: float = 0.0
    shock_max_portfolio_exposure_pct: float = 0.20
    shock_max_asset_exposure_pct: float = 0.125
    shock_risk_per_trade_pct: float = 0.0075
    shock_max_stop_loss_pct: float = 0.08
    shock_max_positions: int = 1
    enable_macro_regime_scaling: bool = False
    vix_scale_mid_threshold: float = 20.0
    vix_scale_mid_factor: float = 0.65
    vix_scale_high_threshold: float = 25.0
    vix_scale_high_factor: float = 0.40
    bear_market_max_exposure_pct: float = 0.35

    def __post_init__(self) -> None:
        if self.vix_scale_mid_threshold < 0.0:
            raise ValueError("vix_scale_mid_threshold must be non-negative")
        if self.vix_scale_high_threshold <= self.vix_scale_mid_threshold:
            raise ValueError("vix_scale_high_threshold must be > vix_scale_mid_threshold")
        if not (0.0 < self.vix_scale_high_factor <= self.vix_scale_mid_factor <= 1.0):
            raise ValueError(
                "VIX scale factors must satisfy 0 < vix_scale_high_factor <= vix_scale_mid_factor <= 1"
            )
        if not (0.0 < self.bear_market_max_exposure_pct <= 1.0):
            raise ValueError("bear_market_max_exposure_pct must be in (0, 1]")


TradeMode = Literal["normal", "shock_reversal"]
DefensiveExitAction = Literal["HOLD", "TIGHTEN_STOP", "PRE_CLOSE_TRIM_50", "DEFENSIVE_SHOCK_EXIT"]


@dataclass(frozen=True, slots=True)
class ShockContext:
    """Deterministic shock-event microstructure, taxonomy, and solvency inputs."""

    event_classification: str | None
    analyst_confidence: float
    independent_sources_count: int
    shock_z_score: float
    shock_rvol: float
    shock_low: float
    bars_since_shock: int
    rsi_14_at_shock: float
    rsi_14_now: float
    rsi_14_prev: float
    today_open: float
    today_high: float
    today_low: float
    today_close: float
    spread_pct: float = 0.0
    shock_5d_drawdown: float = 0.0
    sec_8k_structural_red_flag: bool = False
    free_cash_flow: float | None = None
    debt_to_equity: float | None = None
    pre_shock_close: float | None = None
    shock_stop_atr_mult: float = 0.50


@dataclass(frozen=True, slots=True)
class DefensiveExitDecision:
    """Deterministic defensive exit/tightening verdict for an open position under shock."""

    action: DefensiveExitAction
    triggered: bool
    reason: str
    suggested_stop_price: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PortfolioPosition:
    """Represents an existing open position in the portfolio."""

    symbol: str
    sector: str = ""
    market_value: float = 0.0
    shares: float = 0.0
    avg_price: float = 0.0
    is_shock_position: bool = False
    unrealized_intraday_pl: float | None = None

    @property
    def effective_market_value(self) -> float:
        """Return explicit market_value, falling back to shares * avg_price."""
        if self.market_value > 0.0:
            return self.market_value
        if self.shares > 0.0 and self.avg_price > 0.0:
            return self.shares * self.avg_price
        return 0.0


@dataclass(frozen=True, slots=True)
class TradeCandidate:
    """Represents a proposed equity trade candidate for risk evaluation."""

    symbol: str
    sector: str
    entry_price: float
    atr: float
    win_rate: float | None = None
    payoff_ratio: float | None = None
    earnings_dates: Sequence[datetime] = ()
    side: str = "BUY"
    trade_mode: TradeMode = "normal"
    shock_context: ShockContext | None = None


@dataclass(slots=True)
class MarketContext:
    """Snapshot of deterministic market, portfolio, and calendar state."""

    now: datetime
    vix: float
    starting_equity: float
    daily_pnl: float = 0.0
    available_capital: float | None = None
    portfolio_positions: Sequence[PortfolioPosition] = ()
    correlation_matrix: Mapping[tuple[str, str], float] | Mapping[str, float] = field(
        default_factory=dict
    )
    fed_dates: Sequence[datetime] = ()
    earnings_dates: Sequence[datetime] = ()
    spy_above_sma200: bool | None = None

    def __post_init__(self) -> None:
        self.now = normalize_to_ny(self.now)


@dataclass(frozen=True, slots=True)
class RuleResult:
    """Result of a single deterministic risk rule check."""

    rule_name: str
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PositionSizeResult:
    """Output of deterministic Kelly/ATR capital allocation."""

    shares: int
    allocation_pct: float
    position_value: float
    stop_distance: float
    stop_price: float
    risk_amount: float
    capped_by: str | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class GuardianDecision:
    """Final deterministic decision returned by RiskGuardian."""

    approved: bool
    symbol: str
    timestamp: datetime
    rule_results: list[RuleResult]
    veto_reasons: list[str]
    recommended_shares: int
    position_size: PositionSizeResult | None = None

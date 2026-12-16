"""Comprehensive unit tests for the deterministic Risk Guardian module."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from src.guardian import (
    NY_TZ,
    GuardianConfig,
    MarketContext,
    PortfolioPosition,
    RiskGuardian,
    TradeCandidate,
    calculate_atr_position_size,
    calculate_fractional_kelly,
    check_circuit_breaker,
    check_economic_calendar,
    check_sector_correlation,
    check_vix_regime,
)


# ---------------------------------------------------------------------------
# 1. Dependency Isolation (ZERO AI/LLM imports)
# ---------------------------------------------------------------------------


def test_guardian_has_zero_llm_dependencies() -> None:
    """Verify src/guardian never imports google-genai or any LLM SDK."""
    guardian_dir = Path(__file__).resolve().parents[1] / "src" / "guardian"
    forbidden_modules = ("google.genai", "google-genai", "openai", "anthropic", "vertexai")

    for py_file in guardian_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_modules:
                        assert not alias.name.startswith(forbidden.replace("-", ".")), (
                            f"Forbidden LLM import {alias.name} in {py_file.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in forbidden_modules:
                    assert not node.module.startswith(forbidden.replace("-", ".")), (
                        f"Forbidden LLM import {node.module} in {py_file.name}"
                    )

    # Verify in a clean subprocess so earlier test modules (e.g. test_analyst) don't taint sys.modules
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.guardian; assert 'google.genai' not in sys.modules",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated import leaked LLM module: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Fractional Kelly Sizing Tests
# ---------------------------------------------------------------------------


def test_fractional_kelly_positive_expectancy_and_cap() -> None:
    # f* = 0.60 - (0.40 / 2.0) = 0.40; 0.25 * 0.40 = 0.10
    alloc = calculate_fractional_kelly(
        win_rate=0.60,
        payoff_ratio=2.0,
        kelly_fraction=0.25,
        max_allocation_pct=0.20,
    )
    assert alloc == pytest.approx(0.10)

    # Very high edge should be capped at max_allocation_pct=0.20
    capped = calculate_fractional_kelly(
        win_rate=0.90,
        payoff_ratio=5.0,
        kelly_fraction=0.50,
        max_allocation_pct=0.20,
    )
    assert capped == pytest.approx(0.20)


def test_fractional_kelly_negative_or_zero_expectancy() -> None:
    # Breakeven: 0.50 - 0.50 / 1.0 = 0.0
    assert calculate_fractional_kelly(win_rate=0.50, payoff_ratio=1.0) == 0.0
    # Negative expectancy: 0.30 - 0.70 / 1.5 < 0
    assert calculate_fractional_kelly(win_rate=0.30, payoff_ratio=1.5) == 0.0


@pytest.mark.parametrize(
    ("win_rate", "payoff_ratio", "kelly_fraction", "max_alloc"),
    [
        (0.55, 0.0, 0.25, 0.20),
        (0.55, -1.5, 0.25, 0.20),
        (0.0, 2.0, 0.25, 0.20),
        (-0.1, 2.0, 0.25, 0.20),
        (1.05, 2.0, 0.25, 0.20),
        (0.55, 2.0, 0.0, 0.20),
        (0.55, 2.0, 0.25, 0.0),
        (float("nan"), 2.0, 0.25, 0.20),
        (0.55, float("inf"), 0.25, 0.20),
    ],
)
def test_fractional_kelly_invalid_and_zero_division_inputs(
    win_rate: float,
    payoff_ratio: float,
    kelly_fraction: float,
    max_alloc: float,
) -> None:
    assert calculate_fractional_kelly(win_rate, payoff_ratio, kelly_fraction, max_alloc) == 0.0


# ---------------------------------------------------------------------------
# 3. ATR Position Sizing Tests
# ---------------------------------------------------------------------------


def test_atr_position_size_exact_formula() -> None:
    # Capital=100,000, risk=1% -> $1,000 risk budget
    # ATR=5.0, mult=2.0 -> stop_distance=10.0
    # Raw shares = 1000 / 10 = 100 shares @ $100 = $10,000 (10% <= 20% asset cap)
    res = calculate_atr_position_size(
        capital=100_000.0,
        risk_per_trade=0.01,
        entry_price=100.0,
        atr=5.0,
        atr_multiplier=2.0,
        max_asset_exposure_pct=0.20,
        max_sector_exposure_pct=0.35,
    )
    assert res.shares == 100
    assert res.stop_distance == pytest.approx(10.0)
    assert res.stop_price == pytest.approx(90.0)
    assert res.position_value == pytest.approx(10_000.0)
    assert res.allocation_pct == pytest.approx(0.10)
    assert res.risk_amount == pytest.approx(1_000.0)
    assert res.capped_by is None


def test_atr_position_size_enforces_asset_and_sector_and_kelly_caps() -> None:
    # Raw risk budget = 100,000 * 0.05 = 5,000; stop_distance = 1.0 -> 5,000 shares ($500k)
    # Asset cap 20% = $20,000 (200 shares)
    res_asset = calculate_atr_position_size(
        capital=100_000.0,
        risk_per_trade=0.05,
        entry_price=100.0,
        atr=0.5,
        atr_multiplier=2.0,
        max_asset_exposure_pct=0.20,
        max_sector_exposure_pct=0.35,
    )
    assert res_asset.shares == 200
    assert res_asset.capped_by == "asset_exposure"

    # Sector cap 35% with 25% already used -> only 10% remaining ($10,000 -> 100 shares)
    res_sector = calculate_atr_position_size(
        capital=100_000.0,
        risk_per_trade=0.05,
        entry_price=100.0,
        atr=0.5,
        atr_multiplier=2.0,
        max_asset_exposure_pct=0.20,
        max_sector_exposure_pct=0.35,
        current_sector_exposure_pct=0.25,
    )
    assert res_sector.shares == 100
    assert res_sector.capped_by == "sector_exposure"

    # Sector already at cap -> 0 shares
    res_sector_full = calculate_atr_position_size(
        capital=100_000.0,
        risk_per_trade=0.01,
        entry_price=100.0,
        atr=2.0,
        max_sector_exposure_pct=0.35,
        current_sector_exposure_pct=0.35,
    )
    assert res_sector_full.shares == 0
    assert res_sector_full.capped_by == "sector_exposure"

    # Kelly cap 5% tighter than asset (20%) and sector (35%) -> $5,000 -> 50 shares
    res_kelly = calculate_atr_position_size(
        capital=100_000.0,
        risk_per_trade=0.05,
        entry_price=100.0,
        atr=0.5,
        atr_multiplier=2.0,
        max_asset_exposure_pct=0.20,
        max_sector_exposure_pct=0.35,
        kelly_cap_pct=0.05,
    )
    assert res_kelly.shares == 50
    assert res_kelly.capped_by == "kelly_cap"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capital": 0.0, "risk_per_trade": 0.01, "entry_price": 100.0, "atr": 2.0},
        {"capital": -1000.0, "risk_per_trade": 0.01, "entry_price": 100.0, "atr": 2.0},
        {"capital": 100_000.0, "risk_per_trade": 0.0, "entry_price": 100.0, "atr": 2.0},
        {"capital": 100_000.0, "risk_per_trade": 0.01, "entry_price": 0.0, "atr": 2.0},
        {"capital": 100_000.0, "risk_per_trade": 0.01, "entry_price": 100.0, "atr": 0.0},
        {"capital": 100_000.0, "risk_per_trade": 0.01, "entry_price": 100.0, "atr": -1.0},
        {
            "capital": 100_000.0,
            "risk_per_trade": 0.01,
            "entry_price": 100.0,
            "atr": 2.0,
            "atr_multiplier": 0.0,
        },
        {"capital": float("nan"), "risk_per_trade": 0.01, "entry_price": 100.0, "atr": 2.0},
        {"capital": 100_000.0, "risk_per_trade": 0.01, "entry_price": 100.0, "atr": float("inf")},
        {
            "capital": 100_000.0,
            "risk_per_trade": 0.01,
            "entry_price": 100.0,
            "atr": 2.0,
            "kelly_cap_pct": 0.0,
        },
    ],
)
def test_atr_position_size_safe_zero_division_and_invalid_inputs(kwargs: dict[str, float]) -> None:
    res = calculate_atr_position_size(**kwargs)
    assert res.shares == 0
    assert res.allocation_pct == 0.0
    assert res.position_value == 0.0
    assert res.reason != ""


# ---------------------------------------------------------------------------
# 4. Individual Deterministic Rules Tests
# ---------------------------------------------------------------------------


def test_vix_regime_boundaries_and_invalid_inputs() -> None:
    assert check_vix_regime(18.5).passed is True
    assert check_vix_regime(30.0, max_vix=30.0).passed is True
    assert check_vix_regime(30.01, max_vix=30.0).passed is False
    assert check_vix_regime(-0.1).passed is False
    assert check_vix_regime(float("nan")).passed is False
    assert check_vix_regime(float("inf")).passed is False


def test_sector_correlation_boundaries_symmetric_dict_and_duplicates() -> None:
    # Boundary 0.75 allowed, 0.76 blocked (checking both (a, b) and (b, a))
    assert check_sector_correlation("NVDA", ["AMD"], {("NVDA", "AMD"): 0.75}).passed is True
    assert check_sector_correlation("NVDA", ["AMD"], {("AMD", "NVDA"): 0.75}).passed is True
    assert check_sector_correlation("NVDA", ["AMD"], {("AMD", "NVDA"): 0.76}).passed is False

    # Support dict[str, float] mapping held symbol -> correlation
    assert check_sector_correlation("NVDA", ["MSFT", "JPM"], {"MSFT": 0.75, "JPM": 0.20}).passed is True
    assert check_sector_correlation("NVDA", ["MSFT", "JPM"], {"MSFT": 0.76, "JPM": 0.20}).passed is False

    # Negative correlation (hedging) should pass
    assert check_sector_correlation("TLT", ["SPY"], {"SPY": -0.85}).passed is True

    # Duplicate symbol in portfolio (case-insensitive) must block
    dup = check_sector_correlation("nvda", ["AAPL", "NVDA"], {})
    assert dup.passed is False
    assert "already" in dup.reason.lower()

    # NaN correlation must block
    assert check_sector_correlation("NVDA", ["AMD"], {"AMD": float("nan")}).passed is False


def test_economic_calendar_blackout_boundaries_and_timezones() -> None:
    now_ny = datetime(2026, 5, 1, 10, 0, tzinfo=NY_TZ)

    # Exact 24.0h ahead -> blocked
    earnings_exact_24h = [now_ny + timedelta(hours=24)]
    assert check_economic_calendar(now_ny, earnings_dates=earnings_exact_24h).passed is False

    # < 24h ahead (Fed decision) -> blocked
    fed_12h = [now_ny + timedelta(hours=12)]
    res_fed = check_economic_calendar(now_ny, fed_dates=fed_12h)
    assert res_fed.passed is False
    assert "Fed" in res_fed.reason

    # 0h ahead (happening now) -> blocked
    assert check_economic_calendar(now_ny, earnings_dates=[now_ny]).passed is False

    # > 24h ahead -> allowed
    earnings_25h = [now_ny + timedelta(hours=24, minutes=1)]
    assert check_economic_calendar(now_ny, earnings_dates=earnings_25h).passed is True

    # Past event -> allowed
    past_event = [now_ny - timedelta(hours=2)]
    assert check_economic_calendar(now_ny, earnings_dates=past_event).passed is True

    # Timezone conversion: 2026-05-01 10:00 EDT == 14:00 UTC.
    # Event at 2026-05-02 10:00 UTC == 06:00 EDT (20h ahead) -> blocked!
    now_utc = datetime(2026, 5, 1, 14, 0, tzinfo=timezone.utc)
    event_london = datetime(2026, 5, 2, 11, 0, tzinfo=ZoneInfo("Europe/London"))  # 10:00 UTC = 06:00 EDT
    res_tz = check_economic_calendar(now_utc, earnings_dates=[event_london], blackout_hours=24.0)
    assert res_tz.passed is False


def test_circuit_breaker_thresholds_and_edge_cases() -> None:
    # Below 3% drawdown -> allowed
    assert check_circuit_breaker(daily_pnl=-2999.0, starting_equity=100_000.0).passed is True
    # Positive PnL -> allowed
    assert check_circuit_breaker(daily_pnl=1500.0, starting_equity=100_000.0).passed is True
    # Exact 3.0% drawdown -> blocked
    assert check_circuit_breaker(daily_pnl=-3000.0, starting_equity=100_000.0).passed is False
    # Above 3.0% drawdown -> blocked
    assert check_circuit_breaker(daily_pnl=-4500.0, starting_equity=100_000.0).passed is False
    # Invalid equity or NaN -> blocked
    assert check_circuit_breaker(daily_pnl=0.0, starting_equity=0.0).passed is False
    assert check_circuit_breaker(daily_pnl=-100.0, starting_equity=-5000.0).passed is False
    assert check_circuit_breaker(daily_pnl=float("nan"), starting_equity=100_000.0).passed is False


# ---------------------------------------------------------------------------
# 5. Full RiskGuardian Integration Tests
# ---------------------------------------------------------------------------


def test_risk_guardian_approves_and_sizes_valid_candidate() -> None:
    guardian = RiskGuardian(
        GuardianConfig(
            max_vix=30.0,
            max_correlation=0.75,
            blackout_hours=24.0,
            max_daily_drawdown_pct=0.03,
            risk_per_trade_pct=0.01,
            atr_multiplier=2.0,
            kelly_fraction=0.25,
            max_asset_exposure_pct=0.20,
            max_sector_exposure_pct=0.35,
        )
    )
    now_utc = datetime(2026, 6, 15, 14, 30, tzinfo=timezone.utc)
    context = MarketContext(
        now=now_utc,
        vix=19.5,
        starting_equity=100_000.0,
        daily_pnl=500.0,
        portfolio_positions=[
            PortfolioPosition(symbol="MSFT", sector="Technology", market_value=25_000.0),
        ],
        correlation_matrix={("AAPL", "MSFT"): 0.65},
        fed_dates=[now_utc + timedelta(hours=72)],
    )
    candidate = TradeCandidate(
        symbol="aapl",
        sector="Technology",
        entry_price=200.0,
        atr=2.5,
        win_rate=0.60,
        payoff_ratio=2.0,
        earnings_dates=[now_utc + timedelta(days=10)],
    )

    decision = guardian.evaluate(candidate, context)

    assert decision.approved is True
    assert decision.symbol == "AAPL"
    assert decision.timestamp.tzinfo == NY_TZ
    assert decision.veto_reasons == []
    assert len(decision.rule_results) == 4
    assert all(r.passed for r in decision.rule_results)
    assert decision.position_size is not None
    # Capital = 100,500; risk=1% -> $1,005; stop_dist=5.0 -> raw=201 shares ($40,200)
    # Sector remaining = 35% - 25,000/100,500 (~24.8756%) -> remaining ~$10,175 -> 50 shares
    # Kelly cap = 10% -> $10,050 -> 50 shares
    assert decision.recommended_shares == 50
    assert decision.position_size.position_value <= 100_500.0 * 0.10 + 1e-6


def test_risk_guardian_collects_all_veto_reasons_without_short_circuiting() -> None:
    guardian = RiskGuardian()
    now_ny = datetime(2026, 6, 15, 10, 0, tzinfo=NY_TZ)
    context = MarketContext(
        now=now_ny,
        vix=35.0,  # Veto 1: VIX > 30
        starting_equity=100_000.0,
        daily_pnl=-3500.0,  # Veto 2: drawdown 3.5% >= 3%
        portfolio_positions=[
            PortfolioPosition(symbol="MSFT", sector="Technology", market_value=10_000.0),
        ],
        correlation_matrix={("MSFT", "AAPL"): 0.85},  # Veto 3: corr 0.85 > 0.75
        fed_dates=[now_ny + timedelta(hours=6)],  # Veto 4: Fed within 24h
    )
    candidate = TradeCandidate(
        symbol="AAPL",
        sector="Technology",
        entry_price=150.0,
        atr=3.0,
    )

    decision = guardian.evaluate(candidate, context)

    assert decision.approved is False
    assert decision.recommended_shares == 0
    assert decision.position_size is None
    assert len(decision.rule_results) == 4
    assert len(decision.veto_reasons) == 4
    assert all(not r.passed for r in decision.rule_results)


def test_risk_guardian_vetoes_when_kelly_expectancy_is_negative() -> None:
    guardian = RiskGuardian()
    now_ny = datetime(2026, 6, 15, 10, 0, tzinfo=NY_TZ)
    context = MarketContext(
        now=now_ny,
        vix=15.0,
        starting_equity=100_000.0,
        daily_pnl=0.0,
    )
    candidate = TradeCandidate(
        symbol="XYZ",
        sector="Industrials",
        entry_price=50.0,
        atr=1.5,
        win_rate=0.30,
        payoff_ratio=1.2,
    )

    decision = guardian.evaluate(candidate, context)

    assert decision.approved is False
    assert decision.recommended_shares == 0
    assert decision.position_size is not None
    assert decision.position_size.capped_by == "kelly_cap"
    assert len(decision.veto_reasons) == 1


def test_atr_sizing_respects_max_stop_loss_pct_and_edge_cases() -> None:
    # ATR stop distance = 4.0 * 2.5 = 10.0, capped by 6% of $100 = 6.0
    res = calculate_atr_position_size(
        capital=10_000.0,
        risk_per_trade=0.015,
        entry_price=100.0,
        atr=4.0,
        atr_multiplier=2.5,
        max_asset_exposure_pct=0.50,
        max_sector_exposure_pct=0.50,
        max_stop_loss_pct=0.06,
    )
    assert res.stop_distance == pytest.approx(6.0)
    assert res.stop_price == pytest.approx(94.0)
    # Risk budget = $150 / $6 = 25 shares ($2,500 <= $5,000 cap)
    assert res.shares == 25

    # When ATR stop distance < max_stop_loss_pct, ATR stop dominates
    res_atr = calculate_atr_position_size(
        capital=10_000.0,
        risk_per_trade=0.015,
        entry_price=100.0,
        atr=1.5,
        atr_multiplier=2.5,
        max_asset_exposure_pct=0.50,
        max_sector_exposure_pct=0.50,
        max_stop_loss_pct=0.06,
    )
    assert res_atr.stop_distance == pytest.approx(3.75)
    assert res_atr.stop_price == pytest.approx(96.25)

    # Invalid max_stop_loss_pct boundaries return 0 shares
    for bad_pct in (-0.01, 1.0, 1.5, float("nan")):
        bad = calculate_atr_position_size(
            capital=10_000.0,
            risk_per_trade=0.015,
            entry_price=100.0,
            atr=2.0,
            max_stop_loss_pct=bad_pct,
        )
        assert bad.shares == 0


def test_guardian_available_capital_caps_spend_without_distorting_sector_exposure() -> None:
    guardian = RiskGuardian(
        GuardianConfig(
            risk_per_trade_pct=0.02,
            atr_multiplier=2.5,
            max_asset_exposure_pct=0.25,
            max_sector_exposure_pct=0.40,
            max_stop_loss_pct=0.06,
        )
    )
    # Total equity = $10,000; $2,000 in Tech (20% of equity); remaining cash = $800
    context = MarketContext(
        now=datetime(2026, 11, 18, 10, 30, tzinfo=NY_TZ),
        vix=18.0,
        starting_equity=10_000.0,
        daily_pnl=0.0,
        available_capital=800.0,
        portfolio_positions=[
            PortfolioPosition(symbol="MSFT", sector="Technology", market_value=2_000.0, shares=5, avg_price=400.0)
        ],
    )
    candidate = TradeCandidate(
        symbol="AAPL",
        sector="Technology",
        entry_price=100.0,
        atr=2.0,
    )
    decision = guardian.evaluate(candidate, context)
    assert decision.approved is True
    assert decision.position_size is not None
    assert decision.position_size.stop_distance == pytest.approx(5.0)
    # Available capital ($800) caps at 8 shares instead of 20% remaining sector ($2,000 -> 20 shares)
    assert decision.recommended_shares == 8
    assert decision.position_size.capped_by == "available_capital"

    # Zero available_capital returns vetoed 0 shares
    zero_ctx = MarketContext(
        now=datetime(2026, 11, 18, 10, 30, tzinfo=NY_TZ),
        vix=18.0,
        starting_equity=10_000.0,
        daily_pnl=0.0,
        available_capital=0.0,
    )
    zero_dec = guardian.evaluate(candidate, zero_ctx)
    assert zero_dec.approved is False
    assert zero_dec.recommended_shares == 0
    assert zero_dec.position_size is not None
    assert zero_dec.position_size.capped_by == "available_capital"


def _make_valid_shock_ctx(**overrides) -> object:
    from src.guardian import ShockContext

    base = dict(
        event_classification="TRANSIENT_SOCIAL_SHOCK",
        analyst_confidence=0.80,
        independent_sources_count=4,
        shock_z_score=-3.5,
        shock_rvol=3.2,
        shock_low=94.0,
        bars_since_shock=2,
        rsi_14_at_shock=32.0,
        rsi_14_now=36.0,
        rsi_14_prev=33.0,
        today_open=95.0,
        today_high=99.0,
        today_low=94.5,
        today_close=98.0,
        spread_pct=0.002,
        shock_5d_drawdown=-0.10,
        sec_8k_structural_red_flag=False,
        free_cash_flow=500_000_000.0,
        debt_to_equity=0.8,
        pre_shock_close=110.0,
    )
    base.update(overrides)
    return ShockContext(**base)


def test_shock_reversal_entry_boundary_vetoes_and_approvals() -> None:
    from src.guardian import check_shock_reversal_entry

    # Valid boundary approval: VIX == 30.0, bars == 2 with RSI_at_shock < 35, confidence == 0.75, sources == 3
    ok = check_shock_reversal_entry(
        entry_price=98.0,
        atr=2.0,
        vix=30.0,
        shock_context=_make_valid_shock_ctx(analyst_confidence=0.75, independent_sources_count=3),
    )
    assert ok.passed is True
    assert ok.details["shock_stop_price"] == pytest.approx(93.0)

    # Valid day-1 approval ONLY when extreme oversold RSI < 30
    ok_day1 = check_shock_reversal_entry(
        entry_price=98.0,
        atr=2.0,
        vix=22.0,
        shock_context=_make_valid_shock_ctx(bars_since_shock=1, rsi_14_at_shock=28.0),
    )
    assert ok_day1.passed is True

    # Veto: day 1 with RSI 32 (requires bars >= 2)
    veto_day1 = check_shock_reversal_entry(
        entry_price=98.0,
        atr=2.0,
        vix=22.0,
        shock_context=_make_valid_shock_ctx(bars_since_shock=1, rsi_14_at_shock=32.0),
    )
    assert veto_day1.passed is False

    # Veto: day 0 falling knife
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=20.0, shock_context=_make_valid_shock_ctx(bars_since_shock=0)
    ).passed is False

    # Veto: STRUCTURAL_IMPAIRMENT & SEC 8-K red flag
    assert check_shock_reversal_entry(
        entry_price=98.0,
        atr=2.0,
        vix=20.0,
        shock_context=_make_valid_shock_ctx(event_classification="STRUCTURAL_IMPAIRMENT"),
    ).passed is False
    assert check_shock_reversal_entry(
        entry_price=98.0,
        atr=2.0,
        vix=20.0,
        shock_context=_make_valid_shock_ctx(sec_8k_structural_red_flag=True),
    ).passed is False

    # Veto: VIX > 30
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=30.01, shock_context=_make_valid_shock_ctx()
    ).passed is False

    # Veto: shock stop > 8% (shock_low=85 -> stop=84 on entry=98 -> 14.3% > 8%)
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=20.0, shock_context=_make_valid_shock_ctx(shock_low=85.0, today_low=86.0)
    ).passed is False

    # Veto: floor breached (today_low < shock_low * 0.995)
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=20.0, shock_context=_make_valid_shock_ctx(today_low=92.0)
    ).passed is False

    # Veto: solvency negative FCF or negative/excessive D/E
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=20.0, shock_context=_make_valid_shock_ctx(free_cash_flow=-1.0)
    ).passed is False
    assert check_shock_reversal_entry(
        entry_price=98.0, atr=2.0, vix=20.0, shock_context=_make_valid_shock_ctx(debt_to_equity=-0.5)
    ).passed is False


def test_guardian_shock_reversal_dual_sleeve_sizing_and_slot_limit() -> None:
    guardian = RiskGuardian(
        GuardianConfig(
            max_vix=30.0,
            shock_max_portfolio_exposure_pct=0.20,
            shock_max_asset_exposure_pct=0.125,
            shock_risk_per_trade_pct=0.0075,
            shock_max_stop_loss_pct=0.08,
            shock_max_positions=1,
        )
    )
    cand = TradeCandidate(
        symbol="NVDA",
        sector="Technology",
        entry_price=98.0,
        atr=2.0,
        trade_mode="shock_reversal",
        shock_context=_make_valid_shock_ctx(),
    )
    # $10,000 equity -> 0.75% risk = $75 / $5 stop_distance = 15 shares ($1,470), capped by 12.5% ($1,250) -> 12 shares
    ctx = MarketContext(
        now=datetime(2026, 11, 18, 10, 30, tzinfo=NY_TZ),
        vix=22.0,
        starting_equity=10_000.0,
        daily_pnl=0.0,
    )
    dec = guardian.evaluate(cand, ctx)
    assert dec.approved is True
    assert dec.position_size is not None
    assert dec.position_size.stop_price == pytest.approx(93.0)
    assert dec.recommended_shares == 12
    assert dec.position_size.capped_by == "asset_exposure"

    # Second shock position blocked when shock_max_positions=1
    ctx_full = MarketContext(
        now=datetime(2026, 11, 18, 10, 30, tzinfo=NY_TZ),
        vix=22.0,
        starting_equity=10_000.0,
        daily_pnl=0.0,
        portfolio_positions=[
            PortfolioPosition(
                symbol="CRWD",
                sector="Technology",
                market_value=1_000.0,
                shares=4,
                avg_price=250.0,
                is_shock_position=True,
            )
        ],
    )
    dec_full = guardian.evaluate(cand, ctx_full)
    assert dec_full.approved is False
    assert any("sub-sleeve" in r.lower() for r in dec_full.veto_reasons)


def test_defensive_shock_exit_triggers_a_b_and_c() -> None:
    from src.guardian import check_defensive_shock_exit

    # Trigger B: SEC 8-K structural red flag -> immediate DEFENSIVE_SHOCK_EXIT
    trig_b_sec = check_defensive_shock_exit(
        entry_price=100.0, current_price=98.0, current_stop_price=94.0, atr_14=2.0, qty=1.5,
        sec_8k_structural_red_flag=True,
    )
    assert trig_b_sec.action == "DEFENSIVE_SHOCK_EXIT" and trig_b_sec.triggered is True

    # Trigger B: LLM STRUCTURAL_IMPAIRMENT with conf >= 0.75 and sources >= 2
    trig_b_llm = check_defensive_shock_exit(
        entry_price=100.0, current_price=98.0, current_stop_price=94.0, atr_14=2.0, qty=1.5,
        event_classification="STRUCTURAL_IMPAIRMENT", analyst_confidence=0.80, independent_sources_count=2,
    )
    assert trig_b_llm.action == "DEFENSIVE_SHOCK_EXIT" and trig_b_llm.triggered is True

    # Trigger A1: Severe intraday drop + RVOL >= 3.0 + negative news spike -> DEFENSIVE_SHOCK_EXIT
    trig_a_exit = check_defensive_shock_exit(
        entry_price=100.0, current_price=94.5, current_stop_price=92.0, atr_14=2.0, qty=1.5,
        intraday_drop_pct=-0.055, intraday_rvol=3.5, news_velocity_spike=True, sentiment_score=-0.65,
    )
    assert trig_a_exit.action == "DEFENSIVE_SHOCK_EXIT"

    # Trigger A2: Severe intraday drop + RVOL >= 3.0 without confirmed news -> TIGHTEN_STOP
    trig_a_tight = check_defensive_shock_exit(
        entry_price=100.0, current_price=95.0, current_stop_price=92.0, atr_14=2.0, qty=1.5,
        intraday_drop_pct=-0.05, intraday_rvol=3.2, news_velocity_spike=False,
    )
    assert trig_a_tight.action == "TIGHTEN_STOP"
    assert trig_a_tight.suggested_stop_price == pytest.approx(94.05)

    # Trigger C: Pre-close 15:52 ET fractional guard -> PRE_CLOSE_TRIM_50 (or full if < $10 rem)
    trig_c_trim = check_defensive_shock_exit(
        entry_price=100.0, current_price=98.0, current_stop_price=92.0, atr_14=2.0, qty=1.25,
        news_velocity_spike=True, sentiment_score=-0.40,
        now=datetime(2026, 11, 18, 15, 52, tzinfo=NY_TZ),
    )
    assert trig_c_trim.action == "PRE_CLOSE_TRIM_50"

    trig_c_full = check_defensive_shock_exit(
        entry_price=100.0, current_price=98.0, current_stop_price=92.0, atr_14=2.0, qty=0.15,
        news_velocity_spike=True, sentiment_score=-0.40,
        now=datetime(2026, 11, 18, 15, 52, tzinfo=NY_TZ),
    )
    assert trig_c_full.action == "DEFENSIVE_SHOCK_EXIT"


def test_compute_macro_regime_scale_boundaries() -> None:
    from src.guardian import compute_macro_regime_scale

    disabled_cfg = GuardianConfig(enable_macro_regime_scaling=False)
    assert compute_macro_regime_scale(28.0, False, disabled_cfg)[:2] == (1.0, None)

    cfg = GuardianConfig(
        enable_macro_regime_scaling=True,
        vix_scale_mid_threshold=20.0,
        vix_scale_mid_factor=0.65,
        vix_scale_high_threshold=25.0,
        vix_scale_high_factor=0.40,
        bear_market_max_exposure_pct=0.35,
    )
    # Calm VIX (<= 20.0)
    assert compute_macro_regime_scale(18.0, True, cfg)[:2] == (1.0, None)
    assert compute_macro_regime_scale(20.0, True, cfg)[:2] == (1.0, None)
    # Moderate VIX (20.0, 25.0]
    assert compute_macro_regime_scale(20.01, True, cfg)[:2] == (0.65, None)
    assert compute_macro_regime_scale(25.0, None, cfg)[:2] == (0.65, None)
    # Elevated VIX (25.0, 30.0] + Bear SPY < SMA_200
    assert compute_macro_regime_scale(25.01, False, cfg)[:2] == (0.40, 0.35)
    assert compute_macro_regime_scale(29.9, False, cfg)[:2] == (0.40, 0.35)
    # Invalid VIX falls back to conservative high factor
    assert compute_macro_regime_scale(float("nan"), False, cfg)[:2] == (0.40, 0.35)


def test_guardian_macro_regime_vix_scaling_and_spy_bear_cap() -> None:
    now_ny = datetime(2026, 12, 16, 11, 0, tzinfo=NY_TZ)
    cfg = GuardianConfig(
        enable_macro_regime_scaling=True,
        risk_per_trade_pct=0.02,
        max_asset_exposure_pct=0.50,
        max_sector_exposure_pct=0.50,
        bear_market_max_exposure_pct=0.35,
        use_kelly_cap=False,
    )
    guardian = RiskGuardian(cfg)
    candidate = TradeCandidate(
        symbol="AAPL",
        sector="Technology",
        entry_price=100.0,
        atr=2.0,
    )

    # VIX 15 (1.0x) vs VIX 22 (0.65x) vs VIX 27 (0.40x)
    d_calm = guardian.evaluate(
        candidate,
        MarketContext(now=now_ny, vix=15.0, starting_equity=100_000.0, spy_above_sma200=True),
    )
    d_mid = guardian.evaluate(
        candidate,
        MarketContext(now=now_ny, vix=22.0, starting_equity=100_000.0, spy_above_sma200=True),
    )
    d_high = guardian.evaluate(
        candidate,
        MarketContext(now=now_ny, vix=27.0, starting_equity=100_000.0, spy_above_sma200=True),
    )
    assert d_calm.approved and d_mid.approved and d_high.approved
    assert d_calm.recommended_shares > d_mid.recommended_shares > d_high.recommended_shares
    assert d_mid.recommended_shares == int(d_calm.recommended_shares * 0.65)
    assert d_high.recommended_shares == int(d_calm.recommended_shares * 0.40)

    # Hard VIX veto (> 30) still applies
    d_veto_vix = guardian.evaluate(
        candidate,
        MarketContext(now=now_ny, vix=30.5, starting_equity=100_000.0, spy_above_sma200=True),
    )
    assert not d_veto_vix.approved

    # SPY < SMA_200 caps total portfolio exposure to 35% ($35,000 of $100,000)
    # With $25,000 already invested, only $10,000 budget remains (100 shares at $100)
    d_bear_capped = guardian.evaluate(
        candidate,
        MarketContext(
            now=now_ny,
            vix=15.0,
            starting_equity=100_000.0,
            spy_above_sma200=False,
            portfolio_positions=[
                PortfolioPosition(symbol="JNJ", sector="Healthcare", market_value=25_000.0)
            ],
        ),
    )
    assert d_bear_capped.approved
    assert d_bear_capped.recommended_shares == 100

    # With $35,000 already invested (35% cap reached), new entries are vetoed
    d_bear_veto = guardian.evaluate(
        candidate,
        MarketContext(
            now=now_ny,
            vix=15.0,
            starting_equity=100_000.0,
            spy_above_sma200=False,
            portfolio_positions=[
                PortfolioPosition(symbol="JNJ", sector="Healthcare", market_value=35_000.0)
            ],
        ),
    )
    assert not d_bear_veto.approved
    assert any("Bear macro regime" in r for r in d_bear_veto.veto_reasons)


def test_guardian_config_macro_validation_bounds() -> None:
    with pytest.raises(ValueError, match="vix_scale_high_threshold"):
        GuardianConfig(vix_scale_mid_threshold=25.0, vix_scale_high_threshold=20.0)
    with pytest.raises(ValueError, match="VIX scale factors"):
        GuardianConfig(vix_scale_mid_factor=0.40, vix_scale_high_factor=0.65)
    with pytest.raises(ValueError, match="bear_market_max_exposure_pct"):
        GuardianConfig(bear_market_max_exposure_pct=0.0)

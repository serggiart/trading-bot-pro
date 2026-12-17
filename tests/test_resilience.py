"""Phase 3 chaos and interruption-resilience tests for already-held positions."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from main import ProcessLock, ProcessLockError, TradingBotOrchestrator
from src.execution import AlpacaExecutionClient, ExecutionConfig, ManagedPosition, PositionManager
from src.execution.models import NY_TIMEZONE
from src.storage import TradingAuditStore
from src.universe.models import MarketQuote


def test_cold_restart_with_wiped_db_does_not_false_trigger_flash_crash(tmp_path: Path) -> None:
    """Recovering an underwater swing position on a fresh DB must NOT panic-sell as flash crash."""
    now_ny = datetime(2026, 11, 20, 10, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "fresh_vps.db")
    mock_broker = MagicMock()
    # Pre-existing underwater position (-3.5% vs entry), no local SQLite history, no resting stop
    mock_broker.get_all_positions.return_value = [
        SimpleNamespace(symbol="AMD", qty="11", avg_entry_price="482.16", market_value="5117.75"),
    ]
    mock_broker.get_orders.return_value = []
    mock_broker.submit_order.return_value = SimpleNamespace(
        id="recovered-gtc-stop-1", status="accepted"
    )

    client = AlpacaExecutionClient(
        audit_store=store,
        trading_client=mock_broker,
        config=ExecutionConfig(trailing_atr_multiplier=2.5),
        paper=True,
    )
    reconciled = client.reconcile_managed_positions(now=now_ny, ensure_protective_stops=True)
    assert len(reconciled) == 1
    pos = reconciled[0]
    assert pos.stop_order_id == "recovered-gtc-stop-1"
    assert (now_ny - pos.opened_at) >= timedelta(minutes=15)

    # Evaluate at -3.5% below entry (above stop_price): must HOLD, NOT EMERGENCY_EXIT
    pm = PositionManager(execution_client=client, audit_store=store)
    res = pm.evaluate_and_manage(
        pos,
        current_price=465.25,
        bid_price=465.00,
        now=now_ny,
        dry_run=False,
    )
    assert res.action == "HOLD"
    assert res.should_exit is False
    store.close()


def test_manage_open_positions_isolates_single_ticker_network_failure(tmp_path: Path) -> None:
    """A transient quote/API error on one held position must not block managing remaining positions."""
    now_ny = datetime(2026, 11, 20, 11, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "isolation.db")

    mock_screener = MagicMock()
    def _quote_side_effect(sym: str) -> MarketQuote:
        if sym == "AAPL":
            raise ConnectionError("Simulated Alpaca network drop on AAPL")
        if sym == "KO":
            return MarketQuote("KO", 102.0, 101.95, 102.05, 0.001, 2_000_000.0)
        return MarketQuote("DIS", 110.0, 109.90, 110.10, 0.001, 2_000_000.0)
    mock_screener.market_data.get_quote.side_effect = _quote_side_effect

    mock_exec = MagicMock()
    mock_exec.audit_store = store
    mock_exec.config = ExecutionConfig()
    mock_exec.submit_limit_sell.return_value = SimpleNamespace(
        submitted=True,
        client_order_id="sell-dis-1",
        broker_order_id="brk-dis-1",
        symbol="DIS",
        side="SELL",
        qty=50.0,
        limit_price=109.57,
        stop_price=None,
        order_type="limit",
        status="accepted",
        reason="Trailing stop triggered",
    )
    pm = PositionManager(execution_client=mock_exec, audit_store=store)
    mock_notifier = MagicMock()

    orch = TradingBotOrchestrator(
        screener=mock_screener,
        execution_client=mock_exec,
        position_manager=pm,
        audit_store=store,
        notifier=mock_notifier,
    )

    positions = [
        ManagedPosition("AAPL", 10, 350.0, 335.0, 5.0, now_ny - timedelta(hours=3)),
        ManagedPosition("KO", 100, 95.0, 92.0, 2.0, now_ny - timedelta(hours=3), stop_order_id="stop-ko"),
        ManagedPosition("DIS", 50, 120.0, 115.0, 2.5, now_ny - timedelta(hours=3), stop_order_id="stop-dis"),
    ]

    results = orch._manage_open_positions(
        open_positions=positions,
        now_ny=now_ny,
        dry_run=False,
        current_prices=None,
        bid_prices=None,
    )

    by_sym = {r.symbol: r for r in results}
    assert "AAPL" not in by_sym  # Failed position logged & alerted without aborting loop
    assert by_sym["KO"].action == "TRAIL_UPDATE"
    assert by_sym["KO"].new_stop_price == pytest.approx(98.0)
    assert by_sym["DIS"].action == "TRAILING_STOP_EXIT"
    assert by_sym["DIS"].should_exit is True
    mock_exec.update_stop_order.assert_called_once()
    mock_exec.submit_limit_sell.assert_called_once()
    mock_notifier.send_message.assert_called_once()
    mock_notifier.notify_position_closed.assert_called_once()
    store.close()


def test_stale_stop_order_failure_still_persists_local_trailing_stop_and_clears_stale_id(
    tmp_path: Path,
) -> None:
    """If broker rejects stop replacement with 404/canceled, keep local stop and self-heal ID."""
    now_ny = datetime(2026, 11, 20, 11, 30, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "stale_stop.db")
    mock_exec = MagicMock()
    mock_exec.audit_store = store
    mock_exec.config = ExecutionConfig()
    mock_exec.update_stop_order.side_effect = RuntimeError("404 order not found / already canceled")

    pm = PositionManager(execution_client=mock_exec, audit_store=store)
    pos = ManagedPosition(
        symbol="JNJ",
        qty=73,
        entry_price=266.74,
        current_stop_price=254.54,
        atr_14=5.0,
        opened_at=now_ny - timedelta(hours=20),
        highest_price=266.74,
        stop_order_id="stale-stop-id-999",
    )

    res = pm.evaluate_and_manage(
        pos,
        current_price=275.0,
        bid_price=274.9,
        now=now_ny,
        dry_run=False,
    )
    assert res.action == "TRAIL_UPDATE"
    assert res.new_stop_price == pytest.approx(265.0)
    assert pos.stop_order_id is None  # Cleared so next reconcile auto-attaches fresh GTC stop
    persisted = store.get_position_state("JNJ")
    assert persisted is not None
    assert persisted.current_stop_price == pytest.approx(265.0)
    assert persisted.highest_price == pytest.approx(275.0)
    assert persisted.stop_order_id is None
    store.close()


def test_reconcile_cleans_closed_positions_and_updates_partial_fills_plus_process_lock(
    tmp_path: Path,
) -> None:
    """Verify broker-closed positions are purged, partial fills shrink qty, and ProcessLock blocks races."""
    now_ny = datetime(2026, 11, 20, 12, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "reconcile_sync.db")
    store.upsert_position_state(
        symbol="KO", qty=208.0, entry_price=95.92, current_stop_price=92.77,
        atr_14=1.8, opened_at=now_ny - timedelta(days=1), highest_price=97.25,
        stop_order_id="stop-ko", updated_at=now_ny - timedelta(hours=1),
    )
    store.upsert_position_state(
        symbol="V", qty=49.0, entry_price=403.80, current_stop_price=385.85,
        atr_14=9.0, opened_at=now_ny - timedelta(days=1), highest_price=407.02,
        stop_order_id="stop-v", updated_at=now_ny - timedelta(hours=1),
    )

    mock_broker = MagicMock()
    # KO closed overnight (take-profit filled); V partially reduced from 49 -> 25 shares
    mock_broker.get_all_positions.return_value = [
        SimpleNamespace(symbol="V", qty="25", avg_entry_price="403.80", market_value="10150.00"),
    ]
    mock_broker.get_orders.return_value = [
        SimpleNamespace(id="stop-v", symbol="V", side="sell", order_type="stop_limit", stop_price="385.85"),
    ]

    client = AlpacaExecutionClient(audit_store=store, trading_client=mock_broker, paper=True)
    reconciled = client.reconcile_managed_positions(now=now_ny, ensure_protective_stops=True)
    assert [p.symbol for p in reconciled] == ["V"]
    assert reconciled[0].qty == pytest.approx(25.0)
    assert store.get_position_state("KO") is None
    v_state = store.get_position_state("V")
    assert v_state is not None and v_state.qty == pytest.approx(25.0)

    # Verify duplicate restart race is blocked by ProcessLock
    lock_path = tmp_path / "bot.lock"
    with ProcessLock(lock_path):
        with pytest.raises(ProcessLockError):
            with ProcessLock(lock_path):
                pass
    store.close()


def test_email_notifier_html_good_news_protective_exit_and_veto_dedup() -> None:
    from src.notifications import CompositeNotifier, EmailNotifier

    sent_messages: list[tuple[str, list[str], str]] = []

    class _FakeSmtp:
        def __init__(self, host: str, port: int, timeout: float = 15.0) -> None:
            self.host = host
            self.port = port

        def __enter__(self) -> _FakeSmtp:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def login(self, user: str, password: str) -> None:
            assert user == "bot@example.com"
            assert password == "abcd-efgh-ijkl-mnop"

        def sendmail(self, from_addr: str, to_addrs: list[str], raw_msg: str) -> None:
            sent_messages.append((from_addr, to_addrs, raw_msg))

    notifier = EmailNotifier(
        smtp_user="bot@example.com",
        smtp_app_password="abcd-efgh-ijkl-mnop",
        recipient_email="user@example.com",
        smtp_factory=_FakeSmtp,
    )
    composite = CompositeNotifier(email_notifier=notifier)

    # 1) Buy -> Good News green card
    import email as email_pkg

    def _decode_mime(raw: str) -> str:
        parsed = email_pkg.message_from_string(raw)
        return "\n".join(
            part.get_payload(decode=True).decode("utf-8")
            for part in parsed.walk()
            if part.get_payload(decode=True) is not None
        )

    assert composite.notify_trade_executed(
        symbol="JNJ", side="BUY", qty=73, limit_price=266.74, stop_price=253.13
    ) is True
    assert len(sent_messages) == 1
    assert "16a34a" in _decode_mime(sent_messages[-1][2])  # Green good-news header

    # 2) Profitable exit -> Good News realized profit card (+$402.23 / +2.07%)
    assert composite.notify_position_closed(
        symbol="JNJ",
        action="TRAILING_STOP_EXIT",
        qty=73,
        limit_price=272.25,
        reason="Trailing stop locked profit",
        entry_price=266.74,
    ) is True
    assert len(sent_messages) == 2
    assert "402.23" in _decode_mime(sent_messages[-1][2])

    # 3) Controlled loss exit -> Yellow protective card
    assert composite.notify_position_closed(
        symbol="DIS",
        action="TIME_EXIT",
        qty=100,
        limit_price=119.00,
        reason="Time window expired",
        entry_price=121.29,
    ) is True
    assert len(sent_messages) == 3
    assert "ca8a04" in _decode_mime(sent_messages[-1][2])

    # 4) Guardian veto deduplicates repeated same-day vetoes per symbol
    assert composite.notify_guardian_veto("WMT", ["Earnings in 0.00h"], vix=24.5) is True
    assert composite.notify_guardian_veto("WMT", ["Earnings in 0.00h"], vix=24.5) is False
    assert len(sent_messages) == 4


def test_position_manager_software_take_profit_exit(tmp_path: Path) -> None:
    now_ny = datetime(2026, 11, 20, 14, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "tp_exit.db")
    mock_exec = MagicMock()
    mock_exec.audit_store = store
    mock_exec.config = ExecutionConfig(
        trailing_atr_multiplier=2.5,
        take_profit_atr_multiplier=5.0,
        enable_take_profit_exit=True,
    )
    mock_exec.submit_limit_sell.return_value = SimpleNamespace(
        submitted=True,
        client_order_id="tp-ko-1",
        broker_order_id="brk-tp-ko-1",
        symbol="KO",
        side="SELL",
        qty=200.0,
        limit_price=104.68,
        stop_price=None,
        order_type="limit",
        status="accepted",
        reason="Take-profit target reached",
    )

    pm = PositionManager(
        execution_client=mock_exec,
        audit_store=store,
        config=mock_exec.config,
    )
    pos = ManagedPosition(
        symbol="KO",
        qty=200.0,
        entry_price=95.00,
        current_stop_price=92.00,
        atr_14=2.00,
        opened_at=now_ny - timedelta(hours=24),
        stop_order_id="gtc-stop-ko",
    )
    # Target = 95.00 + 5.0 * 2.00 = 105.00
    res = pm.evaluate_and_manage(
        pos,
        current_price=105.20,
        bid_price=105.00,
        now=now_ny,
        dry_run=False,
    )
    assert res.action == "TAKE_PROFIT_EXIT"
    assert res.should_exit is True
    mock_exec.submit_limit_sell.assert_called_once()
    store.close()


def test_position_manager_peak_exhaustion_and_breakeven_lock(tmp_path: Path) -> None:
    now_ny = datetime(2026, 11, 20, 14, 30, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "peak_exit.db")
    mock_exec = MagicMock()
    mock_exec.audit_store = store
    mock_exec.config = ExecutionConfig(
        trailing_atr_multiplier=2.5,
        take_profit_atr_multiplier=5.0,
        enable_take_profit_exit=False,
        breakeven_trigger_pct=0.05,
        peak_activation_pct=0.05,
        peak_pullback_pct=0.012,
    )
    mock_exec.submit_limit_sell.return_value = SimpleNamespace(
        submitted=True,
        client_order_id="peak-v-1",
        broker_order_id="brk-peak-v-1",
        symbol="V",
        side="SELL",
        qty=50.0,
        limit_price=324.50,
        stop_price=None,
        order_type="limit",
        status="accepted",
        reason="Peak exhaustion detected",
    )

    pm = PositionManager(
        execution_client=mock_exec,
        audit_store=store,
        config=mock_exec.config,
    )
    pos = ManagedPosition(
        symbol="V",
        qty=50.0,
        entry_price=310.00,
        current_stop_price=292.00,
        atr_14=15.00,
        opened_at=now_ny - timedelta(hours=48),
        highest_price=310.00,
        stop_order_id="gtc-stop-v",
    )

    # 1) Surge to +5.5% ($327.05) with wide ATR ($15 * 2.5 = $37.50) -> breakeven lock raises stop to $310.62
    res_ratchet = pm.evaluate_and_manage(
        pos,
        current_price=327.05,
        bid_price=327.00,
        now=now_ny,
        dry_run=False,
    )
    assert res_ratchet.action == "TRAIL_UPDATE"
    assert res_ratchet.new_stop_price == round(310.00 * 1.002, 2)
    assert pos.highest_price == 327.05

    # 2) Pull back 1.4% from peak ($327.05 -> $322.40) while still +4.0% above entry -> PEAK_EXHAUSTION_EXIT
    res_peak = pm.evaluate_and_manage(
        pos,
        current_price=322.40,
        bid_price=322.30,
        now=now_ny + timedelta(minutes=5),
        dry_run=False,
    )
    assert res_peak.action == "PEAK_EXHAUSTION_EXIT"
    assert res_peak.should_exit is True
    mock_exec.submit_limit_sell.assert_called_once()
    store.close()


def test_broker_closed_position_reconciliation_and_daily_summary_email(
    tmp_path: Path,
) -> None:
    now_ny = datetime(2026, 11, 20, 15, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "broker_close.db")
    store.upsert_position_state(
        symbol="JNJ",
        qty=73.0,
        entry_price=266.74,
        current_stop_price=266.96,
        atr_14=3.34,
        opened_at=now_ny - timedelta(hours=20),
        highest_price=275.31,
        stop_order_id="stop-jnj-1",
    )

    mock_trading_client = MagicMock()
    mock_trading_client.get_all_positions.return_value = []  # Closed at broker
    mock_trading_client.get_orders.side_effect = [
        [],  # status=OPEN
        [
            SimpleNamespace(
                symbol="JNJ",
                side="sell",
                status="filled",
                type="stop_limit",
                filled_avg_price="267.10",
            )
        ],  # status=ALL
    ]

    exec_client = AlpacaExecutionClient(
        audit_store=store,
        trading_client=mock_trading_client,
    )
    reconciled = exec_client.reconcile_managed_positions(now=now_ny)
    assert reconciled == []
    assert len(exec_client.last_broker_closed_positions) == 1
    closed_info = exec_client.last_broker_closed_positions[0]
    assert closed_info["symbol"] == "JNJ"
    assert closed_info["exit_price"] == 267.10
    assert store.get_open_position_states() == []

    # Verify daily summary HTML email generation
    from src.notifications import EmailNotifier

    sent_messages: list[tuple[str, str, str]] = []

    class _FakeSMTP:
        def __init__(self, host: str, port: int, timeout: float = 15.0) -> None:
            pass

        def __enter__(self) -> _FakeSMTP:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def starttls(self) -> None:
            pass

        def login(self, user: str, pwd: str) -> None:
            pass

        def sendmail(self, sender: str, recipients: list[str], msg_str: str) -> None:
            sent_messages.append((sender, recipients[0], msg_str))

    email_notifier = EmailNotifier(
        smtp_user="sergio5453@gmail.com",
        smtp_app_password="app-password",
        recipient_email="serggi.art@gmail.com",
        smtp_factory=_FakeSMTP,  # type: ignore[arg-type]
    )
    assert email_notifier.notify_daily_summary(
        equity=100_987.91,
        daily_pnl=985.59,
        cash=30_000.00,
        open_positions=[SimpleNamespace(symbol="JNJ", shares=73)],
    ) is True
    assert len(sent_messages) == 1
    store.close()


def test_cli_close_symbols_submits_limit_sell_and_clears_state(tmp_path: Path) -> None:
    from main import main

    now_ny = datetime(2026, 11, 20, 15, 30, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "cli_close.db")
    store.upsert_position_state(
        symbol="AAPL",
        qty=55.0,
        entry_price=296.45,
        current_stop_price=286.63,
        atr_14=5.61,
        opened_at=now_ny - timedelta(hours=5),
    )

    mock_bot = MagicMock()
    mock_bot.audit_store = store
    mock_bot.execution_client.get_open_positions.return_value = [
        SimpleNamespace(
            symbol="AAPL",
            shares=55.0,
            market_value=16390.0,
            avg_price=296.45,
        )
    ]
    mock_bot.screener.market_data.get_quote.return_value = SimpleNamespace(
        price=298.10,
        bid_price=298.00,
    )
    mock_bot.execution_client.submit_limit_sell.return_value = SimpleNamespace(
        limit_price=297.11,
    )

    rc = main(["--close-symbols", "AAPL"], orchestrator=mock_bot)
    assert rc == 0
    mock_bot.execution_client.submit_limit_sell.assert_called_once()
    assert store.get_open_position_states() == []
    store.close()


def test_position_manager_max_stop_loss_pct_tightens_legacy_wide_stop(
    tmp_path: Path,
) -> None:
    now_ny = datetime(2026, 11, 23, 12, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "max_stop_cap.db")
    mock_exec = MagicMock()
    mock_exec.audit_store = store
    mock_exec.config = ExecutionConfig(
        trailing_atr_multiplier=2.5,
        max_stop_loss_pct=0.06,
    )
    pm = PositionManager(
        execution_client=mock_exec,
        audit_store=store,
        config=mock_exec.config,
    )
    pos = ManagedPosition(
        symbol="AMD",
        qty=11.0,
        entry_price=482.16,
        current_stop_price=396.21,
        atr_14=34.38,
        opened_at=now_ny - timedelta(hours=48),
        highest_price=482.16,
        stop_order_id="stop-amd-legacy",
    )
    res = pm.evaluate_and_manage(
        pos,
        current_price=459.93,
        bid_price=459.80,
        now=now_ny,
        dry_run=False,
    )
    assert res.action == "TRAIL_UPDATE"
    assert res.new_stop_price == round(482.16 * 0.94, 2)  # $453.23 (-6.0%)
    mock_exec.update_stop_order.assert_called_once_with(
        stop_order_id="stop-amd-legacy",
        new_stop_price=453.23,
        dry_run=False,
    )
    store.close()


def test_loop_exits_cleanly_and_sends_daily_summary_when_market_closes() -> None:
    from main import PipelineCycleReport, main

    open_ts = datetime(2026, 11, 23, 15, 58, tzinfo=NY_TIMEZONE)
    close_ts = datetime(2026, 11, 23, 16, 3, tzinfo=NY_TIMEZONE)

    mock_bot = MagicMock()
    mock_bot.run_cycle.side_effect = [
        PipelineCycleReport(timestamp=open_ts, market_open=True, skipped=False),
        PipelineCycleReport(
            timestamp=close_ts,
            market_open=False,
            skipped=True,
            skip_reason="Market closed",
        ),
    ]
    mock_bot._sync_broker_account_state.return_value = (97_945.63, 1_789.73, [], 167.42)

    rc = main(
        ["--loop", "--interval-seconds", "1", "--sync-account"],
        orchestrator=mock_bot,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert mock_bot.run_cycle.call_count == 2
    mock_bot.notifier.notify_daily_summary.assert_called_once_with(
        equity=97_945.63 + 1_789.73,
        daily_pnl=1_789.73,
        cash=167.42,
        open_positions=[],
    )


def test_self_calibrator_applies_improved_report_and_preserves_master_tickers(
    tmp_path: Path,
) -> None:
    import json
    from src.backtest import BacktestMetrics
    from src.calibration import (
        CalibrationReport,
        StrategySelfCalibrator,
        TickerCalibrationScore,
        compute_objective_score,
    )

    base_m = BacktestMetrics(
        total_trades=182,
        winning_trades=82,
        losing_trades=100,
        win_rate=0.4505,
        profit_factor=1.59,
        max_drawdown_pct=0.0483,
        total_return_pct=0.2669,
        initial_capital=10_000.0,
        final_equity=12_668.75,
        compounded_pnl=2_668.75,
        expectancy_per_trade=14.66,
        avg_win=87.64,
        avg_loss=-45.18,
    )
    cal_m = BacktestMetrics(
        total_trades=130,
        winning_trades=68,
        losing_trades=62,
        win_rate=0.5231,
        profit_factor=2.27,
        max_drawdown_pct=0.0480,
        total_return_pct=0.4191,
        initial_capital=10_000.0,
        final_equity=14_190.87,
        compounded_pnl=4_190.87,
        expectancy_per_trade=32.24,
        avg_win=109.10,
        avg_loss=-52.06,
    )
    s_base = compute_objective_score(base_m)
    s_cal = compute_objective_score(cal_m)
    assert s_cal > s_base

    cfg_file = tmp_path / "strategy.local.json"
    cfg_file.write_text(
        json.dumps({"tickers": ["AAPL", "DIS", "V"], "max_stop_loss_pct": 0.06}),
        encoding="utf-8",
    )
    report = CalibrationReport(
        baseline_metrics=base_m,
        calibrated_metrics=cal_m,
        active_tickers=("AAPL", "V"),
        pruned_tickers=("DIS",),
        ticker_scores=(
            TickerCalibrationScore("AAPL", 4, 1.0, 5.0, 0.04, True, "Active"),
            TickerCalibrationScore("DIS", 5, 0.2, 0.34, -0.02, False, "Pruned"),
            TickerCalibrationScore("V", 6, 0.5, 3.34, 0.03, True, "Active"),
        ),
        recommended_params={
            "max_stop_loss_pct": 0.06,
            "max_ema_extension_atr": 1.2,
            "breakeven_trigger_pct": 0.06,
            "peak_activation_pct": 0.06,
            "peak_rsi_threshold": 68.0,
        },
        baseline_score=s_base,
        calibrated_score=s_cal,
        improved=True,
    )
    assert StrategySelfCalibrator.apply_to_config_file(report, cfg_file) is True
    updated = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert updated["master_tickers"] == ["AAPL", "DIS", "V"]
    assert updated["tickers"] == ["AAPL", "V"]
    assert updated["pruned_tickers"] == ["DIS"]


def test_macro_political_and_social_news_context_filtering_and_prompt() -> None:
    from src.analyst.client import _build_analysis_prompt
    from src.analyst.models import AnalystConfig
    from src.analyst.news import NewsAggregator

    now_ny = datetime(2026, 11, 23, 12, 0, tzinfo=NY_TIMEZONE)
    mock_finnhub = MagicMock()
    mock_finnhub.general_news.return_value = [
        {
            "headline": "White House announces new semiconductor export control tariffs",
            "summary": "Geopolitical trade policy tightening impacts AI chip supply chain.",
            "source": "Reuters",
            "url": "https://example.com/tariffs",
            "datetime": int(now_ny.timestamp()),
        },
        {
            "headline": "Celebrity gossip unrelated to markets",
            "summary": "Nothing about economy.",
            "source": "Tabloid",
            "url": "https://example.com/gossip",
            "datetime": int(now_ny.timestamp()),
        },
    ]

    agg = NewsAggregator(finnhub_client=mock_finnhub, news_client=MagicMock())
    macro_items = agg.fetch_macro_context_news(max_items=5, as_of=now_ny)
    assert len(macro_items) == 1
    assert "tariffs" in macro_items[0].headline.lower()

    prompt = _build_analysis_prompt(
        symbol="NVDA",
        current_volume=2_000_000,
        avg_volume_20d=1_000_000,
        relative_volume=2.0,
        news_items=macro_items,
        sources=["Reuters"],
        config=AnalystConfig(),
        macro_news_items=macro_items,
    )
    assert "Macro, Political, Regulatory & Social Context" in prompt
    assert "Evaluate political, geopolitical, tariff, regulatory" in prompt


def test_reconcile_pending_orders_updates_sell_to_filled_with_exact_fill_price(
    tmp_path: Path,
) -> None:
    now_ny = datetime(2026, 11, 24, 10, 0, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "sync_sells.db")
    store.log_order(
        client_order_id="sell-ko-1",
        symbol="KO",
        side="SELL",
        qty=208.0,
        limit_price=96.20,
        stop_price=None,
        status="pending_new",
        broker_order_id="brk-sell-ko-1",
    )

    mock_tc = MagicMock()
    mock_tc.get_orders.return_value = [
        SimpleNamespace(
            id="brk-sell-ko-1",
            client_order_id="sell-ko-1",
            symbol="KO",
            side="sell",
            status="filled",
            filled_avg_price="96.57",
        )
    ]
    client = AlpacaExecutionClient(audit_store=store, trading_client=mock_tc)
    updated = client.reconcile_pending_orders(now=now_ny)
    assert updated == 1

    rec = store.get_orders(symbol="KO")[0]
    assert rec.status == "filled"
    assert rec.limit_price == 96.2
    assert rec.filled_price == 96.57
    store.close()


def test_bearish_sentiment_blocks_buy_even_with_high_confidence(tmp_path: Path) -> None:
    from src.analyst import AnalystConfig, AnalystReport, GeminiAnalyst, NewsAggregator

    store = TradingAuditStore(tmp_path / "bearish_gate.db")
    bearish_report = AnalystReport(
        ticker="AMZN",
        sentiment_score=-0.65,
        confidence_score=0.85,
        independent_sources_count=4,
        volume_confirmed=True,
        manipulation_risk=False,
        rationale="Amazon facing downward pressure amid broader tech sell-off.",
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        parsed=bearish_report
    )
    analyst = GeminiAnalyst(
        audit_store=store,
        news_aggregator=MagicMock(spec=NewsAggregator),
        client=mock_client,
        config=AnalystConfig(min_sentiment_score=0.10),
    )
    res = analyst.evaluate(
        symbol="AMZN",
        current_volume=2_000_000,
        avg_volume_20d=1_000_000,
        news_items=[],
    )
    assert res.approved is False
    assert any("sentiment_score" in r for r in res.rejection_reasons)
    store.close()


def test_fractional_limit_buy_uses_simple_day_order_and_skips_broker_gtc_stop(
    tmp_path: Path,
) -> None:
    from alpaca.trading.enums import OrderClass, TimeInForce

    now_ny = datetime(2026, 11, 27, 10, 30, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "fractional_exec.db")
    mock_tc = MagicMock()
    mock_tc.submit_order.return_value = SimpleNamespace(
        id="brk-frac-v-1",
        status="filled",
        legs=None,
    )
    client = AlpacaExecutionClient(audit_store=store, trading_client=mock_tc)

    res = client.submit_limit_buy(
        symbol="V",
        qty=0.523,
        ask_price=430.00,
        stop_loss_price=404.20,
        take_profit_price=460.00,
        dry_run=False,
    )
    assert res.submitted is True
    submitted_req = mock_tc.submit_order.call_args.kwargs["order_data"]
    assert submitted_req.qty == pytest.approx(0.523)
    assert submitted_req.time_in_force == TimeInForce.DAY
    assert submitted_req.order_class in (None, OrderClass.SIMPLE)
    assert submitted_req.stop_loss is None
    assert submitted_req.take_profit is None

    # Fractional open position skips broker GTC STOP_LIMIT submission during reconcile
    mock_tc.get_all_positions.return_value = [
        SimpleNamespace(
            symbol="V",
            qty="0.523",
            avg_entry_price="430.00",
            current_price="432.00",
            market_value="225.94",
        )
    ]
    mock_tc.get_orders.return_value = []
    mock_tc.submit_order.reset_mock()

    reconciled = client.reconcile_managed_positions(
        now=now_ny,
        ensure_protective_stops=True,
    )
    assert len(reconciled) == 1
    assert reconciled[0].qty == pytest.approx(0.523)
    mock_tc.submit_order.assert_not_called()
    store.close()


def test_fractional_backtest_unlocks_500_usd_account() -> None:
    import numpy as np
    import pandas as pd
    from src.backtest import BacktestConfig, BacktestEngine
    from src.guardian import GuardianConfig, RiskGuardian

    dates = pd.bdate_range("2025-01-02", periods=260)
    # Trending $450+ stock where a $500 account cannot buy 1 whole share under 45% cap ($225 max)
    base = 450.0 + np.linspace(0.0, 40.0, len(dates))
    # Create a controlled pullback (bars 210-217) followed by a volume-backed bounce above EMA(20)
    trend = base.copy()
    trend[210:218] -= np.linspace(1.0, 8.0, 8)
    trend[218:221] = base[218:221] + np.array([1.0, 2.0, 3.0])
    vols = np.full(len(dates), 1_000_000.0)
    vols[218:225] = 2_000_000.0
    df = pd.DataFrame(
        {
            "Open": trend * 0.998,
            "High": trend * 1.01,
            "Low": trend * 0.99,
            "Close": trend,
            "Volume": vols,
        },
        index=dates,
    )

    guardian = RiskGuardian(
        GuardianConfig(
            risk_per_trade_pct=0.02,
            max_asset_exposure_pct=0.45,
            max_sector_exposure_pct=0.50,
            kelly_fraction=0.45,
        )
    )
    whole_rep = BacktestEngine(
        guardian=guardian,
        config=BacktestConfig(initial_capital=500.0, rsi_entry_max=70.0, allow_fractional_shares=False),
    ).run({"V": df}, sector_map={"V": "Financials"})
    frac_rep = BacktestEngine(
        guardian=guardian,
        config=BacktestConfig(initial_capital=500.0, rsi_entry_max=70.0, allow_fractional_shares=True),
    ).run({"V": df}, sector_map={"V": "Financials"})

    assert whole_rep.metrics.total_trades == 0
    assert frac_rep.metrics.total_trades >= 1
    assert any(abs(t.shares - round(t.shares)) > 1e-6 for t in frac_rep.trades)


def test_max_capital_budget_caps_100k_broker_account_to_500_usd(tmp_path: Path) -> None:
    store = TradingAuditStore(tmp_path / "budget_cap.db")
    mock_exec = MagicMock()
    bot = TradingBotOrchestrator(
        execution_client=mock_exec,
        audit_store=store,
        allow_fractional_shares=True,
        max_capital_budget=500.0,
    )

    # Case 1: $100k broker account with $0 open positions
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        last_equity=100_000.0,
        equity=100_000.0,
        daily_pnl=0.0,
        cash=100_000.0,
    )
    mock_exec.get_open_positions.return_value = []
    eq, pnl, positions, cash = bot._sync_broker_account_state(100_000.0, 0.0, ())
    assert eq == pytest.approx(500.0)
    assert cash == pytest.approx(500.0)
    assert pnl == pytest.approx(0.0)
    assert positions == []

    # Case 2: $225 fractional open position + -$12 realistic daily PnL
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        last_equity=100_000.0,
        equity=99_988.0,
        daily_pnl=-12.0,
        cash=99_775.0,
    )
    mock_exec.get_open_positions.return_value = [
        SimpleNamespace(
            symbol="V",
            sector="Financials",
            market_value=213.0,
            shares=0.5,
            avg_price=450.0,
        )
    ]
    eq, pnl, positions, cash = bot._sync_broker_account_state(100_000.0, 0.0, ())
    assert eq == pytest.approx(500.0)
    assert cash == pytest.approx(275.0)
    assert pnl == pytest.approx(-12.0)
    assert len(positions) == 1

    # Case 3: Legacy $95,000 open positions + -$1,500 daily PnL -> cash blocked at $0 and PnL scaled
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        last_equity=100_000.0,
        equity=98_500.0,
        daily_pnl=-1_500.0,
        cash=5_000.0,
    )
    mock_exec.get_open_positions.return_value = [
        SimpleNamespace(
            symbol="AAPL",
            sector="Technology",
            market_value=93_500.0,
            shares=200.0,
            avg_price=475.0,
        )
    ]
    eq, pnl, positions, cash = bot._sync_broker_account_state(100_000.0, 0.0, ())
    assert eq == pytest.approx(500.0)
    assert cash == pytest.approx(0.0)
    assert pnl == pytest.approx(-7.50)
    store.close()


def test_backtest_monthly_contribution_dca_compounds_honestly() -> None:
    import numpy as np
    import pandas as pd
    from src.backtest import BacktestConfig, BacktestEngine
    from src.guardian import RiskGuardian

    # 270 business days: 200 warmup + 70 active bars -> injections at bar 22, 43, 64 (3 * $100)
    dates = pd.bdate_range("2025-01-02", periods=270)
    flat = np.full(len(dates), 100.0)
    df = pd.DataFrame(
        {
            "Open": flat,
            "High": flat,
            "Low": flat,
            "Close": flat,
            "Volume": np.full(len(dates), 1_000_000.0),
        },
        index=dates,
    )
    report = BacktestEngine(
        guardian=RiskGuardian(),
        config=BacktestConfig(
            initial_capital=500.0,
            monthly_contribution=100.0,
            allow_fractional_shares=True,
        ),
    ).run({"AAPL": df}, sector_map={"AAPL": "Technology"})

    m = report.metrics
    assert m.total_trades == 0
    assert m.total_contributed > 500.0
    assert m.total_contributed == pytest.approx(800.0)
    assert m.final_equity == pytest.approx(800.0)
    assert m.compounded_pnl == pytest.approx(0.0)
    assert m.total_return_pct == pytest.approx(0.0)


def test_is_market_open_handles_black_friday_early_close() -> None:
    from main import is_market_open

    assert is_market_open(datetime(2026, 11, 27, 12, 59, tzinfo=NY_TIMEZONE)) is True
    assert is_market_open(datetime(2026, 11, 27, 13, 0, tzinfo=NY_TIMEZONE)) is False
    assert is_market_open(datetime(2026, 11, 20, 15, 30, tzinfo=NY_TIMEZONE)) is True


def test_cycle_executes_top_ranked_candidate_first_for_limited_cash(tmp_path: Path) -> None:
    from src.universe.models import TechnicalIndicators, UniverseScreeningResult

    now_ny = datetime(2026, 12, 2, 10, 30, tzinfo=NY_TIMEZONE)
    store = TradingAuditStore(tmp_path / "ranked_order.db")

    # ALPHA appears first in list but has weaker trend/volume; BETA appears second but ranks #1
    res_alpha = UniverseScreeningResult(
        symbol="ALPHA",
        passed=True,
        quote=MarketQuote(
            symbol="ALPHA",
            price=100.0,
            bid_price=99.95,
            ask_price=100.05,
            spread_pct=0.001,
            volume=500_000,
            source="iex",
            timestamp=now_ny,
        ),
        indicators=TechnicalIndicators(
            symbol="ALPHA",
            current_price=100.0,
            sma_200=98.0,
            ema_20=99.5,
            atr_14=2.0,
            above_sma_200=True,
            vix=15.0,
            latest_volume=500_000,
            avg_volume_20d=500_000,
        ),
    )
    res_beta = UniverseScreeningResult(
        symbol="BETA",
        passed=True,
        quote=MarketQuote(
            symbol="BETA",
            price=100.0,
            bid_price=99.99,
            ask_price=100.01,
            spread_pct=0.0002,
            volume=3_000_000,
            source="iex",
            timestamp=now_ny,
        ),
        indicators=TechnicalIndicators(
            symbol="BETA",
            current_price=100.0,
            sma_200=80.0,
            ema_20=98.0,
            atr_14=3.0,
            above_sma_200=True,
            vix=15.0,
            latest_volume=3_000_000,
            avg_volume_20d=1_000_000,
        ),
    )

    mock_screener = MagicMock()
    mock_screener.screen_symbol.side_effect = lambda sym, **kw: res_alpha if sym == "ALPHA" else res_beta

    processed_order: list[str] = []
    bot = TradingBotOrchestrator(
        screener=mock_screener,
        audit_store=store,
        max_candidates_for_ai=5,
    )

    def _fake_process(symbol: str, **kwargs):
        from main import TickerPipelineOutcome

        processed_order.append(symbol)
        return TickerPipelineOutcome(
            symbol=symbol,
            stage_reached="analyst",
            status="rejected_analyst",
            approved=False,
            reasons=["stub"],
        )

    bot._process_symbol = _fake_process  # type: ignore[method-assign]
    report = bot.run_cycle(
        symbols=["ALPHA", "BETA"],
        now=now_ny,
        enforce_market_hours=True,
    )

    assert processed_order == ["BETA", "ALPHA"]
    assert [o.symbol for o in report.ticker_outcomes] == ["ALPHA", "BETA"]
    store.close()


def test_sqlite_store_retries_transient_unable_to_open_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3

    db_file = tmp_path / "retry_audit.db"
    store = TradingAuditStore(db_file)

    real_connect = sqlite3.connect
    calls = {"count": 0}

    def flaky_connect(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] <= 2:
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr("src.storage.database.sqlite3.connect", flaky_connect)
    monkeypatch.setattr("src.storage.database.time.sleep", lambda _s: None)

    conn = store._open_connection()
    conn.close()
    assert calls["count"] == 3
    store.close()


def test_email_ssl_context_uses_certifi_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    import ssl
    from src.notifications.email_notifier import _create_smtp_ssl_context

    captured: dict[str, str | None] = {}
    real_create = ssl.create_default_context

    def _spy_create(*args, **kwargs):
        captured["cafile"] = kwargs.get("cafile")
        return real_create(*args, **kwargs)

    monkeypatch.setattr("src.notifications.email_notifier.ssl.create_default_context", _spy_create)
    ctx = _create_smtp_ssl_context()
    assert isinstance(ctx, ssl.SSLContext)
    assert captured["cafile"] is not None
    assert captured["cafile"].endswith(".pem")


def test_configure_tls_ca_bundle_sets_certifi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from main import _configure_tls_ca_bundle
    from src.analyst.client import GeminiAnalyst

    monkeypatch.setenv("SSL_CERT_FILE", "/tmp/fake_proxy_cert.pem")
    monkeypatch.delenv("TRADING_BOT_KEEP_ENV_CA", raising=False)

    cafile = _configure_tls_ca_bundle()
    assert cafile is not None
    assert cafile.endswith(".pem")
    assert os.environ["SSL_CERT_FILE"] == cafile
    assert os.environ["REQUESTS_CA_BUNDLE"] == cafile

    tls_ctx = GeminiAnalyst._create_tls_context()
    assert tls_ctx is not None


def test_live_prefilter_blocks_overbought_rsi_and_below_ema20_before_llm(tmp_path: Path) -> None:
    from src.analyst import AnalystConfig
    from src.universe import (
        FundamentalData,
        MarketQuote,
        PriceValidationResult,
        TechnicalIndicators,
        UniverseScreeningResult,
    )

    store = TradingAuditStore(tmp_path / "rsi_ema.db")
    now_ny = datetime(2026, 11, 18, 10, 30, tzinfo=NY_TIMEZONE)
    mock_analyst = MagicMock()
    mock_analyst.config = AnalystConfig(min_relative_volume=1.0, min_independent_sources=1)
    mock_news = MagicMock()
    mock_news.fetch_news.return_value = []

    bot = TradingBotOrchestrator(
        screener=MagicMock(),
        news_aggregator=mock_news,
        analyst=mock_analyst,
        execution_client=MagicMock(),
        audit_store=store,
        notifier=MagicMock(),
        skip_ai_on_prefilter_fail=True,
        rsi_entry_max=55.0,
    )

    def _make_screen(sym: str, price: float, ema_20: float, rsi_14: float) -> UniverseScreeningResult:
        return UniverseScreeningResult(
            symbol=sym,
            passed=True,
            quote=MarketQuote(symbol=sym, price=price, bid_price=price - 0.05, ask_price=price, spread_pct=0.0005, volume=2_000_000.0),
            validation=PriceValidationResult(symbol=sym, alpaca_price=price, yfinance_price=price, z_score=0.0, pct_diff=0.0, is_valid=True),
            indicators=TechnicalIndicators(
                symbol=sym,
                current_price=price,
                sma_200=price * 0.9,
                atr_14=2.0,
                above_sma_200=True,
                vix=16.0,
                latest_volume=2_000_000.0,
                avg_volume_20d=1_000_000.0,
                ema_20=ema_20,
                rsi_14=rsi_14,
            ),
            fundamentals=FundamentalData(symbol=sym, free_cash_flow=1e9, debt_to_equity=0.5, earnings_dates=[]),
        )

    bot.screener.screen_symbol.side_effect = lambda sym, **kw: (
        _make_screen("AAPL", 100.0, ema_20=98.0, rsi_14=68.0)
        if sym == "AAPL"
        else _make_screen("MSFT", 95.0, ema_20=99.0, rsi_14=45.0)
    )
    report = bot.run_cycle(symbols=["AAPL", "MSFT"], now=now_ny, dry_run=True)
    by_sym = {o.symbol: o for o in report.ticker_outcomes}
    assert by_sym["AAPL"].status == "rejected_analyst_prefilter"
    assert any("rsi_14" in r for r in by_sym["AAPL"].reasons)
    assert by_sym["MSFT"].status == "rejected_analyst_prefilter"
    assert any("ema_20" in r for r in by_sym["MSFT"].reasons)
    mock_analyst.evaluate.assert_not_called()
    store.close()


def test_max_capital_budget_does_not_bypass_circuit_breaker_on_large_sandbox_loss(tmp_path: Path) -> None:
    store = TradingAuditStore(tmp_path / "sandbox_cb.db")
    now_ny = datetime(2026, 11, 24, 14, 0, tzinfo=NY_TIMEZONE)
    mock_exec = MagicMock()
    bot = TradingBotOrchestrator(
        execution_client=mock_exec,
        audit_store=store,
        allow_fractional_shares=True,
        max_capital_budget=500.0,
    )

    # $400 position drops to $270 (-$130 = -26% of $500 budget) inside a $100k paper account
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        last_equity=100_000.0,
        equity=99_870.0,
        daily_pnl=-130.0,
        cash=99_600.0,
    )
    mock_exec.get_open_positions.return_value = [
        SimpleNamespace(symbol="PLTR", sector="Technology", market_value=270.0, shares=4.0, avg_price=100.0)
    ]
    eq, pnl, _, cash = bot._sync_broker_account_state(100_000.0, 0.0, (), now_ny=now_ny)
    assert eq == pytest.approx(500.0)
    assert pnl == pytest.approx(-130.0)
    assert cash == pytest.approx(100.0)

    # Realized profit today (+$25) compounds available budget_cash ($500 + $25 - $400 = $125)
    store.log_order(
        client_order_id="sell-v-win",
        symbol="V",
        side="SELL",
        qty=0.5,
        limit_price=300.0,
        status="filled",
        metadata={"entry_price": 250.0},
        created_at=now_ny,
    )
    eq2, pnl2, _, cash2 = bot._sync_broker_account_state(100_000.0, 0.0, (), now_ny=now_ny)
    assert eq2 == pytest.approx(500.0)
    assert pnl2 == pytest.approx(-105.0)
    assert cash2 == pytest.approx(125.0)
    store.close()


def test_build_orchestrator_wires_atr_multiplier_and_rsi_entry_max(tmp_path: Path) -> None:
    from main import _build_orchestrator_from_settings
    from src.config import StrategySettings

    settings = StrategySettings(
        atr_stop_multiplier=2.5,
        max_stop_loss_pct=0.06,
        rsi_entry_max=55.0,
        risk_per_trade_pct=0.015,
        max_asset_exposure_pct=0.25,
        max_sector_exposure_pct=0.40,
    )
    bot = _build_orchestrator_from_settings(
        db_path=tmp_path / "wired.db",
        settings=settings,
        max_candidates=5,
    )
    assert bot.guardian.config.atr_multiplier == pytest.approx(2.5)
    assert bot.guardian.config.max_stop_loss_pct == pytest.approx(0.06)
    assert bot.rsi_entry_max == pytest.approx(55.0)
    bot.audit_store.close()


def test_email_notifier_labels_fractional_positions_as_soft_stop_local() -> None:
    from src.notifications.email_notifier import EmailNotifier

    sent: list[tuple[str, str, str | None]] = []
    notifier = EmailNotifier(
        smtp_user="bot@example.com",
        smtp_app_password="secret",
        recipient_email="user@example.com",
    )
    notifier.send_email = lambda subject, plain_body, html_body=None: (  # type: ignore[method-assign]
        sent.append((subject, plain_body, html_body)) or True
    )

    assert notifier.notify_trade_executed(
        symbol="AAPL",
        side="BUY",
        qty=0.525,
        limit_price=200.0,
        stop_price=190.0,
    ) is True
    assert "SOFT-STOP LOCAL" in sent[0][1]
    assert sent[0][2] is not None and "SOFT-STOP LOCAL" in sent[0][2]
    assert "Stop-Loss GTC automático" not in sent[0][2]

    assert notifier.notify_daily_summary(
        equity=505.0,
        daily_pnl=5.0,
        cash=250.0,
        open_positions=[SimpleNamespace(symbol="AAPL", shares=0.525)],
    ) is True
    assert sent[1][2] is not None and "SOFT-STOP LOCAL" in sent[1][2]


def _make_live_shock_ohlcv_df():
    import numpy as np
    import pandas as pd

    dates = pd.bdate_range("2026-07-01", periods=80)
    rng = np.random.default_rng(7)
    closes = np.empty(80, dtype=np.float64)
    closes[0] = 100.0
    for i in range(1, 77):
        closes[i] = closes[i - 1] * (1.0 + rng.normal(0.0005, 0.007))
    opens = closes * 0.999
    highs = closes * 1.008
    lows = closes * 0.992
    vols = np.full(80, 1_000_000.0)

    # Bar 77 (2 bars ago): -10% shock with 4x RVOL
    pre = closes[76]
    opens[77] = pre * 0.91
    highs[77] = pre * 0.92
    lows[77] = pre * 0.885
    closes[77] = pre * 0.895
    vols[77] = 4_000_000.0

    # Bar 78 (1 bar ago): weak hold
    opens[78] = closes[77] * 0.998
    highs[78] = closes[77] * 1.003
    lows[78] = lows[77] * 1.002
    closes[78] = closes[77] * 0.997
    vols[78] = 2_000_000.0

    # Bar 79 (today): green reversal candle (IBS > 0.70, RSI turning up, floor held)
    opens[79] = closes[78] * 1.002
    lows[79] = lows[77] * 1.005
    closes[79] = closes[78] * 1.025
    highs[79] = closes[79] * 1.004
    vols[79] = 1_800_000.0

    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


def test_live_social_anomaly_sleeve_approves_transient_and_vetoes_structural(tmp_path: Path) -> None:
    from src.analyst import ShockClassificationReport, ShockEvaluationResult, SocialAnomalyMetrics
    from src.universe import FundamentalData, MarketQuote, UniverseScreeningResult

    store = TradingAuditStore(tmp_path / "live_shock.db")
    now_ny = datetime(2026, 11, 18, 10, 30, tzinfo=NY_TIMEZONE)
    df = _make_live_shock_ohlcv_df()
    cur_px = float(df["Close"].iloc[-1])

    mock_screener = MagicMock()
    mock_screener.market_data = MagicMock()
    mock_screener.market_data.get_historical_ohlcv.return_value = df
    mock_screener.screen_symbol.return_value = UniverseScreeningResult(
        symbol="NVDA",
        passed=False,
        rejection_reasons=["Downtrend: price < SMA(200)"],
        quote=MarketQuote(
            symbol="NVDA",
            price=cur_px,
            bid_price=cur_px - 0.02,
            ask_price=cur_px,
            spread_pct=0.0005,
            volume=1_800_000.0,
        ),
        fundamentals=FundamentalData(
            symbol="NVDA", free_cash_flow=10e9, debt_to_equity=0.4, earnings_dates=[]
        ),
    )

    mock_analyst = MagicMock()
    mock_exec = MagicMock()
    mock_exec.submit_limit_buy.return_value = SimpleNamespace(
        submitted=True,
        client_order_id="shock-nvda-1",
        broker_order_id="brk-shock-1",
        symbol="NVDA",
        side="BUY",
        qty=0.65,
        limit_price=cur_px,
        stop_price=round(float(df["Low"].iloc[77]) - 1.0, 2),
        order_type="limit",
        status="accepted",
        reason="",
    )
    mock_notifier = MagicMock()

    bot = TradingBotOrchestrator(
        screener=mock_screener,
        analyst=mock_analyst,
        execution_client=mock_exec,
        audit_store=store,
        notifier=mock_notifier,
        allow_fractional_shares=True,
        enable_social_anomaly_sleeve=True,
    )

    # 1) TRANSIENT_SOCIAL_SHOCK -> approved & executed in isolated shock sub-sleeve
    mock_analyst.evaluate_shock.return_value = ShockEvaluationResult(
        ticker="NVDA",
        approved_shock_reversal=True,
        defensive_exit_triggered=False,
        report=ShockClassificationReport(
            ticker="NVDA",
            event_classification="TRANSIENT_SOCIAL_SHOCK",
            catalyst_category="ceo_exec_scandal",
            sentiment_score=-0.70,
            confidence_score=0.85,
            independent_sources_count=4,
            fundamentals_intact=True,
            is_contagion_or_systemic=False,
            manipulation_risk=False,
            rationale="PR controversy with intact AI demand.",
        ),
        anomaly_metrics=SocialAnomalyMetrics(symbol="NVDA", count_24h=10, news_velocity_spike=True),
        news_count=10,
        sources=["Reuters", "Bloomberg", "CNBC", "WSJ"],
    )
    rep_ok = bot.run_cycle(symbols=["NVDA"], now=now_ny, starting_equity=500.0, dry_run=False)
    assert rep_ok.ticker_outcomes[0].approved is True
    assert rep_ok.ticker_outcomes[0].stage_reached == "shock_execution"
    mock_exec.submit_limit_buy.assert_called_once()
    mock_notifier.notify_trade_executed.assert_called_once()

    # 2) STRUCTURAL_IMPAIRMENT -> vetoed before Guardian / execution
    mock_exec.submit_limit_buy.reset_mock()
    mock_analyst.evaluate_shock.return_value = ShockEvaluationResult(
        ticker="NVDA",
        approved_shock_reversal=False,
        defensive_exit_triggered=True,
        rejection_reasons=["event_classification is STRUCTURAL_IMPAIRMENT"],
        defensive_reasons=["Confirmed STRUCTURAL_IMPAIRMENT"],
        report=ShockClassificationReport(
            ticker="NVDA",
            event_classification="STRUCTURAL_IMPAIRMENT",
            catalyst_category="accounting_fraud_insolvency",
            sentiment_score=-0.95,
            confidence_score=0.95,
            independent_sources_count=4,
            fundamentals_intact=False,
            is_contagion_or_systemic=False,
            manipulation_risk=False,
            rationale="Formal SEC accounting fraud restatement.",
        ),
        anomaly_metrics=SocialAnomalyMetrics(symbol="NVDA", sec_8k_structural_red_flag=True, sec_8k_items=["4.02"]),
        news_count=10,
        sources=["Reuters", "Bloomberg", "CNBC", "WSJ"],
    )
    rep_veto = bot.run_cycle(symbols=["NVDA"], now=now_ny, starting_equity=500.0, dry_run=False)
    assert rep_veto.ticker_outcomes[0].approved is False
    assert rep_veto.ticker_outcomes[0].status == "rejected_shock_analyst"
    mock_exec.submit_limit_buy.assert_not_called()
    store.close()


def test_live_manage_open_positions_triggers_defensive_shock_exit_on_sec_8k_red_flag(
    tmp_path: Path,
) -> None:
    from src.analyst import SecFilingEvent
    from src.execution import ManagedPosition

    store = TradingAuditStore(tmp_path / "defensive_shock.db")
    now_ny = datetime(2026, 11, 18, 11, 0, tzinfo=NY_TIMEZONE)
    opened = now_ny - timedelta(days=2)
    store.upsert_position_state(
        symbol="NVDA",
        qty=1.25,
        entry_price=120.0,
        current_stop_price=112.0,
        atr_14=3.0,
        opened_at=opened,
        highest_price=124.0,
    )

    mock_news = MagicMock()
    mock_news.fetch_sec_8k_events.return_value = [
        SecFilingEvent(
            symbol="NVDA",
            form="8-K",
            filing_date="2026-11-18",
            items=["4.02"],
            is_structural_red_flag=True,
        )
    ]
    mock_exec = MagicMock()
    mock_exec.submit_limit_sell.return_value = SimpleNamespace(
        submitted=True,
        client_order_id="def-nvda-1",
        broker_order_id="brk-def-1",
        symbol="NVDA",
        side="SELL",
        qty=1.25,
        limit_price=115.0,
        stop_price=None,
        order_type="limit",
        status="accepted",
        reason="Trigger B: SEC 8-K",
    )
    mock_pm = MagicMock()
    mock_pm.config = SimpleNamespace(emergency_slippage_pct=0.015)
    mock_notifier = MagicMock()

    bot = TradingBotOrchestrator(
        news_aggregator=mock_news,
        execution_client=mock_exec,
        position_manager=mock_pm,
        audit_store=store,
        notifier=mock_notifier,
        enable_social_anomaly_sleeve=True,
    )
    pos = ManagedPosition(
        symbol="NVDA",
        qty=1.25,
        entry_price=120.0,
        current_stop_price=112.0,
        atr_14=3.0,
        opened_at=opened,
        highest_price=124.0,
    )
    exits = bot._manage_open_positions(
        open_positions=[pos],
        now_ny=now_ny,
        dry_run=False,
        current_prices={"NVDA": 116.0},
        bid_prices={"NVDA": 115.9},
    )
    assert len(exits) == 1
    assert exits[0].action == "DEFENSIVE_SHOCK_EXIT"
    assert exits[0].should_exit is True
    mock_exec.submit_limit_sell.assert_called_once()
    mock_pm.evaluate_and_manage.assert_not_called()
    assert store.get_position_state("NVDA") is None
    assert "NVDA" in bot._stop_loss_cooldowns
    mock_notifier.notify_position_closed.assert_called_once()
    assert mock_notifier.notify_position_closed.call_args.kwargs["action"] == "DEFENSIVE_SHOCK_EXIT"
    store.close()


def test_pre_close_trim_50_runs_once_per_day_and_guards_10_dollar_dust(tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from src.execution import ExecutionOrderResult, ManagedPosition

    store = TradingAuditStore(tmp_path / "preclose_dedup.db")
    opened = datetime(2026, 12, 10, 12, 0, tzinfo=NY_TIMEZONE)
    t_1551 = datetime(2026, 12, 14, 15, 51, tzinfo=NY_TIMEZONE)
    t_1557 = datetime(2026, 12, 14, 15, 57, tzinfo=NY_TIMEZONE)

    mock_news = MagicMock()
    mock_news.fetch_sec_8k_events.return_value = []
    mock_exec = MagicMock()
    mock_exec.submit_limit_sell.return_value = ExecutionOrderResult(
        submitted=True,
        client_order_id="trim-meta-1",
        broker_order_id="brk-trim-1",
        symbol="META",
        side="SELL",
        qty=0.0465,
        limit_price=650.0,
        stop_price=None,
        status="filled",
    )
    mock_pm = MagicMock()
    mock_pm.config = SimpleNamespace(emergency_slippage_pct=0.015)
    mock_analyst = MagicMock()
    mock_analyst.evaluate_shock.return_value = SimpleNamespace(
        anomaly_metrics=SimpleNamespace(news_velocity_spike=True),
        report=SimpleNamespace(
            sentiment_score=-0.55,
            event_classification="TRANSIENT_SOCIAL_SHOCK",
            confidence_score=0.82,
            independent_sources_count=4,
        ),
    )

    bot = TradingBotOrchestrator(
        news_aggregator=mock_news,
        analyst=mock_analyst,
        execution_client=mock_exec,
        position_manager=mock_pm,
        audit_store=store,
        notifier=MagicMock(),
        enable_social_anomaly_sleeve=True,
    )
    pos = ManagedPosition(
        symbol="META",
        qty=0.093,
        entry_price=650.37,
        current_stop_price=615.0,
        atr_14=15.0,
        opened_at=opened,
        highest_price=686.95,
    )

    # First call at 15:51 ET with -3.7% intraday drop -> trims 50% once
    res1 = bot._evaluate_defensive_shock_for_position(
        position=pos,
        current_price=661.0,
        bid_price=661.0,
        now_ny=t_1551,
        dry_run=False,
        intraday_drop_pct=-0.037,
        intraday_rvol=1.2,
    )
    assert res1 is not None
    assert res1.action == "DEFENSIVE_SHOCK_EXIT"
    assert mock_exec.submit_limit_sell.call_count == 1
    assert pos.qty == pytest.approx(0.0465)

    # Second call 6 minutes later (15:57 ET) on same day -> deduped, must NOT double-trim!
    res2 = bot._evaluate_defensive_shock_for_position(
        position=pos,
        current_price=658.0,
        bid_price=658.0,
        now_ny=t_1557,
        dry_run=False,
        intraday_drop_pct=-0.041,
        intraday_rvol=1.2,
    )
    assert res2 is None
    assert mock_exec.submit_limit_sell.call_count == 1
    store.close()


def test_max_capital_budget_uses_strictly_intraday_pl_for_circuit_breaker(tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from src.execution import AccountSnapshot
    from src.guardian import PortfolioPosition

    store = TradingAuditStore(tmp_path / "intraday_cb.db")
    now_ny = datetime(2026, 12, 14, 11, 0, tzinfo=NY_TIMEZONE)

    # Multi-day position is down -$20 (-4% cumulative), but UP +$1.50 today intraday
    pos = PortfolioPosition(
        symbol="AMZN",
        sector="Consumer Discretionary",
        market_value=480.0,
        shares=2.0,
        avg_price=250.0,
        unrealized_intraday_pl=1.50,
    )
    mock_exec = MagicMock()
    mock_exec.get_account_snapshot.return_value = AccountSnapshot(
        equity=100_000.0,
        last_equity=100_000.0,
        cash=99_500.0,
        buying_power=199_000.0,
        daily_pnl=0.0,
    )
    mock_exec.get_open_positions.return_value = [pos]

    bot = TradingBotOrchestrator(
        execution_client=mock_exec,
        audit_store=store,
        max_capital_budget=500.0,
    )
    eq, pnl, positions, cash = bot._sync_broker_account_state(
        starting_equity=100_000.0,
        daily_pnl=0.0,
        portfolio_positions=(),
        now_ny=now_ny,
    )
    assert eq == pytest.approx(500.0)
    # Daily PnL for Circuit Breaker must be strictly intraday (+$1.50), NOT -$20 cumulative!
    assert pnl == pytest.approx(1.50)
    assert len(positions) == 1
    assert cash == pytest.approx(0.0)
    store.close()


def test_cooldown_persists_across_orchestrator_restart(tmp_path: Path) -> None:
    from main import TradingBotOrchestrator

    now_ny = datetime.now(NY_TIMEZONE)
    db_path = tmp_path / "restart_cooldown.db"
    store1 = TradingAuditStore(db_path)
    bot1 = TradingBotOrchestrator(audit_store=store1)
    expires = bot1._record_stop_cooldown("NVDA", now_ny=now_ny, reason="TRAILING_STOP_EXIT")
    assert expires == now_ny + timedelta(hours=24)
    store1.close()

    # Simulate process restart with fresh TradingAuditStore + TradingBotOrchestrator
    store2 = TradingAuditStore(db_path)
    bot2 = TradingBotOrchestrator(audit_store=store2)
    assert "NVDA" in bot2._stop_loss_cooldowns
    assert bot2._stop_loss_cooldowns["NVDA"] == expires
    store2.close()


def test_ai_signal_cache_invalidates_on_breaking_news_and_persists_across_restart(
    tmp_path: Path,
) -> None:
    from main import TradingBotOrchestrator
    from src.analyst.models import AnalystEvaluationResult, AnalystReport, NewsItem

    now_ny = datetime(2026, 12, 16, 11, 0, tzinfo=NY_TIMEZONE)
    db_path = tmp_path / "ai_cache_restart.db"
    store = TradingAuditStore(db_path)

    screening = SimpleNamespace(
        symbol="AAPL",
        passed=True,
        quote=SimpleNamespace(
            symbol="AAPL",
            price=200.0,
            bid_price=199.95,
            ask_price=200.05,
            bid_size=100,
            ask_size=100,
            spread_pct=0.0005,
            daily_volume=50_000_000,
            timestamp=now_ny,
        ),
        indicators=SimpleNamespace(
            symbol="AAPL",
            current_price=200.0,
            sma_200=180.0,
            atr_14=3.0,
            rsi_14=50.0,
            ema_20=199.0,
            vix=16.0,
            current_volume=25_000_000.0,
            avg_volume_20d=20_000_000.0,
        ),
        fundamentals=None,
        rejection_reasons=[],
    )

    base_news = [
        NewsItem(
            headline="Apple launches new MacBook lineup",
            summary="Strong demand expected.",
            source="Reuters",
            published_at=now_ny - timedelta(minutes=20),
            provider="finnhub",
        ),
        NewsItem(
            headline="Analysts raise AAPL target",
            summary="Services growth beats estimates.",
            source="Bloomberg",
            published_at=now_ny - timedelta(minutes=15),
            provider="alpaca",
        ),
        NewsItem(
            headline="Apple supply chain checks positive",
            summary="Orders up QoQ.",
            source="CNBC",
            published_at=now_ny - timedelta(minutes=10),
            provider="google_rss",
        ),
    ]
    eval_result = AnalystEvaluationResult(
        ticker="AAPL",
        approved=False,
        rejection_reasons=["confidence 0.65 < 0.70"],
        report=AnalystReport(
            ticker="AAPL",
            sentiment_score=0.25,
            confidence_score=0.65,
            independent_sources_count=3,
            volume_confirmed=True,
            manipulation_risk=False,
            rationale="Moderate sentiment.",
        ),
        relative_volume=1.25,
        news_count=3,
        sources=["Reuters", "Bloomberg", "CNBC"],
    )

    mock_news = MagicMock()
    mock_news.fetch_news.return_value = list(base_news)
    mock_analyst = MagicMock()
    mock_analyst.config = SimpleNamespace(min_independent_sources=3, min_relative_volume=1.0)
    mock_analyst.evaluate.return_value = eval_result

    bot1 = TradingBotOrchestrator(
        audit_store=store,
        news_aggregator=mock_news,
        analyst=mock_analyst,
        skip_ai_on_prefilter_fail=True,
    )
    out1 = bot1._process_symbol(
        symbol="AAPL",
        now_ny=now_ny,
        shared_vix=16.0,
        dry_run=True,
        portfolio_positions=(),
        correlation_matrix={},
        starting_equity=500.0,
        daily_pnl=0.0,
        fed_dates=(),
        current_prices={"AAPL": 200.0},
        current_volumes={"AAPL": 25_000_000.0},
        avg_volumes_20d={"AAPL": 20_000_000.0},
        pre_screened=screening,
    )
    assert out1.status == "rejected_analyst"
    assert mock_analyst.evaluate.call_count == 1

    # Fresh orchestrator (simulating restart) with SAME news -> hits SQLite cache (0 new LLM calls)
    bot2 = TradingBotOrchestrator(
        audit_store=store,
        news_aggregator=mock_news,
        analyst=mock_analyst,
        skip_ai_on_prefilter_fail=True,
    )
    out2 = bot2._process_symbol(
        symbol="AAPL",
        now_ny=now_ny + timedelta(minutes=10),
        shared_vix=16.0,
        dry_run=True,
        portfolio_positions=(),
        correlation_matrix={},
        starting_equity=500.0,
        daily_pnl=0.0,
        fed_dates=(),
        current_prices={"AAPL": 200.0},
        current_volumes={"AAPL": 25_000_000.0},
        avg_volumes_20d={"AAPL": 20_000_000.0},
        pre_screened=screening,
    )
    assert out2.status == "rejected_analyst"
    assert mock_analyst.evaluate.call_count == 1

    # Breaking news arrives -> fingerprint changes -> cache invalidated -> calls LLM again
    mock_news.fetch_news.return_value = list(base_news) + [
        NewsItem(
            headline="BREAKING: Apple announces surprise $100B buyback",
            summary="Board authorizes expanded repurchase.",
            source="WSJ",
            published_at=now_ny + timedelta(minutes=12),
            provider="finnhub",
        )
    ]
    bot2._process_symbol(
        symbol="AAPL",
        now_ny=now_ny + timedelta(minutes=15),
        shared_vix=16.0,
        dry_run=True,
        portfolio_positions=(),
        correlation_matrix={},
        starting_equity=500.0,
        daily_pnl=0.0,
        fed_dates=(),
        current_prices={"AAPL": 200.0},
        current_volumes={"AAPL": 25_000_000.0},
        avg_volumes_20d={"AAPL": 20_000_000.0},
        pre_screened=screening,
    )
    assert mock_analyst.evaluate.call_count == 2
    store.close()


def test_open_buy_orders_reconciliation_prevents_duplicates_and_reserves_cash(
    tmp_path: Path,
) -> None:
    from main import TradingBotOrchestrator
    from src.execution import AlpacaExecutionClient

    fake_trading = MagicMock()
    fake_trading.get_orders.return_value = [
        SimpleNamespace(
            symbol="NVDA",
            side=SimpleNamespace(value="buy"),
            qty="2.0",
            filled_qty="0.5",
            limit_price="120.0",
        ),
        SimpleNamespace(
            symbol="META",
            side=SimpleNamespace(value="sell"),
            qty="1.0",
            filled_qty="0.0",
            limit_price="600.0",
        ),
    ]
    exec_client = AlpacaExecutionClient(
        trading_client=fake_trading,
        audit_store=TradingAuditStore(tmp_path / "open_buys.db"),
    )
    open_syms, reserved = exec_client.get_open_buy_orders()
    assert open_syms == {"NVDA"}
    assert reserved == pytest.approx(180.0)  # (2.0 - 0.5) * 120.0

    # Verify orchestrator skips NVDA and reserves $180 from available cash
    now_ny = datetime(2026, 12, 16, 11, 0, tzinfo=NY_TIMEZONE)
    mock_exec = MagicMock()
    mock_exec.get_open_buy_orders.return_value = ({"NVDA"}, 180.0)
    mock_exec.get_open_positions.return_value = []
    mock_exec.reconcile_managed_positions.return_value = []
    mock_exec.last_broker_closed_positions = []
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        equity=500.0,
        last_equity=500.0,
        cash=190.0,
        buying_power=190.0,
        daily_pnl=0.0,
    )
    mock_screener = MagicMock()
    bot = TradingBotOrchestrator(
        screener=mock_screener,
        execution_client=mock_exec,
        audit_store=TradingAuditStore(tmp_path / "open_buys_orch.db"),
        allow_fractional_shares=True,
    )
    # With $190 cash and $180 reserved -> $10 left (< $15 min_cash) -> skips entire cycle
    report_low = bot.run_cycle(
        symbols=["NVDA", "AAPL"],
        now=now_ny,
        dry_run=True,
        sync_account=True,
        enforce_market_hours=False,
    )
    assert all(o.status == "skipped_insufficient_cash" for o in report_low.ticker_outcomes)

    # With $400 cash and $180 reserved -> $220 left -> NVDA skipped as OPEN BUY order
    mock_exec.get_account_snapshot.return_value = SimpleNamespace(
        equity=500.0,
        last_equity=500.0,
        cash=400.0,
        buying_power=400.0,
        daily_pnl=0.0,
    )
    report_ok = bot.run_cycle(
        symbols=["NVDA"],
        now=now_ny,
        dry_run=True,
        sync_account=True,
        enforce_market_hours=False,
    )
    assert len(report_ok.ticker_outcomes) == 1
    assert report_ok.ticker_outcomes[0].status == "skipped_open_buy_order"
    mock_screener.screen_symbol.assert_not_called()


def test_defensive_shock_cache_deduplicates_preclose_and_invalidates_on_breaking_news(
    tmp_path: Path,
) -> None:
    from main import TradingBotOrchestrator
    from src.analyst.models import NewsItem
    from src.analyst.news import NewsAggregator
    from src.execution import ManagedPosition

    store = TradingAuditStore(tmp_path / "def_shock_cache.db")
    base_ts = datetime(2026, 12, 17, 15, 50, tzinfo=NY_TIMEZONE)
    news_list = [
        NewsItem(
            headline="AMD trades higher on steady volume",
            summary="Routine update.",
            source="Reuters",
            published_at=base_ts - timedelta(minutes=10),
            provider="finnhub",
        )
    ]

    class _StubNews(NewsAggregator):
        def __init__(self) -> None:
            self.items = list(news_list)

        def fetch_news(self, symbol: str, lookback_hours: int = 48, as_of=None):
            return list(self.items)

        def fetch_google_news_rss(self, symbol: str, lookback_days: int = 1, as_of=None):
            return []

        def fetch_sec_8k_events(self, symbol: str, as_of=None):
            return []

    stub_news = _StubNews()
    mock_analyst = MagicMock()
    mock_analyst.config = SimpleNamespace(lookback_hours=48)
    mock_analyst.evaluate_shock.return_value = SimpleNamespace(
        anomaly_metrics=SimpleNamespace(news_velocity_spike=False),
        report=SimpleNamespace(
            sentiment_score=0.5,
            event_classification="NO_SHOCK_OR_NOISE",
            confidence_score=0.9,
            independent_sources_count=1,
        ),
    )

    bot = TradingBotOrchestrator(
        news_aggregator=stub_news,
        analyst=mock_analyst,
        audit_store=store,
        notifier=MagicMock(),
        enable_social_anomaly_sleeve=True,
    )
    pos = ManagedPosition(
        symbol="AMD",
        qty=0.069,
        entry_price=490.92,
        current_stop_price=470.0,
        atr_14=10.0,
        opened_at=base_ts - timedelta(hours=4),
        highest_price=505.0,
    )

    # 10 consecutive minute cycles (15:50-15:54) with identical news -> ONLY 1 evaluate_shock call!
    for minute in range(5):
        bot._evaluate_defensive_shock_for_position(
            position=pos,
            current_price=504.0,
            bid_price=504.0,
            now_ny=base_ts + timedelta(minutes=minute),
            dry_run=True,
            intraday_drop_pct=0.025,
            intraday_rvol=1.1,
        )
    assert mock_analyst.evaluate_shock.call_count == 1

    # Breaking news arrives at 15:55 -> fingerprint changes -> cache invalidated -> 2nd call!
    stub_news.items.append(
        NewsItem(
            headline="BREAKING: Unexpected regulatory probe announced",
            summary="Regulators open inquiry.",
            source="WSJ",
            published_at=base_ts + timedelta(minutes=5),
            provider="finnhub",
        )
    )
    for minute in range(5, 10):
        bot._evaluate_defensive_shock_for_position(
            position=pos,
            current_price=495.0,
            bid_price=495.0,
            now_ny=base_ts + timedelta(minutes=minute),
            dry_run=True,
            intraday_drop_pct=-0.015,
            intraday_rvol=2.2,
        )
    assert mock_analyst.evaluate_shock.call_count == 2
    store.close()

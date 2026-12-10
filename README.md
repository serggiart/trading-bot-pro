# Trading Bot Pro

Local-first algorithmic equity & volatility trading framework in Python built around a strict separation between **probabilistic discovery (AI Analyst)** and **deterministic risk enforcement (Risk Guardian)**.

> **Core Principle:** The Risk Guardian always holds absolute mathematical veto power. No probabilistic model or LLM can place orders, override exposure limits, or bypass risk controls.

---

## Architecture Overview (5-Stage Decision Funnel)

Every trade candidate must pass five sequential stages. A rejection at any stage aborts execution immediately:

```mermaid
flowchart LR
    S1["1. Universe Screener\nLiquidity · Spread · Fundamentals · Trend"] --> S2["2. AI Analyst\nMulti-Source Consensus · Volume Gate"]
    S2 --> S3["3. Risk Guardian\nVIX · Correlation · Calendar · Circuit Breaker"]
    S3 --> S4["4. Position Sizing\nATR Volatility · Fractional Kelly · Caps"]
    S4 --> S5["5. Execution & Exits\nLimit-Only · Trailing ATR · Peak Score · NYSE Time Exit"]
```

1. **Universe Screening (`src/universe/`):** Filters symbols by liquidity, bid/ask spread, financial health (free cash flow & leverage via FMP with SQLite daily caching), cross-source `3σ` price outlier checks, and macro trend (`Price > SMA_200` / `EMA_20` / `RSI`).
2. **AI Analyst (`src/analyst/`):** Aggregates multi-provider news (Finnhub, Alpaca News, Google News RSS, SEC EDGAR 8-K) and evaluates catalysts via `google-genai` using strict typed `Pydantic` schemas. Enforces independent source consensus, relative volume confirmation, and a news confirmation delay window.
3. **Deterministic Risk Guardian (`src/guardian/`):** Pure mathematical controls with zero LLM involvement:
   - **Volatility Regime Gate:** Blocks new buys when `^VIX` exceeds the configured threshold.
   - **Sector & Return Correlation Gate:** Prevents hidden concentration across correlated equities.
   - **Economic Calendar Blackout:** Blocks entries ahead of earnings reports and Federal Reserve rate decisions (`config/fed_calendar.json`).
   - **Daily Drawdown Circuit Breaker:** Halts new buys for the remainder of the session when daily drawdown reaches the configured limit.
   - **Dual-Sleeve Social Anomaly Protection:** Isolates extreme event/shock opportunities in a capped sub-sleeve with strict stabilization rules (anti-*falling-knife*) and deterministic SEC 8-K red-flag overrides, plus real-time defensive exits for open positions.
4. **Capital Allocation (`src/guardian/sizing.py`):** Volatility-adjusted sizing (`ATR` + stop-loss cap + fractional Kelly ceiling + asset/sector exposure limits) supporting both whole and fractional shares.
5. **Execution & Exit Management (`src/execution/`):**
   - Strictly `Limit` orders (no `Market` orders) with stale-bid floor protection against thin IEX quotes.
   - Dynamic ATR trailing stops, breakeven ratchet, multi-factor peak exhaustion scoring with optional partial take-profit, flash-crash emergency protection, and NYSE trading-hours time-window exits.

---

## Technology Stack (\$0 Operational Cost)

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Runtime** | Python `>= 3.11` (`.venv`), `zoneinfo` (`America/New_York`) | Deterministic market-hours orchestration |
| **Execution** | Alpaca Markets (`alpaca-py`, Paper/Live) | Limit order routing & account state sync |
| **Market Data** | Alpaca Market Data (IEX) + `yfinance` | Quotes, `^VIX`, OHLCV validation (`3σ`) |
| **Fundamentals & Filings** | Financial Modeling Prep (cached) + SEC EDGAR 8-K | Cash flow, debt ratios, earnings, material events |
| **News & AI Analysis** | Finnhub + Alpaca News + Google News RSS + `google-genai` | Multi-source news consensus & typed classification |
| **Persistence** | SQLite (`data/trading_audit.db`) + Apache Parquet (`pyarrow`) | Audit trail, order/position state, historical candles |
| **Notifications** | Gmail SMTP (`certifi` TLS) + optional Telegram | Executive HTML trade, veto, and EOD summary cards |

---

## Project Structure

```text
trading-bot-pro/
├── main.py                      # Pipeline orchestrator, CLI entrypoint & process lock
├── config/
│   ├── strategy.example.json    # Public generic strategy template (safe defaults)
│   ├── fed_calendar.json        # Scheduled FOMC rate decision dates
│   └── strategy.local.json      # Private local parameters (gitignored)
├── src/
│   ├── config.py                # Typed strategy configuration loader
│   ├── universe/                # Market data, FMP client, correlation & screener
│   ├── analyst/                 # Multi-source news, social anomaly metrics & Gemini client
│   ├── guardian/                # Pure deterministic risk rules, dual-sleeve & ATR/Kelly sizing
│   ├── execution/               # Limit-only Alpaca client & PositionManager exit rules
│   ├── backtest/                # Causal OHLCV backtester & long-horizon anomaly simulator
│   ├── calibration/             # Walk-forward parameter & universe self-calibrator
│   ├── storage/                 # SQLite audit log, FMP cache & position state persistence
│   └── notifications/           # Fail-safe HTML Email & Telegram notifiers
├── tests/                       # Comprehensive unit & resilience test suite (pytest)
├── docs/                        # Deployment & security runbooks
├── Dockerfile                   # Hardened non-root container build
└── docker-compose.yml           # Read-only container deployment template
```

---

## Quick Start

### 1. Environment Setup
```zsh
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[dev]"

cp .env.example .env
cp config/strategy.example.json config/strategy.local.json
```
Populate `.env` with your API keys (kept outside Git; `ALPACA_PAPER=True` by default).

### 2. Verify Tests
```zsh
.venv/bin/pytest
```

### 3. Common CLI Modes
```zsh
# Dry-run single cycle (no orders submitted)
.venv/bin/python main.py --dry-run --sync-account --ignore-market-hours

# Test HTML email notification delivery
.venv/bin/python main.py --test-email

# Continuous market-hours session loop (5-minute polling)
.venv/bin/python -u main.py --loop --interval-seconds 300 --sync-account

# Historical strategy backtest & long-horizon shock-anomaly backtest
.venv/bin/python main.py --backtest --backtest-period 3y --initial-capital 1000
.venv/bin/python main.py --backtest-anomalies --anomaly-period 10y

# Walk-forward self-calibration preview
.venv/bin/python main.py --calibrate --backtest-period 3y
```

---

## Security & IP Hygiene
- **Zero hardcoded secrets:** Credentials load strictly from `.env` (gitignored).
- **Private strategy isolation:** Live calibrated parameters, ticker selections, historical databases (`data/*.db`, `data/candles/`), and private research outputs are excluded via `.gitignore`.
- **Container hardening:** See [docs/CLOUD_DEPLOYMENT_AND_SECURITY.md](docs/CLOUD_DEPLOYMENT_AND_SECURITY.md) for non-root Docker execution, read-only filesystems, and Gmail App Password setup.

> **Disclaimer:** This software is an engineering and research framework for algorithmic risk management and paper-trading validation. It is not financial, investment, or tax advice.

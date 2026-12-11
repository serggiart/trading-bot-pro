# Trading Bot Pro

Local-first algorithmic trading framework in Python built around a strict separation between **probabilistic analysis** and **deterministic risk control**.

## Core Architecture

Every trade candidate passes through a 5-stage sequential decision funnel (a rejection at any stage aborts execution):

1. **Universe (`src/universe/`):** Asset selection based on liquidity, financial health, and trend filters.
2. **AI Analyst (`src/analyst/`):** Multi-source news evaluation with typed structured outputs (`Pydantic`).
3. **Risk Guardian (`src/guardian/`):** Pure deterministic mathematical rules with absolute veto power (volatility, correlation, economic calendar, and daily circuit breaker).
4. **Capital Allocation (`src/guardian/sizing.py`):** Volatility-based position sizing and exposure caps.
5. **Execution & Exits (`src/execution/`):** `Limit`-only order routing, dynamic stop management, time-window exits, and notifications.

## Tech Stack

- **Runtime:** Python `>= 3.11` (`.venv`), `America/New_York` market timezone.
- **Broker & Market Data:** Alpaca Markets (`alpaca-py`, Paper/Live), `yfinance`, FMP, Finnhub, and public feeds.
- **AI & Validation:** `google-genai` + `Pydantic`.
- **Storage & Deployment:** `SQLite`, `Parquet` (`pyarrow`), and `Docker`.

## Quick Start

```zsh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

cp .env.example .env
cp config/strategy.example.json config/strategy.local.json
```

### Testing & Execution
```zsh
# Run test suite
.venv/bin/pytest

# Run a single dry-run cycle without submitting orders
.venv/bin/python main.py --dry-run --sync-account --ignore-market-hours

# Run continuously during market hours
.venv/bin/python -u main.py --loop --interval-seconds 300 --sync-account
```

## Security
- Credentials (`.env`), runtime databases (`data/`), private configuration (`config/strategy.local.json`), and internal documentation (`docs/`) are excluded from version control.

> **Disclaimer:** Engineering and algorithmic research framework; not financial, investment, or tax advice.

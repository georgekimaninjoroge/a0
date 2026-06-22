<div align="center">

# NM-ST3

`structure-detection execution engine — CFD instruments`

![python](https://img.shields.io/badge/python-3.12-1a1814?style=flat-square)
![license](https://img.shields.io/badge/license-proprietary-1a1814?style=flat-square)
![status](https://img.shields.io/badge/status-live-1a1814?style=flat-square)

</div>

---

## Overview

NM-ST3 is a rules-based execution system for CFD instruments. Entries are gated entirely by confirmed structural shifts intersected with zone confluence. No discretionary input, no indicator-stacking, no manual override at signal level.

System operates on 15-minute resolution across any CFD pair, with primary focus on `XAUUSD` and `XAGUSD`.

---

## Architecture

```
zone_engine.py        Liquidity-zone detection
structure_engine.py   Structural-shift detection
session_filter.py     Session-window gating
news_filter.py        Economic-calendar blackout (Finnhub)
execution_engine.py   Position sizing, SL/TP, exposure caps
Run.py                 Orchestration loop (live + backtest)
```

Entry condition: `zone_match AND structure_confirm AND session_valid AND NOT news_blackout`. Single failed condition voids the signal — no partial-confidence entries.

---

## Backtest Results

| Metric | Value |
|---|---|
| Sample period | ~1.5 years |
| Sample size | ~50,000 bars (15m) |
| Annualized return | 6–7% |
| Win rate | 50–70% |
| Risk per position | 1% equity |
| Min. reward:risk | 1:2 |
| Entry trigger | Confirmed structural shift |
| Entry selectivity | ~0.05% of bars qualify |

Source: CSV trade log. Figures revise per model version (current: v3).

---

## Setup

```bash
git clone https://github.com/georgekimaninjoroge/NM-Capital.git
cd NM-Capital
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
setx FINNHUB_API_KEY "your_key_here"
```

Backtest:
```bash
python backtest.py
```

MT5-integrated backtest:
```bash
python backtest_mt5.py
```

---

## Dependencies

| Module | Purpose |
|---|---|
| `numpy` | Numerical computation |
| `pandas` | Time-series / OHLCV handling |
| `MetaTrader5` | Broker terminal integration |
| `tvDatafeed` | Chart data feed |
| `requests` | HTTP (news-calendar fetch) |
| `pytz` | Timezone handling |

`tvDatafeed` installs from source, not PyPI:
```bash
pip install git+https://github.com/StreamAlpha/tvdatafeed.git
```
Rest via `pip install -r requirements.txt`.

---

## Module Reference

| File | Function |
|---|---|
| `Run.py` | Live/backtest orchestrator |
| `zone_engine.py` | Liquidity-zone identification |
| `structure_engine.py` | Structural-shift detection |
| `session_filter.py` | Session-window gating |
| `news_filter.py` | High-impact news blackout |
| `execution_engine.py` | Sizing, SL/TP, risk enforcement |
| `backtest.py` / `backtest_mt5.py` | Backtest runners |
| `debug.py` | Diagnostics |

---

## Requirements

- Python 3.12+
- MetaTrader5 (live / MT5 backtest)
- Finnhub API key (free tier)

---

## License

Proprietary. Source provided for evaluation purposes only. No license granted to use, copy, modify, or redistribute.

"""
run_live.py — NM Capital live trading system
Wires: StructureEngine + ZoneEngine + SessionFilter + ExecutionEngine

Two modes:
  python run_live.py          → live mode (MT5 execution)
  python run_live.py --dry    → dry run (signals only, no orders)
"""

import sys
import time
import time as _time
import logging
from datetime import datetime, time as dtime

import pandas as pd
from tvDatafeed import TvDatafeed, Interval

from structure_engine import StructureEngine, Trend
from zone_engine      import ZoneEngine, ZoneType
from session_filter   import SessionFilter, SessionConfig
from news_filter      import NewsFilter, NewsFilterConfig
from execution_engine import (ExecutionEngine, ExecutionConfig,
                               SymbolConfig, RiskConfig, MT5Bridge)

sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("NXCPTL")

# ── Mode ──────────────────────────────────────────────────────────────
DRY_RUN = "--dry" in sys.argv
if DRY_RUN:
    log.info("=== DRY RUN MODE — no orders will be placed ===")
else:
    log.info("=== LIVE MODE — orders will be sent to MT5 ===")

# ── Config ────────────────────────────────────────────────────────────
SYMBOLS = [
    {"name": "EURAUD", "symbol": "EURAUD", "exchange": "FX_IDC",
     "mt5_symbol": "EURAUD", "magic": 20250001},
    {"name": "XAUUSD", "symbol": "XAUUSD", "exchange": "OANDA",
     "mt5_symbol": "XAUUSD", "magic": 20250002},
]

RISK = RiskConfig(
    account_balance    = 5000.0,   # overridden live from MT5
    risk_per_trade_pct = 1.0,      # % per trade
    max_heat_pct       = 3.0,      # max total risk across all trades
    atr_sl_buffer      = 0.5,      # ATR buffer beyond zone edge for SL
    tp1_r              = 1.0,      # close 50% at 1R
    tp2_r              = 3.0,      # close 50% at 3R
    tp1_pct            = 0.5,
)

SESSION = SessionConfig(
    start    = dtime(8, 30),
    end      = dtime(17, 30),
    timezone = "Africa/Nairobi",
)

POLL_SECONDS    = 60      # scan every 60s
BARS            = 5000    # history bars per fetch
WARMUP          = 200     # min bars before engine fires

# ── Data fetcher (TradingView) ────────────────────────────────────────
tv = TvDatafeed()

def fetch_tv(symbol: str, exchange: str):
    """Pull OHLC from TradingView — used for signal detection."""
    try:
        m15 = tv.get_hist(symbol, exchange, interval=Interval.in_15_minute, n_bars=BARS)
        h1  = tv.get_hist(symbol, exchange, interval=Interval.in_1_hour,    n_bars=BARS)
        h4  = tv.get_hist(symbol, exchange, interval=Interval.in_4_hour,    n_bars=BARS)
        if m15 is None or h1 is None or h4 is None:
            log.warning(f"No data for {symbol}:{exchange}")
            return None, None, None
        for df in [m15, h1, h4]:
            df.drop(columns=[c for c in df.columns
                             if c not in ('open','high','low','close','volume')],
                    inplace=True, errors='ignore')
        # Align H1/H4 to M15 start — prevent deep history bias
        m15_start = m15.index[0]
        h1 = h1[h1.index >= m15_start]
        h4 = h4[h4.index >= m15_start]
        return m15, h1, h4
    except Exception as e:
        log.error(f"Fetch error {symbol}: {e}")
        return None, None, None

# ── Signal detector ───────────────────────────────────────────────────
def detect_signal(name: str, m15, h1, h4) -> dict | None:
    """
    Runs StructureEngine + ZoneEngine on latest data.
    Returns signal dict if entry-ready, else None.
    """
    if len(m15) < WARMUP or len(h1) < 50 or len(h4) < 20:
        log.warning(f"{name}: not enough bars")
        return None

    # Structure
    se = StructureEngine()
    se.init(h4, h1, m15)
    state = se.update(h4, h1, m15)

    if not state.tradeable:
        log.info(f"{name}: not tradeable | trend={state.trend.name} "
                 f"regime={state.regime.name} score={state.score}")
        return None

    # Zones
    ze = ZoneEngine()
    ze.run(m15, session_filter=sf)
    ready    = ze.get_entry_ready()
    watching = ze.get_watching()
    log.info(f"{name}: {ze.summary()}")

    # Filter to trend direction
    if state.trend == Trend.BULL:
        zones = [z for z in ready if z.zone_type == ZoneType.DEMAND]
        direction = "BUY"
    else:
        zones = [z for z in ready if z.zone_type == ZoneType.SUPPLY]
        direction = "SELL"

    if not zones:
        log.info(f"{name}: tradeable ({state.trend.name}) but no entry-ready zones")
        return None

    # Filter out SL'd zones
    bad = invalidated_zones.get(name, set())
    zones = [z for z in zones
             if (round(z.low,5), round(z.high,5)) not in bad]
    if not zones:
        log.info(f"{name}: all entry-ready zones previously invalidated")
        return None

    # Most recent zone
    zone = sorted(zones, key=lambda z: z.created_index)[-1]

    signal = {
        "name":       name,
        "direction":  direction,
        "trend":      state.trend.name,
        "score":      state.score,
        "regime":     state.regime.name,
        "zone_low":   zone.low,
        "zone_high":  zone.high,
        "entry_price":zone.entry_price,
        "entry_time": zone.entry_time,
        "retests":    zone.retest_count,
        "x_level":    zone.x_level,
        "zone":       zone,
        "atr":        float((m15['high'] - m15['low']).ewm(
                          alpha=1/14, adjust=False).mean().iloc[-1]),
    }

    log.info(
        f"\n{'='*60}\n"
        f"  SIGNAL: {name} | {direction}\n"
        f"  Trend:  {state.trend.name} | Score: {state.score} | Regime: {state.regime.name}\n"
        f"  Zone:   {zone.low:.5f} - {zone.high:.5f}\n"
        f"  Entry:  {zone.entry_price:.5f} @ {zone.entry_time}\n"
        f"  X:      {zone.x_level:.5f} | Retests: {zone.retest_count}\n"
        f"  BOS:    {state.bos_level:.5f} | CHoCH: {state.choch_level:.5f}\n"
        f"{'='*60}"
    )
    return signal

# ── Session check ─────────────────────────────────────────────────────
sf = SessionFilter(SESSION)
nf = NewsFilter(NewsFilterConfig(api_key="d8103j1r01qler4gf3lgd8103j1r01qler4gf3m0"))

def in_session() -> bool:
    now = pd.Timestamp.now(tz="UTC")
    return sf.is_trade_time(now)

# ── Dry run handler ───────────────────────────────────────────────────
def handle_dry(signal: dict):
    log.info(
        f"[DRY RUN] Would place {signal['direction']} on {signal['name']} | "
        f"zone={signal['zone_low']:.5f}-{signal['zone_high']:.5f} | "
        f"score={signal['score']}"
    )

# ── Live execution ────────────────────────────────────────────────────
exec_cfg = ExecutionConfig(
    symbols=[
        SymbolConfig(symbol=s["mt5_symbol"], magic=s["magic"])
        for s in SYMBOLS
    ],
    risk    = RISK,
    session = SESSION,
    poll_seconds       = POLL_SECONDS,
    max_trades_per_day = 1,
)

bridge = MT5Bridge()
trades_today:      dict[str, int]             = {}
invalidated_zones: dict[str, set]             = {}  # per symbol — zones that got SL'd

def handle_live(signal: dict, sym_cfg: dict):
    """Send order to MT5."""
    from execution_engine import OrderManager, PositionSizer
    sizer  = PositionSizer(RISK)
    orders = OrderManager(bridge, sizer, RISK)

    balance = bridge.get_balance()
    heat    = bridge.get_total_risk_pct(balance)

    if heat >= RISK.max_heat_pct:
        log.warning(f"Heat cap: {heat:.2f}% — skipping {signal['name']}")
        return

    if trades_today.get(signal['name'], 0) >= 1:
        log.info(f"{signal['name']}: max 1 trade per day reached")
        return

    ok = orders.enter_trade(
        symbol  = sym_cfg["mt5_symbol"],
        zone    = signal["zone"],
        atr     = signal["atr"],
        balance = balance,
        magic   = sym_cfg["magic"],
    )
    if ok:
        trades_today[signal['name']] = trades_today.get(signal['name'], 0) + 1
        # Note: SL tracking happens via MT5 position monitor (future enhancement)
        # For now, manually call: invalidated_zones.setdefault(signal['name'], set())
        #                         .add((round(signal['zone_low'],5), round(signal['zone_high'],5)))

# ── Main loop ─────────────────────────────────────────────────────────
def main():
    log.info("NM Capital — system starting")

    if not DRY_RUN:
        if not bridge.connect():
            log.error("MT5 not connected — open terminal and log in first")
            sys.exit(1)
        live_bal = bridge.get_balance()
        if live_bal > 0:
            RISK.account_balance = live_bal
            log.info(f"Live balance: ${live_bal:,.2f}")

    try:
        while True:
            _scan_start = _time.time()
            log.info(f"\n── Scan @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ──")

            if not in_session():
                log.info("Outside session (08:30-17:30 EAT) — waiting...")
                time.sleep(POLL_SECONDS)
                continue

            for sym in SYMBOLS:
                today = __import__('datetime').date.today()
                if nf.is_news_day(today, sym['name']):
                    log.info(f"{sym['name']}: news blackout today — skipping")
                    continue
                log.info(f"Fetching {sym['name']}...")
                m15, h1, h4 = fetch_tv(sym['symbol'], sym['exchange'])
                if m15 is None:
                    continue

                signal = detect_signal(sym['name'], m15, h1, h4)
                if signal is None:
                    continue

                if DRY_RUN:
                    handle_dry(signal)
                else:
                    handle_live(signal, sym)

            _scan_elapsed = _time.time() - _scan_start
            log.info(f"Scan took {_scan_elapsed:.1f}s | Sleeping {POLL_SECONDS}s...")
            time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        log.info("Stopped by user (Ctrl+C)")
    finally:
        if not DRY_RUN:
            bridge.disconnect()

if __name__ == "__main__":
    main()
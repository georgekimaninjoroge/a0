"""
Run.py — αθ live execution
Modes:
  python Run.py        → live (MT5 orders)
  python Run.py --dry  → dry run (signals only)
"""

import sys
import time as _time
import logging
from datetime import datetime, timedelta, time as dtime, date

import logging
import pandas as pd
from tvDatafeed import TvDatafeed, Interval
logging.getLogger("tvDatafeed").setLevel(logging.ERROR)

from structure_engine import StructureEngine, Trend
from zone_engine      import ZoneEngine, ZoneType, ZoneStatus
from session_filter   import SessionFilter, SessionConfig
from news_filter      import NewsFilter
from execution_engine import (MT5Bridge, OrderManager, PositionSizer,
                               RiskConfig, SymbolConfig)

sys.stdout.reconfigure(encoding='utf-8', errors='ignore')
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("")

# ── Mode ──────────────────────────────────────────────────────────────
DRY_RUN        = "--dry"    in sys.argv
NEWS_OFF       = "--nonews" in sys.argv
MAX_TRADES_DAY = 1   # max trades per symbol per day
log.info(f"=== {'DRY RUN' if DRY_RUN else 'LIVE'} MODE ===")

# ── Symbols ───────────────────────────────────────────────────────────
SYMBOLS = [
    {"name": "XAUUSD", "symbol": "XAUUSD", "exchange": "OANDA",  "magic": 20250001},
    {"name": "EURUSD", "symbol": "EURUSD", "exchange": "FX_IDC", "magic": 20250002},
    {"name": "USDJPY", "symbol": "USDJPY", "exchange": "FX_IDC", "magic": 20250003},
    {"name": "USDCHF", "symbol": "USDCHF", "exchange": "FX_IDC", "magic": 20250004},
]

# ── Risk ──────────────────────────────────────────────────────────────
RISK = RiskConfig(
    risk_per_trade_pct = 1.0,
    max_heat_pct       = 3.0,
    atr_sl_buffer      = 0.5,
    tp1_r              = 1.0,
    tp2_r              = 2.0,
    tp1_pct            = 0.5,
)

# ── Session ───────────────────────────────────────────────────────────
SESSION = SessionConfig(
    start    = dtime(8, 30),
    end      = dtime(17, 30),
    timezone = "Africa/Nairobi",
)

POLL_SECONDS = 300
BARS         = 500
WARMUP       = 200

# ── Init ──────────────────────────────────────────────────────────────
tv     = TvDatafeed()
sf     = SessionFilter(SESSION)
nf     = NewsFilter()
se     = StructureEngine()
bridge = MT5Bridge()
sizer  = PositionSizer(RISK)
orders = OrderManager(bridge, sizer, RISK)

# State
trades_today:       dict[str, int] = {}
invalidated_zones:  dict[str, set] = {}
_last_date:         date           = date.today()
_news_fetched_date: date | None    = None   # track last news fetch


# ── Data fetch ────────────────────────────────────────────────────────
def fetch(symbol: str, exchange: str):
    try:
        m15 = tv.get_hist(symbol, exchange, interval=Interval.in_15_minute, n_bars=BARS)
        h1  = tv.get_hist(symbol, exchange, interval=Interval.in_1_hour,    n_bars=BARS)
        if m15 is None or h1 is None:
            log.warning(f"{symbol}: no data")
            return None, None
        for df in [m15, h1]:
            df.drop(columns=[c for c in df.columns
                              if c not in ('open','high','low','close')],
                    inplace=True, errors='ignore')
        h1 = h1[h1.index >= m15.index[0]]
        return m15, h1
    except Exception as e:
        log.error(f"{symbol} fetch error: {e}")
        return None, None


# ── Daily reset ───────────────────────────────────────────────────────
def reset_daily():
    global trades_today, _last_date
    today = date.today()
    if today != _last_date:
        trades_today = {}
        _last_date   = today
        log.info("Daily reset — trade counts cleared")


# ── News refresh — once per day ───────────────────────────────────────
def maybe_refresh_news():
    global _news_fetched_date
    today = date.today()
    if _news_fetched_date == today:
        return
    try:
        nf.refresh()
        _news_fetched_date = today
        log.info("News refreshed for today")
    except Exception as e:
        log.warning(f"News refresh failed ({e}) — using cached/empty events")


# ── Signal detection ──────────────────────────────────────────────────
def detect(name: str, m15, h1) -> dict | None:
    if len(m15) < WARMUP or len(h1) < 50:
        return None

    state = se.update(None, h1, m15)
    if not state.tradeable:
        log.info(f"{name}: {state}")
        return None

    ze = ZoneEngine(impulse_mult=1.0, lookback_bars=3)
    ze.run(m15, session_filter=sf)
    ready = ze.get_entry_ready()

    if state.trend == Trend.BULL:
        zones     = [z for z in ready if z.zone_type == ZoneType.DEMAND]
        direction = "BUY"
    else:
        zones     = [z for z in ready if z.zone_type == ZoneType.SUPPLY]
        direction = "SELL"

    bad   = invalidated_zones.get(name, set())
    zones = [z for z in zones if (round(z.low,5), round(z.high,5)) not in bad]

    if not zones:
        log.info(f"{name}: {state.trend.name} — no valid entry-ready zones")
        return None

    zone = min(zones, key=lambda z: z.high - z.low)
    atr  = float((m15['high'] - m15['low']).ewm(alpha=1/14, adjust=False).mean().iloc[-1])

    log.info(f"\n{'='*55}\n"
             f"  SIGNAL  {name} | {direction} | {state.trend.name}\n"
             f"  Zone    {zone.low:.5f} – {zone.high:.5f}\n"
             f"  Entry   {zone.entry_price:.5f} @ {zone.entry_time}\n"
             f"{'='*55}")

    return {"name": name, "direction": direction, "zone": zone, "atr": atr}


# ── Execution ─────────────────────────────────────────────────────────
def execute(signal: dict, magic: int):
    name = signal["name"]

    if trades_today.get(name, 0) >= MAX_TRADES_DAY:
        log.info(f"{name}: daily limit reached")
        return

    heat = bridge.get_total_risk_pct(bridge.get_balance())
    if heat >= RISK.max_heat_pct:
        log.warning(f"Heat cap {heat:.1f}% — skipping {name}")
        return

    balance = bridge.get_balance()
    ok = orders.enter_trade(symbol=name, zone=signal["zone"],
                            atr=signal["atr"], balance=balance, magic=magic)
    if ok:
        trades_today[name] = trades_today.get(name, 0) + 1


# ── M15 close timer ──────────────────────────────────────────────────
def next_m15_close(now: datetime) -> datetime:
    next_min = (now.minute // 15 + 1) * 15
    delta    = timedelta(minutes=next_min - now.minute, seconds=-now.second, microseconds=-now.microsecond)
    return now + delta

# ── Main loop ─────────────────────────────────────────────────────────
def main():
    log.info("αθ starting...")

    if not DRY_RUN:
        if not bridge.connect():
            log.error("MT5 not connected")
            sys.exit(1)
        bal = bridge.get_balance()
        log.info(f"Balance: ${bal:,.2f}")

    try:
        while True:
            now = datetime.now()
            log.info(f"\n── Scan {now.strftime('%Y-%m-%d %H:%M:%S')} ──")
            reset_daily()

            # Session gate
            if not sf.is_trade_time(pd.Timestamp.now(tz="UTC")):
                nxt  = next_m15_close(datetime.now())
                secs = int((nxt - datetime.now()).total_seconds())
                m, s = divmod(secs, 60)
                log.info(f"Outside session | Next M15: {nxt.strftime('%H:%M:%S')} ({m}m {s}s)")
                _time.sleep(POLL_SECONDS)
                continue

            # News — once per day
            maybe_refresh_news()

            for sym in SYMBOLS:
                name = sym["name"]

                # News gate
                if not NEWS_OFF:
                    try:
                        if nf.is_news_day(date.today(), name):
                            log.info(f"{name}: news blackout")
                            continue
                    except Exception:
                        pass
                else:
                    log.debug(f"{name}: news filter OFF")

                # BE check + open position guard
                if not DRY_RUN:
                    orders.move_sl_to_breakeven(name, sym["magic"])
                    if bridge.get_open_trades(sym["magic"]):
                        log.info(f"{name}: position open — managing")
                        continue

                log.info(f"Scanning {name}...")
                m15, h1 = fetch(sym["symbol"], sym["exchange"])
                if m15 is None:
                    continue

                signal = detect(name, m15, h1)
                if signal is None:
                    continue

                if DRY_RUN:
                    log.info(f"[DRY] {name} {signal['direction']} "
                             f"zone={signal['zone'].low:.5f}-{signal['zone'].high:.5f}")
                else:
                    execute(signal, sym["magic"])

            nxt   = next_m15_close(datetime.now())
            secs  = int((nxt - datetime.now()).total_seconds())
            m, s  = divmod(secs, 60)
            log.info(f"Sleeping {POLL_SECONDS}s | Next M15 close: {nxt.strftime('%H:%M:%S')} ({m}m {s}s)")
            _time.sleep(POLL_SECONDS)

    except KeyboardInterrupt:
        log.info("Stopped")
    finally:
        if not DRY_RUN:
            bridge.disconnect()


if __name__ == "__main__":
    main()

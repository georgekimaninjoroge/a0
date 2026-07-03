"""
backtest_dsk.py — NM-ST3 backtest using Dukascopy historical data
Same strategy logic as backtest_mt5.py — only the data source changed.
No MT5 terminal needed. Goes back to 2014+ (vs MT5's ~1.5yr cap).
"""

import sys
import pandas as pd
import numpy as np
from datetime import datetime, time as dtime, date, timedelta
import dukascopy_python
from dukascopy_python.instruments import (
    INSTRUMENT_FX_METALS_XAU_USD,
    INSTRUMENT_FX_MAJORS_USD_CAD
)
import time as _time

from structure_engine import StructureEngine, Trend
from zone_engine      import ZoneEngine, ZoneType
from session_filter   import SessionFilter, SessionConfig
from news_filter      import NewsFilter, NewsFilterConfig

sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

# ── CLI arg — run single symbol: python backtest_dsk.py XAUUSD ──────
RUN_SYMBOL = sys.argv[1].upper() if len(sys.argv) > 1 else None
if RUN_SYMBOL:
    print(f"Running single symbol: {RUN_SYMBOL}")

# ── Config ────────────────────────────────────────────────────────────
SYMBOLS = [
    {"name": "XAUUSD", "dsk": INSTRUMENT_FX_METALS_XAU_USD},
    {"name": "USDCAD", "dsk": INSTRUMENT_FX_MAJORS_USD_CAD}

]

# Confirmed real history depth via test_dukascopy.py:
#   XAUUSD -> 2010, EURGBP -> 2014, USDJPY -> 2012
# Use 2014 as common start so all 3 symbols cover the same window.
HISTORY_START   = datetime(2025, 7, 3)  
HISTORY_END     = datetime.now()
WARMUP          = 300
STEP            = 1
BE_TRIGGER_R    = 1.5   # widened from 1.3 — 1.3 armed BE too early, NY pullback hunted stops
# Symbol-specific BE triggers (EURGBP has NY-session pullback mechanic 1pm-6:30pm EAT)
BE_TRIGGERS = {
    "EURGBP": 1.5,
    "default": 1.5,
}
TP2_R           = 2.0   # full position exits here
RISK_PCT        = 2.0
START_BALANCE   = 10000.0
MAX_TRADES_DAY  = 1     # reduced from 2 — zone invalidation post-TP2 makes 2nd entry noise
MIN_SCORE       = 4   # raised from 3 — score 3 trades were net negative

SESSION = SessionConfig(
    start    = dtime(8, 30),
    end      = dtime(17, 30),
    timezone = "Africa/Nairobi",
)

sf = SessionFilter(SESSION)
nf = NewsFilter()   # reads FINNHUB_API_KEY from env; falls back to static if unset

# ── Dukascopy data fetcher ───────────────────────────────────────────
def fetch_dsk(instrument, interval, start: datetime, end: datetime) -> pd.DataFrame | None:
    """Pulls OHLC from Dukascopy free historical feed."""
    try:
        df = dukascopy_python.fetch(
            instrument,
            interval,
            dukascopy_python.OFFER_SIDE_BID,
            start, end,
        )
        if df is None or len(df) == 0:
            return None
        df = df.rename(columns={
            "open": "open", "high": "high", "low": "low",
            "close": "close", "volume": "volume",
        })
        df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
        df.index = pd.to_datetime(df.index).tz_localize(None) if df.index.tz is not None else df.index
        return df
    except Exception as e:
        print(f"fetch error: {e}")
        return None

def fetch_all(instrument):
    print(f"  Fetching M15...", end=" ")
    m15 = fetch_dsk(instrument, dukascopy_python.INTERVAL_MIN_15, HISTORY_START, HISTORY_END)
    print(f"{len(m15) if m15 is not None else 0} bars")

    print(f"  Fetching H1... ", end=" ")
    h1  = fetch_dsk(instrument, dukascopy_python.INTERVAL_HOUR_1, HISTORY_START, HISTORY_END)
    print(f"{len(h1)  if h1  is not None else 0} bars")

    print(f"  Fetching H4... ", end=" ")
    h4  = fetch_dsk(instrument, dukascopy_python.INTERVAL_HOUR_4, HISTORY_START, HISTORY_END)
    print(f"{len(h4)  if h4  is not None else 0} bars")


    # Align H1 and H4 to M15 start date — prevents deep history bias
    if m15 is not None:
        m15_start = m15.index[0]
        if h1  is not None: h1  = h1[h1.index   >= m15_start]
        if h4  is not None: h4  = h4[h4.index   >= m15_start]
        print(f"  Aligned H1={len(h1) if h1 is not None else 0} "
              f"H4={len(h4) if h4 is not None else 0} bars to M15 start ({m15_start})")
    return m15, h1, h4

# ── Trade simulator ───────────────────────────────────────────────────
def simulate_trade(m15, entry_bar, direction, zone_low, zone_high, symbol: str = "default"):
    entry_price = m15['close'].iat[entry_bar]

    # ATR buffer — 30% of ATR below zone low / above zone high
    # prevents wicks stopping out before reversal
    atr_val = float((m15['high'] - m15['low']).ewm(alpha=1/14, adjust=False).mean().iat[entry_bar])
    atr_buf = atr_val * 0.3

    be_r = BE_TRIGGERS.get(symbol, BE_TRIGGERS["default"])

    if direction == "BUY":
        sl         = zone_low  - atr_buf
        r          = entry_price - sl
        be_trigger = entry_price + r * be_r
        tp2        = entry_price + r * TP2_R
    else:
        sl         = zone_high + atr_buf
        r          = sl - entry_price
        be_trigger = entry_price - r * be_r
        tp2        = entry_price - r * TP2_R

    if r <= 0:
        return None

    be_armed   = False   # SL has moved to breakeven
    result     = "OPEN"
    exit_price = None
    exit_bar   = None
    be_sl      = None

    for i in range(entry_bar + 1, len(m15)):
        hi = m15['high'].iat[i]
        lo = m15['low'].iat[i]
        current_sl = be_sl if be_sl is not None else sl

        if direction == "BUY":
            if lo <= current_sl:
                result     = "BE" if be_armed else "SL"
                exit_price = current_sl
                exit_bar   = i
                break
            if not be_armed and hi >= be_trigger:
                be_armed = True
                be_sl    = entry_price
            if hi >= tp2:
                result     = "TP2"
                exit_price = tp2
                exit_bar   = i
                break
        else:
            if hi >= current_sl:
                result     = "BE" if be_armed else "SL"
                exit_price = current_sl
                exit_bar   = i
                break
            if not be_armed and lo <= be_trigger:
                be_armed = True
                be_sl    = entry_price
            if lo <= tp2:
                result     = "TP2"
                exit_price = tp2
                exit_bar   = i
                break

    if result == "OPEN":
        exit_price = m15['close'].iat[-1]
        exit_bar   = len(m15) - 1

    # No partial closes — full position size on every trade.
    # TP2  -> full TP2_R
    # BE   -> ~0R (stopped at entry, may differ slightly from 0 due to spread/slippage modeling — currently exact 0)
    # SL   -> negative, proportional to how far past SL price moved (normally exactly -1.0)
    if result == "TP2":
        pnl_r = TP2_R
    elif result == "BE":
        pnl_r = 0.0
    else:
        if direction == "BUY":
            pnl_r = (exit_price - entry_price) / r
        else:
            pnl_r = (entry_price - exit_price) / r

    return {
        "result":      result,
        "be_armed":    be_armed,
        "entry_price": round(entry_price, 5),
        "exit_price":  round(exit_price,  5),
        "sl":          round(sl,           5),
        "be_trigger":  round(be_trigger,   5),
        "tp2":         round(tp2,          5),
        "r_distance":  round(r,            5),
        "pnl_r":       round(pnl_r,        2),
        "exit_bar":    exit_bar,
    }

# ── Main backtest loop ────────────────────────────────────────────────
def backtest(name: str, m15, h1, h4) -> list[dict]:
    print(f"\n{'='*70}")
    print(f"  BACKTEST: {name}  |  {len(m15)} M15 bars")
    print(f"  Range: {m15.index[0]}  →  {m15.index[-1]}")
    print(f"{'='*70}")

    trades       = []
    balance      = START_BALANCE
    _start_time  = _time.time()
    trades_today = {}
    last_date    = None
    skipped_bars      = set()
    invalidated_zones = set()
    _cached_ready     = []
    _last_zone_scan   = -1   # zones that got SL'd — never re-enter

    # ── TRUE WALK-FORWARD ─────────────────────────────────────────────
    # Init structure engine ONCE on warmup period only
    # Then update bar by bar — no lookahead
    print(f"  Building initial structure (warmup {WARMUP} bars)...")
    se = StructureEngine()
    se.init(
        h4[h4.index <= m15.index[WARMUP]],
        h1[h1.index <= m15.index[WARMUP]],
        m15.iloc[:WARMUP+1]
    )

    prev_h4_bar = m15.index[WARMUP]
    prev_h1_bar = m15.index[WARMUP]

    total_bars = len(range(WARMUP, len(m15) - 1, STEP))
    total_bars  = len(range(WARMUP, len(m15) - 1, STEP))
    _sym_start  = _time.time()
    _bar_count  = 0
    print(f"  Scanning {total_bars:,} bars...")

    for end in range(WARMUP, len(m15) - 1, STEP):
        _bar_count += 1
        if _bar_count % 5000 == 0:
            _elapsed  = _time.time() - _sym_start
            _pct      = _bar_count / total_bars * 100
            _eta      = (_elapsed / _bar_count) * (total_bars - _bar_count)
            print(f"  Progress: {_pct:.0f}% ({_bar_count:,}/{total_bars:,}) | "
                  f"Elapsed: {int(_elapsed//60)}m{int(_elapsed%60)}s | "
                  f"ETA: {int(_eta//60)}m{int(_eta%60)}s | "
                  f"Trades: {len(trades)}",
                  flush=True)
        end_ts   = m15.index[end]
        end_date = end_ts.date() if hasattr(end_ts, 'date') else date.fromisoformat(str(end_ts)[:10])

        # Reset daily count
        if end_date != last_date:
            trades_today = {}
            last_date    = end_date

        # Session gate
        if not sf.is_trade_time(end_ts):
            continue

        # News filter
        if nf.is_news_day(end_date, name):
            continue

        # Skip bars inside active trade
        if end in skipped_bars:
            continue

        # Max trades per day
        if trades_today.get(name, 0) >= MAX_TRADES_DAY:
            continue

        # Incremental structure update — only process new bars
        h1_slice  = h1[h1.index <= end_ts]
        h4_slice  = h4[h4.index <= end_ts]
        m15_slice = m15.iloc[:end+1]

        if len(h1_slice) < 50 or len(h4_slice) < 20:
            continue

        # Update SE incrementally (no full rescan)
        state = se.update(h4_slice, h1_slice, m15_slice)

        if not state.tradeable:
            continue

        # Score gate — require score >= MIN_SCORE
        if state.score < MIN_SCORE:
            continue

        # ATR spike filter — skip entry if current bar range > 2× ATR (spread spike / news candle)
        atr_now = float((m15_slice['high'] - m15_slice['low']).ewm(alpha=1/14, adjust=False).mean().iat[-1])
        bar_range = m15_slice['high'].iat[-1] - m15_slice['low'].iat[-1]
        if bar_range > 2.0 * atr_now:   # tightened from 2.0 — catches news candles at 1.5-1.8× ATR
            continue

        # Zones — rescan every bar (cheap, prevents stale ENTRY_READY miss)
        if end != _last_zone_scan:
            _ze = ZoneEngine(impulse_mult=1.0, consolidation_ratio=1.2, consolidation_bars=3)
            _ze.run(m15_slice, session_filter=sf)
            _cached_ready  = _ze.get_entry_ready()
            _last_zone_scan = end
        ready = _cached_ready

        if state.trend == Trend.BULL:
            zones     = [z for z in ready if z.zone_type == ZoneType.DEMAND]
            direction = "BUY"
        else:
            zones     = [z for z in ready if z.zone_type == ZoneType.SUPPLY]
            direction = "SELL"

        # Zone age filter — discard zones older than 500 M15 bars (~5 trading days)
        # More robust than calendar-week boundary (avoids Monday bias)
        ZONE_MAX_AGE_BARS = 500
        zones = [z for z in zones if (end - z.created_index) <= ZONE_MAX_AGE_BARS]

        if not zones:
            continue

        # Filter out zones that previously got SL'd
        zones = [z for z in zones
                 if (round(z.low,5), round(z.high,5)) not in invalidated_zones]
        if not zones:
            continue

        zone    = min(zones, key=lambda z: z.high - z.low)   # tightest zone = cleanest level
        outcome = simulate_trade(m15, end, direction, zone.low, zone.high, symbol=name)
        if outcome is None:
            continue

        risk_usd = balance * (RISK_PCT / 100)
        pnl_usd  = outcome['pnl_r'] * risk_usd
        balance += pnl_usd

        trade = {
            "symbol":      name,
            "entry_time":  end_ts,
            "exit_time":   m15.index[outcome['exit_bar']] if outcome['exit_bar'] else None,
            "direction":   direction,
            "trend":       state.trend.name,
            "score":       state.score,
            "zone_low":    round(zone.low,  5),
            "zone_high":   round(zone.high, 5),
            "entry_price": outcome['entry_price'],
            "exit_price":  outcome['exit_price'],
            "sl":          outcome['sl'],
            "tp1":         None,   # unused — no partial-close target, kept for CSV column compatibility
            "tp2":         outcome['tp2'],
            "result":      outcome['result'],
            "be_armed":    outcome['be_armed'],
            "pnl_r":       outcome['pnl_r'],
            "pnl_usd":     round(pnl_usd, 2),
            "balance":     round(balance,  2),
        }
        trades.append(trade)
        trades_today[name] = trades_today.get(name, 0) + 1

        # Invalidate zone after SL or TP2 — prevents noise re-entries on same zone
        if outcome['result'] in ('SL', 'TP2'):
            invalidated_zones.add((round(zone.low,5), round(zone.high,5)))

        if outcome['exit_bar']:
            for b in range(end, outcome['exit_bar'] + 1):
                skipped_bars.add(b)

        print(f"  [{name}] {end_ts} | {direction} | {outcome['result']:4s} | "
              f"R={outcome['pnl_r']:+.2f} | bal=${balance:,.2f}")

    return trades

# ── Stats printer ─────────────────────────────────────────────────────
def print_stats(trades: list[dict], name: str):
    if not trades:
        print(f"\n{name}: No trades found")
        return

    df      = pd.DataFrame(trades)
    total   = len(df)
    wins    = (df['pnl_r'] > 0).sum()
    winrate = wins / total * 100
    avg_r   = df['pnl_r'].mean()
    total_r = df['pnl_r'].sum()
    max_dd  = (df['balance'].cummax() - df['balance']).max()
    tp2s    = (df['result'] == 'TP2').sum()
    bes     = (df['result'] == 'BE').sum()
    sls     = (df['result'] == 'SL').sum()
    months  = max(1, (df['entry_time'].iloc[-1] - df['entry_time'].iloc[0]).days / 30)

    print(f"\n{'─'*50}")
    print(f"  {name} — BACKTEST RESULTS")
    print(f"{'─'*50}")
    print(f"  Period    : {df['entry_time'].iloc[0].date()} → {df['entry_time'].iloc[-1].date()}")
    print(f"  Months    : {months:.1f}")
    print(f"  Trades    : {total} ({total/months:.1f}/month)")
    print(f"  Win rate  : {winrate:.1f}%")
    print(f"  Avg R     : {avg_r:+.2f}")
    print(f"  Total R   : {total_r:+.2f}")
    print(f"  TP2 hits  : {tp2s} ({tp2s/total*100:.0f}%)")
    print(f"  BE exits  : {bes}  ({bes/total*100:.0f}%)")
    print(f"  SL hits   : {sls} ({sls/total*100:.0f}%)")
    print(f"  Max DD    : ${max_dd:,.2f}")
    print(f"  Final bal : ${df['balance'].iloc[-1]:,.2f}")
    print(f"  Return    : {(df['balance'].iloc[-1]-START_BALANCE)/START_BALANCE*100:+.1f}%")
    print(f"  Monthly R : {total_r/months:+.2f}R/month")
    print(f"{'─'*50}")

# ── Worker function (runs in separate process) ────────────────────────
def run_symbol(sym_name: str, instrument, result_queue):
    """Runs in a child process — fetches from Dukascopy, backtests, sends results back."""
    m15, h1, h4 = fetch_all(instrument)
    if any(x is None for x in [m15, h1, h4]):
        result_queue.put((sym_name, [], "data error"))
        return
    trades = backtest(sym_name, m15, h1, h4)
    result_queue.put((sym_name, trades, None))

# ── Run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import multiprocessing as mp

    SYMBOLS_TO_RUN = [s for s in SYMBOLS
                      if not RUN_SYMBOL or s['name'] == RUN_SYMBOL]

    _run_start  = _time.time()
    all_trades  = []

    if len(SYMBOLS_TO_RUN) == 1:
        # Single symbol — run directly, no multiprocessing overhead
        sym = SYMBOLS_TO_RUN[0]
        print(f"\nFetching {sym['name']} from Dukascopy...")
        m15, h1, h4 = fetch_all(sym['dsk'])
        trades = backtest(sym['name'], m15, h1, h4)
        all_trades.extend(trades)
        print_stats(trades, sym['name'])

    else:
        # Multiple symbols — run in parallel processes
        print(f"\nRunning {len(SYMBOLS_TO_RUN)} symbols in parallel: "
              f"{[s['name'] for s in SYMBOLS_TO_RUN]}\n")

        result_queue = mp.Queue()
        processes    = []

        for sym in SYMBOLS_TO_RUN:
            p = mp.Process(
                target=run_symbol,
                args=(sym['name'], sym['dsk'], result_queue),
                name=sym['name']
            )
            p.start()
            processes.append(p)

        # Collect results as they finish
        results = {}
        for _ in SYMBOLS_TO_RUN:
            sym_name, trades, err = result_queue.get()
            if err:
                print(f"\n[{sym_name}] ERROR: {err}")
            else:
                print(f"\n[{sym_name}] finished — {len(trades)} trades")
                results[sym_name] = trades
                print_stats(trades, sym_name)

        for p in processes:
            p.join()

        # Merge in SYMBOLS order
        for sym in SYMBOLS_TO_RUN:
            if sym['name'] in results:
                all_trades.extend(results[sym['name']])

    # ── Save combined CSV ─────────────────────────────────────────────
    if all_trades:
        df_out = pd.DataFrame(all_trades)
        df_out.sort_values('entry_time', inplace=True, ignore_index=True)

        # ── Reconstruct shared portfolio balance ──────────────────────
        # Each pair ran with its own $10k — recalculate as if one shared account
        # Risk per trade = 1% of CURRENT shared balance at time of entry
        shared_bal = START_BALANCE
        shared_pnl = []
        shared_bals = []
        for _, row in df_out.iterrows():
            risk_usd = shared_bal * (RISK_PCT / 100)
            pnl_usd  = row['pnl_r'] * risk_usd
            shared_bal += pnl_usd
            shared_pnl.append(round(pnl_usd, 2))
            shared_bals.append(round(shared_bal, 2))

        df_out['portfolio_pnl_usd'] = shared_pnl
        df_out['portfolio_balance'] = shared_bals

        out_path = "trades_dsk.csv"
        df_out.to_csv(out_path, index=False)
        print(f"\nTrade log → {out_path}  ({len(all_trades)} trades across all symbols)")

        # ── Per-symbol summary ────────────────────────────────────────
        total_r  = df_out['pnl_r'].sum()
        winrate  = (df_out['pnl_r'] > 0).mean() * 100
        sls      = (df_out['result'] == 'SL').sum()
        tp2s     = (df_out['result'] == 'TP2').sum()
        bes      = (df_out['result'] == 'BE').sum()
        final_portfolio = df_out['portfolio_balance'].iloc[-1]
        max_dd = (df_out['portfolio_balance'].cummax() - df_out['portfolio_balance']).max()
        months = max(1, (df_out['entry_time'].iloc[-1] - df_out['entry_time'].iloc[0]).days / 30)

        print(f"\n{'='*50}")
        print(f"  PORTFOLIO RESULTS — SHARED $10k ACCOUNT")
        print(f"{'='*50}")
        print(f"  Symbols   : {df_out['symbol'].nunique()} "
              f"({', '.join(df_out['symbol'].unique())})")
        print(f"  Period    : {df_out['entry_time'].iloc[0].date()} → "
              f"{df_out['entry_time'].iloc[-1].date()}")
        print(f"  Months    : {months:.1f}")
        print(f"  Trades    : {len(all_trades)} ({len(all_trades)/months:.1f}/month)")
        print(f"  Win rate  : {winrate:.1f}%")
        print(f"  Avg R     : {df_out['pnl_r'].mean():+.2f}")
        print(f"  Total R   : {total_r:+.2f}")
        print(f"  TP2 hits  : {tp2s} ({tp2s/len(all_trades)*100:.0f}%)")
        print(f"  BE exits  : {bes}  ({bes/len(all_trades)*100:.0f}%)")
        print(f"  SL hits   : {sls} ({sls/len(all_trades)*100:.0f}%)")
        print(f"  Max DD    : ${max_dd:,.2f}")
        print(f"  Final bal : ${final_portfolio:,.2f}")
        print(f"  Return    : {(final_portfolio-START_BALANCE)/START_BALANCE*100:+.1f}%")
        print(f"  Monthly   : {(final_portfolio-START_BALANCE)/START_BALANCE*100/months:+.2f}%/month")
        print(f"{'='*50}")
    else:
        print("\nNo trades — check MT5 connection and symbol names")

    _elapsed = _time.time() - _run_start
    print(f"\nTotal runtime: {int(_elapsed//60)}m {int(_elapsed%60)}s")
    print("Done.")

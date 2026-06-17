"""
backtest.py — NM Capital strategy backtest
Uses: StructureEngine + ZoneEngine + SessionFilter
Data: TradingView via tvDatafeed
Output: trades.csv + summary stats

No MT5 needed. No spread simulation.
SL: just below zone low (demand) / just above zone high (supply)
TP1: 1R (50% close), TP2: 3R (50% close), breakeven after TP1
"""

import sys
import pandas as pd
import numpy as np
from datetime import time as dtime
from tvDatafeed import TvDatafeed, Interval

from structure_engine import StructureEngine, Trend
from zone_engine      import ZoneEngine, ZoneType, ZoneStatus
from session_filter   import SessionFilter, SessionConfig
from news_filter      import NewsFilter, NewsFilterConfig

sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

# ── Config ────────────────────────────────────────────────────────────
SYMBOLS = [
    {"name": "EURAUD", "symbol": "EURAUD", "exchange": "FX_IDC"},
    {"name": "XAUUSD", "symbol": "XAUUSD", "exchange": "OANDA"},
]

BARS            = 5000
WARMUP          = 300     # bars before we start backtesting
STEP            = 1       # bar by bar (set to 4 for speed)
TP1_R           = 1.0
TP2_R           = 2.0
TP1_PCT         = 0.5     # 50% closed at TP1
RISK_PCT        = 1.0     # % of balance per trade
START_BALANCE   = 10000.0
MAX_TRADES_DAY  = 1       # per symbol per day

SESSION = SessionConfig(
    start    = dtime(8, 30),
    end      = dtime(17, 30),
    timezone = "Africa/Nairobi",
)

sf = SessionFilter(SESSION)
nf = NewsFilter(NewsFilterConfig(api_key="d8103j1r01qler4gf3lgd8103j1r01qler4gf3m0"))

# ── Fetch ─────────────────────────────────────────────────────────────
tv = TvDatafeed()

def fetch(symbol, exchange):
    try:
        m15 = tv.get_hist(symbol, exchange, interval=Interval.in_15_minute, n_bars=BARS)
        h1  = tv.get_hist(symbol, exchange, interval=Interval.in_1_hour,    n_bars=BARS)
        h4  = tv.get_hist(symbol, exchange, interval=Interval.in_4_hour,    n_bars=BARS)
        if any(x is None for x in [m15, h1, h4]):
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
        print(f"Fetch error {symbol}: {e}")
        return None, None, None

# ── Trade simulator ───────────────────────────────────────────────────
def simulate_trade(m15: pd.DataFrame, entry_bar: int,
                   direction: str, zone_low: float, zone_high: float) -> dict:
    """
    Simulate trade outcome from entry_bar forward.
    SL: just below zone low / just above zone high
    TP1: 1R, TP2: 3R
    Returns outcome dict.
    """
    entry_price = m15['close'].iat[entry_bar]

    if direction == "BUY":
        sl    = zone_low
        r     = entry_price - sl
        tp1   = entry_price + r * TP1_R
        tp2   = entry_price + r * TP2_R
    else:
        sl    = zone_high
        r     = sl - entry_price
        tp1   = entry_price - r * TP1_R
        tp2   = entry_price - r * TP2_R

    if r <= 0:
        return None

    # Walk forward bars to find outcome
    tp1_hit = False
    result  = "OPEN"
    exit_price  = None
    exit_bar    = None
    be_sl       = None   # breakeven SL after TP1

    for i in range(entry_bar + 1, len(m15)):
        hi = m15['high'].iat[i]
        lo = m15['low'].iat[i]

        current_sl = be_sl if be_sl is not None else sl

        if direction == "BUY":
            # Check SL
            if lo <= current_sl:
                if not tp1_hit:
                    result = "SL"
                    exit_price = current_sl
                else:
                    result = "BE"   # stopped at breakeven after TP1
                    exit_price = current_sl
                exit_bar = i
                break
            # Check TP1
            if not tp1_hit and hi >= tp1:
                tp1_hit = True
                be_sl   = entry_price  # move SL to breakeven
            # Check TP2
            if tp1_hit and hi >= tp2:
                result = "TP2"
                exit_price = tp2
                exit_bar = i
                break
        else:  # SELL
            if hi >= current_sl:
                if not tp1_hit:
                    result = "SL"
                    exit_price = current_sl
                else:
                    result = "BE"
                    exit_price = current_sl
                exit_bar = i
                break
            if not tp1_hit and lo <= tp1:
                tp1_hit = True
                be_sl   = entry_price
            if tp1_hit and lo <= tp2:
                result = "TP2"
                exit_price = tp2
                exit_bar = i
                break

    if result == "OPEN":
        # Trade still open at end of data
        exit_price = m15['close'].iat[-1]
        exit_bar   = len(m15) - 1

    # PnL in R multiples
    if direction == "BUY":
        pnl_r = (exit_price - entry_price) / r
    else:
        pnl_r = (entry_price - exit_price) / r

    # Account for partial close at TP1
    if tp1_hit and result == "TP2":
        # TP1 portion: +1R on 50%, TP2 portion: +3R on 50%
        pnl_r = (TP1_R * TP1_PCT) + (TP2_R * (1 - TP1_PCT))
    elif tp1_hit and result == "BE":
        # TP1 hit (+1R on 50%), remainder closed at BE (0R on 50%)
        pnl_r = TP1_R * TP1_PCT

    return {
        "result":      result,
        "tp1_hit":     tp1_hit,
        "entry_price": round(entry_price, 5),
        "exit_price":  round(exit_price,  5),
        "sl":          round(sl,           5),
        "tp1":         round(tp1,          5),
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
    trades_today: dict = {}
    last_date    = None
    skipped_bars: set = set()   # bars already used as entry — skip re-entry

    for end in range(WARMUP, len(m15) - 1, STEP):
        end_ts   = m15.index[end]
        end_date = end_ts.date() if hasattr(end_ts, 'date') else str(end_ts)[:10]

        # Reset daily trade count
        if end_date != last_date:
            trades_today = {}
            last_date    = end_date

        # Session gate
        if not sf.is_trade_time(end_ts):
            continue

        # News filter — skip high-impact event days
        if nf.is_news_day(end_date if isinstance(end_date, __import__('datetime').date) else __import__('datetime').date.fromisoformat(str(end_date)[:10]), sym['name'] if 'sym' in dir() else name):
            continue

        # Skip if this bar is inside a trade we already entered
        if end in skipped_bars:
            continue

        # Align slices
        h1_slice  = h1[h1.index   <= end_ts]
        h4_slice  = h4[h4.index   <= end_ts]
        m15_slice = m15.iloc[:end+1]

        if len(h1_slice) < 50 or len(h4_slice) < 20:
            continue

        # Structure
        se = StructureEngine()
        se.init(h4_slice, h1_slice, m15_slice)
        state = se.update(h4_slice, h1_slice, m15_slice)

        if not state.tradeable:
            continue

        # Zones — session-aware
        ze = ZoneEngine(impulse_mult=1.0, consolidation_ratio=1.2, consolidation_bars=3)
        ze.run(m15_slice, session_filter=sf)
        ready = ze.get_entry_ready()

        if state.trend == Trend.BULL:
            zones     = [z for z in ready if z.zone_type == ZoneType.DEMAND]
            direction = "BUY"
        else:
            zones     = [z for z in ready if z.zone_type == ZoneType.SUPPLY]
            direction = "SELL"

        log_ze = f"{ze.summary()} | direction={direction}"
        if end % 200 == 0:  # print zone status every 200 bars
            print(f"  [{end_ts}] {log_ze}")
        if not zones:
            continue

        # Most recent zone
        zone = sorted(zones, key=lambda z: z.created_index)[-1]

        # Max 1 trade per day per symbol
        if trades_today.get(name, 0) >= MAX_TRADES_DAY:
            continue

        # Simulate trade on full m15 (future bars visible for simulation)
        entry_bar = end
        outcome   = simulate_trade(m15, entry_bar, direction,
                                   zone.low, zone.high)
        if outcome is None:
            continue

        # Risk sizing — % of current balance
        risk_usd = balance * (RISK_PCT / 100)

        # Simple R-based PnL in USD
        pnl_usd  = outcome['pnl_r'] * risk_usd
        balance += pnl_usd

        trade = {
            "symbol":      name,
            "entry_time":  end_ts,
            "exit_time":   m15.index[outcome['exit_bar']] if outcome['exit_bar'] else None,
            "direction":   direction,
            "trend":       state.trend.name,
            "score":       state.score,
            "zone_low":    zone.low,
            "zone_high":   zone.high,
            "entry_price": outcome['entry_price'],
            "exit_price":  outcome['exit_price'],
            "sl":          outcome['sl'],
            "tp1":         outcome['tp1'],
            "tp2":         outcome['tp2'],
            "result":      outcome['result'],
            "tp1_hit":     outcome['tp1_hit'],
            "pnl_r":       outcome['pnl_r'],
            "pnl_usd":     round(pnl_usd, 2),
            "balance":     round(balance, 2),
        }
        trades.append(trade)
        trades_today[name] = trades_today.get(name, 0) + 1

        # Mark bars used in this trade as off-limits
        if outcome['exit_bar']:
            for b in range(entry_bar, outcome['exit_bar'] + 1):
                skipped_bars.add(b)

        print(f"  {end_ts} | {direction} | {outcome['result']:4s} | "
              f"R={outcome['pnl_r']:+.2f} | bal=${balance:,.2f}")

    return trades

# ── Stats ─────────────────────────────────────────────────────────────
def print_stats(trades: list[dict], name: str):
    if not trades:
        print(f"\n{name}: No trades found")
        return

    df = pd.DataFrame(trades)
    total   = len(df)
    wins    = (df['pnl_r'] > 0).sum()
    losses  = (df['pnl_r'] <= 0).sum()
    winrate = wins / total * 100
    avg_r   = df['pnl_r'].mean()
    total_r = df['pnl_r'].sum()
    max_dd  = (df['balance'].cummax() - df['balance']).max()
    tp2s    = (df['result'] == 'TP2').sum()
    bes     = (df['result'] == 'BE').sum()
    sls     = (df['result'] == 'SL').sum()

    print(f"\n{'─'*50}")
    print(f"  {name} — BACKTEST RESULTS")
    print(f"{'─'*50}")
    print(f"  Trades    : {total}")
    print(f"  Win rate  : {winrate:.1f}%")
    print(f"  Avg R     : {avg_r:+.2f}")
    print(f"  Total R   : {total_r:+.2f}")
    print(f"  TP2 hits  : {tp2s} ({tp2s/total*100:.0f}%)")
    print(f"  BE exits  : {bes}  ({bes/total*100:.0f}%)")
    print(f"  SL hits   : {sls} ({sls/total*100:.0f}%)")
    print(f"  Max DD    : ${max_dd:,.2f}")
    print(f"  Final bal : ${df['balance'].iloc[-1]:,.2f}")
    print(f"  Start bal : ${START_BALANCE:,.2f}")
    pnl_pct = (df['balance'].iloc[-1] - START_BALANCE) / START_BALANCE * 100
    print(f"  Return    : {pnl_pct:+.1f}%")
    print(f"{'─'*50}")

# ── Run ───────────────────────────────────────────────────────────────
all_trades = []

for sym in SYMBOLS:
    print(f"\nFetching {sym['name']}...")
    m15, h1, h4 = fetch(sym['symbol'], sym['exchange'])
    if m15 is None:
        print(f"Skipping {sym['name']} — no data")
        continue

    trades = backtest(sym['name'], m15, h1, h4)
    all_trades.extend(trades)
    print_stats(trades, sym['name'])

# ── Export CSV ────────────────────────────────────────────────────────
if all_trades:
    df_out = pd.DataFrame(all_trades)
    out_path = "trades.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nTrade log saved → {out_path}")
    print(f"Total trades across all symbols: {len(all_trades)}")
else:
    print("\nNo trades generated — check zone detection or widen WARMUP/STEP")

print("\nDone.")
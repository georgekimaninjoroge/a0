"""
debug_direction.py — diagnose why XAUUSD only shows SELL signals
Checks structure direction at key points in 2024 bull run
MT5 terminal must be open
"""

import sys
import pandas as pd
from datetime import datetime
import MetaTrader5 as mt5

from structure_engine import StructureEngine, Trend, Regime

sys.stdout.reconfigure(encoding='utf-8', errors='ignore')

# ── Connect ───────────────────────────────────────────────────────────
if not mt5.initialize():
    print(f"MT5 failed: {mt5.last_error()}")
    sys.exit(1)

info = mt5.account_info()
print(f"Connected: {info.name} | {info.company}")

# ── Fetch ─────────────────────────────────────────────────────────────
def fetch(symbol, timeframe, bars):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)
    return df[['open','high','low','close','volume']].astype(float)

print("\nFetching XAUUSD...")
m15 = fetch("XAUUSD", mt5.TIMEFRAME_M15, 50000)
h1  = fetch("XAUUSD", mt5.TIMEFRAME_H1,  50000)
h4  = fetch("XAUUSD", mt5.TIMEFRAME_H4,  24315)

# Align H1/H4 to M15 start — prevent deep history bias
m15_start = m15.index[0]
h1 = h1[h1.index >= m15_start]
h4 = h4[h4.index >= m15_start]
print(f"M15: {len(m15)} bars | {m15.index[0]} → {m15.index[-1]}")
print(f"H1:  {len(h1)}  bars | {h1.index[0]}  → {h1.index[-1]}")
print(f"H4:  {len(h4)}  bars | {h4.index[0]}  → {h4.index[-1]}")

# ── Test 1: Spot-check structure at key 2024 dates ────────────────────
print("\n── TEST 1: Structure at key 2024 dates ──")
print(f"{'Date':<25} {'Price':>8} {'H4':>6} {'H1':>6} {'M15':>6} {'Trend':>6} {'Score':>6} {'Regime':>10}")
print("─" * 80)

key_dates = [
    "2024-04-15",   # gold ~$2350 — mid bull run
    "2024-06-01",   # gold ~$2340
    "2024-07-15",   # gold ~$2420
    "2024-09-01",   # gold ~$2500
    "2024-10-15",   # gold ~$2650
    "2024-11-15",   # gold ~$2570
    "2024-12-15",   # gold ~$2650
    "2025-01-15",   # gold ~$2700
    "2025-03-01",   # gold ~$2850
    "2025-04-01",   # gold ~$3100
    "2025-05-01",   # gold ~$3250
    "2026-01-01",   # gold recent
    "2026-03-01",
]

for ds in key_dates:
    ts = pd.Timestamp(ds)
    if ts > m15.index[-1] or ts < m15.index[0]:
        continue

    h1_sl  = h1[h1.index   <= ts]
    h4_sl  = h4[h4.index   <= ts]
    m15_sl = m15[m15.index  <= ts]

    if len(h1_sl) < 50 or len(h4_sl) < 20 or len(m15_sl) < 100:
        continue

    se = StructureEngine()
    se.init(h4_sl, h1_sl, m15_sl)
    s = se.update(h4_sl, h1_sl, m15_sl)

    price = m15_sl['close'].iloc[-1]
    h4_dir = "BULL" if s.h4_bull else "BEAR" if s.h4_bear else "NONE"
    h1_dir = "BULL" if s.h1_bull else "BEAR" if s.h1_bear else "NONE"
    m15b   = se.m15.confirmed_trend == Trend.BULL
    m15r   = se.m15.confirmed_trend == Trend.BEAR
    m15_dir= "BULL" if m15b else "BEAR" if m15r else "NONE"

    print(f"{ds:<25} {price:>8.2f} {h4_dir:>6} {h1_dir:>6} {m15_dir:>6} "
          f"{s.trend.name:>6} {s.score:>6} {s.regime.name:>10}")

# ── Test 2: Rolling direction scan — every 500 bars ───────────────────
print("\n── TEST 2: Rolling direction (every 500 bars from warmup) ──")
print(f"{'Date':<25} {'Price':>8} {'Trend':>6} {'Score':>6} {'Regime':>10} {'Tradeable':>10}")
print("─" * 70)

bull_count = 0
bear_count = 0
none_count = 0

for end in range(300, len(m15), 500):
    end_ts   = m15.index[end]
    h1_sl    = h1[h1.index   <= end_ts]
    h4_sl    = h4[h4.index   <= end_ts]
    m15_sl   = m15.iloc[:end+1]

    if len(h1_sl) < 50 or len(h4_sl) < 20:
        continue

    se = StructureEngine()
    se.init(h4_sl, h1_sl, m15_sl)
    s  = se.update(h4_sl, h1_sl, m15_sl)

    price = m15_sl['close'].iloc[-1]

    if s.trend == Trend.BULL:   bull_count += 1
    elif s.trend == Trend.BEAR: bear_count += 1
    else:                       none_count += 1

    tradeable_str = "YES" if s.tradeable else "no"
    print(f"{str(end_ts)[:19]:<25} {price:>8.2f} "
          f"{s.trend.name:>6} {s.score:>6} {s.regime.name:>10} {tradeable_str:>10}")

print(f"\nDirection breakdown:")
print(f"  BULL: {bull_count} bars")
print(f"  BEAR: {bear_count} bars")
print(f"  NONE: {none_count} bars")

# ── Test 3: Check if M15 confirmed_trend matches H1 ──────────────────
print("\n── TEST 3: H4/H1/M15 agreement check at Apr 2024 ──")
ts     = pd.Timestamp("2024-07-01")
h1_sl  = h1[h1.index  <= ts]
h4_sl  = h4[h4.index  <= ts]
m15_sl = m15[m15.index <= ts]

se = StructureEngine()
se.init(h4_sl, h1_sl, m15_sl)
s  = se.update(h4_sl, h1_sl, m15_sl)

print(f"  Date: 2024-07-01 | Price: {m15_sl['close'].iloc[-1]:.2f}")
print(f"  H4 confirmed_trend : {se.h4.confirmed_trend.name}")
print(f"  H1 confirmed_trend : {se.h1.confirmed_trend.name}")
print(f"  M15 confirmed_trend: {se.m15.confirmed_trend.name}")
print(f"  H4 last_event      : {se.h4.last_event.name} @ {se.h4.last_event_level:.2f}")
print(f"  H1 last_event      : {se.h1.last_event.name} @ {se.h1.last_event_level:.2f}")
print(f"  M15 last_event     : {se.m15.last_event.name} @ {se.m15.last_event_level:.2f}")
print(f"  Final trend        : {s.trend.name}")
print(f"  Tradeable          : {s.tradeable}")
print(f"  Score              : {s.score}")
print(f"  BOS level          : {s.bos_level:.2f}")

mt5.shutdown()
print("\nDone.")
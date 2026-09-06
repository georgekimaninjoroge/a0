# structure_engine.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from enum import IntEnum


class Trend(IntEnum):
    NONE = 0
    BULL = 1
    BEAR = -1


@dataclass
class MarketState:
    trend:     Trend = Trend.NONE
    tradeable: bool  = False
    h1_bull:   bool  = False
    m15_bull:  bool  = False
    score:     int   = 0
    def __str__(self): return f"[SE] trend={self.trend.name} tradeable={self.tradeable}"


def _supertrend(df, atr_period=10, factor=3.0):
    hi, lo, cl = df['high'].values, df['low'].values, df['close'].values
    n    = len(cl)
    prev = np.empty(n); prev[0] = cl[0]; prev[1:] = cl[:-1]
    tr   = np.maximum.reduce([hi-lo, np.abs(hi-prev), np.abs(lo-prev)])
    # EMA of TR
    alpha = 1 / atr_period
    atr   = np.empty(n); atr[0] = tr[0]
    for i in range(1, n): atr[i] = alpha*tr[i] + (1-alpha)*atr[i-1]
    hl2 = (hi + lo) / 2
    ub_basic = hl2 + factor * atr
    lb_basic = hl2 - factor * atr
    ub = ub_basic.copy(); lb = lb_basic.copy()
    d  = np.ones(n)
    for i in range(1, n):
        ub[i] = ub_basic[i] if ub_basic[i] < ub[i-1] or cl[i-1] > ub[i-1] else ub[i-1]
        lb[i] = lb_basic[i] if lb_basic[i] > lb[i-1] or cl[i-1] < lb[i-1] else lb[i-1]
        d[i]  = 1 if cl[i] > ub[i-1] else -1 if cl[i] < lb[i-1] else d[i-1]
    return int(d[-1])


def _pivot_trend(df, pp=5):
    hi, lo, n = df['high'].values, df['low'].values, len(df)
    if n < pp*2+5: return 0
    ph, pl = [], []
    for i in range(max(pp, n-200), n-pp):
        if hi[i] == max(hi[i-pp:i+pp+1]): ph.append(hi[i])
        if lo[i] == min(lo[i-pp:i+pp+1]): pl.append(lo[i])
    if len(ph) < 2 or len(pl) < 2: return 0
    if ph[-1] > ph[-2] and pl[-1] > pl[-2]: return  1
    if ph[-1] < ph[-2] and pl[-1] < pl[-2]: return -1
    return 0


class StructureEngine:
    def __init__(self, pp=5, atr_period=10, factor=3.0):
        self.pp, self.atr_period, self.factor = pp, atr_period, factor

    def update(self, h4_df, h1_df, m15_df) -> MarketState:
        h1_piv  = _pivot_trend(h1_df,  self.pp)
        m15_piv = _pivot_trend(m15_df, self.pp)
        h1_st   = _supertrend(h1_df,  self.atr_period, self.factor)
        m15_st  = _supertrend(m15_df, self.atr_period, self.factor)

        # Pivot leads — ST only blocks if hard opposing
        h1_bull  = h1_piv  ==  1 and h1_st  != -1
        h1_bear  = h1_piv  == -1 and h1_st  !=  1
        m15_bull = m15_piv ==  1 and m15_st != -1
        m15_bear = m15_piv == -1 and m15_st !=  1

        if h1_bull and m15_bull:   trend = Trend.BULL
        elif h1_bear and m15_bear: trend = Trend.BEAR
        else:                      trend = Trend.NONE

        tradeable = trend != Trend.NONE
        return MarketState(trend=trend, tradeable=tradeable,
                           h1_bull=h1_bull, m15_bull=m15_bull,
                           score=2 if tradeable else 0)

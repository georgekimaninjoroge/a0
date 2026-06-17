"""
structure_engine.py
Port of StructureEngine.mqh -> Python
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import IntEnum

class Trend(IntEnum):
    NONE = 0; BULL = 1; BEAR = -1

class Regime(IntEnum):
    RANGING = 0; TRENDING = 1; VOLATILE = 2

class Structure(IntEnum):
    NONE = 0; CHOCH = 1; BOS = 2

@dataclass
class StructureState:
    trend:           Trend     = Trend.NONE
    regime:          Regime    = Regime.RANGING
    score:           int       = 0
    tradeable:       bool      = False
    h4_bull:         bool      = False
    h1_bull:         bool      = False
    h4_bear:         bool      = False
    h1_bear:         bool      = False
    regime_trending: bool      = False
    delta_positive:  bool      = False
    delta_negative:  bool      = False
    last_event:      Structure = Structure.NONE
    bos_level:       float     = 0.0   # most recent confirmed BOS level
    choch_level:     float     = 0.0   # most recent confirmed CHoCH level
    atr_current:     float     = 0.0
    atr_ma:          float     = 0.0
    cum_delta:       float     = 0.0

    def __str__(self):
        return (f"[SE] trend={self.trend.name} regime={self.regime.name} "
                f"score={self.score} tradeable={self.tradeable} | "
                f"H4={'BULL' if self.h4_bull else 'BEAR' if self.h4_bear else 'NONE'} "
                f"H1={'BULL' if self.h1_bull else 'BEAR' if self.h1_bear else 'NONE'} | "
                f"delta={self.cum_delta:.2f} | "
                f"ATR={self.atr_current:.5f}/{self.atr_ma:.5f} | "
                f"BOS={self.bos_level:.5f} CHoCH={self.choch_level:.5f}")

@dataclass
class TFState:
    swing_high_val:     float     = 0.0
    swing_high_bar:     int       = -1
    swing_high_crossed: bool      = False
    swing_low_val:      float     = float('inf')
    swing_low_bar:      int       = -1
    swing_low_crossed:  bool      = False
    os:                 int       = 0
    pending_flip:       int       = 0
    bos_target:         float     = 0.0
    last_event:         Structure = Structure.NONE
    last_event_level:   float     = 0.0
    confirmed_trend:    Trend     = Trend.NONE
    # Persistent level trackers — update only when new event fires
    last_bos_level:     float     = 0.0
    last_choch_level:   float     = 0.0


class StructureEngine:
    def __init__(self, pivot_len=5, atr_period=14, atr_ma_period=20,
                 delta_lookback=50, score_threshold=3, atr_volatile_mult=2.0,
                 atr_trend_mult=1.2):
        self.pivot_len         = pivot_len
        self.atr_period        = atr_period
        self.atr_ma_period     = atr_ma_period
        self.delta_lookback    = delta_lookback
        self.score_threshold   = score_threshold
        self.atr_volatile_mult = atr_volatile_mult
        self.atr_trend_mult    = atr_trend_mult
        self.h4    = TFState()
        self.h1    = TFState()
        self.m15   = TFState()
        self.state = StructureState()

    # ── Pivot detection ──────────────────────────────────────────────
    def _is_pivot_high(self, hi, i):
        p = self.pivot_len
        if i - p < 0 or i + p >= len(hi): return False
        peak = hi[i]
        return all(hi[i-k] < peak and hi[i+k] < peak for k in range(1, p+1))

    def _is_pivot_low(self, lo, i):
        p = self.pivot_len
        if i - p < 0 or i + p >= len(lo): return False
        trough = lo[i]
        return all(lo[i-k] > trough and lo[i+k] > trough for k in range(1, p+1))

    # ── Process one bar ──────────────────────────────────────────────
    def _process_bar(self, st, hi, lo, cl, i):
        if self._is_pivot_high(hi, i):
            st.swing_high_val = hi[i]; st.swing_high_bar = i; st.swing_high_crossed = False
        if self._is_pivot_low(lo, i):
            st.swing_low_val = lo[i];  st.swing_low_bar  = i; st.swing_low_crossed  = False

        c = cl[i]

        # Initial structure — no os yet
        if st.os == 0 and st.pending_flip == 0:
            if st.swing_high_val > 0 and not st.swing_high_crossed and c > st.swing_high_val:
                st.swing_high_crossed = True; st.os = 1
                st.confirmed_trend = Trend.BULL
                st.last_event = Structure.BOS
                st.last_event_level = st.swing_high_val
                st.last_bos_level   = st.swing_high_val   # update persistent
            elif st.swing_low_val < float('inf') and not st.swing_low_crossed and c < st.swing_low_val:
                st.swing_low_crossed = True; st.os = -1
                st.confirmed_trend = Trend.BEAR
                st.last_event = Structure.BOS
                st.last_event_level = st.swing_low_val
                st.last_bos_level   = st.swing_low_val    # update persistent
            return

        # CHoCH bull
        if (st.os == -1 and st.pending_flip == 0 and
                not st.swing_high_crossed and st.swing_high_val > 0 and c > st.swing_high_val):
            st.swing_high_crossed = True; st.pending_flip = 1
            st.bos_target = st.swing_high_val
            st.last_event = Structure.CHOCH
            st.last_event_level   = st.swing_high_val
            st.last_choch_level   = st.swing_high_val     # update persistent

        # CHoCH bear
        if (st.os == 1 and st.pending_flip == 0 and
                not st.swing_low_crossed and st.swing_low_val < float('inf') and c < st.swing_low_val):
            st.swing_low_crossed = True; st.pending_flip = -1
            st.bos_target = st.swing_low_val
            st.last_event = Structure.CHOCH
            st.last_event_level  = st.swing_low_val
            st.last_choch_level  = st.swing_low_val       # update persistent

        # BOS bull
        if (st.pending_flip == 1 and not st.swing_high_crossed and
                st.swing_high_val > 0 and c > st.swing_high_val):
            st.swing_high_crossed = True; st.os = 1; st.pending_flip = 0
            st.confirmed_trend = Trend.BULL
            st.last_event = Structure.BOS
            st.last_event_level = st.swing_high_val
            st.last_bos_level   = st.swing_high_val       # update persistent

        # BOS bear
        if (st.pending_flip == -1 and not st.swing_low_crossed and
                st.swing_low_val < float('inf') and c < st.swing_low_val):
            st.swing_low_crossed = True; st.os = -1; st.pending_flip = 0
            st.confirmed_trend = Trend.BEAR
            st.last_event = Structure.BOS
            st.last_event_level = st.swing_low_val
            st.last_bos_level   = st.swing_low_val        # update persistent

        # CHoCH invalidation — reset pending only, keep persistent levels
        if st.pending_flip == 1 and st.swing_low_val < float('inf') and c < st.swing_low_val:
            st.pending_flip = 0; st.last_event = Structure.NONE
        if st.pending_flip == -1 and st.swing_high_val > 0 and c > st.swing_high_val:
            st.pending_flip = 0; st.last_event = Structure.NONE

    # ── Scan full history ────────────────────────────────────────────
    def _scan_history(self, st, df):
        hi = df['high'].values; lo = df['low'].values; cl = df['close'].values
        st.__init__()
        p = self.pivot_len
        for i in range(len(df) - p - 2, p, -1):
            self._process_bar(st, hi, lo, cl, i)

    # ── ATR ──────────────────────────────────────────────────────────
    @staticmethod
    def _calc_atr(df, period):
        if isinstance(df.columns, __import__('pandas').MultiIndex):
            df = df.copy(); df.columns = df.columns.get_level_values(0)
        hi = df['high'].astype(float); lo = df['low'].astype(float)
        cl = df['close'].astype(float); prev = cl.shift(1)
        tr = __import__('pandas').concat([hi-lo,(hi-prev).abs(),(lo-prev).abs()],axis=1).max(axis=1)
        return tr.ewm(alpha=1/period, adjust=False).mean()

    # ── Regime ───────────────────────────────────────────────────────
    def _classify_regime(self, h1_df):
        atr     = self._calc_atr(h1_df, self.atr_period)
        atr_cur = atr.iloc[-2]
        atr_ma  = atr.iloc[-self.atr_ma_period-1:-1].mean()
        if atr_cur > atr_ma * self.atr_volatile_mult: return Regime.VOLATILE, atr_cur, atr_ma
        if atr_cur > atr_ma * self.atr_trend_mult:    return Regime.TRENDING,  atr_cur, atr_ma
        return Regime.RANGING, atr_cur, atr_ma

    # ── Cumulative delta ─────────────────────────────────────────────
    def _calc_cum_delta(self, m15_df):
        df  = m15_df.iloc[-self.delta_lookback-1:-1]
        hi  = df['high'].values; lo = df['low'].values; cl = df['close'].values
        rng = hi - lo
        mask     = rng > 1e-10
        safe_rng = np.where(mask, rng, 1.0)
        delta    = np.where(mask, ((cl-lo) - (hi-cl)) / safe_rng, 0)
        return float(delta.sum())

    # ── Score ────────────────────────────────────────────────────────
    def _calc_score(self, h4_dir, h1_dir, regime_trend, delta_aligned):
        s = sum([h4_dir, h1_dir, regime_trend, delta_aligned])
        if self.h4.last_event == Structure.BOS and self.h1.last_event == Structure.BOS:
            s += 1
        return s

    # ── Public API ───────────────────────────────────────────────────
    def init(self, h4_df, h1_df, m15_df=None):
        self._scan_history(self.h4, h4_df)
        self._scan_history(self.h1, h1_df)
        if m15_df is not None:
            self._scan_history(self.m15, m15_df)

    def update(self, h4_df, h1_df, m15_df):
        for st, df in [(self.h4, h4_df), (self.h1, h1_df), (self.m15, m15_df)]:
            hi = df['high'].values; lo = df['low'].values; cl = df['close'].values
            i  = len(df) - self.pivot_len - 2
            if i > self.pivot_len:
                self._process_bar(st, hi, lo, cl, i)

        regime, atr_cur, atr_ma = self._classify_regime(h1_df)
        cum_delta = self._calc_cum_delta(m15_df)

        h4b = self.h4.confirmed_trend == Trend.BULL
        h4r = self.h4.confirmed_trend == Trend.BEAR
        h1b = self.h1.confirmed_trend == Trend.BULL
        h1r = self.h1.confirmed_trend == Trend.BEAR
        m15b= self.m15.confirmed_trend == Trend.BULL
        m15r= self.m15.confirmed_trend == Trend.BEAR

        trend = Trend.NONE
        # H1 + M15 must agree — minimum requirement
        if h1b and m15b: trend = Trend.BULL
        if h1r and m15r: trend = Trend.BEAR
        # H4 does NOT gate the trade — only adds to score

        da = (trend == Trend.BULL and cum_delta > 0) or (trend == Trend.BEAR and cum_delta < 0)
        rt = regime == Regime.TRENDING

        score = self._calc_score(
            h4b if trend == Trend.BULL else h4r,
            h1b if trend == Trend.BULL else h1r,
            rt, da
        ) if trend != Trend.NONE else 0

        s = self.state
        s.trend           = trend
        s.regime          = regime
        s.score           = score
        s.tradeable       = score >= self.score_threshold and regime == Regime.TRENDING and trend != Trend.NONE
        s.h4_bull         = h4b; s.h1_bull = h1b
        s.h4_bear         = h4r; s.h1_bear = h1r
        s.regime_trending = rt
        s.delta_positive  = cum_delta > 0
        s.delta_negative  = cum_delta < 0
        s.last_event      = self.h1.last_event
        # Use persistent levels — update only when new event fires
        s.bos_level       = self.h1.last_bos_level
        s.choch_level     = self.h1.last_choch_level
        s.atr_current     = atr_cur
        s.atr_ma          = atr_ma
        s.cum_delta       = cum_delta
        return s

    def get_state(self):
        return self.state
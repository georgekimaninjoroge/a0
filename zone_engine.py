# zone_engine.py
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional


class ZoneType(IntEnum):
    DEMAND = 1
    SUPPLY = -1


class ZoneStatus(IntEnum):
    ACTIVE      = 0   # building retests
    WATCHING    = 1   # 3 retests done outside session — waiting for session entry candle
    ENTRY_READY = 2   # entry candle confirmed inside session → execute
    INVALID     = 3   # closed beyond zone boundary
    COMPLETE    = 4   # order placed


@dataclass
class Zone:
    zone_type:     ZoneType
    low:           float
    high:          float
    created_index: int
    created_time:  object = None

    # Retest tracking
    retest_count:  int   = 0
    x_level:       float = 0.0    # swing high after retest 1 (demand) / swing low (supply)
    x_broken:      bool  = False  # True after retest 2 push breaks x_level

    # Entry
    status:        ZoneStatus = ZoneStatus.ACTIVE
    entry_bar:     int        = -1
    entry_time:    object     = None
    entry_price:   float      = 0.0

    def __str__(self):
        return (f"[ZONE {self.zone_type.name}] "
                f"{self.low:.5f}-{self.high:.5f} | "
                f"retests={self.retest_count} x_broken={self.x_broken} "
                f"status={self.status.name}")


class ZoneEngine:
    """
    Detects supply/demand zones and tracks the 3-retest entry sequence.

    DEMAND:
      - Zone = consolidation (tight bars) before bullish displacement
      - Retest 1: touch zone → close ABOVE zone high → log swing high (x_level)
      - Retest 2: touch zone → close above x_level (X broken)
      - Retest 3: touch zone → bullish candle close above 8 EMA
          If inside session  → ENTRY_READY immediately
          If outside session → WATCHING (wait for session entry candle)
      - Inside session + WATCHING → next touch + bull/bear EMA candle → ENTRY_READY
      - Invalid: any candle CLOSES below zone low (demand) / above zone high (supply)

    SUPPLY: mirror image.
    """

    def __init__(self,
                 atr_period:           int   = 14,
                 impulse_mult:         float = 1.0,
                 consolidation_bars:   int   = 3,
                 consolidation_ratio:  float = 1.2,
                 ema_period:           int   = 8):

        self.atr_period          = atr_period
        self.impulse_mult        = impulse_mult
        self.consolidation_bars  = consolidation_bars
        self.consolidation_ratio = consolidation_ratio
        self.ema_period          = ema_period
        self.zones: list[Zone]   = []

    # ── Vectorised ATR ───────────────────────────────────────────────
    def _calc_atr(self, df: pd.DataFrame) -> pd.Series:
        hi   = df['high']
        lo   = df['low']
        cl   = df['close']
        prev = cl.shift(1)
        tr   = pd.concat([hi-lo, (hi-prev).abs(), (lo-prev).abs()], axis=1).max(axis=1)
        return tr.ewm(alpha=1/self.atr_period, adjust=False).mean()

    # ── Vectorised EMA ───────────────────────────────────────────────
    def _calc_ema(self, df: pd.DataFrame) -> pd.Series:
        return df['close'].ewm(span=self.ema_period, adjust=False).mean()

    # ── Consolidation check ──────────────────────────────────────────
    def _is_consolidation(self, df: pd.DataFrame, end_idx: int,
                          atr_vals: pd.Series) -> bool:
        start = end_idx - self.consolidation_bars
        if start < 0:
            return False
        segment = df.iloc[start:end_idx]
        atr_val = atr_vals.iloc[end_idx]
        if atr_val <= 0:
            return False
        bar_ranges = segment['high'] - segment['low']
        return (bar_ranges < self.consolidation_ratio * atr_val).all()

    # ── Zone detection ───────────────────────────────────────────────
    def detect_zones(self, df: pd.DataFrame) -> list[Zone]:
        atr_vals = self._calc_atr(df)
        zones    = []
        n        = len(df)

        for i in range(self.atr_period + self.consolidation_bars + 1, n - 1):
            o   = df['open'].iat[i]
            c   = df['close'].iat[i]
            atr = atr_vals.iat[i]
            if atr <= 0:
                continue

            body = abs(c - o)
            if body < atr * self.impulse_mult:
                continue

            if not self._is_consolidation(df, i, atr_vals):
                continue

            direction = ZoneType.DEMAND if c > o else ZoneType.SUPPLY

            start     = i - self.consolidation_bars
            block     = df.iloc[start:i]
            zone_low  = float(block['low'].min())
            zone_high = float(block['high'].max())

            duplicate = any(
                abs(z.low - zone_low) < atr * 0.1 and z.zone_type == direction
                for z in zones
            )
            if duplicate:
                continue

            ts = df.index[i] if hasattr(df.index, '__getitem__') else None
            zones.append(Zone(
                zone_type     = direction,
                low           = zone_low,
                high          = zone_high,
                created_index = i,
                created_time  = ts,
            ))

        self.zones = zones
        return zones

    # ── Retest sequence evaluator ────────────────────────────────────
    def evaluate_zones(self, df: pd.DataFrame,
                       session_times: set | None = None) -> list[Zone]:
        """
        Walk forward tracking retests.
        session_times: optional set of bar indices that fall inside session.
        If provided, retest 3 outside session → WATCHING instead of ENTRY_READY.
        """
        ema_vals = self._calc_ema(df)
        n        = len(df)

        for z in self.zones:
            if z.status not in (ZoneStatus.ACTIVE, ZoneStatus.WATCHING):
                continue

            for i in range(z.created_index + 1, n):
                bar_high  = df['high'].iat[i]
                bar_low   = df['low'].iat[i]
                bar_close = df['close'].iat[i]
                bar_open  = df['open'].iat[i]
                ema       = ema_vals.iat[i]

                # ── Invalidation — applies to ALL statuses incl. WATCHING ──
                if z.zone_type == ZoneType.DEMAND and bar_close < z.low:
                    z.status = ZoneStatus.INVALID
                    break
                if z.zone_type == ZoneType.SUPPLY and bar_close > z.high:
                    z.status = ZoneStatus.INVALID
                    break

                # ── Touch ────────────────────────────────────────────
                touches_zone = bar_low <= z.high and bar_high >= z.low
                if not touches_zone:
                    continue

                bull_candle = bar_close > bar_open
                bear_candle = bar_close < bar_open
                in_session  = (session_times is None) or (i in session_times)

                # ── Retest 1 ─────────────────────────────────────────
                if z.retest_count == 0:
                    if z.zone_type == ZoneType.DEMAND and bar_close > z.high:
                        z.retest_count = 1
                        z.x_level      = bar_high
                    elif z.zone_type == ZoneType.SUPPLY and bar_close < z.low:
                        z.retest_count = 1
                        z.x_level      = bar_low

                # ── Retest 2 ─────────────────────────────────────────
                elif z.retest_count == 1 and not z.x_broken:
                    if z.zone_type == ZoneType.DEMAND and bar_close > z.x_level:
                        z.retest_count = 2
                        z.x_broken     = True
                    elif z.zone_type == ZoneType.SUPPLY and bar_close < z.x_level:
                        z.retest_count = 2
                        z.x_broken     = True

                # ── Retest 3 ─────────────────────────────────────────
                elif z.retest_count == 2 and z.x_broken:
                    if z.zone_type == ZoneType.DEMAND and bull_candle and bar_close > ema:
                        z.retest_count = 3
                        if in_session:
                            z.status      = ZoneStatus.ENTRY_READY
                            z.entry_bar   = i
                            z.entry_time  = df.index[i]
                            z.entry_price = bar_close
                            break
                        else:
                            # Completed outside session — watch for session entry
                            z.status = ZoneStatus.WATCHING

                    elif z.zone_type == ZoneType.SUPPLY and bear_candle and bar_close < ema:
                        z.retest_count = 3
                        if in_session:
                            z.status      = ZoneStatus.ENTRY_READY
                            z.entry_bar   = i
                            z.entry_time  = df.index[i]
                            z.entry_price = bar_close
                            break
                        else:
                            z.status = ZoneStatus.WATCHING

                # ── Session entry for WATCHING zones ──────────────────
                # Already done 3 retests outside session.
                # Wait for a fresh touch + qualifying candle inside session.
                elif z.retest_count == 3 and z.status == ZoneStatus.WATCHING:
                    if not in_session:
                        continue
                    # Another touch + EMA candle inside session = go
                    if z.zone_type == ZoneType.DEMAND and bull_candle and bar_close > ema:
                        z.status      = ZoneStatus.ENTRY_READY
                        z.entry_bar   = i
                        z.entry_time  = df.index[i]
                        z.entry_price = bar_close
                        break
                    elif z.zone_type == ZoneType.SUPPLY and bear_candle and bar_close < ema:
                        z.status      = ZoneStatus.ENTRY_READY
                        z.entry_bar   = i
                        z.entry_time  = df.index[i]
                        z.entry_price = bar_close
                        break

        return self.zones

    # ── Session index builder ─────────────────────────────────────────
    @staticmethod
    def build_session_index(df: pd.DataFrame,
                            session_filter) -> set:
        """
        Returns set of integer positions in df that fall inside session.
        Pass your SessionFilter instance.
        """
        idx     = df.index
        in_sess = set()
        for i, ts in enumerate(idx):
            if session_filter.is_trade_time(ts):
                in_sess.add(i)
        return in_sess

    # ── Public helpers ───────────────────────────────────────────────
    def get_entry_ready(self) -> list[Zone]:
        return [z for z in self.zones if z.status == ZoneStatus.ENTRY_READY]

    def get_watching(self) -> list[Zone]:
        """Zones that completed 3 retests outside session — waiting for session candle."""
        return [z for z in self.zones if z.status == ZoneStatus.WATCHING]

    def get_active(self) -> list[Zone]:
        return [z for z in self.zones if z.status == ZoneStatus.ACTIVE]

    def run(self, df: pd.DataFrame, session_filter=None) -> list[Zone]:
        """Detect + evaluate. Pass session_filter to enable session-aware tracking."""
        self.detect_zones(df)
        session_times = None
        if session_filter is not None:
            session_times = self.build_session_index(df, session_filter)
        self.evaluate_zones(df, session_times)
        return self.zones

    def summary(self) -> str:
        total    = len(self.zones)
        active   = len(self.get_active())
        watching = len(self.get_watching())
        ready    = len(self.get_entry_ready())
        invalid  = sum(1 for z in self.zones if z.status == ZoneStatus.INVALID)
        return (f"Zones: {total} total | {active} active | "
                f"{watching} watching | {ready} entry-ready | {invalid} invalid")

# zone_engine.py
"""
Zone detection — JP&FX Orderblock methodology.

Zone boundary logic:
  DEMAND (bull displacement candle preceded by bearish "sell" candle):
    - Imbalance wick-to-wick : zone_low  = trigger candle LOW,  zone_high = trigger candle HIGH
    - Imbalance wick-to-open : zone_low  = trigger candle LOW,  zone_high = trigger candle OPEN
    - Zone drawn from WICK   : zone_low  = trigger candle LOW,  zone_high = trigger candle HIGH
    - Zone drawn from OPEN   : zone_low  = trigger candle OPEN, zone_high = trigger candle HIGH

  SUPPLY (bear displacement candle preceded by bullish "buy" candle):
    Mirror of demand.

Trigger candle = the last bearish candle before bullish displacement (demand)
              OR the last bullish candle before bearish displacement (supply).

Retest / LQ-sweep / session-gate logic unchanged from v1.
"""

import pandas as pd
from dataclasses import dataclass
from enum import IntEnum


# ── Enums ────────────────────────────────────────────────────────────────────

class ZoneType(IntEnum):
    DEMAND = 1
    SUPPLY = -1


class ImbalanceType(IntEnum):
    WICK_TO_WICK = 0   # gap between displacement candle wick and trigger candle wick
    WICK_TO_OPEN = 1   # gap between displacement candle wick and trigger candle open


class ZoneBoundary(IntEnum):
    FROM_WICK = 0   # zone floor/ceiling = trigger candle wick
    FROM_OPEN = 1   # zone floor/ceiling = trigger candle open


class ZoneStatus(IntEnum):
    ACTIVE      = 0
    WATCHING    = 1
    ENTRY_READY = 2
    INVALID     = 3
    COMPLETE    = 4


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class Zone:
    zone_type:      ZoneType
    low:            float
    high:           float
    created_index:  int
    created_time:   object = None

    # JP&FX metadata
    imbalance_type: ImbalanceType = ImbalanceType.WICK_TO_WICK
    boundary:       ZoneBoundary  = ZoneBoundary.FROM_WICK

    # Retest tracking
    retest_count:   int   = 0
    retest1_low:    float = 0.0   # LQ level: low of retest-1 candle (demand) / high (supply)
    lq_swept:       bool  = False

    # Entry
    status:         ZoneStatus = ZoneStatus.ACTIVE
    entry_bar:      int        = -1
    entry_time:     object     = None
    entry_price:    float      = 0.0

    def __str__(self):
        return (f"[{self.zone_type.name}] {self.low:.5f}-{self.high:.5f} | "
                f"imb={self.imbalance_type.name} bnd={self.boundary.name} | "
                f"retests={self.retest_count} lq_swept={self.lq_swept} "
                f"status={self.status.name}")


# ── Engine ───────────────────────────────────────────────────────────────────

class ZoneEngine:
    """
    JP&FX orderblock zone detection + LQ-sweep entry sequence.

    Detection logic
    ───────────────
    Scan for displacement candle (body >= impulse_mult * ATR).
    Look back 1–lookback_bars for a trigger candle (opposite colour).
    Classify imbalance type and boundary from gap geometry.
    Place zone on trigger candle using classified boundary.

    Retest / entry logic (unchanged from v1)
    ─────────────────────────────────────────
    DEMAND:
      Retest 1  : touch zone → close above zone_high → log retest1_low
      LQ sweep  : any bar wick/body < retest1_low
      Entry     : bull candle closes above zone_high + above EMA
                  in session → ENTRY_READY; outside → WATCHING
      Invalid   : close below zone_low

    SUPPLY: mirror.
    """

    def __init__(self,
                 atr_period:    int   = 14,
                 impulse_mult:  float = 1.0,  # raised from 1.0 — only strong displacement candles
                 lookback_bars: int   = 3,    # immediate trigger only — candle directly before displacement
                 ema_period:    int   = 8,
                 gap_threshold: float = 0.1,  # fraction of ATR; below = wick-to-open
                 max_zone_age:  int   = 500): # bars; expire old zones
        self.atr_period    = atr_period
        self.impulse_mult  = impulse_mult
        self.lookback_bars = lookback_bars
        self.ema_period    = ema_period
        self.gap_threshold = gap_threshold
        self.max_zone_age  = max_zone_age
        self.zones: list[Zone] = []

    # ── Indicators ───────────────────────────────────────────────────

    def _calc_atr(self, df: pd.DataFrame) -> pd.Series:
        hi, lo, cl = df['high'], df['low'], df['close']
        prev = cl.shift(1)
        tr = pd.concat([hi - lo, (hi - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
        return tr.ewm(alpha=1 / self.atr_period, adjust=False).mean()

    def _calc_ema(self, df: pd.DataFrame) -> pd.Series:
        return df['close'].ewm(span=self.ema_period, adjust=False).mean()

    # ── JP&FX imbalance classifier ───────────────────────────────────

    def _classify_zone(self,
                       df: pd.DataFrame,
                       trigger_idx: int,
                       disp_idx: int,
                       zone_type: ZoneType,
                       atr: float) -> tuple[float, float, ImbalanceType, ZoneBoundary]:
        """
        Given trigger candle and displacement candle indices,
        return (zone_low, zone_high, imbalance_type, boundary).

        DEMAND (trigger = bearish, displacement = bullish):
          gap = displacement candle low  vs trigger candle high
          If gap >= gap_threshold * ATR → wick-to-wick imbalance
            zone = trigger full range (low → high)   [FROM_WICK]
          Else → wick-to-open imbalance
            zone = trigger low → trigger open         [FROM_OPEN]

        SUPPLY (trigger = bullish, displacement = bearish):
          gap = trigger candle low  vs displacement candle high
          If gap >= gap_threshold * ATR → wick-to-wick
            zone = trigger full range (low → high)   [FROM_WICK]
          Else → wick-to-open
            zone = trigger open → trigger high        [FROM_OPEN]
        """
        t_open  = df['open'].iat[trigger_idx]
        t_high  = df['high'].iat[trigger_idx]
        t_low   = df['low'].iat[trigger_idx]
        d_open  = df['open'].iat[disp_idx]
        d_high  = df['high'].iat[disp_idx]
        d_low   = df['low'].iat[disp_idx]
        thresh  = self.gap_threshold * atr

        if zone_type == ZoneType.DEMAND:
            # gap between displacement low and trigger high
            gap = d_low - t_high
            if gap >= thresh:
                # clean wick-to-wick gap
                imb = ImbalanceType.WICK_TO_WICK
                bnd = ZoneBoundary.FROM_WICK
                z_low, z_high = t_low, t_high
            else:
                # partial gap — use trigger open as ceiling
                imb = ImbalanceType.WICK_TO_OPEN
                bnd = ZoneBoundary.FROM_OPEN
                z_low, z_high = t_low, t_open

        else:  # SUPPLY
            # gap between trigger low and displacement high
            gap = t_low - d_high
            if gap >= thresh:
                imb = ImbalanceType.WICK_TO_WICK
                bnd = ZoneBoundary.FROM_WICK
                z_low, z_high = t_low, t_high
            else:
                imb = ImbalanceType.WICK_TO_OPEN
                bnd = ZoneBoundary.FROM_OPEN
                z_low, z_high = t_open, t_high

        return float(z_low), float(z_high), imb, bnd

    # ── Zone detection ───────────────────────────────────────────────

    def detect_zones(self, df: pd.DataFrame) -> list[Zone]:
        atr_vals = self._calc_atr(df)
        zones: list[Zone] = []
        n = len(df)
        min_i = self.atr_period + self.lookback_bars + 1

        for i in range(min_i, n - 1):
            o   = df['open'].iat[i]
            c   = df['close'].iat[i]
            atr = atr_vals.iat[i]
            if atr <= 0:
                continue

            body = abs(c - o)
            if body < atr * self.impulse_mult:
                continue

            bull_disp = c > o   # bullish displacement → demand zone
            bear_disp = c < o   # bearish displacement → supply zone

            # Find trigger candle: look back up to lookback_bars
            # Trigger must be opposite colour to displacement
            trigger_idx = None
            for lb in range(1, self.lookback_bars + 1):
                j = i - lb
                if j < 0:
                    break
                tj_o = df['open'].iat[j]
                tj_c = df['close'].iat[j]
                if bull_disp and tj_c < tj_o:   # bearish trigger before bull disp
                    trigger_idx = j
                    break
                elif bear_disp and tj_c > tj_o:  # bullish trigger before bear disp
                    trigger_idx = j
                    break

            if trigger_idx is None:
                continue

            zone_type = ZoneType.DEMAND if bull_disp else ZoneType.SUPPLY

            z_low, z_high, imb, bnd = self._classify_zone(
                df, trigger_idx, i, zone_type, atr
            )

            if z_low >= z_high:
                continue  # degenerate zone

            # Deduplicate — wider threshold kills clustered noise zones
            duplicate = any(
                abs(z.low - z_low) < atr * 0.5 and z.zone_type == zone_type
                for z in zones
            )
            if duplicate:
                continue

            ts = df.index[i] if hasattr(df.index, '__getitem__') else None
            zones.append(Zone(
                zone_type      = zone_type,
                low            = z_low,
                high           = z_high,
                created_index  = i,
                created_time   = ts,
                imbalance_type = imb,
                boundary       = bnd,
            ))

        self.zones = zones
        return zones

    # ── Retest sequence evaluator ────────────────────────────────────

    def evaluate_zones(self, df: pd.DataFrame,
                       session_times: set | None = None) -> list[Zone]:
        ema_vals = self._calc_ema(df)
        n = len(df)

        atr_vals = self._calc_atr(df)

        for z in self.zones:
            if z.status not in (ZoneStatus.ACTIVE, ZoneStatus.WATCHING):
                continue

            for i in range(z.created_index + 1, n):
                # Fix 3: expire stale zones
                if i - z.created_index > self.max_zone_age:
                    z.status = ZoneStatus.INVALID
                    break

                bar_high  = df['high'].iat[i]
                bar_low   = df['low'].iat[i]
                bar_close = df['close'].iat[i]
                bar_open  = df['open'].iat[i]
                ema       = ema_vals.iat[i]
                atr       = atr_vals.iat[i]

                # ── Invalidation ─────────────────────────────────────
                if z.zone_type == ZoneType.DEMAND and bar_close < z.low:
                    z.status = ZoneStatus.INVALID
                    break
                if z.zone_type == ZoneType.SUPPLY and bar_close > z.high:
                    z.status = ZoneStatus.INVALID
                    break

                bull_candle  = bar_close > bar_open
                bear_candle  = bar_close < bar_open
                in_session   = (session_times is None) or (i in session_times)
                touches_zone = bar_low <= z.high and bar_high >= z.low

                # ── Entry after LQ sweep ──────────────────────────────
                if z.retest_count == 1 and z.lq_swept:
                    if z.zone_type == ZoneType.DEMAND and bull_candle and bar_close > z.high and bar_close > ema:
                        if in_session:
                            z.status      = ZoneStatus.ENTRY_READY
                            z.entry_bar   = i
                            z.entry_time  = df.index[i]
                            z.entry_price = bar_close
                            break
                        else:
                            z.status = ZoneStatus.WATCHING
                        continue
                    elif z.zone_type == ZoneType.SUPPLY and bear_candle and bar_close < z.low and bar_close < ema:
                        if in_session:
                            z.status      = ZoneStatus.ENTRY_READY
                            z.entry_bar   = i
                            z.entry_time  = df.index[i]
                            z.entry_price = bar_close
                            break
                        else:
                            z.status = ZoneStatus.WATCHING
                        continue

                # WATCHING → wait for zone touch to resume retest sequence
                if z.status == ZoneStatus.WATCHING:
                    if not touches_zone:
                        continue
                    z.status = ZoneStatus.ACTIVE  # back to active, fall through to retest logic

                if not touches_zone:
                    continue

                # ── Retest 1 ─────────────────────────────────────────
                # Fix 4: require meaningful body on retest candle (not a doji/wick close)
                if z.retest_count == 0:
                    retest_body = abs(bar_close - bar_open)
                    if retest_body < atr * 0.3:
                        continue  # weak candle — skip, wait for conviction close
                    if z.zone_type == ZoneType.DEMAND and bar_close > z.high:
                        z.retest_count = 1
                        z.retest1_low  = bar_low
                    elif z.zone_type == ZoneType.SUPPLY and bar_close < z.low:
                        z.retest_count = 1
                        z.retest1_low  = bar_high

                # ── LQ sweep ─────────────────────────────────────────
                elif z.retest_count == 1 and not z.lq_swept:
                    if z.zone_type == ZoneType.DEMAND and bar_low < z.retest1_low:
                        if (z.retest1_low - bar_low) >= atr * 0.3:  # min sweep depth — filters fake wicks
                            z.lq_swept = True
                    elif z.zone_type == ZoneType.SUPPLY and bar_high > z.retest1_low:
                        if (bar_high - z.retest1_low) >= atr * 0.3:  # min sweep depth — filters fake wicks
                            z.lq_swept = True

        return self.zones

    # ── Session index builder ────────────────────────────────────────

    @staticmethod
    def build_session_index(df: pd.DataFrame, session_filter) -> set:
        return {i for i, ts in enumerate(df.index) if session_filter.is_trade_time(ts)}

    # ── Public API ───────────────────────────────────────────────────

    def get_entry_ready(self) -> list[Zone]:
        return [z for z in self.zones if z.status == ZoneStatus.ENTRY_READY]

    def get_watching(self) -> list[Zone]:
        return [z for z in self.zones if z.status == ZoneStatus.WATCHING]

    def get_active(self) -> list[Zone]:
        return [z for z in self.zones if z.status == ZoneStatus.ACTIVE]

    def run(self, df: pd.DataFrame, session_filter=None) -> list[Zone]:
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
        wtw = sum(1 for z in self.zones if z.imbalance_type == ImbalanceType.WICK_TO_WICK)
        wto = sum(1 for z in self.zones if z.imbalance_type == ImbalanceType.WICK_TO_OPEN)
        return (f"Zones: {total} total | {active} active | "
                f"{watching} watching | {ready} entry-ready | {invalid} invalid | "
                f"imb: {wtw} wick-to-wick / {wto} wick-to-open")

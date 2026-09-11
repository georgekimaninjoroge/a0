# execution_engine.py
"""
Execution module — wires StructureEngine + ZoneEngine + SessionFilter
into live MT5 order execution.

Works with ANY MT5 broker (Pepperstone, Exness, HFM etc).
MT5 terminal must be running and logged in on the same machine.

Risk model (institutional-grade):
  - Base risk: 1% per trade (customizable)
  - SL: below zone low (demand) / above zone high (supply) + ATR buffer
  - TP: 50% closed at 1R → SL to breakeven → 50% runs to 3R
  - Heat cap: max 3% total account at risk across all open trades
  - Lot sizing: volatility-normalized (shrinks when ATR spikes)
  - Max: 1 trade per symbol per day
"""

import time
import logging
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Optional

import MetaTrader5 as mt5
import pandas as pd

from structure_engine import StructureEngine, Trend
from zone_engine      import ZoneEngine, Zone, ZoneType, ZoneStatus
from session_filter   import SessionFilter, SessionConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


# ── Config ────────────────────────────────────────────────────────────
@dataclass
class RiskConfig:
    account_balance:    float = 5000.0    # USD — update or pull live
    risk_per_trade_pct: float = 1.0       # % of balance per trade
    max_heat_pct:       float = 3.0       # max total % at risk across all trades
    atr_sl_buffer:      float = 0.5       # ATR multiplier added beyond zone edge for SL
    tp1_r:              float = 1.0       # first partial close at 1R
    tp2_r:              float = 2.0       # final close at 2R — matches backtest
    tp1_pct:            float = 0.5       # % of position to close at TP1
    vol_norm_atr_ref:   float = 0.0       # reference ATR for vol normalization
                                          # 0 = disabled, set e.g. 0.0010 for EURUSD


@dataclass
class SymbolConfig:
    symbol:       str
    timeframe_m15: int = mt5.TIMEFRAME_M15
    timeframe_h1:  int = mt5.TIMEFRAME_H1
    timeframe_h4:  int = mt5.TIMEFRAME_H4
    magic:        int  = 20250001          # unique EA magic number per symbol
    bars:         int  = 500


@dataclass
class ExecutionConfig:
    symbols:        list = field(default_factory=list)
    risk:           RiskConfig    = field(default_factory=RiskConfig)
    session:        SessionConfig = field(default_factory=SessionConfig)
    poll_seconds:   int  = 60             # how often to check for signals
    max_trades_per_day: int = 1           # per symbol


# ── MT5 connection ────────────────────────────────────────────────────
class MT5Bridge:
    def __init__(self):
        self.connected = False

    def connect(self) -> bool:
        if not mt5.initialize():
            log.error(f"MT5 init failed: {mt5.last_error()}")
            return False
        info = mt5.account_info()
        if info is None:
            log.error("No account info — is MT5 terminal running and logged in?")
            return False
        log.info(f"Connected: {info.name} | Balance: {info.balance} | "
                 f"Broker: {info.company} | Server: {info.server}")
        self.connected = True
        return True

    def disconnect(self):
        mt5.shutdown()
        self.connected = False
        log.info("MT5 disconnected")

    def get_balance(self) -> float:
        info = mt5.account_info()
        return info.balance if info else 0.0

    def get_open_trades(self, magic: int) -> list:
        positions = mt5.positions_get()
        if positions is None:
            return []
        return [p for p in positions if p.magic == magic]

    def get_total_risk_pct(self, balance: float) -> float:
        """Estimate total % of balance currently at risk across all open positions."""
        positions = mt5.positions_get()
        if not positions:
            return 0.0
        total_risk = 0.0
        for p in positions:
            # SL distance in price
            if p.sl == 0:
                continue
            sl_dist = abs(p.price_open - p.sl)
            tick    = mt5.symbol_info(p.symbol)
            if tick is None:
                continue
            pip_val = tick.trade_tick_value / tick.trade_tick_size
            risk_usd = sl_dist * pip_val * p.volume
            total_risk += risk_usd
        return (total_risk / balance) * 100 if balance > 0 else 0.0

    def get_ohlc(self, symbol: str, timeframe: int, bars: int) -> Optional[pd.DataFrame]:
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
        if rates is None or len(rates) == 0:
            log.warning(f"No data for {symbol} tf={timeframe}")
            return None
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        df.rename(columns={'tick_volume': 'volume'}, inplace=True)
        return df[['open', 'high', 'low', 'close', 'volume']]

    def get_atr(self, symbol: str, timeframe: int, period: int = 14) -> float:
        df = self.get_ohlc(symbol, timeframe, period * 3)
        if df is None:
            return 0.0
        hi   = df['high']
        lo   = df['low']
        cl   = df['close']
        prev = cl.shift(1)
        tr   = pd.concat([hi-lo, (hi-prev).abs(), (lo-prev).abs()], axis=1).max(axis=1)
        return float(tr.ewm(alpha=1/period, adjust=False).mean().iloc[-1])


# ── Position sizer ────────────────────────────────────────────────────
class PositionSizer:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg

    def calc_lot(self, symbol: str, sl_pips: float, balance: float) -> float:
        """
        Risk % of balance on this trade.
        Vol-normalizes lot if atr_sl_buffer reference ATR is set.
        Returns lot size rounded to broker step.
        """
        if sl_pips <= 0:
            return 0.0

        risk_usd = balance * (self.cfg.risk_per_trade_pct / 100)

        # Vol normalization — shrink lot when current ATR > reference
        vol_scale = 1.0
        if self.cfg.vol_norm_atr_ref > 0:
            info = mt5.symbol_info(symbol)
            if info:
                # proxy: use current spread as vol indicator
                current_vol = info.spread * info.point
                if current_vol > 0:
                    vol_scale = min(1.0, self.cfg.vol_norm_atr_ref / current_vol)

        risk_usd *= vol_scale

        info = mt5.symbol_info(symbol)
        if info is None:
            return 0.0

        # Hardcoded pip values (USD per pip per 1.0 lot) — matches position size calculator
        # MT5 trade_tick_value unreliable on some brokers (quote currency, not USD)
        PIP_VALUES = {
            "EURUSD": 10.0, "GBPUSD": 10.0, "AUDUSD": 10.0, "NZDUSD": 10.0,
            "USDJPY": 6.61, "USDCAD": 7.23, "USDCHF": 11.36,
            "EURJPY": 6.61, "GBPJPY": 6.48, "AUDJPY": 6.59, "CADJPY": 6.59,
            "EURGBP": 12.25, "EURAUD": 6.43, "GBPAUD": 6.43,
            "USDCHF": 11.92, "XAUUSD": 1.0,
        }
        pip_val  = PIP_VALUES.get(symbol, 10.0)  # default 10 for USD-quoted pairs
        lot_step = info.volume_step
        lot_min  = info.volume_min
        lot_max  = info.volume_max

        lot_raw = risk_usd / (sl_pips * pip_val)
        lot     = round(lot_raw / lot_step) * lot_step
        lot     = max(lot_min, min(lot_max, lot))
        return round(lot, 2)


# ── Order manager ─────────────────────────────────────────────────────
class OrderManager:
    def __init__(self, bridge: MT5Bridge, sizer: PositionSizer, cfg: RiskConfig):
        self.bridge = bridge
        self.sizer  = sizer
        self.cfg    = cfg

    def _send_order(self, symbol: str, order_type: int, lot: float,
                    price: float, sl: float, tp: float,
                    magic: int, comment: str) -> bool:
        info = mt5.symbol_info(symbol)
        if info is None:
            log.error(f"Symbol {symbol} not found")
            return False

        deviation = 10

        # Detect supported filling mode (broker-specific)
        filling_mode = mt5.ORDER_FILLING_IOC
        filling_type = info.filling_mode  # bitmask: 1=FOK, 2=IOC, 4=RETURN
        if filling_type & 1:   filling_mode = mt5.ORDER_FILLING_FOK
        elif filling_type & 2: filling_mode = mt5.ORDER_FILLING_IOC
        else:                  filling_mode = mt5.ORDER_FILLING_RETURN

        request = {
            "action":    mt5.TRADE_ACTION_DEAL,
            "symbol":    symbol,
            "volume":    lot,
            "type":      order_type,
            "price":     price,
            "sl":        round(sl,    info.digits),
            "tp":        round(tp,    info.digits),
            "deviation": deviation,
            "magic":     magic,
            "comment":   comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            log.error(f"Order failed {symbol}: retcode={result.retcode} | {result.comment}")
            return False
        log.info(f"Order placed {symbol} | type={'BUY' if order_type==mt5.ORDER_TYPE_BUY else 'SELL'} "
                 f"lot={lot} price={price:.5f} SL={sl:.5f} TP={tp:.5f}")
        return True

    def enter_trade(self, symbol: str, zone: Zone, atr: float,
                    balance: float, magic: int) -> bool:
        info  = mt5.symbol_info_tick(symbol)
        if info is None:
            return False

        point = mt5.symbol_info(symbol).point

        if zone.zone_type == ZoneType.DEMAND:
            # BUY
            entry     = info.ask
            sl        = zone.low  - (atr * self.cfg.atr_sl_buffer)
            sl_pips   = (entry - sl) / point / 10
            r         = entry - sl
            tp1       = entry + r * self.cfg.tp1_r
            tp2       = entry + r * self.cfg.tp2_r
            order_type = mt5.ORDER_TYPE_BUY
        else:
            # SELL
            entry     = info.bid
            sl        = zone.high + (atr * self.cfg.atr_sl_buffer)
            sl_pips   = (sl - entry) / point / 10
            r         = sl - entry
            tp1       = entry - r * self.cfg.tp1_r
            tp2       = entry - r * self.cfg.tp2_r
            order_type = mt5.ORDER_TYPE_SELL

        if sl_pips <= 0:
            log.warning(f"{symbol}: invalid SL distance {sl_pips:.1f} pips — skipping")
            return False

        lot_total = self.sizer.calc_lot(symbol, sl_pips, balance)
        if lot_total <= 0:
            log.warning(f"{symbol}: lot size 0 — skipping")
            return False

        # Single position — full size, TP at 2R. BE triggered externally at 1R.
        return self._send_order(symbol, order_type, lot_total, entry, sl, tp2,
                                magic, f"NXCPTL_{zone.zone_type.name}")

    def move_sl_to_breakeven(self, symbol: str, magic: int):
        """Move SL to BE when current price has reached 1R from entry."""
        positions = mt5.positions_get(symbol=symbol)
        if not positions:
            return

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return

        for p in positions:
            if p.magic != magic:
                continue
            if "NXCPTL" not in p.comment:
                continue

            sym_info = mt5.symbol_info(symbol)
            if sym_info is None:
                continue

            # Already at BE — skip
            if abs(p.sl - p.price_open) < sym_info.point * 2:
                continue

            r = abs(p.price_open - p.sl)
            if r <= 0:
                continue

            # Check if price has moved 1R in our favour
            if p.type == 0:  # BUY
                be_trigger = p.price_open + r
                if tick.bid < be_trigger:
                    continue
            else:  # SELL
                be_trigger = p.price_open - r
                if tick.ask > be_trigger:
                    continue

            request = {
                "action":   mt5.TRADE_ACTION_SLTP,
                "position": p.ticket,
                "sl":       p.price_open,
                "tp":       p.tp,
            }
            result = mt5.order_send(request)
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                log.info(f"{symbol}: SL moved to BE at {p.price_open:.5f} (1R reached)")


# ── Main execution engine ─────────────────────────────────────────────
class ExecutionEngine:
    def __init__(self, config: ExecutionConfig):
        self.config  = config
        self.bridge  = MT5Bridge()
        self.sizer   = PositionSizer(config.risk)
        self.orders  = OrderManager(self.bridge, self.sizer, config.risk)
        self.session = SessionFilter(config.session)

        # Track trades placed today per symbol
        self._trades_today: dict[str, int]  = {}
        self._last_date:    date            = date.today()

    def _reset_daily_counts(self):
        today = date.today()
        if today != self._last_date:
            self._trades_today = {}
            self._last_date    = today

    def _can_trade(self, symbol: str, balance: float) -> bool:
        self._reset_daily_counts()

        # Max trades per day per symbol
        if self._trades_today.get(symbol, 0) >= self.config.max_trades_per_day:
            log.info(f"{symbol}: max trades per day reached")
            return False

        # Heat check
        heat = self.bridge.get_total_risk_pct(balance)
        if heat >= self.config.risk.max_heat_pct:
            log.info(f"Heat cap reached: {heat:.2f}% >= {self.config.risk.max_heat_pct}%")
            return False

        # Session check
        now = pd.Timestamp.now(tz="UTC")
        if not self.session.is_trade_time(now):
            log.info(f"{symbol}: outside session window")
            return False

        return True

    def _process_symbol(self, sym_cfg: SymbolConfig):
        symbol = sym_cfg.symbol
        magic  = sym_cfg.magic

        # Skip if already in trade for this symbol
        open_trades = self.bridge.get_open_trades(magic)
        if open_trades:
            log.info(f"{symbol}: position already open — checking breakeven")
            self.orders.move_sl_to_breakeven(symbol, magic)
            return

        # Fetch OHLC
        m15 = self.bridge.get_ohlc(symbol, sym_cfg.timeframe_m15, sym_cfg.bars)
        h1  = self.bridge.get_ohlc(symbol, sym_cfg.timeframe_h1,  sym_cfg.bars)
        h4  = self.bridge.get_ohlc(symbol, sym_cfg.timeframe_h4,  sym_cfg.bars)
        if m15 is None or h1 is None or h4 is None:
            return

        # Structure
        se = StructureEngine()
        state = se.update(h4, h1, m15)

        if not state.tradeable:
            log.info(f"{symbol}: structure not tradeable "
                     f"(trend={state.trend.name})")
            return

        # Zones on M15
        ze = ZoneEngine(impulse_mult=1.0, lookback_bars=1)  # synced with backtest
        ze.run(m15, session_filter=self.session)
        ready_zones = ze.get_entry_ready()

        # Filter zones matching trend direction
        if state.trend == Trend.BULL:
            zones = [z for z in ready_zones if z.zone_type == ZoneType.DEMAND]
        else:
            zones = [z for z in ready_zones if z.zone_type == ZoneType.SUPPLY]

        if not zones:
            log.info(f"{symbol}: no entry-ready zones in trend direction")
            return

        # Use tightest zone — matches backtest logic
        zone = min(zones, key=lambda z: z.high - z.low)

        # H4 displacement filter — only enter when H4 is actively displacing (not pulling back/consolidating)
        atr_m15   = self.bridge.get_atr(symbol, sym_cfg.timeframe_m15)
        h4_bar    = h4.iloc[-1]
        h4_body   = abs(h4_bar['close'] - h4_bar['open'])
        bull_aln  = state.trend == Trend.BULL and h4_bar['close'] > h4_bar['open']
        bear_aln  = state.trend == Trend.BEAR and h4_bar['close'] < h4_bar['open']
        if not (h4_body > atr_m15 * 1.5 and (bull_aln or bear_aln)):
            log.info(f"{symbol}: H4 not displacing — skip (body={h4_body:.5f} threshold={atr_m15*2.5:.5f})")
            return

        # Check price is near zone (within 1 ATR)
        atr   = atr_m15
        tick  = mt5.symbol_info_tick(symbol)
        if tick is None:
            return

        price = tick.ask if state.trend == Trend.BULL else tick.bid
        near_zone = zone.low - atr <= price <= zone.high + atr

        if not near_zone:
            log.info(f"{symbol}: price {price:.5f} not near zone "
                     f"{zone.low:.5f}-{zone.high:.5f}")
            return

        # Final checks
        balance = self.bridge.get_balance()
        if not self._can_trade(symbol, balance):
            return

        # Execute
        log.info(f"{symbol}: SIGNAL | {state.trend.name} | "
                 f"zone={zone.low:.5f}-{zone.high:.5f} | "
                 f"entry={price:.5f}")

        ok = self.orders.enter_trade(symbol, zone, atr, balance, magic)
        if ok:
            self._trades_today[symbol] = self._trades_today.get(symbol, 0) + 1

    def run_once(self):
        """Single scan across all symbols."""
        for sym in self.config.symbols:
            try:
                self._process_symbol(sym)
            except Exception as e:
                log.error(f"{sym.symbol} error: {e}", exc_info=True)

    def run_loop(self):
        """Live loop — polls every poll_seconds."""
        log.info("ExecutionEngine starting...")
        if not self.bridge.connect():
            log.error("Failed to connect to MT5 — is terminal open and logged in?")
            return

        # Pull live balance and update config
        live_balance = self.bridge.get_balance()
        if live_balance > 0:
            self.config.risk.account_balance = live_balance
            log.info(f"Live balance: ${live_balance:,.2f}")

        try:
            while True:
                log.info("── Scanning ──")
                self.run_once()
                log.info(f"Sleeping {self.config.poll_seconds}s...")
                time.sleep(self.config.poll_seconds)
        except KeyboardInterrupt:
            log.info("Stopped by user")
        finally:
            self.bridge.disconnect()


# ── Entry point ───────────────────────────────────────────────────────
if __name__ == "__main__":
    config = ExecutionConfig(
        symbols=[
            SymbolConfig(symbol="EURAUD", magic=20250001),
            SymbolConfig(symbol="XAUUSD", magic=20250002),
        ],
        risk=RiskConfig(
            account_balance    = 5000.0,   # overridden live from MT5
            risk_per_trade_pct = 1.0,
            max_heat_pct       = 3.0,
            atr_sl_buffer      = 0.5,
            tp1_r              = 1.0,
            tp2_r              = 2.0,
            tp1_pct            = 0.5,
        ),
        session=SessionConfig(
            start    = __import__('datetime').time(8, 30),
            end      = __import__('datetime').time(17, 30),
            timezone = "Africa/Nairobi",
        ),
        poll_seconds       = 60,
        max_trades_per_day = 1,
    )

    engine = ExecutionEngine(config)
    engine.run_loop()

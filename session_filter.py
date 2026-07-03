# session_filter.py
from dataclasses import dataclass
from datetime import time
import pandas as pd
import pytz

@dataclass
class SessionConfig:
    start:    time = time(8, 30)
    end:      time = time(17, 30)
    timezone: str  = "Africa/Nairobi"

class SessionFilter:
    def __init__(self, config: SessionConfig = SessionConfig(), data_tz: str = "UTC"):
        """
        config   : session window in local (Nairobi) time
        data_tz  : timezone of incoming timestamps
                   pass "UTC" if tvdatafeed gives naive/UTC timestamps (default)
                   pass "Africa/Nairobi" if TV already gave you local time
                   pass "auto" to sniff from a DataFrame index at filter time
        """
        self.config   = config
        self.tz       = pytz.timezone(config.timezone)
        self.data_tz  = data_tz

    # ── Internal ─────────────────────────────────────────────────────
    def _resolve_data_tz(self, idx):
        """Return the pytz tz to use for naive index localization."""
        if self.data_tz == "auto":
            # Sniff: if first bar is between 03:00-06:00 it looks UTC, else local
            t = idx[0].replace(tzinfo=None).hour
            return pytz.utc if 0 <= t <= 6 else self.tz
        return pytz.timezone(self.data_tz)

    def _to_local(self, ts):
        """Convert a single Timestamp to Nairobi local time."""
        if ts.tzinfo is None:
            src_tz = pytz.timezone(self.data_tz) if self.data_tz != "auto" else pytz.utc
            ts = ts.tz_localize(src_tz)
        return ts.tz_convert(self.tz)

    # ── Public ───────────────────────────────────────────────────────
    def is_trade_time(self, ts) -> bool:
        """True if ts falls within the allowed session window."""
        t = self._to_local(ts).time()
        return self.config.start <= t < self.config.end

    def filter_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return only rows inside the session window."""
        idx = df.index
        if idx.tz is None:
            src_tz = self._resolve_data_tz(idx)
            idx = idx.tz_localize(src_tz)
        idx_local = idx.tz_convert(self.tz)
        times = pd.Index([ts.time() for ts in idx_local])
        mask  = (times >= self.config.start) & (times < self.config.end)
        return df.loc[mask]

    @classmethod
    def detect_data_tz(cls, df: pd.DataFrame) -> str:
        """
        Helper — call this once to figure out what your data timezone is.
        Prints the first 3 timestamps and their UTC offset.
        """
        idx = df.index
        print("Index timezone:", idx.tz)
        print("First 3 bars  :", idx[:3].tolist())
        if idx.tz is None:
            print("Timestamps are NAIVE — assuming UTC. Pass data_tz='UTC' (default).")
            return "UTC"
        name = str(idx.tz)
        print(f"Timestamps are tz-aware: {name}")
        return name

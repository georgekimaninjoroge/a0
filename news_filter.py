# news_filter.py
"""
News filter for NM-ST3 — blocks trading on high-impact news days.
Uses Finnhub economic calendar (free API key required).

Get free key: https://finnhub.io/register
Set env var:  set FINNHUB_API_KEY=your_key_here

Blocked events per symbol:
  EURAUD → USD, EUR, AUD high impact
  XAUUSD → USD high impact (NFP, CPI, FOMC always)

Blackout window: entire day of event (conservative)
or ±2 hours around event time (precise mode).
"""

import os
import json
import logging
import requests
from datetime import datetime, timedelta, date
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("NXCPTL.news")

# ── High-impact event keywords ────────────────────────────────────────
HIGH_IMPACT_KEYWORDS = [
    "nonfarm", "nfp", "non-farm",
    "cpi", "consumer price",
    "fomc", "fed rate", "federal funds", "interest rate decision",
    "gdp",
    "unemployment",
    "pce",
    "rba rate", "rba decision",        # AUD
    "ecb rate", "ecb decision",        # EUR
    "retail sales",
]

# Currencies that affect each symbol
SYMBOL_CURRENCIES = {
    "EURAUD": ["USD", "EUR", "AUD"],
    "XAUUSD": ["USD"],
    "EURGBP": ["EUR", "GBP"],
    "USDJPY": ["USD", "JPY"],
    "GBPAUD": ["GBP", "AUD"],
    "EURJPY": ["EUR", "JPY"],
    "USDCAD": ["USD", "CAD"],
    "GBPUSD": ["GBP", "USD"],
    "GBPJPY": ["GBP", "JPY"],
    "EURUSD": ["EUR", "USD"],
    "AUDUSD": ["AUD", "USD"],
}


@dataclass
class NewsEvent:
    event:    str
    country:  str
    currency: str
    impact:   str       # "high" "medium" "low"
    time:     datetime
    actual:   str = ""
    estimate: str = ""


@dataclass
class NewsFilterConfig:
    api_key:        str   = ""          # set via FINNHUB_API_KEY env var or pass explicitly
    blackout_mode:  str   = "day"       # "day" = whole day | "window" = ±hours
    blackout_hours: int   = 2           # hours before/after event (window mode)
    cache_hours:    int   = 6           # refresh calendar every N hours


class NewsFilter:
    """
    Fetches economic calendar from Finnhub and blocks trading
    around high-impact events.

    Usage:
        nf = NewsFilter(NewsFilterConfig(api_key="your_key"))
        if nf.is_news_day(date.today(), "EURAUD"):
            print("Skip today — high impact news")
        event = nf.next_event_today("XAUUSD")
    """

    BASE_URL = "https://finnhub.io/api/v1/calendar/economic"

    def __init__(self, config: NewsFilterConfig = NewsFilterConfig()):
        self.config = config
        self._cache: list[NewsEvent] = []
        self._cache_time: Optional[datetime] = None

        # Try API key from env if not provided
        if not self.config.api_key:
            self.config.api_key = os.environ.get("d8103j1r01qler4gf3lgd8103j1r01qler4gf3m0", "d8103j1r01qler4gf3lgd8103j1r01qler4gf3m0")

        if not self.config.api_key:
            log.warning("No Finnhub API key — news filter running in STATIC mode")

    # ── Fetch ─────────────────────────────────────────────────────────
    def _fetch(self) -> list[NewsEvent]:
        """Fetch next 14 days of economic events from Finnhub."""
        if not self.config.api_key:
            return self._static_events()

        now   = datetime.utcnow()
        start = now.strftime("%Y-%m-%d")
        end   = (now + timedelta(days=14)).strftime("%Y-%m-%d")

        url = (f"{self.BASE_URL}"
               f"?from={start}&to={end}"
               f"&token={self.config.api_key}")
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            events = []
            for e in data.get("economicCalendar", []):
                impact = e.get("impact", "").lower()
                if impact != "high":
                    continue
                event_name = e.get("event", "").lower()
                if not any(kw in event_name for kw in HIGH_IMPACT_KEYWORDS):
                    continue
                try:
                    dt = datetime.strptime(e["time"], "%Y-%m-%d %H:%M:%S")
                except Exception:
                    continue
                events.append(NewsEvent(
                    event    = e.get("event", ""),
                    country  = e.get("country", ""),
                    currency = e.get("unit", ""),   # Finnhub uses "unit" for currency
                    impact   = impact,
                    time     = dt,
                    actual   = str(e.get("actual",   "")),
                    estimate = str(e.get("estimate", "")),
                ))
            log.info(f"NewsFilter: fetched {len(events)} high-impact events")
            return events
        except Exception as ex:
            log.error(f"NewsFilter fetch error: {ex} — falling back to static")
            return self._static_events()

    def _refresh_if_stale(self):
        now = datetime.utcnow()
        if (self._cache_time is None or
                (now - self._cache_time).seconds > self.config.cache_hours * 3600):
            self._cache = self._fetch()
            self._cache_time = now

    # ── Static fallback — hardcoded 2026 key dates ────────────────────
    @staticmethod
    def _static_events() -> list[NewsEvent]:
        """
        Hardcoded high-impact dates for 2026.
        Update monthly if not using API key.
        Format: (YYYY, M, D, H, MM, event_name, currency)
        """
        raw = [
            # NFP — first Friday of each month
            (2026, 1,  2,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 2,  6,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 3,  6,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 4,  3,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 5,  1,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 6,  5,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 7,  2,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 8,  7,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 9,  4,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 10, 2,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 11, 6,  13, 30, "Nonfarm Payrolls", "USD"),
            (2026, 12, 4,  13, 30, "Nonfarm Payrolls", "USD"),
            # CPI — usually 2nd Wed of month
            (2026, 1,  14, 13, 30, "CPI", "USD"),
            (2026, 2,  11, 13, 30, "CPI", "USD"),
            (2026, 3,  11, 13, 30, "CPI", "USD"),
            (2026, 4,  10, 13, 30, "CPI", "USD"),
            (2026, 5,  13, 13, 30, "CPI", "USD"),
            (2026, 6,  10, 13, 30, "CPI", "USD"),
            (2026, 7,  14, 13, 30, "CPI", "USD"),
            (2026, 8,  12, 13, 30, "CPI", "USD"),
            (2026, 9,  11, 13, 30, "CPI", "USD"),
            (2026, 10, 13, 13, 30, "CPI", "USD"),
            (2026, 11, 12, 13, 30, "CPI", "USD"),
            (2026, 12,  9, 13, 30, "CPI", "USD"),
            # FOMC — 8 meetings/year
            (2026, 1,  28, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 3,  18, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 5,   6, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 6,  17, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 7,  29, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 9,  16, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 10, 28, 19,  0, "FOMC Rate Decision", "USD"),
            (2026, 12,  9, 19,  0, "FOMC Rate Decision", "USD"),
            # RBA — first Tuesday of month (AUD)
            (2026, 2,  3,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 3,  3,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 4,  7,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 5,  5,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 6,  2,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 7,  7,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 8,  4,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 9,  1,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 10, 6,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 11, 3,  3,  30, "RBA Rate Decision", "AUD"),
            (2026, 12, 1,  3,  30, "RBA Rate Decision", "AUD"),
            # ECB — ~6 weeks apart (EUR)
            (2026, 1,  30, 13, 15, "ECB Rate Decision", "EUR"),
            (2026, 3,  5,  13, 15, "ECB Rate Decision", "EUR"),
            (2026, 4,  16, 13, 15, "ECB Rate Decision", "EUR"),
            (2026, 6,  4,  13, 15, "ECB Rate Decision", "EUR"),
            (2026, 7,  23, 13, 15, "ECB Rate Decision", "EUR"),
            (2026, 9,  10, 13, 15, "ECB Rate Decision", "EUR"),
            (2026, 10, 22, 13, 15, "ECB Rate Decision", "EUR"),
            (2026, 12, 3,  13, 15, "ECB Rate Decision", "EUR"),
        ]
        events = []
        for y, mo, d, h, mi, name, ccy in raw:
            events.append(NewsEvent(
                event    = name,
                country  = "US" if ccy == "USD" else ccy,
                currency = ccy,
                impact   = "high",
                time     = datetime(y, mo, d, h, mi),
            ))
        return events

    # ── Public API ────────────────────────────────────────────────────
    def is_news_day(self, check_date: date, symbol: str) -> bool:
        """
        True if check_date has a high-impact event affecting symbol's currencies.
        In day mode: blocks entire day.
        """
        self._refresh_if_stale()
        currencies = SYMBOL_CURRENCIES.get(symbol, ["USD"])

        for ev in self._cache:
            if ev.time.date() != check_date:
                continue
            if ev.currency.upper() in [c.upper() for c in currencies]:
                log.info(f"News block: {ev.event} ({ev.currency}) on {check_date} "
                         f"for {symbol}")
                return True
        return False

    def is_news_window(self, check_dt: datetime, symbol: str) -> bool:
        """
        True if check_dt is within blackout_hours of a high-impact event.
        Use this for ±2hr window mode.
        """
        self._refresh_if_stale()
        currencies  = SYMBOL_CURRENCIES.get(symbol, ["USD"])
        window_hrs  = timedelta(hours=self.config.blackout_hours)

        for ev in self._cache:
            if ev.currency.upper() not in [c.upper() for c in currencies]:
                continue
            if abs(check_dt - ev.time) <= window_hrs:
                log.info(f"News window block: {ev.event} @ {ev.time} "
                         f"within {self.config.blackout_hours}h of {check_dt}")
                return True
        return False

    def upcoming_events(self, symbol: str, days: int = 7) -> list[NewsEvent]:
        """Return upcoming high-impact events for symbol's currencies."""
        self._refresh_if_stale()
        currencies = SYMBOL_CURRENCIES.get(symbol, ["USD"])
        now        = datetime.utcnow()
        cutoff     = now + timedelta(days=days)
        return [
            ev for ev in self._cache
            if ev.currency.upper() in [c.upper() for c in currencies]
            and now <= ev.time <= cutoff
        ]

    def print_upcoming(self, days: int = 14):
        """Print all upcoming high-impact events."""
        self._refresh_if_stale()
        now    = datetime.utcnow()
        cutoff = now + timedelta(days=days)
        events = [e for e in self._cache if now <= e.time <= cutoff]
        events.sort(key=lambda e: e.time)

        print(f"\n── Upcoming high-impact events (next {days} days) ──")
        if not events:
            print("  None found")
            return
        for ev in events:
            print(f"  {ev.time.strftime('%Y-%m-%d %H:%M')} UTC | "
                  f"{ev.currency:3s} | {ev.event}")
        print()


# ── Quick test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)

    nf = NewsFilter()   # no API key = static mode
    nf.print_upcoming(days=30)

    today = date.today()
    for sym in ["EURAUD", "XAUUSD"]:
        blocked = nf.is_news_day(today, sym)
        print(f"{sym} today ({today}): {'BLOCKED' if blocked else 'CLEAR'}")

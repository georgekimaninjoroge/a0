# news_filter.py
"""
News filter — live forward deployment only.

Source: ForexFactory JSON feed (this/next week), cached to disk.

USD full-day blocks : CPI, Core CPI, PPI, FOMC statement/rate/projections/presser, Fed Chair
All other H-impact  : ±window_minutes (default 15) around release
"""

import os
import json
import logging
import requests
from datetime import datetime, timedelta, date
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("NXCPTL.news")

SYMBOL_CURRENCIES = {
    "XAUUSD": ["USD"],
    "EURAUD": ["EUR", "AUD"],
    "EURGBP": ["EUR", "GBP"],
    "AUDUSD": ["AUD", "USD"],
    "GBPAUD": ["GBP", "AUD"],
    "USDJPY": ["USD", "JPY"],
    "EURUSD": ["EUR", "USD"],
    "USDCHF": ["USD", "CHF"],
}

USD_FULL_DAY_KEYWORDS = [
    "cpi", "core cpi",
    "ppi", "core ppi", "producer price",
    "fomc statement", "federal funds rate",
    "fomc economic projections", "fomc press conference",
    "fed chair", "fed chairman",
]

FF_FEEDS = {
    "thisweek": "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "nextweek":  "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
}
FF_CACHE_PATH = os.path.join(os.path.dirname(__file__), ".ff_news_cache.json")
RELEVANT_CCY  = {"USD", "EUR", "GBP", "AUD", "JPY", "CHF"}


@dataclass
class NewsEvent:
    currency: str
    event:    str
    dt:       datetime
    full_day: bool = False


class NewsFilter:
    def __init__(self, cache_path: str = FF_CACHE_PATH, cache_only: bool = False):
        self._events: list[NewsEvent] = []
        self._cache_path = cache_path
        live_evs = self._fetch_live(cache_path, cache_only=cache_only)
        self._events.extend(live_evs)
        log.info(f"NewsFilter ready: {len(self._events)} events")

    def _fetch_live(self, cache_path: str, cache_only: bool = False) -> list[NewsEvent]:
        raw: list[dict] = []

        if not cache_only:
            any_ok = False
            for label, url in FF_FEEDS.items():
                try:
                    r = requests.get(url, timeout=10)
                    r.raise_for_status()
                    data = r.json()
                    raw.extend(data)
                    any_ok = True
                    log.info(f"FF feed '{label}': {len(data)} rows")
                except Exception as e:
                    log.debug(f"FF feed '{label}' unavailable ({e})")

            if any_ok:
                with open(cache_path, "w") as f:
                    json.dump(raw, f)
            else:
                log.warning("All FF feeds failed — trying cache")
                raw = self._load_cache(cache_path)
        else:
            raw = self._load_cache(cache_path)

        return self._parse_ff_json(raw)

    def _load_cache(self, cache_path: str) -> list[dict]:
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                data = json.load(f)
            log.info(f"Cache loaded: {len(data)} rows")
            return data
        log.warning("No cache available. News filter inactive.")
        return []

    def _parse_ff_json(self, rows: list[dict]) -> list[NewsEvent]:
        events = []
        for row in rows:
            if row.get("impact", "").lower() != "high":
                continue
            ccy = str(row.get("country", "")).upper()
            if ccy not in RELEVANT_CCY:
                continue
            ev_str = str(row.get("title", ""))
            dt_str = row.get("date", "")
            try:
                dt_str_clean = dt_str[:19]
                dt_local = datetime.fromisoformat(dt_str_clean)
                if "-05:00" in dt_str or "-0500" in dt_str:
                    dt_utc = dt_local + timedelta(hours=5)
                elif "-04:00" in dt_str or "-0400" in dt_str:
                    dt_utc = dt_local + timedelta(hours=4)
                else:
                    dt_utc = dt_local
            except Exception:
                continue
            events.append(NewsEvent(
                currency = ccy,
                event    = ev_str,
                dt       = dt_utc,
                full_day = self._is_full_day(ccy, ev_str),
            ))
        return events

    def _is_full_day(self, currency: str, event: str) -> bool:
        if currency != "USD":
            return False
        return any(kw in event.lower() for kw in USD_FULL_DAY_KEYWORDS)

    def _relevant(self, symbol: str) -> list[NewsEvent]:
        ccys = [c.upper() for c in SYMBOL_CURRENCIES.get(symbol, ["USD"])]
        return [e for e in self._events if e.currency in ccys]

    def is_news_day(self, check_date: date, symbol: str) -> bool:
        return any(
            ev.full_day and ev.dt.date() == check_date
            for ev in self._relevant(symbol)
        )

    def is_blocked(self, bar_dt_utc: datetime, symbol: str,
                   window_minutes: int = 15) -> bool:
        window = timedelta(minutes=window_minutes)
        for ev in self._relevant(symbol):
            if ev.full_day:
                if ev.dt.date() == bar_dt_utc.date():
                    return True
            else:
                if abs(bar_dt_utc - ev.dt) <= window:
                    return True
        return False

    def upcoming(self, symbol: str, from_dt: datetime,
                 days: int = 7) -> list[NewsEvent]:
        cutoff = from_dt + timedelta(days=days)
        return sorted(
            [e for e in self._relevant(symbol) if from_dt <= e.dt <= cutoff],
            key=lambda e: e.dt,
        )

    def refresh(self):
        self._events.clear()
        self._events.extend(self._fetch_live(self._cache_path))
        log.info(f"NewsFilter refreshed: {len(self._events)} events")

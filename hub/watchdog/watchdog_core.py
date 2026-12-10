"""Pure logic for the hub watchdog: config and silence tracking.

No network or MQTT here, so it can be unit-tested on any machine (tests/test_watchdog_core.py).

A *source* is one MQTT topic that should keep publishing (for example cooling/sensors/array).
It goes *silent* when nothing has arrived on it for `silence_s` (default 120 s), and is *back*
when a message arrives again. The nightly backup is tracked the same way: its "message" is the
finish time written to /var/backups/influx/latest/COMPLETED, and it is silent once that is older
than `max_age_h`.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Source:
    name: str
    topic: str            # exact topic, no wildcards
    silence_s: float


@dataclass(frozen=True)
class WatchdogConfig:
    sources: tuple[Source, ...]
    check_every_s: float = 10.0
    backup_file: str = ""             # empty = backup not checked
    backup_max_age_h: float = 26.0

    def __post_init__(self) -> None:
        topics = [s.topic for s in self.sources]
        if len(set(topics)) != len(topics):
            raise ValueError("each topic may be watched only once")
        for s in self.sources:
            if "+" in s.topic or "#" in s.topic:
                raise ValueError(f"{s.name}: topic must be exact, got {s.topic!r}")
            if not s.silence_s > 0:
                raise ValueError(f"{s.name}: silence_s must be > 0")
        if not self.check_every_s > 0:
            raise ValueError("check_every_s must be > 0")


def load_config(path: str | Path) -> WatchdogConfig:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    default_silence = float(raw.get("silence_s", 120))
    sources = tuple(
        Source(name, s["topic"], float(s.get("silence_s", default_silence)))
        for name, s in raw.get("sources", {}).items()
        if s.get("enabled", True)
    )
    backup = raw.get("backup", {})
    return WatchdogConfig(
        sources=sources,
        check_every_s=float(raw.get("check_every_s", 10)),
        backup_file=backup.get("file", ""),
        backup_max_age_h=float(backup.get("max_age_h", 26)),
    )


@dataclass(frozen=True)
class Event:
    kind: str       # "silent" or "back"
    name: str
    gap_s: float    # silent: time since the last message; back: length of the outage

    def text(self) -> str:
        if self.kind == "silent":
            return f"{self.name} silent for {fmt_duration(self.gap_s)}"
        return f"{self.name} back after {fmt_duration(self.gap_s)}"


@dataclass
class _State:
    limit_s: float
    last: float
    silent: bool = False
    heard: bool = False       # until the first message, `last` is the watchdog's start time
    outage_s: float = 0.0     # while silent: gap from the last message before it to the next one


@dataclass
class Tracker:
    """Last-seen times per name; check() reports each silent/back transition once.

    Every name starts as if heard at `start`, so a source that never publishes at all is
    reported `limit` seconds after the watchdog starts. The first seen() may be older than `start`
    (the backup file's time), and then counts from there.
    """
    start: float
    _states: dict[str, _State] = field(default_factory=dict)

    def watch(self, name: str, limit_s: float) -> None:
        self._states[name] = _State(limit_s, self.start)

    def seen(self, name: str, t: float) -> None:
        st = self._states.get(name)
        if st is None or (st.heard and t <= st.last):
            return
        if st.silent:
            st.outage_s = max(t - st.last, 0.0)
        st.last, st.heard = t, True

    def check(self, now: float) -> list[Event]:
        events = []
        for name, st in self._states.items():
            gap = now - st.last
            if not st.silent and gap > st.limit_s:
                st.silent = True
                events.append(Event("silent", name, gap))
            elif st.silent and gap <= st.limit_s:
                st.silent = False
                events.append(Event("back", name, st.outage_s))
        return events

    def silent(self) -> list[str]:
        return [n for n, st in self._states.items() if st.silent]


def fmt_duration(s: float) -> str:
    s = int(round(s))
    if s < 120:
        return f"{s} s"
    if s < 7200:
        return f"{s // 60} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"

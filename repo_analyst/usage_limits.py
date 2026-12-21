"""Limit model-backed actions on the public Render deployment."""

from collections import deque
from ipaddress import IPv6Address, ip_address, ip_network
from math import ceil
from threading import Lock
from time import monotonic
from typing import Literal


Action = Literal["analysis", "planning"]
_DAY = 24 * 60 * 60
_LABELS = {"analysis": "analysis starts", "planning": "plan requests"}


class UsageLimitError(ValueError):
    """Reject a model-backed action that cannot be charged to the visitor's quota."""


class PublicUsageLimiter:
    """Track rolling daily quotas by IPv4 address or IPv6 network within one process."""

    def __init__(self, *, analysis_limit: int, planning_limit: int) -> None:
        """Set the separate analysis and planning budgets for each visitor address."""
        self.analysis_limit = analysis_limit
        self.planning_limit = planning_limit
        self._events: deque[tuple[float, tuple[str, Action]]] = deque()
        self._usage: dict[tuple[str, Action], deque[float]] = {}
        self._lock = Lock()

    def check(self, visitor_ip: str, action: Action) -> None:
        """Charge one permitted action and release counters outside the 24-hour window."""
        try:
            address = ip_address(visitor_ip.strip())
        except ValueError:
            raise UsageLimitError("Could not identify this visitor. Open the public Render URL and try again.") from None
        if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        network = str(ip_network((address, 64), strict=False)) if address.version == 6 else str(address)
        key = (network, action)
        limit = self.analysis_limit if action == "analysis" else self.planning_limit

        with self._lock:
            now = monotonic()
            while self._events and self._events[0][0] <= now - _DAY:
                _, expired = self._events.popleft()
                self._usage[expired].popleft()
                if not self._usage[expired]:
                    del self._usage[expired]

            usage = self._usage.setdefault(key, deque())
            if len(usage) >= limit:
                minutes = ceil((usage[0] + _DAY - now) / 60)
                amount, unit = (ceil(minutes / 60), "hour") if minutes >= 60 else (minutes, "minute")
                delay = f"{amount} {unit}{'s' if amount != 1 else ''}"
                raise UsageLimitError(
                    f"This IP has reached the limit of {limit} {_LABELS[action]} in 24 hours. Try again in about {delay}."
                )
            usage.append(now)
            self._events.append((now, key))

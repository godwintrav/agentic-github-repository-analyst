from concurrent.futures import ThreadPoolExecutor

import pytest

from repo_analyst import usage_limits
from repo_analyst.usage_limits import PublicUsageLimiter, UsageLimitError


def test_limits_expire_incrementally_and_normalize_ip_addresses(monkeypatch):
    """Return slots as each request ages out and group addresses by visitor network."""
    now = 0
    monkeypatch.setattr(usage_limits, "monotonic", lambda: now)
    limiter = PublicUsageLimiter(analysis_limit=2, planning_limit=1)
    limiter.check("192.0.2.1", "analysis")
    now = 12 * 60 * 60
    limiter.check("::ffff:192.0.2.1", "analysis")
    with pytest.raises(UsageLimitError, match="Try again in about 12 hours"):
        limiter.check("192.0.2.1", "analysis")

    now = 24 * 60 * 60
    limiter.check("192.0.2.1", "analysis")
    with pytest.raises(UsageLimitError, match="limit of 2"):
        limiter.check("192.0.2.1", "analysis")
    limiter.check("192.0.2.1", "planning")

    limiter.check("2001:db8:1:2::1", "planning")
    with pytest.raises(UsageLimitError, match="limit of 1"):
        limiter.check("2001:db8:1:2::2", "planning")
    limiter.check("2001:db8:1:3::1", "planning")


def test_concurrent_requests_obey_the_same_limit():
    """Reserve each available slot at most once when multiple requests race."""
    limiter = PublicUsageLimiter(analysis_limit=3, planning_limit=12)

    def try_start(_):
        """Report whether the shared address could start an analysis."""
        try:
            limiter.check("192.0.2.1", "analysis")
        except UsageLimitError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(try_start, range(20))) == 3

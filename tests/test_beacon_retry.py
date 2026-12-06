"""A transient transport error on a watchdog read is retried; a write never is."""

import httpx
import pytest

from gpu4agents.core import beacon
from gpu4agents.core.beacon import WatchdogClient, WatchdogUnavailable


class _Reply:
    status_code = 200
    text = "{}"

    def json(self):
        return {"ok": True}


def _flaky(failures: int, calls: list):
    def request(method, url, **kwargs):
        calls.append(method)
        if len(calls) <= failures:
            raise httpx.ReadTimeout("timed out")
        return _Reply()

    return request


def test_a_read_survives_one_timeout(monkeypatch):
    calls: list = []
    monkeypatch.setattr(beacon.httpx, "request", _flaky(1, calls))
    monkeypatch.setattr(beacon, "READ_RETRY_PAUSE_S", 0)
    c = WatchdogClient("http://x", "t")
    c.read_attempts = beacon.READ_ATTEMPTS
    assert c._request("GET", "/state") == {"ok": True}
    assert calls == ["GET", "GET"]


def test_a_read_gives_up_after_the_attempts(monkeypatch):
    calls: list = []
    monkeypatch.setattr(beacon.httpx, "request", _flaky(99, calls))
    monkeypatch.setattr(beacon, "READ_RETRY_PAUSE_S", 0)
    c = WatchdogClient("http://x", "t")
    c.read_attempts = beacon.READ_ATTEMPTS
    with pytest.raises(WatchdogUnavailable):
        c._request("GET", "/state")
    assert len(calls) == beacon.READ_ATTEMPTS


def test_a_write_is_never_repeated(monkeypatch):
    calls: list = []
    monkeypatch.setattr(beacon.httpx, "request", _flaky(1, calls))
    c = WatchdogClient("http://x", "t")
    c.read_attempts = beacon.READ_ATTEMPTS
    with pytest.raises(WatchdogUnavailable):
        c._request("POST", "/jobs", {"a": 1})
    assert calls == ["POST"]


def test_by_default_a_read_is_tried_once(monkeypatch):
    calls: list = []
    monkeypatch.setattr(beacon.httpx, "request", _flaky(1, calls))
    with pytest.raises(WatchdogUnavailable):
        WatchdogClient("http://x", "t")._request("GET", "/state")
    assert calls == ["GET"]

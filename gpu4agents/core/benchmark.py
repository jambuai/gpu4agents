"""Measure a served model's real decode throughput against the estimate.

`gpu recommend` prints a memory-bound *estimate* of single-stream tok/s. This
turns the estimate into a measurement: send a few decode requests to the live
endpoint, time them, and report tokens per second so the user can confirm the
sizing on the card they actually rented. Pure summary math (`summarize`) is
separated from the HTTP so it tests without a network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class BenchmarkResult:
    requests: int
    total_output_tokens: int
    total_seconds: float
    tok_s: float  # output tokens / wall time, averaged over the requests
    per_request_tok_s: list[float] = field(default_factory=list)
    estimate_tok_s: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "requests": self.requests,
            "total_output_tokens": self.total_output_tokens,
            "total_seconds": round(self.total_seconds, 3),
            "tok_s": round(self.tok_s, 1),
            "per_request_tok_s": [round(x, 1) for x in self.per_request_tok_s],
            "estimate_tok_s": self.estimate_tok_s,
        }


def summarize(
    samples: list[tuple[int, float]], estimate_tok_s: Optional[float] = None
) -> BenchmarkResult:
    """Build a result from ``(output_tokens, seconds)`` samples.

    tok/s is the mean of each request's own rate, so one slow request does not
    get hidden by many fast ones. A sample with no output or no elapsed time is
    dropped (it carries no rate), and all-dropped raises.
    """
    rates: list[float] = []
    total_tokens = 0
    total_seconds = 0.0
    for tokens, seconds in samples:
        total_tokens += max(0, tokens)
        total_seconds += max(0.0, seconds)
        if tokens > 0 and seconds > 0:
            rates.append(tokens / seconds)
    if not rates:
        raise ValueError("no usable benchmark samples (every request was empty or instant)")
    return BenchmarkResult(
        requests=len(rates),
        total_output_tokens=total_tokens,
        total_seconds=total_seconds,
        tok_s=sum(rates) / len(rates),
        per_request_tok_s=rates,
        estimate_tok_s=estimate_tok_s,
    )


def http_decode_request(
    base_url: str, api_key: Optional[str], model: str, prompt: str,
    max_tokens: int, timeout: float = 180.0,
) -> tuple[int, float]:
    """One decode request to an OpenAI-compatible endpoint; returns
    ``(completion_tokens, seconds)``. ``base_url`` is the endpoint root (the
    ``/v1`` is added here). Kept thin so the engine can inject a fake instead."""
    import time

    import httpx

    url = base_url.rstrip("/") + "/v1/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0.0, "stream": False}
    start = time.perf_counter()
    resp = httpx.post(url, json=body, headers=headers, timeout=timeout)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    data = resp.json()
    tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return tokens, elapsed


def run_benchmark(
    request_once: Callable[[], tuple[int, float]],
    requests: int = 3,
    estimate_tok_s: Optional[float] = None,
) -> BenchmarkResult:
    """Call ``request_once`` ``requests`` times and summarize. ``request_once``
    returns ``(output_tokens, seconds)`` for one decode request; keeping the HTTP
    behind that callable is what lets this be tested without a server."""
    if requests < 1:
        raise ValueError("requests must be >= 1")
    samples = [request_once() for _ in range(requests)]
    return summarize(samples, estimate_tok_s=estimate_tok_s)

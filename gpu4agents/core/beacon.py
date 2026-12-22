"""Client for the remote lifecycle watchdog.

The watchdog is the authority on activity: it holds the heartbeat state and
performs the shutdown. The CLI only reports activity to it and reads it back.
Every call is best-effort - losing the watchdog must never break a workload,
and an unreachable watchdog is surfaced as a warning, not a crash.
"""

from __future__ import annotations

import time
from typing import Any, Optional
from urllib.parse import quote

import httpx

from .errors import JambuError

READ_ATTEMPTS = 3  # what a caller opts into with `client.read_attempts`; the default is one try
READ_RETRY_PAUSE_S = 2.0


class WatchdogUnavailable(JambuError):
    """The remote watchdog could not be reached."""


class WatchdogClient:
    def __init__(self, base_url: str, token: Optional[str], timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.read_attempts = 1

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Jambu-Token": self.token} if self.token else {}

    # -- transport ----------------------------------------------------------

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        # A read is safe to repeat: a single timeout through a provider's port
        # proxy right after boot must not fail a whole setup. A write is not
        # repeated (a second job submit would start a second server).
        attempts = max(1, self.read_attempts) if method.upper() == "GET" else 1
        for attempt in range(1, attempts + 1):
            try:
                response = httpx.request(
                    method,
                    url,
                    json=payload,
                    headers=self.headers,
                    timeout=self.timeout,
                )
                break
            except httpx.HTTPError as exc:
                if attempt == attempts:
                    raise WatchdogUnavailable(f"watchdog unreachable at {url}: {exc}") from exc
                time.sleep(READ_RETRY_PAUSE_S)
        if response.status_code == 401:
            raise WatchdogUnavailable("watchdog rejected the control token")
        if response.status_code >= 400:
            raise WatchdogUnavailable(
                f"watchdog returned {response.status_code}: {response.text[:200]}"
            )
        try:
            return response.json()
        except ValueError:
            return {}

    def try_request(self, method: str, path: str, payload: Optional[dict] = None) -> Optional[dict]:
        try:
            return self._request(method, path, payload)
        except WatchdogUnavailable:
            return None

    # -- routes -------------------------------------------------------------

    def ping(self) -> bool:
        try:
            self._request("GET", "/health")
            return True
        except WatchdogUnavailable:
            return False

    def state(self) -> dict[str, Any]:
        return self._request("GET", "/state")

    def try_state(self) -> Optional[dict[str, Any]]:
        return self.try_request("GET", "/state")

    def events(self, limit: int = 100) -> list[dict[str, Any]]:
        data = self.try_request("GET", f"/events?limit={limit}") or {}
        return data.get("events", [])

    def logs(self, name: str = "runtime", lines: int = 200) -> list[str]:
        """Tail of an instance log (runtime | onstart | watchdog).

        Raises WatchdogUnavailable, so a caller can tell "empty" from "unreachable".
        """
        data = self._request("GET", f"/logs?name={quote(name)}&lines={int(lines)}")
        return [str(line) for line in data.get("lines") or []]

    def identify(
        self,
        instance_id: str,
        hourly_cost_usd: Optional[float] = None,
        policy: Optional[dict] = None,
    ) -> Optional[dict]:
        body: dict[str, Any] = {
            "instance_id": instance_id,
            "hourly_cost_usd": hourly_cost_usd,
        }
        if policy:
            body["policy"] = dict(policy)
        return self.try_request("POST", "/identify", body)

    def activity(self) -> Optional[dict]:
        return self.try_request("POST", "/activity")

    def mark_starting(self) -> Optional[dict]:
        return self.try_request("POST", "/starting")

    def mark_ready(self) -> Optional[dict]:
        return self.try_request("POST", "/ready")

    def workload_start(self, workload_id: str, label: str = "") -> Optional[dict]:
        return self.try_request(
            "POST", "/workload/start", {"id": workload_id, "label": label}
        )

    def workload_heartbeat(self, workload_id: str) -> Optional[dict]:
        return self.try_request("POST", "/workload/heartbeat", {"id": workload_id})

    def workload_end(
        self, workload_id: str, returncode: Optional[int], state: Optional[str] = None
    ) -> Optional[dict]:
        return self.try_request(
            "POST",
            "/workload/end",
            {"id": workload_id, "returncode": returncode, "state": state},
        )

    def lock(self, ttl_seconds: Optional[float], reason: str = "") -> dict:
        return self._request("POST", "/lock", {"ttl_seconds": ttl_seconds, "reason": reason})

    def set_deadline(self, until: float) -> dict:
        return self._request("POST", "/deadline", {"until": until})

    def unlock(self, reason: str = "manual") -> dict:
        return self._request("POST", "/unlock", {"reason": reason})

    def ensure_extension(self, name: str, source: str) -> bool:
        """Load ``source`` as extension ``name`` unless this version already runs.

        False when the watchdog is unreachable or predates extensions.
        """
        import base64
        import hashlib
        import zlib

        state = self.try_state()
        if state is None or "extensions" not in state:
            return False
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        if (state.get("extensions") or {}).get(name) == digest:
            return True
        payload = base64.b64encode(zlib.compress(source.encode(), 9)).decode()
        return self.try_request("POST", "/extend", {"name": name, "source": payload}) is not None

    def fetch_start(self, request: dict) -> Optional[dict]:
        return self.try_request("POST", "/fetch", request)

    def fetch_status(self) -> Optional[dict]:
        return self.try_request("GET", "/fetch")

    def shutdown(self, action: str = "stop", reason: str = "manual") -> Optional[dict]:
        return self.try_request("POST", "/shutdown", {"action": action, "reason": reason})

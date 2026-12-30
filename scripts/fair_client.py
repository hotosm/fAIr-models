"""The fAIr API client and command helpers that scripts/try.py and scripts/staging_preview.py share."""

import subprocess
import time
from pathlib import Path
from typing import Any

import httpx


class StepError(Exception):
    pass


def require(condition: object, message: str) -> None:
    if not condition:
        raise StepError(message)


def run(*command: str, cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if result.returncode != 0:
        detail = result.stderr.strip()[-600:]
        raise StepError(f"`{' '.join(command[:4])} ...` exited {result.returncode}: {detail}")
    return result.stdout.strip()


def wait_for_http(url: str, timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=5).status_code == 200:
                return
        except httpx.TransportError:  # the container is still starting; retry until the deadline
            pass
        time.sleep(5)
    raise StepError(f"{url} did not answer 200 within {timeout_seconds}s")


class FairApi:
    def __init__(self, base_url: str, token: str, survives_restarts: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.survives_restarts = survives_restarts
        self.http = httpx.Client(
            base_url=f"{self.base_url}/api/v1",
            headers={"Authorization": f"Bearer {token}"},
            timeout=120.0,
        )

    def get(self, path: str) -> Any:
        return self._json(self.http.get(path))

    def post(self, path: str, payload: dict | None = None, **kwargs: Any) -> Any:
        return self._json(self.http.post(path, json=payload, **kwargs))

    def wait(self, path: str, finished: set[str], timeout_seconds: int) -> dict:
        deadline = time.monotonic() + timeout_seconds
        while (record := self.poll(path) if self.survives_restarts else self.get(path))["status"] not in finished:
            require(time.monotonic() < deadline, f"{path} still {record['status']}")
            time.sleep(10)
        return record

    def poll(self, path: str) -> dict:
        try:
            response = self.http.get(path)
        except httpx.TransportError:  # the server restarts; keep polling until the deadline
            return {"status": "unreachable"}
        # A shared fAIr answers 5xx while another change restarts its backend.
        if response.status_code >= 500:
            return {"status": f"HTTP {response.status_code}"}
        return self._json(response)

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        if response.is_error:
            raise StepError(f"HTTP {response.status_code} {response.url}: {response.text[:300]}")
        return response.json()

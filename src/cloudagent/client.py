from __future__ import annotations

import asyncio
import time

import httpx


class CloudClient:
    """Thin transport adapter. No agent loop, product kernel or hidden policy lives here."""

    def __init__(self, url: str, token: str):
        self.http = httpx.AsyncClient(base_url=url, headers={"Authorization": "Bearer " + token},
                                      timeout=10, follow_redirects=False, trust_env=False)

    async def request(self, method: str, path: str, **kwargs):
        response = await self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def create(self, request: dict) -> dict:
        for attempt in range(3):
            try:
                return await self.request("POST", "/v1/runs", json=request)
            except httpx.TransportError:
                if attempt == 2:
                    raise
                # Only the identical idempotent create is retried automatically.
                await asyncio.sleep(0.1 * (attempt + 1))
        raise AssertionError("unreachable")

    async def wait(self, run_id: str, timeout: float = 300) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                result = await self.request("GET", f"/v1/runs/{run_id}")
                if result["state"] == "SEALED":
                    return result
            except httpx.TransportError:
                pass  # polling is read-only and reconnectable
            await asyncio.sleep(0.1)
        raise TimeoutError(f"Run {run_id} is not sealed; remote execution may still require reconciliation")

    async def close(self):
        await self.http.aclose()

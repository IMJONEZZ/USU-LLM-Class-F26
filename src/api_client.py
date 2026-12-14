"""HTTP client for the deployed Modal speculative-decoding FastAPI service."""

from __future__ import annotations

import os
from typing import Any

import httpx

from src.schemas import (
    DecodingMode,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

DEFAULT_API_TIMEOUT = 180.0


class SpeculativeApiError(RuntimeError):
    """Raised when the remote FastAPI service returns an error or cannot be reached."""


def get_api_base_url(override: str | None = None) -> str:
    """Resolve the Modal API base URL from override or ``MODAL_API_URL`` env var."""
    url = (override or os.environ.get("MODAL_API_URL", "")).strip().rstrip("/")
    if not url:
        raise SpeculativeApiError(
            "MODAL_API_URL is not configured. Deploy the Modal API or pass --api-url."
        )
    return url


class SpeculativeApiClient:
    """Thin synchronous httpx client wrapping ``/health`` and ``/generate``."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = DEFAULT_API_TIMEOUT,
        http_client: Any | None = None,
    ) -> None:
        cleaned = base_url.strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must be non-empty")
        self.base_url = cleaned
        self.timeout = timeout
        self._http_client = http_client

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            if self._http_client is not None:
                resp = self._http_client.request(
                    method, url, timeout=self.timeout, **kwargs
                )
            else:
                with httpx.Client(
                    timeout=self.timeout, follow_redirects=True
                ) as client:
                    resp = client.request(method, url, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text.strip() or str(exc)
            raise SpeculativeApiError(
                f"API returned HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise SpeculativeApiError(
                f"Failed to connect to Modal API at {self.base_url}: {exc}"
            ) from exc

    def health(self) -> HealthResponse:
        """Fetch service health, GPU metadata, and active router policy."""
        data = self._request("GET", "/health")
        return HealthResponse.model_validate(data)

    def generate(
        self,
        prompt: str,
        *,
        mode: DecodingMode = "auto",
        k: int | None = None,
        max_new_tokens: int = 180,
        do_sample: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.9,
        system_prompt: str | None = None,
    ) -> GenerateResponse:
        """Call ``POST /generate`` and return the validated response."""
        payload = GenerateRequest(
            prompt=prompt,
            mode=mode,
            k=k,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            system_prompt=system_prompt,
        ).model_dump()
        data = self._request("POST", "/generate", json=payload)
        return GenerateResponse.model_validate(data)

"""Unit tests for the FastAPI HTTP client using mocked httpx responses."""

import httpx
import pytest

from src.api_client import (
    SpeculativeApiClient,
    SpeculativeApiError,
    get_api_base_url,
)


def _sample_health_payload() -> dict:
    return {
        "status": "ok",
        "gpu": "NVIDIA L4 (24 GB)",
        "dtype": "bfloat16",
        "target_model": "Qwen/Qwen2.5-3B-Instruct",
        "draft_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "router_policy": {"urdu_script_threshold": 0.25},
    }


def _sample_generate_payload() -> dict:
    return {
        "text": "Solar panels convert light into electrical current.",
        "stats": {
            "prompt_tokens": 30,
            "generated_tokens": 10,
            "output_chars": 50,
            "latency_seconds": 0.25,
            "tokens_per_sec": 40.0,
            "chars_per_sec": 200.0,
            "tokens_per_char": 0.2,
            "sampling_method": "greedy",
        },
        "routing": {
            "requested_mode": "auto",
            "resolved_path": "speculative",
            "k": 4,
            "detected_language": "en",
            "arabic_script_ratio": 0.0,
            "reason": "Auto-routed en prompt to speculative decoding.",
        },
        "models": {
            "target": "Qwen/Qwen2.5-3B-Instruct",
            "draft": "Qwen/Qwen2.5-0.5B-Instruct",
        },
    }


def test_get_api_base_url(monkeypatch):
    monkeypatch.delenv("MODAL_API_URL", raising=False)
    with pytest.raises(SpeculativeApiError, match="MODAL_API_URL"):
        get_api_base_url()

    assert get_api_base_url("https://example.modal.run/") == "https://example.modal.run"

    monkeypatch.setenv("MODAL_API_URL", "https://env.modal.run/")
    assert get_api_base_url() == "https://env.modal.run"


def test_client_health_and_generate():
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(200, json=_sample_health_payload())
        return httpx.Response(200, json=_sample_generate_payload())

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = SpeculativeApiClient(
            "https://demo.modal.run/", http_client=http_client
        )
        health = client.health()
        assert health.status == "ok"
        assert "L4" in health.gpu

        resp = client.generate("Explain solar panels.", mode="auto", max_new_tokens=64)
        assert resp.routing.resolved_path == "speculative"
        assert resp.stats.tokens_per_sec == 40.0

    assert seen == [("GET", "/health"), ("POST", "/generate")]


def test_client_default_httpx_context_and_errors(monkeypatch):
    with pytest.raises(ValueError, match="non-empty"):
        SpeculativeApiClient("   ")

    # Test real httpx.Client instantiation path via monkeypatched MockTransport
    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_health_payload())

    real_client_cls = httpx.Client

    def patched_client(*args, **kwargs):
        return real_client_cls(transport=httpx.MockTransport(ok_handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", patched_client)
    direct = SpeculativeApiClient("https://demo.modal.run")
    assert direct.health().status == "ok"

    # HTTP status error
    err_transport = httpx.MockTransport(
        lambda _req: httpx.Response(503, text="Container warming up")
    )
    with (
        real_client_cls(transport=err_transport) as err_http,
        pytest.raises(SpeculativeApiError, match="HTTP 503"),
    ):
        SpeculativeApiClient("https://demo.modal.run", http_client=err_http).health()

    # Network error
    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    net_transport = httpx.MockTransport(fail_handler)
    with (
        real_client_cls(transport=net_transport) as net_http,
        pytest.raises(SpeculativeApiError, match="Failed to connect"),
    ):
        SpeculativeApiClient("https://demo.modal.run", http_client=net_http).health()

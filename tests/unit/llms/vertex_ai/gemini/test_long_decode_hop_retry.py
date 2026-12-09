import json
import math
from collections.abc import Callable, Sequence
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.vertex_ai.gemini.long_decode import (
    HOP_RETRIES_ENV,
    HOP_RETRY_BASE_SECONDS_ENV,
    hop_retry_delays,
)

MODEL: Final = "gemini/gemini-3.8-flash"
MESSAGES: Final = ({"role": "user", "content": "Prove it"},)

HOP_1: Final = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "hello"}]},
            "finishReason": "CONTINUATION",
            "continuationToken": "dG9rLTE=",
        }
    ],
    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 30, "totalTokenCount": 40},
}
HOP_2: Final = {
    "candidates": [{"content": {"role": "model", "parts": [{"text": " world"}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20, "totalTokenCount": 30},
}
STREAM_FIRST_CHUNK: Final = {"candidates": [{"content": {"role": "model", "parts": [{"text": "hel"}]}}]}
STREAM_HOP_1_END: Final = {
    "candidates": [{**HOP_1["candidates"][0], "content": {"role": "model", "parts": [{"text": "lo"}]}}],
    "usageMetadata": HOP_1["usageMetadata"],
}


def _refused(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": status}})


def _sse(*chunks: dict[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(chunk)}\r\n\r\n" for chunk in chunks).encode(),
        headers={"content-type": "text/event-stream"},
    )


def _replay(hops: Sequence[httpx.Response], sent: list[dict[str, object]]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return hops[len(sent) - 1]

    return handler


def _retrying(monkeypatch: pytest.MonkeyPatch, retries: int) -> None:
    monkeypatch.setenv(HOP_RETRIES_ENV, str(retries))
    monkeypatch.setenv(HOP_RETRY_BASE_SECONDS_ENV, "0")


async def _unary(is_async: bool, hops: Sequence[httpx.Response], sent: list[dict[str, object]]):
    kwargs: Final = {"model": MODEL, "messages": list(MESSAGES), "max_tokens": 100_000, "api_key": "fake-gemini-key"}
    if is_async:
        return await litellm.acompletion(
            **kwargs, client=AsyncHTTPHandler(transport=httpx.MockTransport(_replay(hops, sent)))
        )
    return litellm.completion(
        **kwargs, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_replay(hops, sent))))
    )


async def _stream(is_async: bool, hops: Sequence[httpx.Response], sent: list[dict[str, object]]) -> list:
    kwargs: Final = {
        "model": MODEL,
        "messages": list(MESSAGES),
        "max_tokens": 100_000,
        "stream": True,
        "api_key": "fake-gemini-key",
    }
    if is_async:
        stream: Final = await litellm.acompletion(
            **kwargs, client=AsyncHTTPHandler(transport=httpx.MockTransport(_replay(hops, sent)))
        )
        return [chunk async for chunk in stream]
    return list(
        litellm.completion(
            **kwargs, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_replay(hops, sent))))
        )
    )


def _stream_text(chunks: list) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)


def _stream_finish_reasons(chunks: list) -> list[str]:
    return [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_unary_continuation_hop_refused_with_a_retryable_status_is_sent_again_and_the_answer_completes(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, status: int
):
    _retrying(monkeypatch, 2)
    sent: Final[list[dict[str, object]]] = []
    hops: Final = (httpx.Response(200, json=HOP_1), _refused(status), httpx.Response(200, json=HOP_2))

    response: Final = await _unary(is_async, hops, sent)

    assert len(sent) == 3
    assert sent[2] == sent[1] == {**sent[0], "continuationToken": "dG9rLTE="}
    assert response.choices[0].message.content == "hello world"
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.completion_tokens == 50


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_streaming_continuation_hop_refused_with_429_is_opened_again_and_the_stream_completes(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
):
    _retrying(monkeypatch, 2)
    sent: Final[list[dict[str, object]]] = []
    hops: Final = (_sse(STREAM_FIRST_CHUNK, STREAM_HOP_1_END), _refused(429), _refused(429), _sse(HOP_2))

    chunks: Final = await _stream(is_async, hops, sent)

    assert len(sent) == 4
    assert sent[3] == sent[1] == {**sent[0], "continuationToken": "dG9rLTE="}
    assert _stream_text(chunks) == "hello world"
    assert _stream_finish_reasons(chunks) == ["stop"]


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_continuation_hop_still_refused_after_every_retry_returns_the_answer_so_far_with_its_token(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
):
    _retrying(monkeypatch, 2)
    sent: Final[list[dict[str, object]]] = []
    hops: Final = (httpx.Response(200, json=HOP_1), _refused(429), _refused(429), _refused(429))

    response: Final = await _unary(is_async, hops, sent)

    assert len(sent) == 4
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].finish_reason == "length"
    assert response.choices[0].message.provider_specific_fields["continuation_token"] == "dG9rLTE="


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_streaming_continuation_hop_still_refused_after_every_retry_ends_with_length_and_the_token(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
):
    _retrying(monkeypatch, 1)
    sent: Final[list[dict[str, object]]] = []
    hops: Final = (_sse(STREAM_FIRST_CHUNK, STREAM_HOP_1_END), _refused(429), _refused(429))

    chunks: Final = await _stream(is_async, hops, sent)

    assert len(sent) == 3
    assert _stream_text(chunks) == "hello"
    assert _stream_finish_reasons(chunks) == ["length"]


@pytest.mark.parametrize("status", [400, 401, 403, 404])
@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.asyncio
async def test_continuation_hop_refused_with_a_status_that_will_not_change_is_never_sent_again(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, status: int
):
    _retrying(monkeypatch, 3)
    sent: Final[list[dict[str, object]]] = []
    hops: Final = (httpx.Response(200, json=HOP_1), _refused(status))

    response: Final = await _unary(is_async, hops, sent)

    assert len(sent) == 2
    assert response.choices[0].message.content == "hello"
    assert response.choices[0].finish_reason == "length"


@pytest.mark.parametrize("retries", [None, "", "0", "-1", "many"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_continuation_hop_is_sent_once_unless_retries_are_configured(
    monkeypatch: pytest.MonkeyPatch, stream: bool, retries: str | None
):
    if retries is None:
        monkeypatch.delenv(HOP_RETRIES_ENV, raising=False)
    else:
        monkeypatch.setenv(HOP_RETRIES_ENV, retries)
    monkeypatch.setenv(HOP_RETRY_BASE_SECONDS_ENV, "0")
    sent: Final[list[dict[str, object]]] = []
    first: Final = _sse(STREAM_FIRST_CHUNK, STREAM_HOP_1_END) if stream else httpx.Response(200, json=HOP_1)

    answer: Final = await (_stream if stream else _unary)(True, (first, _refused(429)), sent)

    assert len(sent) == 2
    assert hop_retry_delays() == ()
    assert answer is not None


@pytest.mark.parametrize(
    ("retries", "base", "delays"),
    [
        ("6", None, (5.0, 10.0, 20.0, 40.0, 60.0, 60.0)),
        ("3", "1.5", (1.5, 3.0, 6.0)),
        ("2", "0", (0.0, 0.0)),
        ("2", "-4", (5.0, 10.0)),
        ("2", "nan", (5.0, 10.0)),
        ("2", "inf", (60.0, 60.0)),
        ("2", "soon", (5.0, 10.0)),
        ("500", "0", (0.0,) * 10),
    ],
)
def test_retry_delays_double_from_the_base_up_to_a_minute_and_stop_at_ten_retries(
    monkeypatch: pytest.MonkeyPatch, retries: str, base: str | None, delays: tuple[float, ...]
):
    monkeypatch.setenv(HOP_RETRIES_ENV, retries)
    if base is None:
        monkeypatch.delenv(HOP_RETRY_BASE_SECONDS_ENV, raising=False)
    else:
        monkeypatch.setenv(HOP_RETRY_BASE_SECONDS_ENV, base)

    assert hop_retry_delays() == delays
    assert all(math.isfinite(delay) for delay in hop_retry_delays())

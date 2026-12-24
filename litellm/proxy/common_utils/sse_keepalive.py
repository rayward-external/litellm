import asyncio
import contextlib
import json
import math
import time
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Final

import anyio

from litellm._logging import verbose_proxy_logger
from litellm.constants import STREAM_SSE_KEEPALIVE_PING_CHUNK

ANTHROPIC_PING_SSE_CHUNK: Final = STREAM_SSE_KEEPALIVE_PING_CHUNK
UPSTREAM_IDLE_SSE_ERROR_TYPE: Final = "timeout_error"
SSE_COMMENT_PING: Final = ": ping\n\n"
SSE_COMMENT_PING_BYTES: Final = SSE_COMMENT_PING.encode()
# The byte form of proxy_server._SSE_FRAME_DELIMITERS, CR-only included: SSE
# terminates a line with CRLF, LF or CR, so a blank line is any of these three.
_SSE_FRAME_DELIMITERS: Final = (b"\r\n\r\n", b"\n\n", b"\r\r")
_SSE_DELIMITER_LOOKBACK: Final = max(len(delimiter) for delimiter in _SSE_FRAME_DELIMITERS)
SSE_STREAM_START_TAIL: Final = b"\n\n"
_SSE_MEDIA_TYPE: Final = "text/event-stream"


def coerce_keepalive_interval(ping_interval_seconds: float | str | None) -> float | None:
    if ping_interval_seconds is None:
        return None
    try:
        interval: Final = float(ping_interval_seconds)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(interval) or interval <= 0:
        return None
    return interval


def keepalive_ping_has_fired(elapsed_seconds: float, ping_interval_seconds: float | str | None) -> bool:
    """Whether a keepalive ping has already gone out, which flushes the response headers.

    A caller that discovers a failure after that point cannot raise its way to the client, since
    the status line is already on the wire. With pings disabled nothing flushes early, so a raise
    still carries its real status.
    """
    interval: Final = coerce_keepalive_interval(ping_interval_seconds)
    return interval is not None and elapsed_seconds >= interval


def anthropic_upstream_idle_sse_chunk(max_upstream_idle_seconds: float) -> str:
    """Terminal Anthropic ``error`` event for a stream ended by the upstream-idle cap.

    This fires mid-stream, once a ping or a chunk has flushed the response
    status, so the failure can no longer be raised - it has to travel as a
    frame. Shaped like the ``error`` events this proxy already emits for a failure
    discovered after the headers flushed (``guardrails.anthropic_sse``), for the
    same reason ``ping_chunk`` defaults to Anthropic's own ping: that is the
    protocol the caller which enables this cap speaks.
    """
    message: Final = f"upstream produced no output for {max_upstream_idle_seconds:g}s; ending the stream"
    return (
        f'event: error\ndata: {{"type": "error", "error": '
        f'{{"type": "{UPSTREAM_IDLE_SSE_ERROR_TYPE}", "message": {json.dumps(message)}}}}}\n\n'
    )


@dataclass(frozen=True, slots=True)
class UpstreamStreamIdentity:
    """Caller-supplied identifiers for the upstream-idle cap's own warning.

    The cap's log line otherwise carries only ``idle_seconds`` and the
    configured cap - no model, provider, deployment or call id (gateway issue
    rayward-internal/llm-gateway-infra#791) - so neither a log-based metric
    nor any downstream join can attribute a firing to a leg. Every field is
    optional: a caller that only has some of this (or none of it, on a route
    that never resolved a deployment) should not be blocked from labelling
    the rest, and the cap must keep firing and keep logging with everything
    ``None``.
    """

    model: str | None = None
    custom_llm_provider: str | None = None
    model_id: str | None = None
    litellm_call_id: str | None = None


def _format_stream_identity(identity: "UpstreamStreamIdentity | None") -> str:
    """Render ``identity`` as a trailing ``" [key=value ...]"``, or ``""``.

    Appended after the cap warning's fixed text rather than woven into it, so
    a log-based metric anchored on the format string's own prefix (the text
    before its first ``%``-substitution) keeps matching whether or not a
    caller ever passes an identity - the two are independent by construction,
    not by coincidence.
    """
    if identity is None:
        return ""
    fields: Final = (
        ("model", identity.model),
        ("custom_llm_provider", identity.custom_llm_provider),
        ("model_id", identity.model_id),
        ("litellm_call_id", identity.litellm_call_id),
    )
    present: Final = tuple(f"{name}={value}" for name, value in fields if value)
    return f" [{' '.join(present)}]" if present else ""


class UpstreamStreamMonitor:
    """The two-way channel between the SSE keepalive wrapper and the stream under it.

    Both directions exist because the wrapper sits on the *processed* stream and
    the thing it is reasoning about is the *provider*:

    - ``record_upstream_activity`` is stamped where the raw provider chunks are
      pulled, below every post-call hook. A hook that withholds output until an
      end-of-stream moderation pass completes (``streaming_buffer_until_moderated``)
      consumes a perfectly healthy upstream while deliberately yielding nothing,
      so silence measured on the processed side is not a statement about the
      provider at all. Reading the stamp instead keeps the cap measuring the one
      thing it claims to.
    - ``ended_by_upstream_idle`` carries the termination the other way. When the
      cap fires it is this proxy, not the client, that ends the stream - but it
      ends it by closing the generator below, whose cancellation path would
      otherwise file the proxy's own timeout as a client disconnect.

    Created only when the cap will actually arm (``upstream_stream_monitor_for``),
    so the default configuration allocates nothing and stamps nothing.
    """

    __slots__ = ("_last_upstream_activity", "ended_by_upstream_idle")

    def __init__(self) -> None:
        # Seeded now rather than at 0: the wrapper takes the later of this and
        # its own restamp, and an epoch-zero seed would simply never win.
        self._last_upstream_activity = time.monotonic()
        self.ended_by_upstream_idle = False

    @property
    def last_upstream_activity(self) -> float:
        """``time.monotonic()`` when the provider last produced a chunk."""
        return self._last_upstream_activity

    def record_upstream_activity(self) -> None:
        self._last_upstream_activity = time.monotonic()


def upstream_stream_monitor_for(
    ping_interval_seconds: float | str | None,
    max_upstream_idle_seconds: float | str | None,
) -> UpstreamStreamMonitor | None:
    """A monitor when this pair of settings will arm the idle cap, else ``None``.

    Keeps the arming rule in one place: the cap needs a value of its own AND the
    keepalive pings whose gap it is measured in, so a caller cannot end up paying
    for the monitor on a stream the cap can never fire on.
    """
    if coerce_keepalive_interval(ping_interval_seconds) is None:
        return None
    if coerce_keepalive_interval(max_upstream_idle_seconds) is None:
        return None
    return UpstreamStreamMonitor()


def _never_holds_the_first_ping() -> bool:
    return False


def _reraise_every_failure(_failure: BaseException) -> None:
    return None


def wrap_sse_stream_with_keepalive_pings(
    stream: AsyncGenerator[str, None],
    ping_interval_seconds: float | str | None,
    ping_chunk: str = ANTHROPIC_PING_SSE_CHUNK,
    max_upstream_idle_seconds: float | str | None = None,
    idle_error_chunk: str | None = None,
    monitor: UpstreamStreamMonitor | None = None,
    identity: UpstreamStreamIdentity | None = None,
    error_frame_after_start: Callable[[BaseException], str | None] = _reraise_every_failure,
    holds_first_ping: Callable[[], bool] = _never_holds_the_first_ping,
) -> AsyncGenerator[str, None]:
    """Fill idle gaps in an SSE stream, including the one before its first chunk.

    ``ping_chunk`` is what gets written into those gaps. It defaults to Anthropic's
    own ``ping`` event because that is the protocol the first caller speaks; a
    stream carrying anything else wants ``SSE_COMMENT_PING``, which is a comment
    every conformant SSE client discards rather than a frame it has to understand.

    ``max_upstream_idle_seconds`` additionally bounds how long the *upstream* may
    produce nothing before the stream is ended with ``idle_error_chunk`` (by
    default the matching Anthropic ``error`` event). Off unless a caller asks for
    it, and necessarily off when pings are disabled, since the gap between two
    pings is where the measurement lives.

    ``monitor`` is that cap's channel to the stream underneath: the caller stamps
    provider activity on it (so a post-call hook that buffers a healthy upstream
    does not read as silence) and the stream's own teardown reads back whether
    the cap, rather than the client, is what ended it.

    ``identity`` labels the cap's own warning line if and when it fires - see
    ``UpstreamStreamIdentity``. Purely cosmetic to the stream itself: nothing
    here reads it except the one log line, so passing it changes no chunk,
    no timing and no termination behaviour.
    A ping ahead of the first chunk sends the response headers. ``holds_first_ping``
    keeps it back while the headers would still describe an attempt that failed.
    """
    interval: Final = coerce_keepalive_interval(ping_interval_seconds)
    if interval is None:
        return stream
    max_idle: Final = coerce_keepalive_interval(max_upstream_idle_seconds)
    return _keepalive_ping_stream(
        stream=stream,
        ping_interval_seconds=interval,
        ping_chunk=ping_chunk,
        max_upstream_idle_seconds=max_idle,
        idle_error_chunk=(
            anthropic_upstream_idle_sse_chunk(max_idle)
            if idle_error_chunk is None and max_idle is not None
            else idle_error_chunk
        ),
        monitor=monitor,
        identity=identity,
        error_frame_after_start=error_frame_after_start,
        holds_first_ping=holds_first_ping,
    )


def _mark_failure_read(pending: asyncio.Future[str] | asyncio.Future[bytes]) -> None:
    """Read a settled read's failure without raising it, so asyncio does not report it as never retrieved."""
    if pending.done() and not pending.cancelled():
        pending.exception()


async def _keepalive_ping_stream(
    stream: AsyncGenerator[str, None],
    ping_interval_seconds: float,
    ping_chunk: str,
    error_frame_after_start: Callable[[BaseException], str | None],
    holds_first_ping: Callable[[], bool],
    max_upstream_idle_seconds: float | None = None,
    idle_error_chunk: str | None = None,
    monitor: UpstreamStreamMonitor | None = None,
    identity: UpstreamStreamIdentity | None = None,
) -> AsyncGenerator[str, None]:
    # `upstream_wait_started` is restamped whenever the wrapper starts waiting on
    # the next chunk of the stream it consumes, so time spent suspended at a
    # `yield` -- a consumer that is not reading, which is
    # `litellm.stream_stalled_write_timeout_seconds`' business, not this cap's --
    # is never charged to the upstream. `monitor` supplies the other half: the
    # last moment the PROVIDER produced something, stamped below the post-call
    # hooks, so a hook that buffers a healthy upstream is not read as silence.
    # The idle window runs from whichever of the two is later, which is exactly
    # "the wrapper has been waiting, and so has the provider".
    #
    # Every clock read and both restamps are guarded on the cap being
    # configured, and it is off by default. With it off this generator does
    # exactly what it did before the cap existed: same chunks, same order, and
    # not one extra clock read per chunk on the streaming hot path.
    idle_deadline_seconds: Final = max_upstream_idle_seconds
    pending = asyncio.ensure_future(
        stream.__anext__()
    )  # rebind-ok: re-armed with the next __anext__ after each delivered chunk
    upstream_wait_started = (  # rebind-ok: restamped per upstream __anext__
        time.monotonic() if idle_deadline_seconds is not None else 0.0
    )
    next_ping_at = upstream_wait_started + ping_interval_seconds  # rebind-ok: re-armed after each ping and chunk
    started = False  # rebind-ok: flips once the first frame has sent the response status

    def idle_window_started() -> float:
        if monitor is not None and monitor.last_upstream_activity > upstream_wait_started:
            return monitor.last_upstream_activity
        return upstream_wait_started

    try:
        while True:
            if idle_deadline_seconds is not None:
                # Sleep to whichever lands first. Waiting a whole ping interval
                # regardless is what made a cap shorter than the ping cadence
                # fire at the cadence instead of at the configured value, i.e.
                # not an upper bound at all.
                wake_at = min(  # rebind-ok: recomputed each wake
                    next_ping_at, idle_window_started() + idle_deadline_seconds
                )
                await asyncio.wait((pending,), timeout=max(wake_at - time.monotonic(), 0.0))
            else:
                await asyncio.wait((pending,), timeout=ping_interval_seconds)
            if not pending.done():
                if idle_deadline_seconds is not None:
                    now = time.monotonic()  # rebind-ok: re-measured each wake
                    idle_seconds = now - idle_window_started()  # rebind-ok: re-measured each wake
                    if idle_seconds >= idle_deadline_seconds:
                        verbose_proxy_logger.warning(
                            "upstream produced no output for %.1fs (cap %ss); ending the stream%s",
                            idle_seconds,
                            idle_deadline_seconds,
                            _format_stream_identity(identity),
                        )
                        # Told to the stream below before it is closed, so its
                        # teardown reports the proxy's own timeout as itself
                        # rather than as the client disconnect a close looks
                        # like. Writing to the caller's object is the point: the
                        # monitor exists to carry exactly this.
                        if monitor is not None:
                            monitor.ended_by_upstream_idle = True  # rebind-ok: the monitor is the channel
                        if idle_error_chunk:
                            yield idle_error_chunk
                        return
                    if now < next_ping_at:
                        # Woken by the idle deadline rather than the ping cadence.
                        continue
                    next_ping_at = now + ping_interval_seconds
                # A ping is this proxy's own byte, not upstream output, so it
                # deliberately leaves the idle window alone. Resetting it here
                # would make the cap unreachable on exactly the stream shape it
                # exists for: a hung upstream held open by our own pings.
                if not started and holds_first_ping():
                    continue
                started = True
                yield ping_chunk
                continue
            if isinstance(failure := pending.exception(), StopAsyncIteration):
                return
            if failure is not None:
                if not started or (late_frame := error_frame_after_start(failure)) is None:
                    raise failure
                yield late_frame
                return
            started = True
            yield pending.result()
            if idle_deadline_seconds is not None:
                # After the yield, never before: the restamp marks the start of
                # the wait on the NEXT upstream chunk, so a consumer that parked
                # at that yield is not charged to the upstream.
                upstream_wait_started = time.monotonic()
                next_ping_at = upstream_wait_started + ping_interval_seconds
            pending = asyncio.ensure_future(stream.__anext__())
    finally:
        pending.cancel()
        with anyio.CancelScope(shield=True):
            with contextlib.suppress(BaseException):
                await asyncio.wait({pending})
            _mark_failure_read(pending)
            await stream.aclose()


def is_sse_content_type(content_type: str | None) -> bool:
    return content_type is not None and content_type.split(";", 1)[0].strip().lower() == _SSE_MEDIA_TYPE


def _delimiter_end(buffer: bytes | bytearray, start: int, delimiter: bytes, floor: int) -> int:
    index: Final = buffer.rfind(delimiter, start)
    return floor if index < 0 else index + len(delimiter)


def last_sse_frame_end(buffer: bytes | bytearray, floor: int, appended: int) -> int:
    """End of the last frame terminator past ``floor`` that a read of ``appended`` bytes completed, else ``floor``."""
    start: Final = max(floor, len(buffer) - appended - _SSE_DELIMITER_LOOKBACK + 1)
    return max(_delimiter_end(buffer, start, delimiter, floor) for delimiter in _SSE_FRAME_DELIMITERS)


def split_complete_sse_frames(pending: bytes) -> tuple[bytes, bytes]:
    """Split buffered SSE bytes into ``(complete_frames, unterminated_tail)``."""
    boundary_end: Final = max(
        (pending.rfind(delimiter) + len(delimiter) for delimiter in _SSE_FRAME_DELIMITERS if delimiter in pending),
        default=0,
    )
    if boundary_end == 0:
        return b"", pending
    return pending[:boundary_end], pending[boundary_end:]


def wrap_passthrough_sse_bytes_with_keepalive_pings(
    stream: AsyncGenerator[bytes, None],
    ping_interval_seconds: float | str | None,
    upstream_headers: Mapping[str, str],
) -> AsyncGenerator[bytes, None]:
    """Fill upstream silence on a byte-relaying passthrough stream with SSE comments.

    Passthrough routes relay upstream bytes verbatim, so a model that thinks for
    longer than an intermediary's idle read timeout has its connection dropped
    before the first token. Only streams the upstream itself declares as
    ``text/event-stream`` are wrapped: a comment spliced into a binary transport
    (AWS event streams on ``/bedrock``, protobuf, NDJSON) would corrupt it.
    """
    interval: Final = coerce_keepalive_interval(ping_interval_seconds)
    if interval is None or not is_sse_content_type(upstream_headers.get("content-type")):
        return stream
    return _keepalive_ping_byte_stream(stream=stream, ping_interval_seconds=interval)


async def _keepalive_ping_byte_stream(
    stream: AsyncGenerator[bytes, None],
    ping_interval_seconds: float,
) -> AsyncGenerator[bytes, None]:
    pending = asyncio.ensure_future(stream.__anext__())
    # The tail of the bytes relayed so far, long enough to hold any delimiter.
    # Seeded as a delimiter because a stream starts at a frame boundary, and kept
    # across chunks because a delimiter can be split between two transport reads,
    # which testing only the latest chunk would miss for the rest of the stream.
    recent_tail = SSE_STREAM_START_TAIL  # rebind-ok: rolling window over the relayed bytes
    try:
        while True:
            await asyncio.wait((pending,), timeout=ping_interval_seconds)
            if not pending.done():
                # The relayed chunks are raw transport reads, not whole SSE
                # frames, so an upstream that stalls halfway through a frame
                # must not have a comment spliced into it.
                if recent_tail.endswith(_SSE_FRAME_DELIMITERS):
                    yield SSE_COMMENT_PING_BYTES
                continue
            try:
                chunk: bytes = pending.result()
            except StopAsyncIteration:
                return
            if chunk:
                recent_tail = (recent_tail + chunk)[-_SSE_DELIMITER_LOOKBACK:]
            yield chunk
            pending = asyncio.ensure_future(stream.__anext__())
    finally:
        pending.cancel()
        with anyio.CancelScope(shield=True):
            with contextlib.suppress(BaseException):
                await asyncio.wait({pending})
            _mark_failure_read(pending)
            await stream.aclose()


def advance_sse_tail(recent_tail: bytes, chunk: object) -> bytes:
    written: Final = _sse_tail_bytes(chunk)
    if not written:
        return recent_tail
    return (recent_tail + written)[-_SSE_DELIMITER_LOOKBACK:]


def _sse_tail_bytes(chunk: object) -> bytes:
    if isinstance(chunk, bytes):
        return chunk[-_SSE_DELIMITER_LOOKBACK:]
    if isinstance(chunk, str):
        return chunk[-_SSE_DELIMITER_LOOKBACK:].encode()
    return b""


def seal_open_sse_frame(recent_tail: bytes) -> str:
    if recent_tail.endswith(_SSE_FRAME_DELIMITERS):
        return ""
    line_break: Final = "" if recent_tail.endswith((b"\n", b"\r")) else "\n"
    return f"{line_break}{ANTHROPIC_PING_SSE_CHUNK}"


def resolve_ttft_keepalive_interval(
    deployments: Iterable[Mapping[str, object]],
    global_interval: float | str | None,
) -> float | None:
    """The keepalive interval to use before the upstream has answered at all.

    No deployment has served the request yet, so a per-deployment
    ``keepalive_seconds`` is only trusted when every candidate under the requested
    model carries the same one, which is how the mid-stream engine treats its own
    model_name fallback. Otherwise the operator's global default applies.

    An explicit ``0`` survives as a disable, since coercion rejects it: that keeps
    an operator's documented hard disable working on this path too, rather than
    letting the global switch a deployment back on behind their back.

    A client-supplied value is deliberately not consulted. Opening the response
    early is an operator decision, and a request must not be able to enable it for
    a deployment that never did.
    """
    configured: Final = frozenset(_keepalive_param(deployment) for deployment in deployments)
    agreed: Final = next(iter(configured)) if len(configured) == 1 else None
    return coerce_keepalive_interval(global_interval if agreed is None else agreed)


def _keepalive_param(deployment: Mapping[str, object]) -> float | str | None:
    params: Final = deployment.get("litellm_params")
    if not isinstance(params, Mapping):
        return None
    value: Final = params.get("keepalive_seconds")
    return value if isinstance(value, (int, float, str)) else None

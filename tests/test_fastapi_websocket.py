#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the FastAPI WebSocket transport."""

import asyncio
import contextlib
import io
import unittest
from unittest.mock import AsyncMock, PropertyMock

import pytest
import websockets
from fastapi import FastAPI, WebSocket
from loguru import logger
from starlette.websockets import WebSocketDisconnect, WebSocketState

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketCallbacks,
    FastAPIWebsocketClient,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.utils.asyncio.task_manager import TaskManager
from pipecat.workers.runner import WorkerRunner
from tests.frame_processor_helpers import frame_processor_setup
from tests.websocket_transport_helpers import (
    DISCONNECT,
    FakeWebSocket,
    FastAPICall,
    PacingClock,
    binary,
    text,
)

try:
    import uvicorn
except ModuleNotFoundError:
    # uvicorn comes with the `runner` extra.
    uvicorn = None

FASTAPI_MODULE = "pipecat.transports.websocket.fastapi"

SAMPLE_RATE = 8000


@contextlib.contextmanager
def _captured_logs(level: str):
    """Capture loguru output (pipecat uses loguru, not stdlib logging)."""
    sink = io.StringIO()
    handler_id = logger.add(sink, level=level, format="{message}")
    try:
        yield sink
    finally:
        logger.remove(handler_id)


async def _make_client(
    websocket: FakeWebSocket, holders: int = 1, ws_close_timeout: float = 0.5
) -> FastAPIWebsocketClient:
    """A client set up by ``holders`` transports, as an input and an output set it up."""
    callbacks = FastAPIWebsocketCallbacks(
        on_client_connected=AsyncMock(),
        on_client_disconnected=AsyncMock(),
        on_session_timeout=AsyncMock(),
    )
    client = FastAPIWebsocketClient(
        websocket,  # pyright: ignore[reportArgumentType]
        callbacks,
        ws_close_timeout=ws_close_timeout,
    )
    for _ in range(holders):
        await client.setup(frame_processor_setup())
    return client


class _WordSerializer(FrameSerializer):
    """Deserializes a message to one TextFrame per word."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        if isinstance(data, bytes):
            data = data.decode()
        return [TextFrame(text=word) for word in data.split()]


class _CoalescingSerializer(FrameSerializer):
    """Emits one coalesced payload every third frame, buffering the two before it."""

    def __init__(self):
        super().__init__()
        self.seen = 0

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        self.seen += 1
        if self.seen % 3:
            return []
        return [b"\x00" * 960]

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


class _TextSerializer(FrameSerializer):
    """Serializes a TextFrame as its text."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        return [frame.text] if isinstance(frame, TextFrame) else []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        return []


def _received_words(call: FastAPICall) -> list[str]:
    return [frame.text for frame in call.downstream.of_type(TextFrame)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages,words",
    [
        ([binary(b"binary data")], ["binary", "data"]),
        ([text("text data")], ["text", "data"]),
        (
            [binary(b"binary"), text("text"), binary(b"more binary")],
            ["binary", "text", "more", "binary"],
        ),
        ([], []),
    ],
    ids=["binary", "text", "mixed", "none"],
)
async def test_messages_are_received_until_the_client_disconnects(messages, words):
    """Binary and text messages both reach the serializer, in order, until the disconnect."""
    call = FastAPICall(serializer=_WordSerializer())
    call.websocket.deliver(*messages, DISCONNECT, text("after the disconnect"))

    async with call.running():
        await call.wait_for_disconnect()
        await call.send()

    assert _received_words(call) == words
    assert call.events == ["on_client_connected", "on_client_disconnected"]


@pytest.mark.asyncio
async def test_receiving_continues_after_a_malformed_protobuf_message():
    serializer = ProtobufFrameSerializer()
    [text_data] = await serializer.serialize(TextFrame(text="Still connected"))
    audio = b"\x00\x00" * 160
    [audio_data] = await serializer.serialize(
        OutputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)
    )
    call = FastAPICall(serializer=serializer, audio_in_enabled=True)
    call.websocket.deliver(binary(b"\x80"), binary(text_data), binary(audio_data), DISCONNECT)

    async with call.running():
        await call.wait_for_disconnect()
        await call.send()

    assert _received_words(call) == ["Still connected"]
    [frame] = call.downstream.of_type(InputAudioRawFrame)
    assert frame.audio == audio


@pytest.mark.asyncio
async def test_every_frame_of_a_message_is_pushed_in_order():
    call = FastAPICall(serializer=_WordSerializer())
    call.websocket.deliver(text("hello there world"))

    async with call.running():
        await call.send()

    assert _received_words(call) == ["hello", "there", "world"]


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"audio data", "text data"], ids=["bytes", "text"])
async def test_a_failed_send_does_not_mark_the_client_closing(data):
    """Tests for issue #3912: only a close we start marks the client closing."""
    websocket = FakeWebSocket(send_error=WebSocketDisconnect(code=1006))
    client = await _make_client(websocket)

    await client.send(data)

    assert websocket.send_attempts == 1
    assert not client.is_closing


@pytest.mark.asyncio
async def test_sends_stop_after_a_send_fails():
    """A failed send leaves Starlette's application side disconnected, so later sends are skipped."""
    websocket = FakeWebSocket(send_error=WebSocketDisconnect(code=1006))
    client = await _make_client(websocket)

    await client.send(b"audio data")
    await client.send(b"more audio")

    assert websocket.send_attempts == 1


@pytest.mark.asyncio
async def test_the_client_disconnect_is_reported_when_a_send_fails_first():
    """Regression test for issue #3912.

    A send fails because the peer has gone, and only then does the receive loop
    read the peer's disconnect. The peer closed the connection, not us, so
    on_client_disconnected still fires.
    """
    websocket = FakeWebSocket(send_error=WebSocketDisconnect(code=1006))
    call = FastAPICall(websocket, serializer=_TextSerializer())

    async with call.running():
        await call.send(TextFrame("hello"))
        assert websocket.send_attempts == 1
        assert "on_client_disconnected" not in call.events

        websocket.deliver(DISCONNECT)
        await call.wait_for_disconnect()


@pytest.mark.asyncio
async def test_disconnect_skips_close_after_a_send_fails():
    """disconnect() does not close a socket Starlette already marked DISCONNECTED.

    When the input transport stops first, the receive loop never reads the
    peer's disconnect, so client_state stays CONNECTED while a failed send has
    already set application_state to DISCONNECTED. Starlette refuses a close
    in that state with "Cannot call "send" once a close message has been sent".
    """
    websocket = FakeWebSocket(send_error=WebSocketDisconnect(code=1006))
    client = await _make_client(websocket)
    await client.send(b"audio data")

    await client.disconnect()

    assert websocket.close_calls == 0


@pytest.mark.asyncio
async def test_disconnect_is_bounded_when_close_hangs():
    """Tests for issue #4528.

    A half-closed peer that never acknowledges the close handshake doesn't
    hold disconnect() past ``ws_close_timeout``.
    """
    websocket = FakeWebSocket(hold_close=True)
    client = await _make_client(websocket, ws_close_timeout=0.05)

    try:
        with _captured_logs("DEBUG") as logs:
            await asyncio.wait_for(client.disconnect(), timeout=5.0)

        assert websocket.close_calls == 1
        assert client.is_closing
        assert "WebSocket close exceeded 0.05s" in logs.getvalue()
    finally:
        websocket.release_close()
        await asyncio.wait_for(websocket.closed.wait(), 5.0)


@pytest.mark.asyncio
async def test_disconnect_closes_the_websocket():
    websocket = FakeWebSocket()
    client = await _make_client(websocket, ws_close_timeout=5.0)

    with _captured_logs("ERROR") as logs:
        await client.disconnect()

    assert websocket.close_calls == 1
    assert client.is_closing
    assert logs.getvalue() == ""


@pytest.mark.asyncio
async def test_disconnect_waits_for_the_last_holder():
    """The input and output transports both hold the client; it closes when both let go."""
    websocket = FakeWebSocket()
    client = await _make_client(websocket, holders=2)

    await client.disconnect()
    assert websocket.close_calls == 0
    assert not client.is_closing

    await client.disconnect()
    assert websocket.close_calls == 1


@pytest.mark.asyncio
async def test_a_close_error_is_logged_not_raised():
    websocket = FakeWebSocket(close_error=RuntimeError("boom"))
    client = await _make_client(websocket, ws_close_timeout=5.0)

    with _captured_logs("ERROR") as logs:
        await client.disconnect()

    assert "exception while closing the websocket: RuntimeError (boom)" in logs.getvalue()


@pytest.mark.asyncio
async def test_a_close_after_the_peer_is_gone_is_logged_at_debug():
    websocket = FakeWebSocket(close_error=WebSocketDisconnect(code=1006))
    client = await _make_client(websocket, ws_close_timeout=5.0)

    with _captured_logs("ERROR") as errors, _captured_logs("DEBUG") as logs:
        await client.disconnect()

    assert errors.getvalue() == ""
    assert "peer already disconnected" in logs.getvalue()
    assert "WebSocketDisconnect (code=1006)" in logs.getvalue()


@pytest.mark.asyncio
async def test_the_transport_bounds_its_close_by_ws_close_timeout():
    websocket = FakeWebSocket(hold_close=True)
    call = FastAPICall(websocket, ws_close_timeout=0.05)

    try:
        with _captured_logs("DEBUG") as logs:
            async with call.running():
                await call.end()

        assert websocket.close_calls == 1
        assert "WebSocket close exceeded 0.05s" in logs.getvalue()
    finally:
        websocket.release_close()
        await asyncio.wait_for(websocket.closed.wait(), 5.0)


async def _make_output(serializer: FrameSerializer, **params):
    """An output transport on a FakeWebSocket, set up for 8 kHz audio."""
    websocket = FakeWebSocket()
    output = FastAPIWebsocketTransport(
        websocket,  # pyright: ignore[reportArgumentType]
        FastAPIWebsocketParams(audio_out_enabled=True, serializer=serializer, **params),
    ).output()
    await output.setup(frame_processor_setup(TaskManager(), audio_out_sample_rate=SAMPLE_RATE))
    return output, websocket


def _audio_frame() -> OutputAudioRawFrame:
    return OutputAudioRawFrame(audio=b"\x00" * 320, sample_rate=SAMPLE_RATE, num_channels=1)


@pytest.mark.asyncio
async def test_every_frame_is_paced_when_payloads_are_coalesced():
    """Tests for issue #5592.

    The telephony serializers resample through a stream resampler, which buffers
    audio across calls: most calls emit no payload and a later one emits a larger
    block. Those frames have still been written, so pacing follows the frames
    taken rather than the payloads that go out.
    """
    output, websocket = await _make_output(_CoalescingSerializer())
    interval = output.audio_chunk_size / (SAMPLE_RATE * 2)

    with PacingClock().patching(FASTAPI_MODULE) as clock:
        written = [await output.write_frame(_audio_frame()) for _ in range(9)]

    assert written == [True] * 9
    assert clock.sleeps == [0] + [pytest.approx(interval)] * 8
    assert len(websocket.sent) == 3


class _RawAudioSerializer(FrameSerializer):
    """Sends output audio as its raw bytes and reads incoming bytes as input audio."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        """Return the audio of an output audio frame, nothing for other frames."""
        return [frame.audio] if isinstance(frame, OutputAudioRawFrame) else []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        """Wrap incoming bytes in an input audio frame."""
        if isinstance(data, bytes):
            return [InputAudioRawFrame(audio=data, sample_rate=8000, num_channels=1)]
        return []


class TestInputReadsAfterEndFrame(unittest.IsolatedAsyncioTestCase):
    """The input transport keeps reading the WebSocket after the ``EndFrame``.

    The ``EndFrame`` stops the input transport while the output transport may
    still hold audio to play, and the WebSocket stays open until that audio is
    out. A telephony peer keeps sending audio during that time. Left unread, it
    fills the ASGI server's receive queue; the server then stops reading the
    socket, never sees the replies to its own keepalive pings, and closes the
    connection with a keepalive ping timeout, so the rest of the bot's audio is
    lost.
    """

    SAMPLE_RATE = 8000

    def _audio(self, secs: float) -> OutputAudioRawFrame:
        return OutputAudioRawFrame(
            audio=b"\x01\x00" * int(self.SAMPLE_RATE * secs),
            sample_rate=self.SAMPLE_RATE,
            num_channels=1,
        )

    def _make_worker(self, websocket) -> tuple[FastAPIWebsocketTransport, PipelineWorker]:
        transport = FastAPIWebsocketTransport(
            websocket,
            FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                # No trailing silence, so the bytes sent can be counted.
                audio_out_end_silence_secs=0,
                serializer=_RawAudioSerializer(),
            ),
        )
        worker = PipelineWorker(
            Pipeline([transport.input(), transport.output()]),
            params=PipelineParams(
                audio_in_sample_rate=self.SAMPLE_RATE, audio_out_sample_rate=self.SAMPLE_RATE
            ),
        )
        return transport, worker

    @staticmethod
    async def _run(worker: PipelineWorker):
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        await runner.run()

    def _make_mock_websocket(self):
        """A connected WebSocket whose peer sends nothing and never disconnects.

        ``mock_ws.reads`` counts the calls to ``receive()`` and
        ``mock_ws.reading`` tells whether one is waiting for a message.
        """
        never = asyncio.Event()
        mock_ws = AsyncMock()
        type(mock_ws).client_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        type(mock_ws).application_state = PropertyMock(return_value=WebSocketState.CONNECTED)
        mock_ws.reads = 0
        mock_ws.reading = False

        async def receive():
            mock_ws.reads += 1
            mock_ws.reading = True
            try:
                await never.wait()
            finally:
                mock_ws.reading = False

        mock_ws.receive = receive
        return mock_ws

    @unittest.skipIf(uvicorn is None, "uvicorn (the `runner` extra) is not installed")
    async def test_audio_outlasting_the_keepalive_reaches_a_peer_that_keeps_sending(self):
        """Audio queued with the ``EndFrame`` arrives in full, past the server's keepalive.

        A real uvicorn server runs the transport and a real WebSocket client
        stands in for a telephony media stream. The keepalive is shortened from
        uvicorn's default of 20 seconds to 0.5, so audio of 2.4 seconds outlasts
        it. Without the read after the ``EndFrame`` the server closes the
        connection with code 1011 (keepalive ping timeout) about a second in
        and the client receives less than half of the audio.
        """
        keepalive_secs = 0.5
        audio = self._audio(2.4)

        app = FastAPI()

        @app.websocket("/ws")
        async def endpoint(websocket: WebSocket):
            await websocket.accept()
            _, worker = self._make_worker(websocket)
            # The bot's last words and the end of the session arrive together.
            await worker.queue_frames([audio, EndFrame()])
            await self._run(worker)

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0,
                log_level="error",
                ws_ping_interval=keepalive_secs,
                ws_ping_timeout=keepalive_secs,
            )
        )
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        received = 0
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws", ping_interval=None) as peer:

                async def keep_sending():
                    # A telephony peer sends about 50 messages a second; faster
                    # here, to fill the server's receive queue sooner.
                    while True:
                        await peer.send(b"\x00" * 160)
                        await asyncio.sleep(0.005)

                sending = asyncio.create_task(keep_sending())
                try:
                    async for message in peer:
                        received += len(message)
                except websockets.ConnectionClosed:
                    pass
                finally:
                    sending.cancel()
                close_code = peer.close_code
        finally:
            server.should_exit = True
            await serving

        self.assertEqual(close_code, 1000)
        self.assertEqual(received, len(audio.audio))

    async def test_cancel_stops_the_read_after_end_frame(self):
        """A ``CancelFrame`` stops the read at once, while audio is still playing."""
        mock_ws = self._make_mock_websocket()
        transport, worker = self._make_worker(mock_ws)
        await worker.queue_frames([self._audio(10), EndFrame()])
        running = asyncio.create_task(self._run(worker))

        try:
            # The first read is the receive loop's, which the EndFrame stops.
            # The second is the read that goes on while the audio plays.
            async with asyncio.timeout(2):
                while not (mock_ws.reads == 2 and mock_ws.reading):
                    await asyncio.sleep(0.01)
        finally:
            # A CancelFrame queued on the worker would wait behind the EndFrame.
            await transport.input().queue_frame(CancelFrame())
            await asyncio.wait_for(running, timeout=2)

        self.assertFalse(mock_ws.reading)
        self.assertEqual(mock_ws.reads, 2)

    async def test_read_after_end_frame_ends_with_the_pipeline(self):
        """Once the output transport has closed the WebSocket, nothing is left reading."""
        mock_ws = self._make_mock_websocket()
        _, worker = self._make_worker(mock_ws)
        await worker.queue_frames([self._audio(0.2), EndFrame()])

        await asyncio.wait_for(self._run(worker), timeout=5)

        mock_ws.close.assert_awaited_once()
        self.assertFalse(mock_ws.reading)
        self.assertEqual(
            sum(len(call.args[0]) for call in mock_ws.send_bytes.await_args_list),
            int(self.SAMPLE_RATE * 0.2) * 2,
        )


@pytest.mark.asyncio
async def test_other_frames_go_to_the_serializer_unpaced():
    serializer = _CoalescingSerializer()
    serializer.serialize = AsyncMock(return_value=["hello"])
    output, websocket = await _make_output(serializer)
    frame = TextFrame("hello")

    with PacingClock().patching(FASTAPI_MODULE) as clock:
        written = await output.write_frame(frame)

    assert written
    serializer.serialize.assert_awaited_once_with(frame)
    assert websocket.sent == ["hello"]
    assert clock.sleeps == []


@pytest.mark.asyncio
async def test_every_payload_of_a_list_is_sent_in_order():
    serializer = _CoalescingSerializer()
    serializer.serialize = AsyncMock(return_value=["first", b"second"])
    output, websocket = await _make_output(serializer)

    assert await output.write_frame(TextFrame("hello"))

    assert websocket.sent == ["first", b"second"]


@pytest.mark.asyncio
async def test_payloads_are_cut_into_fixed_size_packets():
    serializer = _CoalescingSerializer()
    serializer.serialize = AsyncMock(return_value=[b"\x01" * 6, b"\x02" * 2])
    output, websocket = await _make_output(serializer, fixed_audio_packet_size=4)

    assert await output.write_frame(TextFrame("hello"))

    assert websocket.sent == [b"\x01" * 4, b"\x01\x01\x02\x02"]


@pytest.mark.asyncio
async def test_a_frame_is_not_written_when_serializing_fails():
    """A serializer that raises leaves the frame unwritten, and unpaced."""
    serializer = _CoalescingSerializer()
    serializer.serialize = AsyncMock(side_effect=RuntimeError("cannot serialize"))
    output, websocket = await _make_output(serializer)

    with PacingClock().patching(FASTAPI_MODULE) as clock:
        written = await output.write_frame(_audio_frame())

    assert not written
    assert clock.sleeps == []
    assert websocket.sent == []

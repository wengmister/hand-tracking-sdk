"""Cross-format tests for the experimental HTSB v1 and v2 protocols."""

from collections.abc import Iterator
from pathlib import Path
from socket import AF_INET, SOCK_DGRAM, create_connection, socket
from struct import pack

import pytest

from hand_tracking_sdk import (
    BodyFrame,
    ErrorPolicy,
    HandFilter,
    HandFrame,
    HandSide,
    HeadFrame,
    HeadPosePacket,
    HTSClient,
    HTSClientConfig,
    LandmarksPacket,
    ParseError,
    StreamOutput,
    TCPClientConfig,
    TCPClientLineReceiver,
    TCPServerConfig,
    TCPServerLineReceiver,
    TrackingLost,
    TransportDisconnectedError,
    UDPLineReceiver,
    UDPReceiverConfig,
    WristPacket,
)
from hand_tracking_sdk.binary import decode_binary
from hand_tracking_sdk.transport import _pop_message

# Independent of the decoder constants. Sequence 10 embeds a newline in the header.
STAMP = 0x0102030405060708
POSE = (-0.18044, 0.8074, 0.2123, 0.1, -0.2, 0.3, 0.92736185)
JOINTS = tuple(v for i in range(21) for v in (float(i), float(-i), i / 4))


def _frame(kind: int, seq: int = 10, scale: int = 1) -> bytes:
    head = kind == 3
    values = POSE if head else POSE + JOINTS
    return pack(
        "<4sBBHIIQ", b"HTSB", 1, kind, 1 if head else 7, len(values) * 4, seq, STAMP
    ) + pack(f"<{len(values)}f", *(v * scale for v in values))


@pytest.mark.parametrize(("kind", "name"), [(1, "left"), (2, "right"), (3, "head")])
def test_unity_wire_format(kind: int, name: str) -> None:
    fixture = Path(__file__).parent / "fixtures" / "htsb" / f"{name}.bin"
    data = fixture.read_bytes()
    assert data == _frame(kind)
    packets = decode_binary(data)
    assert isinstance(packets[0], (WristPacket, HeadPosePacket))
    assert packets[0].side == (HandSide.LEFT, HandSide.RIGHT, HandSide.HEAD)[kind - 1]
    assert packets[0].data.qz == pytest.approx(0.3)
    assert packets[0].debug and packets[0].debug.source_ts_ns == STAMP
    if len(packets) == 2:
        assert packets[1].data.points[17] == (17, -17, 4.25)


def test_datagram_round_trip() -> None:
    config = UDPReceiverConfig(host="127.0.0.1", port=0, timeout_s=1)
    with UDPLineReceiver(config) as receiver, socket(AF_INET, SOCK_DGRAM) as sender:
        for kind in (1, 2, 3):
            data = _frame(kind)
            sender.sendto(data, receiver.local_address)
            assert receiver.recv_message() == data
        sender.sendto(b"still CSV\n", receiver.local_address)
        assert receiver.recv_line() == "still CSV"


def test_tcp_fragmentation_at_every_boundary() -> None:
    hand, head = _frame(1), _frame(3)
    for split in range(len(hand)):
        buf = bytearray(hand[:split])
        assert _pop_message(buf, "utf-8") is None
        buf.extend(hand[split:] + head)
        assert _pop_message(buf, "utf-8") == hand
        assert _pop_message(buf, "utf-8") == head
        assert not buf


def test_tcp_server_rejects_oversize_then_accepts_new_client() -> None:
    config = TCPServerConfig(host="127.0.0.1", port=0)
    with TCPServerLineReceiver(config) as server:
        with create_connection(server.local_address) as sender:
            sender.sendall(_frame(1)[:8] + b"\xff" * 16)
            invalid = server.recv_message()
            assert isinstance(invalid, bytes)
            with pytest.raises(ParseError):
                decode_binary(invalid)
        with create_connection(server.local_address) as sender:
            sender.sendall(_frame(1) + _frame(3))
            assert server.recv_message() == _frame(1)
            assert server.recv_message() == _frame(3)


def test_tcp_client_discards_incomplete_frame_on_close() -> None:
    with socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        config = TCPClientConfig(host="127.0.0.1", port=server.getsockname()[1])
        with TCPClientLineReceiver(config) as receiver:
            sender, _ = server.accept()
            with sender:
                sender.sendall(_frame(3) + _frame(1)[:48])
            assert receiver.recv_message() == _frame(3)
            with pytest.raises(TransportDisconnectedError):
                receiver.recv_message()


@pytest.mark.parametrize(
    "bad",
    [
        b"HTSB",
        b"XXXX" + _frame(1)[4:],
        b"HTSB\x03" + _frame(1)[5:],
        _frame(1)[:5] + b"\x04" + _frame(1)[6:],
        _frame(1)[:6] + b"\x01" + _frame(1)[7:],
        _frame(2)[:-1],
        _frame(3) + b"\x00",
        _frame(1)[:-4] + pack("<f", float("nan")),
    ],
)
def test_reject_malformed_frames(bad: bytes) -> None:
    with pytest.raises(ParseError):
        decode_binary(bad)


class _Samples(UDPLineReceiver):
    """Bounded message source in place of the blocking socket loop."""

    def iter_messages(self) -> Iterator[str | bytes]:
        yield b"HTSB"
        yield _frame(1)
        yield _frame(1, seq=11, scale=2)
        yield _frame(2)
        yield _frame(3)


def _client(config: HTSClientConfig) -> HTSClient:
    return HTSClient(config, receiver_factory=lambda _: _Samples(UDPReceiverConfig(port=0)))


def test_atomic_frames_and_output_modes() -> None:
    client = _client(HTSClientConfig(output=StreamOutput.BOTH, error_policy=ErrorPolicy.TOLERANT))
    events = list(client.iter_events())
    assert len(events) == 11
    assert isinstance(events[0], WristPacket)
    assert isinstance(events[1], LandmarksPacket)
    first, second, right, head = events[2], events[5], events[8], events[10]
    assert isinstance(first, HandFrame) and first.side == HandSide.LEFT
    assert first.source_ts_ns == STAMP and first.source_frame_seq == 10
    assert first.wrist.x == pytest.approx(-0.18044)
    assert first.landmarks.points[-1] == (20, -20, 5)
    assert isinstance(second, HandFrame) and second.source_frame_seq == 11
    assert second.sequence_id == first.sequence_id + 1
    assert second.wrist.x == pytest.approx(-0.36088)
    assert second.landmarks.points[-1] == (40, -40, 10)
    assert second.wrist_recv_ts_ns == second.landmarks_recv_ts_ns
    assert isinstance(right, HandFrame) and right.side == HandSide.RIGHT
    assert isinstance(head, HeadFrame) and head.head.x == pytest.approx(-0.18044)
    assert client.get_stats().parse_errors == 1
    assert client.get_stats().frames_emitted == 4


def test_strict_and_filter() -> None:
    with pytest.raises(ParseError):
        next(_client(HTSClientConfig()).iter_events())
    config = HTSClientConfig(hand_filter=HandFilter.RIGHT, error_policy=ErrorPolicy.TOLERANT)
    (right,) = _client(config).iter_events()
    assert isinstance(right, HandFrame) and right.side == HandSide.RIGHT


def _v2(kind: int, flags: int, payload: bytes, sequence: int = 11) -> bytes:
    return pack("<4sBBHIIQ", b"HTSB", 2, kind, flags, len(payload), sequence, STAMP) + payload


class _V2Samples(_Samples):
    def iter_messages(self) -> Iterator[str | bytes]:
        yield _v2(1, 15, _frame(1)[24:], 10)
        yield _v2(1, 0, b"")
        yield _v2(4, 9, pack("<I54f", 2, *range(54)))
        yield _v2(1, 7, _frame(1)[24:], 12)


def test_v2_confidence_loss_body_and_recovery() -> None:
    client = HTSClient(
        HTSClientConfig(), receiver_factory=lambda _: _V2Samples(UDPReceiverConfig(port=0))
    )
    first, lost, body, last = client.iter_events()
    assert isinstance(first, HandFrame) and first.tracked and first.high_confidence
    assert HandFrame.from_dict(first.to_dict()) == first
    assert isinstance(lost, TrackingLost) and not lost.tracked
    assert lost.side == HandSide.LEFT and lost.source_frame_seq == 11
    assert isinstance(body, BodyFrame) and body.high_confidence
    assert body.points[0] is None and body.points[1] == (3.0, 4.0, 5.0)
    assert isinstance(last, HandFrame) and last.high_confidence is False
    assert last.sequence_id == 1 and last.source_frame_seq == 12


def test_v2_body_requires_consistent_mask() -> None:
    for mask in [0, 1 << 18]:
        with pytest.raises(ParseError):
            decode_binary(_v2(4, 1, pack("<I54f", mask, *range(54))))


def test_v2_loss_header_followed_by_pose() -> None:
    lost = _v2(2, 0, b"")
    buf = bytearray(lost + _frame(3))
    assert _pop_message(buf, "utf-8") == lost
    assert _pop_message(buf, "utf-8") == _frame(3)
    with pytest.raises(ParseError):
        decode_binary(_v2(2, 0, _frame(2)[24:]))

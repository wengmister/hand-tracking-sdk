"""Experimental little-endian HTSB v1/v2 wire format. No dependencies beyond the SDK."""

from __future__ import annotations

from math import isfinite
from struct import Struct

from hand_tracking_sdk.exceptions import ParseError
from hand_tracking_sdk.models import (
    BodyFrame,
    HandLandmarks,
    HandSide,
    HeadPose,
    HeadPosePacket,
    LandmarksPacket,
    PacketDebugInfo,
    PacketType,
    TrackingLost,
    WristPacket,
    WristPose,
)

MAGIC = b"HTSB"
HEADER = Struct("<4sBBHIIQ")
_HAND = Struct("<70f")
_HEAD = Struct("<7f")
_BODY = Struct("<I54f")
BinaryPackets = (
    tuple[WristPacket, LandmarksPacket] | tuple[HeadPosePacket] | tuple[TrackingLost | BodyFrame]
)


def frame_size(header: bytes | bytearray) -> int:
    """Check sizes before buffering a TCP payload."""
    if len(header) < HEADER.size:
        raise ParseError("Truncated HTSB header")
    magic, version, kind, flags, size, _, _ = HEADER.unpack_from(header)
    if magic != MAGIC or version not in (1, 2):
        raise ParseError("Unsupported HTSB header")
    if kind in (1, 2):
        expected = 0 if version == 2 and flags == 0 else _HAND.size
    elif kind == 3:
        expected = _HEAD.size
    elif kind == 4 and version == 2:
        expected = _BODY.size
    else:
        raise ParseError("Unsupported HTSB type")
    if size != expected:
        raise ParseError("Invalid HTSB payload length")
    return HEADER.size + expected


def decode_binary(data: bytes) -> BinaryPackets:
    """Decode exactly one complete datagram or length-framed TCP record."""
    if frame_size(data) != len(data):
        raise ParseError("HTSB frame size mismatch")
    _, version, kind, flags, _, sequence, timestamp = HEADER.unpack_from(data)
    if kind == 4:
        mask, *coordinates = _BODY.unpack_from(data, HEADER.size)
        if mask >= 1 << 18 or flags not in ((1, 9) if mask else (0,)):
            raise ParseError("Invalid body flags or joint mask")
        if not all(map(isfinite, coordinates)):
            raise ParseError("Non-finite body pose")
        joints = tuple(
            (coordinates[i * 3], coordinates[i * 3 + 1], coordinates[i * 3 + 2])
            if mask & (1 << i)
            else None
            for i in range(18)
        )
        return (BodyFrame(joints, sequence, timestamp, bool(mask), bool(flags & 8)),)

    side = HandSide.LEFT if kind == 1 else HandSide.RIGHT
    if version == 2 and kind in (1, 2) and flags == 0:
        return (TrackingLost(side, sequence, timestamp),)
    if flags not in ((1,) if kind == 3 else (7, 15)):
        raise ParseError("Incomplete HTSB tracking sample")
    debug = PacketDebugInfo(
        source_frame_seq=sequence,
        source_ts_ns=timestamp,
        high_confidence=bool(flags & 8) if version == 2 and kind != 3 else None,
    )
    values = (_HEAD if kind == 3 else _HAND).unpack_from(data, HEADER.size)
    if not all(map(isfinite, values)):
        raise ParseError("Non-finite HTSB pose")
    if kind == 3:
        return (HeadPosePacket(HandSide.HEAD, PacketType.POSE, HeadPose(*values), debug),)

    points = tuple((values[i], values[i + 1], values[i + 2]) for i in range(7, 70, 3))
    return (
        WristPacket(side, PacketType.WRIST, WristPose(*values[:7]), debug),
        LandmarksPacket(side, PacketType.LANDMARKS, HandLandmarks(points), debug),
    )

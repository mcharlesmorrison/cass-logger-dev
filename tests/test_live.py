"""Tests for the live view frame parser and decoder (no hardware needed)."""

import struct

import numpy as np
import pytest

from cass_logger_dev.cass_commands import CassCommands
from cass_logger_dev.firmware_structs import FIRMWARE_DTYPES
from cass_logger_dev.live import (
    FLAG_LOGGING,
    FLAG_SENSOR_INIT_FAILED,
    FRAME_SNAPSHOT,
    SYNC,
    FrameParser,
    ProtocolError,
    crc16,
    decode_frame,
    decode_payload,
    live_columns,
    supports_live_view,
)


def make_frame(payload: bytes = b"", flags: int = 0, frame_type: int = FRAME_SNAPSHOT) -> bytes:
    """Build a frame exactly as the spec describes."""
    body = bytes([frame_type, flags]) + struct.pack("<H", len(payload)) + payload
    return SYNC + body + struct.pack("<H", crc16(body))


def make_payload(fw_ver: str, seed: int = 1) -> tuple[bytes, np.ndarray]:
    dt = FIRMWARE_DTYPES[CassCommands.get_dtype_key(fw_ver)]().newbyteorder("<")
    rec = np.zeros(1, dtype=dt)
    for i, name in enumerate(dt.names):
        rec[name] = seed + i
    return rec.tobytes(), rec[0]


STD = "0.12-std"


def test_crc_check_value():
    assert crc16(b"123456789") == 0x29B1


@pytest.mark.parametrize(
    "fw_ver,size",
    [("0.12-std", 76), ("0.12-i2c_1", 108), ("0.12-i2c_45686", 108),
     ("0.12-i2c_2", 136), ("0.12-i2c_45686_2", 136)],
)
def test_payload_sizes_match_firmware(fw_ver, size):
    payload, _ = make_payload(fw_ver)
    assert len(payload) == size


def test_clean_frame():
    payload, _ = make_payload(STD)
    frames = FrameParser().feed(make_frame(payload))
    assert len(frames) == 1
    assert frames[0].frame_type == FRAME_SNAPSHOT
    assert frames[0].flags == 0
    assert frames[0].payload == payload


def test_garbage_before_sync():
    payload, _ = make_payload(STD)
    parser = FrameParser()
    frames = parser.feed(b"didn't get spi data!!!\r\n\xa5\x00junk" + make_frame(payload))
    assert [f.payload for f in frames] == [payload]
    assert parser.stats.skipped_bytes > 0


def test_frame_split_across_feeds():
    payload, _ = make_payload("0.12-i2c_2")
    data = b"noise" + make_frame(payload)
    parser = FrameParser()
    frames = []
    for i in range(len(data)):
        frames += parser.feed(data[i : i + 1])
    assert [f.payload for f in frames] == [payload]


def test_split_inside_sync():
    payload, _ = make_payload(STD)
    data = make_frame(payload)
    parser = FrameParser()
    assert parser.feed(b"text" + data[:1]) == []
    assert [f.payload for f in parser.feed(data[1:])] == [payload]


def test_two_frames_in_one_chunk():
    p1, _ = make_payload(STD, seed=1)
    p2, _ = make_payload(STD, seed=100)
    frames = FrameParser().feed(make_frame(p1) + make_frame(p2))
    assert [f.payload for f in frames] == [p1, p2]


def test_bad_crc_then_good_frame():
    payload, _ = make_payload(STD)
    bad = bytearray(make_frame(payload))
    bad[-1] ^= 0xFF
    parser = FrameParser()
    frames = parser.feed(bytes(bad) + make_frame(payload))
    assert [f.payload for f in frames] == [payload]
    assert parser.stats.crc_errors >= 1


def test_false_sync_inside_payload():
    payload = bytearray(make_payload(STD)[0])
    payload[10:12] = SYNC  # a sync pattern inside the data must not split the frame
    payload[12:14] = b"\x00\x00"  # looks like a zero-length header if mis-parsed
    payload = bytes(payload)
    frames = FrameParser().feed(make_frame(payload) + make_frame(payload))
    assert [f.payload for f in frames] == [payload, payload]


def test_logging_frame():
    parser = FrameParser()
    frames = parser.feed(make_frame(b"", flags=FLAG_LOGGING))
    assert len(frames) == 1
    snap = decode_frame(frames[0], STD)
    assert snap.logging is True
    assert snap.values is None


def test_empty_payload_without_logging_is_protocol_error():
    payload, _ = make_payload(STD)
    parser = FrameParser()
    with pytest.raises(ProtocolError):
        parser.feed(make_frame(payload) + make_frame(b"", flags=0))
    # The good frame parsed before the error isn't lost.
    assert [f.payload for f in parser.feed(b"")] == [payload]


def test_payload_len_over_max_is_false_sync():
    payload, _ = make_payload(STD)
    fake_header = SYNC + bytes([FRAME_SNAPSHOT, 0]) + struct.pack("<H", 600)
    parser = FrameParser()
    frames = parser.feed(fake_header + make_frame(payload))
    assert [f.payload for f in frames] == [payload]
    assert parser.stats.false_syncs == 1


def test_sensor_init_failed_flag():
    payload, _ = make_payload(STD)
    frame = FrameParser().feed(make_frame(payload, flags=FLAG_SENSOR_INIT_FAILED))[0]
    snap = decode_frame(frame, STD)
    assert snap.sensor_init_failed is True
    assert snap.logging is False
    assert snap.values is not None


@pytest.mark.parametrize("fw_ver", ["0.12-std", "0.12-i2c_1", "0.12-i2c_2", "0.12-i2c_45686_2"])
def test_decode_payload_values(fw_ver):
    payload, rec = make_payload(fw_ver)
    values = decode_payload(payload, fw_ver)
    assert list(values) == live_columns(fw_ver)
    assert "_pad" not in values
    for name, value in values.items():
        assert value == rec[name].item()
        assert type(value) in (int, float)


def test_decode_payload_variant_mismatch():
    payload, _ = make_payload("0.12-i2c_2")
    with pytest.raises(ValueError, match="Variant mismatch"):
        decode_payload(payload, "0.12-std")


def test_supports_live_view():
    assert not supports_live_view("0.11-std")
    assert not supports_live_view("0.9-std")
    assert not supports_live_view("")
    assert not supports_live_view("garbage")
    assert supports_live_view("0.12-i2c_2")
    assert supports_live_view("0.13")
    assert supports_live_view("1.0-std")


class FakeSerial:
    """Minimal pyserial stand-in: replies to b'k' with a canned byte string."""

    def __init__(self, reply: bytes = b""):
        self.reply = reply
        self.rx = b""
        self.peer = None
        self.writes = []
        self.resets = 0

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        out, self.rx = self.rx[:n], self.rx[n:]
        return out

    def write(self, data):
        self.writes.append(data)
        if data == b"k" and self.peer is not None:
            self.peer.rx += self.reply

    def reset_input_buffer(self):
        self.resets += 1
        self.rx = b""


def make_cass(reply: bytes) -> CassCommands:
    cass = CassCommands()
    data, cmd = FakeSerial(), FakeSerial(reply)
    cmd.peer = data
    data.is_open = cmd.is_open = True
    cass._ser_data, cass._ser_command = data, cmd
    return cass


def test_snapshot_round_trip():
    payload, rec = make_payload(STD)
    cass = make_cass(b"stale debug text\r\n" + make_frame(payload))
    snap = cass.snapshot(STD)
    assert cass._ser_command.writes == [b"k"]
    assert snap.values["tmicros"] == rec["tmicros"]


def test_snapshot_timeout_clears_input():
    cass = make_cass(b"")  # old firmware: ignores 'k'
    with pytest.raises(TimeoutError, match="too old"):
        cass.snapshot("0.11-std", timeout=0.05)
    assert cass._ser_data.resets >= 1


# ── SNAPSHOT_IMU frames (firmware 0.13+) ─────────────────────────────────────

from cass_logger_dev.live import (  # noqa: E402
    FRAME_SNAPSHOT_IMU,
    LIVE_IMU,
    LIVE_IMU_ACCEL,
    LIVE_IMU_GYRO,
    LIVE_IMU_HG,
    LIVE_IMU_MAG,
)


def make_imu_payload(fw_ver: str, imus: list, seed: int = 1) -> tuple[bytes, np.ndarray]:
    record, rec = make_payload(fw_ver, seed)
    body = struct.pack("<H", len(record)) + record + bytes([len(imus)])
    for port, valid, values in imus:
        body += LIVE_IMU.pack(3 if port == "S" else 1, 1, port.encode(), valid, *values)
    return body, rec


def test_snapshot_imu_frame_decodes_to_record_style_columns():
    fw = "0.13-i2c_45686"
    vals_s = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 0.0, 0.0, 0.0]
    vals_c = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    payload, rec = make_imu_payload(fw, [("S", LIVE_IMU_ACCEL | LIVE_IMU_GYRO | LIVE_IMU_MAG, vals_s),
                                         ("C", LIVE_IMU_ACCEL | LIVE_IMU_GYRO, vals_c)])  # no mag
    frame = FrameParser().feed(make_frame(payload, frame_type=FRAME_SNAPSHOT_IMU))[0]
    snap = decode_frame(frame, fw)
    assert list(snap.values) == live_columns(fw)
    assert snap.values["tmicros"] == rec["tmicros"]
    assert (snap.values["gx"], snap.values["wy"], snap.values["Tz"]) == (1.0, 5.0, 9.0)
    assert (snap.values["gx_i2c_c"], snap.values["wz_i2c_c"]) == (10.0, 60.0)
    assert np.isnan(snap.values["Tx_i2c_c"])  # not read


def test_snapshot_imu_frame_high_g():
    fw = "0.13-i2c_320g"
    vals = [0.0] * 9 + [100.0, 200.0, 300.0]
    payload, _ = make_imu_payload(fw, [("C", LIVE_IMU_HG, vals)])
    snap = decode_frame(FrameParser().feed(make_frame(payload, frame_type=FRAME_SNAPSHOT_IMU))[0], fw)
    assert snap.values["hgz_i2c_c"] == 300.0
    assert np.isnan(snap.values["gx"])  # the internal IMU missing from the frame


@pytest.mark.parametrize("fw_ver,imu_cols", [
    ("0.12-std", ["gx", "Tz"]),                       # in the record
    ("0.13-std", ["gx", "Tz"]),                       # internal FIFO IMU
    ("0.13-i2c_45686_2", ["gx", "Tz_i2c_c", "Tz_i2c_e"]),
    ("0.13-i2c_320g", ["gx", "hgx_i2c_c"]),
])
def test_live_columns_include_imus(fw_ver, imu_cols):
    cols = live_columns(fw_ver)
    assert all(c in cols for c in imu_cols)
    assert len(cols) == len(set(cols))


def test_snapshot_imu_frame_bad_length():
    payload, _ = make_imu_payload("0.13-std", [("S", LIVE_IMU_ACCEL, [0.0] * 12)])
    with pytest.raises(ValueError):
        decode_frame(FrameParser().feed(make_frame(payload[:-4], frame_type=FRAME_SNAPSHOT_IMU))[0], "0.13-std")


def test_snapshot_accepts_imu_frames():
    payload, rec = make_imu_payload("0.13-std", [("S", LIVE_IMU_ACCEL, [1.0] * 12)])
    cass = make_cass(make_frame(payload, frame_type=FRAME_SNAPSHOT_IMU))
    snap = cass.snapshot("0.13-std")
    assert snap.values["gx"] == 1.0 and snap.values["tmicros"] == rec["tmicros"]


# ── SNAPSHOT_PORTS (firmware 0.14, one "auto" firmware) ──────────────────────

from cass_logger_dev.live import (  # noqa: E402
    FLAG_IMU_FAILING,
    FLAG_PORT_WARNING,
    FRAME_SNAPSHOT_PORTS,
)
from cass_logger_dev.stream_format import PORT_ANALOG, PORT_IMU_NO_MAG, PORT_IMU_OK  # noqa: E402

AUTO = "0.14-auto"


def make_ports_payload(mask: int, ports, imus: list, seed: int = 1,
                       imu_on_analog: int = 0, pullup_mask: int = 0,
                       changed_mask: int = 0) -> tuple[bytes, np.ndarray]:
    record, rec = make_payload(AUTO, seed)
    body = struct.pack("<H", len(record)) + record + struct.pack("<III3B3BB", mask, pullup_mask, changed_mask,
                                                                 *ports[0], *ports[1], imu_on_analog)
    body += bytes([len(imus)])
    for port, valid, values in imus:
        body += LIVE_IMU.pack(3 if port == "S" else 1, 4, port.encode(), valid, *values)
    return body, rec


def test_snapshot_ports_frame():
    mask = 0x3FFFF & ~(0x7 << 9)  # port C has an IMU
    ports = ((PORT_IMU_OK, 4, 0x6B), (PORT_ANALOG, 0, 0))
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    payload, rec = make_ports_payload(mask, ports, [("C", LIVE_IMU_ACCEL | LIVE_IMU_HG, vals)])
    assert len(payload) == 2 + 40 + 4 + 4 + 4 + 6 + 1 + 1 + 52  # as the firmware sends it
    frame = FrameParser().feed(make_frame(payload, frame_type=FRAME_SNAPSHOT_PORTS))[0]
    snap = decode_frame(frame, AUTO)
    assert list(snap.values) == live_columns(AUTO)
    assert snap.values["d0"] == rec["d0"] and snap.values["e2"] == rec["e2"]
    assert all(np.isnan(snap.values[c]) for c in ("c0", "c1", "c2"))  # not real channels
    assert snap.values["gx_i2c_c"] == 1.0 and snap.values["hgz_i2c_c"] == 12.0
    assert np.isnan(snap.values["wx_i2c_c"]) and np.isnan(snap.values["gx_i2c_e"])
    assert snap.analog_mask == mask and snap.pullup_mask == 0 and snap.changed_mask == 0
    assert snap.ports["C"].device == "LSM6DSV320X + QMC6309" and snap.ports["E"].is_analog
    assert not (snap.port_warning or snap.imu_failing or snap.sensor_init_failed)
    assert snap.imu_on_analog == []


def test_snapshot_ports_imu_on_analog_port():
    ports = ((PORT_ANALOG, 0, 0), (PORT_ANALOG, 0, 0))
    payload, _ = make_ports_payload(0x3FFFF, ports, [], imu_on_analog=0b100001,  # A and F
                                    pullup_mask=0x38)
    snap = decode_frame(FrameParser().feed(
        make_frame(payload, flags=FLAG_SENSOR_INIT_FAILED, frame_type=FRAME_SNAPSHOT_PORTS))[0], AUTO)
    assert snap.sensor_init_failed and snap.imu_on_analog == ["A", "F"] and snap.pullup_mask == 0x38


def test_snapshot_ports_flags():
    ports = ((PORT_IMU_NO_MAG, 4, 0x6B), (PORT_ANALOG, 0, 0))
    payload, _ = make_ports_payload(0x3FFFF & ~(0x7 << 9), ports, [])
    snap = decode_frame(FrameParser().feed(
        make_frame(payload, flags=FLAG_PORT_WARNING, frame_type=FRAME_SNAPSHOT_PORTS))[0], AUTO)
    assert snap.port_warning and snap.ports["C"].state == PORT_IMU_NO_MAG
    # While recording: no payload, but the flag says a port IMU stopped answering.
    snap = decode_frame(FrameParser().feed(
        make_frame(flags=FLAG_LOGGING | FLAG_IMU_FAILING, frame_type=FRAME_SNAPSHOT_PORTS))[0], AUTO)
    assert snap.logging and snap.imu_failing and snap.values is None and snap.ports is None


def test_live_columns_auto_cover_every_port():
    cols = live_columns(AUTO)
    assert {"c0", "e0", "gx", "gx_i2c_c", "hgx_i2c_c", "gx_i2c_e", "hgx_i2c_e"} <= set(cols)
    assert len(cols) == len(set(cols))


def test_snapshot_ports_bad_length():
    payload, _ = make_ports_payload(0x3FFFF, ((0, 0, 0), (0, 0, 0)), [("S", LIVE_IMU_ACCEL, [0.0] * 12)])
    with pytest.raises(ValueError):
        decode_frame(FrameParser().feed(make_frame(payload[:-4], frame_type=FRAME_SNAPSHOT_PORTS))[0], AUTO)



# ── changed_mask: what changed since the logger powered up ────────────────────

from cass_logger_dev.live import CHANGED_PORT_BIT, changed_names  # noqa: E402


def test_snapshot_ports_changed_mask():
    ports = ((PORT_IMU_OK, 4, 0x6B), (PORT_ANALOG, 0, 0))
    changed = 1 << 12 | 1 << (CHANGED_PORT_BIT + 2)  # channel A0 and port C
    payload, _ = make_ports_payload(0x3FFFF & ~(0x7 << 9), ports, [("C", LIVE_IMU_ACCEL, [1.0] * 12)],
                                    pullup_mask=0x38, changed_mask=changed)
    snap = decode_frame(FrameParser().feed(
        make_frame(payload, flags=FLAG_SENSOR_INIT_FAILED, frame_type=FRAME_SNAPSHOT_PORTS))[0], AUTO)
    assert snap.changed_mask == changed and changed_names(changed) == ["A0", "port C"]
    assert snap.pullup_mask == 0x38 and snap.sensor_init_failed
    assert snap.ports["C"].state == PORT_IMU_OK and snap.values["gx_i2c_c"] == 1.0

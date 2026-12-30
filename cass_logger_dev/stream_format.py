"""
Block stream file format: parsing and decoding.

From firmware 0.13 the logger writes one file of tagged blocks instead of
back-to-back datrec structs.
Every block is a 5-byte header and a payload, all little-endian and packed::

    [0]     sync     0xA5
    [1]     type     0x01 FILE_HEADER, 0x02 SOURCE_INFO, 0x10 RECORD, 0x20 FIFO
    [2]     source   0 = the logger itself, else a FIFO source id
    [3..4]  len      uint16, payload bytes after the header

The file starts with one FILE_HEADER and one SOURCE_INFO per FIFO source,
then interleaves RECORD blocks (one datrec per 500 Hz tick) and FIFO blocks
(every FIFO word an IMU produced, each with its own time). All times are
``filemicros`` (µs), the same clock as the datrec ``tmicros``.

This parser reads format versions 3 (firmware 0.13, the first released version)
and 4 (0.14: one firmware that detects ports C and E; FILE_HEADER adds the
analog channel mask and what was on each port, and the datrec is always the
18-channel layout).

This module does no serial I/O, so it can be tested without hardware. Full
spec: ``docs/stream-format.md`` in cass-logger-fw.
"""

from __future__ import annotations

import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .firmware_structs import COLUMN_ORDERS, FIRMWARE_DTYPES

SYNC = 0xA5
MAGIC = b"CASS"
FORMAT_VERSIONS = (3, 4)

BLOCK_FILE_HEADER = 0x01
BLOCK_SOURCE_INFO = 0x02
BLOCK_RECORD = 0x10
BLOCK_FIFO = 0x20
KNOWN_BLOCKS = {BLOCK_FILE_HEADER, BLOCK_SOURCE_INFO, BLOCK_RECORD, BLOCK_FIFO}

HEADER_LEN = 5
FILE_HEADER = struct.Struct("<4sH16s8sHHB")  # magic, format_version, fw_version, device_id, record_rate_hz, record_len, n_sources
# v4 appends: analog_mask, pullup_mask, then (state, device_type, i2c_addr) for
# port C and port E.
FILE_HEADER_V4_EXTRA = struct.Struct("<II3B3B")
FILE_HEADER_SIZES = {3: FILE_HEADER.size, 4: FILE_HEADER.size + FILE_HEADER_V4_EXTRA.size}  # 35, 49
FILE_HEADER_MAX = max(FILE_HEADER_SIZES.values())

# Port states (StreamPortInfo.state, v4+).
PORT_ANALOG = 0      # 3 analog channels in the datrec
PORT_IMU_OK = 1      # an IMU, with its magnetometer if it has one
PORT_IMU_NO_MAG = 2  # an IMU whose expected magnetometer didn't answer: recorded 6-DoF
PORT_FAULT = 3       # an I2C device the logger doesn't know, or an IMU that failed to set up
PORT_WRONG_PORT = 4  # an IMU wired for the other port (SDA/SCL swapped): a fault too
PORT_IMU_LOST = 5    # an IMU found earlier no longer answers (unplugged/broken cable): a fault too
PORT_STATE_NAMES = {PORT_ANALOG: "analog", PORT_IMU_OK: "imu", PORT_IMU_NO_MAG: "imu_no_mag", PORT_FAULT: "fault",
                    PORT_WRONG_PORT: "wrong_port", PORT_IMU_LOST: "imu_lost"}

# FIFO block header: flags, entry count, read time.
FIFO_HEADER = struct.Struct("<BBI")

# FIFO block flags: events since the source's previous block.
FIFO_BLOCK_FLAGS = {
    0x01: "overrun",      # the IMU FIFO overran: oldest words lost
    0x02: "read_failed",  # a FIFO read failed on the bus: words may be lost
    0x04: "late",         # a read was still running a tick later and was aborted
    0x08: "sync_lost",    # sample timing lost (INT1 pairing or clock fit): times are estimates
    0x10: "resynced",     # sample timing re-established
}

# FIFO entry flags. With neither set, t_us is an estimate (the time of the read).
FIFO_ENTRY_T_EDGE = 0x01  # t_us is the INT1 edge of the sample's ODR instant
FIFO_ENTRY_T_FIT = 0x02   # t_us is from a converged fit of the IMU's sample clock

FIFO_ENTRY_DTYPE = np.dtype(
    [("t_us", "<u4"), ("tag", "u1"), ("flags", "u1"), ("data", "u1", (6,))]
)
"""One FIFO entry: filemicros time, FIFO tag byte, FIFO_ENTRY_* flags, 6 raw data bytes."""

# Device types (DEVICE_* in cass-logger-fw variantConfig.h)
DEVICE_ICM20948 = 1
DEVICE_ICM45686 = 2
DEVICE_ICM45686_MAG = 3
DEVICE_LSM6DSV320X = 4
DEVICE_NAMES = {
    DEVICE_ICM20948: "ICM-20948",
    DEVICE_ICM45686: "ICM-45686",
    DEVICE_ICM45686_MAG: "ICM-45686 + QMC6309",
    DEVICE_LSM6DSV320X: "LSM6DSV320X",  # + " + QMC6309" when it has its magnetometer
}


def device_name(device_type: int, has_mag: bool = True) -> str:
    """A part's display name. The LSM6DSV320X's QMC6309 is named only when
    present (the ICM-45686's has its own device type)."""
    name = DEVICE_NAMES.get(device_type, f"device {device_type}")
    if device_type == DEVICE_LSM6DSV320X and has_mag:
        name += " + QMC6309"
    return name

# Sensor codes (tag >> 3), the same for every source (the LSM6DSV320X's own FIFO tags).
TAG_GYRO = 0x01
TAG_ACCEL = 0x02       # the LSM6DSV320X's low-g accelerometer
TAG_TIMESTAMP = 0x04
TAG_MAG = 0x0E
TAG_MAG_NACK = 0x19
TAG_ACCEL_HG = 0x1D

# SOURCE_INFO: a common header (source_kind, device_type, port),
# then a kind-specific part. IMU: i2c_addr, sensors bitmask, then one
# (rate_hz, scale) pair per set bit, in bit order.
SOURCE_HEADER = struct.Struct("<BBc")
SOURCE_KIND_IMU = 1
IMU_INFO = struct.Struct("<BB")
IMU_SENSOR_PAIR = struct.Struct("<ff")

# IMU sensor bits (SOURCE_INFO `sensors`, live view `valid`), in pair order.
IMU_ACCEL = 0x01
IMU_GYRO = 0x02
IMU_MAG = 0x04
IMU_ACCEL_HG = 0x08
IMU_SENSOR_NAMES = {IMU_ACCEL: "accel", IMU_GYRO: "gyro", IMU_MAG: "mag", IMU_ACCEL_HG: "accel_hg"}


class StreamFormatError(ValueError):
    """The file isn't a block stream file, or its header is unusable."""


@dataclass
class SourceInfo:
    """One source, from its SOURCE_INFO block.

    ``source_kind`` is ``SOURCE_KIND_IMU`` for every source so far; the IMU
    fields are only meaningful for IMUs. ``sensors`` is the IMU's sensor
    bitmask (``IMU_*``); a sensor not in it has rate and scale 0.
    """

    source_id: int
    source_kind: int
    device_type: int
    port: str
    i2c_addr: int = 0
    sensors: int = 0
    accel_hz: float = 0.0
    gyro_hz: float = 0.0
    mag_hz: float = 0.0
    hg_hz: float = 0.0
    accel_mg_per_lsb: float = 0.0
    gyro_mdps_per_lsb: float = 0.0
    mag_mG_per_lsb: float = 0.0
    hg_mg_per_lsb: float = 0.0

    @property
    def device(self) -> str:
        return device_name(self.device_type, self.has_mag)

    @property
    def is_imu(self) -> bool:
        return self.source_kind == SOURCE_KIND_IMU

    @property
    def has_mag(self) -> bool:
        return bool(self.sensors & IMU_MAG)


@dataclass
class PortInfo:
    """What was on port C or E (FILE_HEADER v4+, live view 0.14+)."""

    state: int          # PORT_*
    device_type: int    # DEVICE_*, 0 if no IMU was identified
    i2c_addr: int       # 7-bit address of the device found, 0 if none

    @property
    def state_name(self) -> str:
        return PORT_STATE_NAMES.get(self.state, f"state {self.state}")

    @property
    def is_analog(self) -> bool:
        return self.state == PORT_ANALOG

    @property
    def device(self) -> str:
        """The IMU's name, or "" if there is none."""
        if not self.device_type:
            return ""
        return device_name(self.device_type, has_mag=self.state != PORT_IMU_NO_MAG)


def ports_from_bytes(raw: bytes) -> dict[str, PortInfo]:
    """Two StreamPortInfo (port C, then port E) as {"C": ..., "E": ...}."""
    return {port: PortInfo(*raw[3 * i : 3 * i + 3]) for i, port in enumerate("CE")}


def _parse_source_info(buf: bytes, p: int, length: int, src: int) -> Optional[SourceInfo]:
    """A SOURCE_INFO payload, or None if it's malformed. Kinds this parser
    doesn't know are returned with just the common header filled in."""
    if length < SOURCE_HEADER.size:
        return None
    kind, dev, port = SOURCE_HEADER.unpack_from(buf, p)
    info = SourceInfo(src, kind, dev, port.decode("ascii", errors="replace"))
    if kind != SOURCE_KIND_IMU:
        return info
    q = p + SOURCE_HEADER.size
    if length < SOURCE_HEADER.size + IMU_INFO.size:
        return None
    info.i2c_addr, info.sensors = IMU_INFO.unpack_from(buf, q)
    q += IMU_INFO.size
    n_pairs = bin(info.sensors).count("1")
    if length != SOURCE_HEADER.size + IMU_INFO.size + n_pairs * IMU_SENSOR_PAIR.size:
        return None
    # One pair per set bit, in bit order; pairs for bits not known yet are skipped.
    for bit in range(8):
        if not info.sensors & (1 << bit):
            continue
        rate, scale = IMU_SENSOR_PAIR.unpack_from(buf, q)
        q += IMU_SENSOR_PAIR.size
        name = IMU_SENSOR_NAMES.get(1 << bit)
        if name == "accel":
            info.accel_hz, info.accel_mg_per_lsb = rate, scale
        elif name == "gyro":
            info.gyro_hz, info.gyro_mdps_per_lsb = rate, scale
        elif name == "mag":
            info.mag_hz, info.mag_mG_per_lsb = rate, scale
        elif name == "accel_hg":
            info.hg_hz, info.hg_mg_per_lsb = rate, scale
    return info


@dataclass
class StreamFile:
    """A parsed block stream file, still in raw units.

    ``records`` are the raw datrec structs. ``fifo`` maps source id to its raw
    FIFO entries (``FIFO_ENTRY_DTYPE``) in file order. ``blocks`` maps source id
    to one ``(record_index, flags, read_us, count)`` per FIFO block: the record
    index is how many RECORD blocks came before it, and read_us the filemicros
    time of its FIFO read.
    """

    fw_version: str
    format_version: int
    record_rate_hz: int
    record_len: int
    sources: dict[int, SourceInfo]
    records: np.ndarray
    fifo: dict[int, np.ndarray]
    blocks: dict[int, list[tuple[int, int, int, int]]]
    device_id: str = ""       # "" if the logger's ID wasn't set
    truncated: bool = False   # the last block ran past the end of the file
    skipped_bytes: int = 0    # bytes dropped while resyncing after corruption
    analog_mask: Optional[int] = None  # v4+: bit n set = datrec field a<n> is a real channel
    pullup_mask: Optional[int] = None  # v4+: bit n set = channel a<n> had the 22k pull-up on
    ports: dict[str, PortInfo] = field(default_factory=dict)  # v4+: "C", "E"


@dataclass
class ImuData:
    """Decoded data from one FIFO IMU, in physical units.

    Every frame has ``tmicros`` (µs) and ``t`` (s) on the same zero as the
    records DataFrame, and two flags for how good the time is: ``t_edge``, the
    sample's INT1 edge (LSM6DSV320X), and ``t_fit``, from a converged fit of the
    IMU's sample clock (ICM-20948, ICM-45686, which have no INT pin wired). With neither,
    the time is an estimate (timing lost; see ``events``). Accelerometers are in
    mg, the gyro in dps and the magnetometer in µT, like the other variants.
    """

    port: str
    device: str
    accel: pd.DataFrame       # accelerometer (LSM6DSV320X: low-g, ±16 g): x, y, z [mg]
    accel_hg: pd.DataFrame    # high-g accelerometer (LSM6DSV320X, ±320 g): x, y, z [mg]; else empty
    gyro: pd.DataFrame        # x, y, z [dps]
    mag: pd.DataFrame         # x, y, z [µT]
    timestamp: pd.DataFrame   # raw IMU timestamp counter: ticks (LSM ~22.2 µs, ICM 1 µs)
    events: pd.DataFrame      # tmicros, t, and one bool column per FIFO_BLOCK_FLAGS name
    reads: pd.DataFrame       # one row per FIFO block: tmicros, t of its read, entries
    mag_nacks: int            # LSM6DSV320X sensor hub cycles where the QMC6309 didn't answer
    unknown_words: int        # FIFO words with an unexpected tag
    dropped_samples: dict[str, int] = field(default_factory=dict)  # isolated bad times per sensor
    backward_steps: dict[str, list[int]] = field(default_factory=dict)  # row indices after filtering

    def timing_warnings(self) -> list[str]:
        """Describe FIFO timing problems, including steps we couldn't safely remove."""
        messages = [
            f"{self.port} {name}: dropped {count} sample(s) with an isolated bad time"
            for name, count in self.dropped_samples.items()
        ]
        for name, rows in self.backward_steps.items():
            times = getattr(self, name)["t"]
            i = rows[0]
            messages.append(
                f"{self.port} {name}: {len(rows)} backward step(s), first at sample {i} "
                f"({times.iloc[i - 1]:.6f} to {times.iloc[i]:.6f} s)"
            )
        return messages


@dataclass
class StreamData:
    """Everything in a block stream file, decoded.

    ``records`` is the same DataFrame ``CassCommands.process_data_file``
    returns. ``imu`` maps port letter ("C", "E") to that IMU's data.
    ``ports`` (firmware 0.14+) says what was on ports C and E; it's empty
    for older files, where the variant in ``fw_version`` says.
    """

    fw_version: str
    records: pd.DataFrame
    imu: dict[str, ImuData] = field(default_factory=dict)
    device_id: str = ""       # "" for legacy files and loggers with no ID set
    truncated: bool = False
    skipped_bytes: int = 0
    ports: dict[str, PortInfo] = field(default_factory=dict)
    pullup_mask: Optional[int] = None  # 0.14+: bit n set = channel a<n> had the 22k pull-up on


def is_stream_file(path: Union[str, Path]) -> bool:
    """True if the file starts with a block stream FILE_HEADER."""
    with open(path, "rb") as f:
        head = f.read(HEADER_LEN + len(MAGIC))
    return _is_stream_header(head)


def _is_stream_header(head: bytes) -> bool:
    return (
        len(head) >= HEADER_LEN + len(MAGIC)
        and head[0] == SYNC
        and head[1] == BLOCK_FILE_HEADER
        and head[HEADER_LEN : HEADER_LEN + len(MAGIC)] == MAGIC
    )


def _record_dtype(fw_version: str, record_len: Optional[int] = None) -> tuple[np.dtype, list[str]]:
    # Imported here to avoid a circular import (cass_commands imports this module).
    from .cass_commands import CassCommands

    key = CassCommands.get_dtype_key(fw_version, record_len)
    return FIRMWARE_DTYPES[key]().newbyteorder("<"), COLUMN_ORDERS[key]


def _block_ok(buf: bytes, i: int, btype: int, length: int, record_len: int, header_len: int) -> bool:
    """Checks a block's length against what its type allows."""
    if btype == BLOCK_RECORD:
        return length == record_len
    if btype == BLOCK_FIFO:
        return (length >= FIFO_HEADER.size
                and length == FIFO_HEADER.size + FIFO_ENTRY_DTYPE.itemsize * buf[i + HEADER_LEN + 1])
    if btype == BLOCK_FILE_HEADER:
        return length == header_len
    return length >= 1  # SOURCE_INFO: device-specific


@dataclass
class FileInfo:
    """A stream file's FILE_HEADER: who wrote it and how to read its records."""

    fw_version: str
    device_id: str            # "" if the logger's ID wasn't set
    format_version: int
    record_rate_hz: int
    record_len: int
    analog_mask: Optional[int] = None  # v4+
    pullup_mask: Optional[int] = None  # v4+
    ports: dict[str, PortInfo] = field(default_factory=dict)  # v4+

    @property
    def header_len(self) -> int:
        return FILE_HEADER_SIZES[self.format_version]


def _parse_file_header(buf: bytes) -> FileInfo:
    """The FILE_HEADER at the start of buf (header block included)."""
    if not _is_stream_header(buf):
        raise StreamFormatError("Not a block stream file (no FILE_HEADER at the start)")
    hdr_len = struct.unpack_from("<H", buf, 3)[0]
    if len(buf) < HEADER_LEN + 6:
        raise StreamFormatError("FILE_HEADER is cut short")
    fmt = struct.unpack_from("<H", buf, HEADER_LEN + 4)[0]
    if fmt not in FORMAT_VERSIONS:
        raise StreamFormatError(f"Unsupported stream format version {fmt} (parser knows {FORMAT_VERSIONS})")
    expected = FILE_HEADER_SIZES[fmt]
    if hdr_len != expected or len(buf) < HEADER_LEN + expected:
        raise StreamFormatError(f"FILE_HEADER is cut short or the wrong length ({hdr_len} bytes, "
                                f"expected {expected} for format version {fmt})")
    _magic, _fmt, fw, dev, rate, record_len, _n_sources = FILE_HEADER.unpack_from(buf, HEADER_LEN)
    info = FileInfo(
        fw_version=fw.split(b"\0", 1)[0].decode("ascii", errors="replace"),
        device_id=dev.split(b"\0", 1)[0].decode("ascii", errors="replace"),
        format_version=fmt,
        record_rate_hz=rate,
        record_len=record_len,
    )
    if fmt >= 4:
        mask, pullups, *port_bytes = FILE_HEADER_V4_EXTRA.unpack_from(buf, HEADER_LEN + FILE_HEADER.size)
        info.analog_mask = mask
        info.pullup_mask = pullups
        info.ports = ports_from_bytes(bytes(port_bytes))
    return info


def read_file_info(path: Union[str, Path]) -> Optional[FileInfo]:
    """A stream file's FILE_HEADER, without reading the rest of the file.

    Returns None for a pre-0.13 file (raw datrec structs, no header): its
    firmware version and device ID are only in the download's metadata.txt.

    Raises
    ------
    StreamFormatError
        If the header is unusable (see ``read_stream``).
    """
    with open(path, "rb") as f:
        head = f.read(HEADER_LEN + FILE_HEADER_MAX)
    if not _is_stream_header(head):
        return None
    return _parse_file_header(head)


def read_stream(source: Union[str, Path, bytes]) -> StreamFile:
    """Parse a block stream file (path or bytes) into raw arrays.

    A block that runs past the end of the file (power loss, or the download
    skipping a partial last buffer) ends the parse with ``truncated`` set.
    Bytes that don't start a valid block are skipped until the next one, and
    counted in ``skipped_bytes``.

    Raises
    ------
    StreamFormatError
        If the data doesn't start with a FILE_HEADER, or its format version or
        record layout isn't one this parser knows.
    """
    buf = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    buf = bytes(buf)
    mv = memoryview(buf)
    n = len(buf)
    info = _parse_file_header(buf)
    fw_version, device_id, fmt = info.fw_version, info.device_id, info.format_version
    rate, record_len = info.record_rate_hz, info.record_len
    try:
        rec_dtype, _ = _record_dtype(fw_version, record_len)
    except ValueError as exc:
        raise StreamFormatError(str(exc)) from exc
    if rec_dtype.itemsize != record_len:
        raise StreamFormatError(
            f"Record length mismatch: file says {record_len} bytes, firmware '{fw_version}' "
            f"layout is {rec_dtype.itemsize}"
        )

    sources: dict[int, SourceInfo] = {}
    record_slices: list[memoryview] = []
    fifo_slices: dict[int, list[memoryview]] = {}
    blocks: dict[int, list[tuple[int, int, int, int]]] = {}
    truncated = False
    skipped = 0
    entry_len = FIFO_ENTRY_DTYPE.itemsize

    # A block that runs past the end is either the cut-off last block or a
    # corrupt header. It only counts as truncation if no valid block follows;
    # this holds the skip count from that point, to restore if so.
    past_end_skipped: Optional[int] = None

    i = 0
    while i + HEADER_LEN <= n:
        btype = buf[i + 1]
        length = buf[i + 3] | (buf[i + 4] << 8)
        end = i + HEADER_LEN + length
        if buf[i] == SYNC and btype in KNOWN_BLOCKS:
            if end > n:
                if past_end_skipped is None:
                    past_end_skipped = skipped
            elif _block_ok(buf, i, btype, length, record_len, info.header_len):
                past_end_skipped = None
                src = buf[i + 2]
                p = i + HEADER_LEN
                if btype == BLOCK_RECORD:
                    record_slices.append(mv[p:end])
                elif btype == BLOCK_FIFO:
                    flags, count, read_us = FIFO_HEADER.unpack_from(buf, p)
                    if count:
                        first = p + FIFO_HEADER.size
                        fifo_slices.setdefault(src, []).append(mv[first : first + count * entry_len])
                    blocks.setdefault(src, []).append((len(record_slices), flags, read_us, count))
                elif btype == BLOCK_SOURCE_INFO:
                    src_info = _parse_source_info(buf, p, length, src)
                    if src_info is not None:
                        sources[src] = src_info
                i = end
                continue
        # Not a valid block here: resync at the next sync byte.
        nxt = buf.find(bytes([SYNC]), i + 1)
        if nxt < 0:
            skipped += n - i
            i = n
            break
        skipped += nxt - i
        i = nxt
    if past_end_skipped is not None:
        truncated = True
        skipped = past_end_skipped
    elif 0 < n - i < HEADER_LEN:
        truncated = True

    records = np.frombuffer(b"".join(record_slices), dtype=rec_dtype)
    fifo = {
        src: np.frombuffer(b"".join(slices), dtype=FIFO_ENTRY_DTYPE)
        for src, slices in fifo_slices.items()
    }
    return StreamFile(fw_version, fmt, rate, record_len, sources, records, fifo, blocks,
                      device_id, truncated, skipped, analog_mask=info.analog_mask,
                      pullup_mask=info.pullup_mask, ports=info.ports)


def unwrap_u32(values: np.ndarray) -> np.ndarray:
    """Unwrap a uint32 µs counter (wraps every ~71.6 min) into int64.

    Steps between neighbours are taken as signed 32-bit differences, so values
    may go slightly backwards (FIFO entries do) but never jump by half a wrap.
    """
    v = np.asarray(values).astype(np.int64) & 0xFFFFFFFF
    if v.size == 0:
        return v
    steps = ((np.diff(v) + 2**31) % 2**32) - 2**31
    return np.concatenate(([v[0]], v[0] + np.cumsum(steps)))


def _time_columns(t_us: np.ndarray, t0: int) -> dict[str, np.ndarray]:
    tmicros = unwrap_u32(t_us) - t0
    return {"tmicros": tmicros, "t": tmicros * 1e-6}


def _time_flags(entries: np.ndarray) -> dict[str, np.ndarray]:
    return {"t_edge": (entries["flags"] & FIFO_ENTRY_T_EDGE) != 0,
            "t_fit": (entries["flags"] & FIFO_ENTRY_T_FIT) != 0}


def _xyz_frame(entries: np.ndarray, scale: float, t0: int) -> pd.DataFrame:
    xyz = entries["data"].copy().view("<i2").reshape(-1, 3).astype(np.float64) * scale
    cols = _time_columns(entries["t_us"], t0)
    cols.update(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], **_time_flags(entries))
    return pd.DataFrame(cols)


def _isolated_bad_times(t: np.ndarray) -> np.ndarray:
    """Find lone excursions in one sensor's unwrapped µs times.

    Before the FIFO clock fix a single sample could be seconds off. Keep
    small steps (a few ms) and require the excursion to exceed the span
    between the neighbours, so a real gap by itself never qualifies.
    """
    prev, cur, nxt = t[:-2], t[1:-1], t[2:]
    margin = np.maximum(nxt - prev, 10_000)
    bad = np.zeros(len(t), dtype=bool)
    bad[1:-1] = (nxt >= prev) & ((cur > nxt + margin) | (cur < prev - margin))
    # If both sides of a reversal qualify, we can't tell which one is wrong.
    return np.flatnonzero(bad[1:-1] & ~bad[:-2] & ~bad[2:]) + 1


def decode_imu(entries: np.ndarray, info: SourceInfo, t0: int,
               blocks: list[tuple[int, int, int, int]]) -> ImuData:
    """Decode one IMU source's raw FIFO entries into physical units.

    ``t0`` is the raw (unwrapped) tmicros that becomes zero.
    """
    sensor = entries["tag"] >> 3
    pick = lambda code: entries[sensor == code]  # noqa: E731

    ts = pick(TAG_TIMESTAMP)
    ts_cols = _time_columns(ts["t_us"], t0)
    ts_cols["ticks"] = ts["data"][:, :4].copy().view("<u4").ravel()
    ts_cols.update(_time_flags(ts))

    # Each block's time: the time of its FIFO read.
    block_t = unwrap_u32(np.array([b[2] for b in blocks], dtype=np.int64)) - t0
    block_flags = np.array([b[1] for b in blocks], dtype=np.int64)

    has_flags = block_flags != 0
    ev = {"tmicros": block_t[has_flags], "t": block_t[has_flags] * 1e-6}
    for bit, name in FIFO_BLOCK_FLAGS.items():
        ev[name] = (block_flags[has_flags] & bit) != 0

    reads = pd.DataFrame({"tmicros": block_t, "t": block_t * 1e-6,
                          "entries": np.array([b[3] for b in blocks], dtype=np.int64)})

    known = {TAG_GYRO, TAG_ACCEL, TAG_TIMESTAMP, TAG_MAG, TAG_MAG_NACK, TAG_ACCEL_HG}
    imu = ImuData(
        port=info.port,
        device=info.device,
        accel=_xyz_frame(pick(TAG_ACCEL), info.accel_mg_per_lsb, t0),
        accel_hg=_xyz_frame(pick(TAG_ACCEL_HG), info.hg_mg_per_lsb, t0),
        gyro=_xyz_frame(pick(TAG_GYRO), info.gyro_mdps_per_lsb / 1000.0, t0),
        mag=_xyz_frame(pick(TAG_MAG), info.mag_mG_per_lsb * 0.1, t0),  # 1 mG = 0.1 µT
        timestamp=pd.DataFrame(ts_cols),
        events=pd.DataFrame(ev),
        reads=reads,
        mag_nacks=int(np.count_nonzero(sensor == TAG_MAG_NACK)),
        unknown_words=int(np.count_nonzero(~np.isin(sensor, list(known)))),
    )
    # Check each sensor separately, across FIFO reads. Never alter the raw
    # counter, block diagnostics or acquisition order.
    for name in ("accel", "accel_hg", "gyro", "mag"):
        frame = getattr(imu, name)
        t = frame["tmicros"].to_numpy()
        bad = _isolated_bad_times(t)
        if bad.size:
            imu.dropped_samples[name] = len(bad)
            frame = frame.drop(index=bad).reset_index(drop=True)
            setattr(imu, name, frame)
            t = frame["tmicros"].to_numpy()
        backwards = np.flatnonzero(np.diff(t) < 0) + 1
        if backwards.size:
            imu.backward_steps[name] = backwards.tolist()
    return imu


def masked_analog_fields(dtype: np.dtype, analog_mask: Optional[int]) -> list[str]:
    """The datrec fields ``analog_mask`` marks as not real (empty if there's no
    mask). Bit n is the n-th analog field after ``tmicros`` (Teensy pin An)."""
    if analog_mask is None:
        return []
    fields = [n for n in dtype.names if n != "tmicros" and not n.startswith("_")]
    return [name for bit, name in enumerate(fields) if not analog_mask >> bit & 1]


def records_frame(stream: StreamFile) -> tuple[pd.DataFrame, int]:
    """The RECORD blocks as a DataFrame, plus the raw tmicros used as zero.

    Same columns and ``t`` as ``CassCommands.process_data_file`` gives for the
    legacy format, but with tmicros properly unwrapped across the 32-bit wrap.

    From format v4 the record always has all 18 analog fields; the ones not in
    ``analog_mask`` (a port with an I2C device) are left out, so the columns
    match what 0.13 gave for the same ports (e.g. no ``c0``-``c2`` with an IMU
    on port C).
    """
    _, column_order = _record_dtype(stream.fw_version, stream.record_len)
    df = pd.DataFrame(stream.records)
    df = df.drop(columns=masked_analog_fields(stream.records.dtype, stream.analog_mask))
    tmicros = unwrap_u32(stream.records["tmicros"])
    t0 = int(tmicros[0]) if len(tmicros) else 0
    df["tmicros"] = tmicros - t0
    df.insert(1, "t", df["tmicros"] * 1e-6)
    df = df[[col for col in column_order if col in df.columns]]
    return df, t0


def process_stream(source: Union[str, Path, bytes, StreamFile]) -> StreamData:
    """Parse and decode a block stream file into DataFrames.

    All times (records and every IMU frame) share one zero: the first record.
    """
    stream = source if isinstance(source, StreamFile) else read_stream(source)
    records, t0 = records_frame(stream)

    data = StreamData(stream.fw_version, records, device_id=stream.device_id,
                      truncated=stream.truncated, skipped_bytes=stream.skipped_bytes,
                      ports=stream.ports, pullup_mask=stream.pullup_mask)
    for src, info in stream.sources.items():
        if not info.is_imu:
            continue  # a kind this parser can't decode yet
        entries = stream.fifo.get(src, np.zeros(0, dtype=FIFO_ENTRY_DTYPE))
        data.imu[info.port] = decode_imu(entries, info, t0, stream.blocks.get(src, []))
    return data


# ── Files from before firmware 0.13 ───────────────────────────────────────────
# Back-to-back datrec structs with the IMUs polled into each record (500 Hz).
# legacy_stream_data() presents them the same way as a stream file, so code
# written for process_stream_file() reads both.

# Record column suffix per port in the legacy layouts.
_LEGACY_IMU_SUFFIXES = {"S": [""], "C": ["_i2c", "_i2c_c"], "E": ["_i2c_e"]}


# One ICM-45686 gyro LSB at ±2000 dps, in mdps (2000 dps / 32768 × 1000).
ICM45686_GYRO_MDPS_PER_LSB = 2000 / 32.768


def gyro_in_mdps(values: np.ndarray) -> bool:
    """True if pre-0.13 ICM-45686 gyro readings are in mdps instead of dps.

    Firmware 0.10 built between 2026-07-07 and 2026-08-03 scaled the ICM-45686
    gyro by FSR / 32.768 (mdps per LSB) instead of FSR / 32768 (dps), under the
    same version string, so the data has to say which. In mdps every reading
    is a whole number of 61.035 mdps LSBs, so no nonzero reading is smaller
    than that. A dps recording always has nonzero readings below 61 dps (any
    time the logger isn't spinning), so converted data never matches again.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v) & (v != 0)]
    if v.size == 0:
        return False  # gyro off or never read: nothing to convert
    lsbs = np.abs(v) / ICM45686_GYRO_MDPS_PER_LSB
    whole = np.abs(lsbs - np.round(lsbs)) < 0.01
    return bool((lsbs >= 0.99).mean() > 0.999 and whole.mean() > 0.999)


def fix_icm45686_gyro_units(records: pd.DataFrame, fw_version: str, name: str = "") -> pd.DataFrame:
    """A pre-0.13 record table with its ICM-45686 gyro columns in dps.

    Returns ``records`` itself if nothing needs converting, else a copy with
    the mdps columns divided by 1000 (and a warning). Only variants with an
    ICM-45686 in the records ("45686" in the variant) are checked.
    """
    variant = fw_version.strip().split("-", 1)[1] if "-" in (fw_version or "") else "std"
    if "45686" not in variant:
        return records
    for suffix in ("_i2c", "_i2c_c", "_i2c_e"):
        cols = [f"w{axis}{suffix}" for axis in "xyz"]
        if all(c in records.columns for c in cols) and gyro_in_mdps(records[cols].to_numpy()):
            records = records.copy()
            records[cols] = records[cols] / 1000.0
            warnings.warn(
                f"{name or 'records'}: ICM-45686 gyro columns {cols} were written in mdps "
                "(firmware 0.10 built 2026-07-07 to 08-03); converted to dps.",
                stacklevel=3,
            )
    return records


def _empty_frame(*cols: str) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in ("tmicros", "t") + cols})


def legacy_stream_data(records: pd.DataFrame, fw_version: str) -> StreamData:
    """A legacy (pre-0.13) file's records as a StreamData.

    ``records`` is the DataFrame from ``CassCommands.process_data_file`` and is
    kept as-is (IMU columns included), except that ICM-45686 gyro columns
    written in mdps are converted to dps (see ``fix_icm45686_gyro_units``).
    Each IMU in it also gets an ``ImuData`` built from its record columns: one
    sample per record (500 Hz), timed by the record (``t_edge`` and ``t_fit``
    False), with no timestamp, event or read tables.
    """
    variant = fw_version.split("-", 1)[1] if "-" in fw_version else "std"
    records = fix_icm45686_gyro_units(records, fw_version)  # a no-op for process_data_file's output
    data = StreamData(fw_version, records)
    for port, suffixes in _LEGACY_IMU_SUFFIXES.items():
        s = next((s for s in suffixes if f"gx{s}" in records.columns), None)
        if s is None:
            continue
        device = "ICM-45686 + QMC6309" if port != "S" and "45686" in variant else "ICM-20948"

        def frame(prefix: str) -> pd.DataFrame:
            f = pd.DataFrame({"tmicros": records["tmicros"], "t": records["t"]})
            for axis in "xyz":
                f[axis] = records[f"{prefix}{axis}{s}"].astype(np.float64)
            f["t_edge"] = False
            f["t_fit"] = False
            return f

        data.imu[port] = ImuData(
            port=port,
            device=device,
            accel=frame("g"),
            accel_hg=_empty_frame("x", "y", "z", "t_edge", "t_fit"),
            gyro=frame("w"),
            mag=frame("T"),
            timestamp=_empty_frame("ticks", "t_edge", "t_fit"),
            events=_empty_frame(*FIFO_BLOCK_FLAGS.values()),
            reads=_empty_frame("entries"),
            mag_nacks=0,
            unknown_words=0,
        )
    return data

"""Minimal zero-dependency 32-bit float linear OpenEXR writer and reader for RGBA/RGB arrays.

Writes standard uncompressed scanline OpenEXR 2.0 files (FLOAT pixel type, B/G/R/A channel order)
natively readable by Blender 5.0+ with full 32-bit linear float precision.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _exr_attr(name: str, attr_type: str, data: bytes) -> bytes:
    return (
        name.encode("ascii")
        + b"\x00"
        + attr_type.encode("ascii")
        + b"\x00"
        + struct.pack("<I", len(data))
        + data
    )


def write_exr(path: str | Path, image: np.ndarray) -> None:
    """Write an (H, W, 3) or (H, W, 4) float32 array to an uncompressed scanline OpenEXR file.

    Convention: image[0] is the TOP row (standard image/EXR top-down scanline order).
    Values are stored verbatim as 32-bit IEEE 754 floats (linear scene-referred).
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected (H, W, 3|4) array, got {arr.shape}")

    height, width, channels = arr.shape
    if channels == 3:
        rgba = np.empty((height, width, 4), dtype=np.float32)
        rgba[..., :3] = arr
        rgba[..., 3] = 1.0
    else:
        rgba = arr

    # OpenEXR channels must be sorted alphabetically: A, B, G, R
    ch_names = ["A", "B", "G", "R"]
    ch_indices = [3, 2, 1, 0]

    chlist = bytearray()
    for ch in ch_names:
        chlist += ch.encode("ascii") + b"\x00"
        # pixel_type=2 (FLOAT), pLinear=0, reserved=0,0,0, xSampling=1, ySampling=1
        chlist += struct.pack("<iB3sii", 2, 0, b"\x00\x00\x00", 1, 1)
    chlist += b"\x00"

    header = bytearray()
    header += struct.pack("<II", 20000630, 2)  # Magic + version 2 (single-part scanline)
    header += _exr_attr("channels", "chlist", bytes(chlist))
    header += _exr_attr("compression", "compression", struct.pack("<B", 0))  # NO_COMPRESSION
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header += _exr_attr("dataWindow", "box2i", box)
    header += _exr_attr("displayWindow", "box2i", box)
    header += _exr_attr("lineOrder", "lineOrder", struct.pack("<B", 0))  # INCREASING_Y
    header += _exr_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _exr_attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += _exr_attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += b"\x00"  # End of header

    # Scanline offset table: height uint64 entries
    offset_table_start = len(header)
    scanline_data_bytes = width * 4 * 4  # 4 channels * 4 bytes/float
    scanline_record_bytes = 8 + scanline_data_bytes  # int32 y + int32 size + data
    data_start = offset_table_start + height * 8

    offsets = np.arange(height, dtype=np.uint64) * np.uint64(scanline_record_bytes) + np.uint64(data_start)

    # Pre-pack scanlines cleanly via structured buffer
    # Layout per row: y (int32), size (int32), then A row, B row, G row, R row (all little-endian float32)
    packed = np.empty((height, 4, width), dtype="<f4")
    for k, idx in enumerate(ch_indices):
        packed[:, k, :] = rgba[:, :, idx]

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(offsets.astype("<u8").tobytes())
        for y in range(height):
            f.write(struct.pack("<ii", y, scanline_data_bytes))
            f.write(packed[y].tobytes())


def read_exr(path: str | Path) -> np.ndarray:
    """Read an uncompressed float32 scanline OpenEXR written by write_exr() -> (H, W, 4) float32."""
    with open(path, "rb") as f:
        data = f.read()

    magic, ver = struct.unpack_from("<II", data, 0)
    if magic != 20000630:
        raise ValueError(f"Not an OpenEXR file: {path}")

    pos = 8
    ch_names: list[str] = []
    width = height = 0
    while data[pos] != 0:
        end_name = data.index(b"\x00", pos)
        name = data[pos:end_name].decode("ascii")
        pos = end_name + 1
        end_type = data.index(b"\x00", pos)
        atype = data[pos:end_type].decode("ascii")
        pos = end_type + 1
        size = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        val = data[pos : pos + size]
        pos += size
        if name == "channels":
            cpos = 0
            while val[cpos] != 0:
                cend = val.index(b"\x00", cpos)
                ch_names.append(val[cpos:cend].decode("ascii"))
                cpos = cend + 1 + 16
        elif name == "dataWindow":
            xmin, ymin, xmax, ymax = struct.unpack("<iiii", val)
            width = xmax - xmin + 1
            height = ymax - ymin + 1
    pos += 1  # null terminator

    offsets = np.frombuffer(data, dtype="<u8", count=height, offset=pos)
    nch = len(ch_names)
    out = np.zeros((height, width, 4), dtype=np.float32)
    out[..., 3] = 1.0
    name_to_idx = {"R": 0, "G": 1, "B": 2, "A": 3}

    for row_i, off in enumerate(offsets):
        off = int(off)
        y, sz = struct.unpack_from("<ii", data, off)
        row_arr = np.frombuffer(data, dtype="<f4", count=nch * width, offset=off + 8).reshape(nch, width)
        for k, ch in enumerate(ch_names):
            if ch in name_to_idx:
                out[y, :, name_to_idx[ch]] = row_arr[k]
    return out


# Blender multilayer output (render passes, AOVs): float32/half, NONE / ZIPS / ZIP compression.
def read_exr_channels(path):
    """-> {channel_name: (H, W) float32}, row 0 = top of the picture. Single- or multi-part scanline EXR (Blender 5 writes one
    part per pass); float32/half; NONE / ZIPS / ZIP. Tiled and deep files are rejected."""
    b = Path(path).read_bytes()
    if b[:4] != b"\x76\x2f\x31\x01":
        raise ValueError("not an OpenEXR file")
    flags = struct.unpack_from("<i", b, 4)[0]
    if flags & (0x200 | 0x800):
        raise NotImplementedError("tiled / deep EXR")
    multipart = bool(flags & 0x1000)
    pos, parts = 8, []
    while True:
        if multipart and b[pos] == 0:                       # empty header ends the header list
            pos += 1
            break
        hdr = {}
        while b[pos] != 0:
            e = b.index(b"\0", pos)
            name = b[pos:e].decode()
            pos = e + 1
            pos = b.index(b"\0", pos) + 1                   # attribute type string
            size = struct.unpack_from("<i", b, pos)[0]
            pos += 4
            hdr[name] = b[pos:pos + size]
            pos += size
        pos += 1
        parts.append(hdr)
        if not multipart:
            break
    dt = {1: np.dtype("<f2"), 2: np.dtype("<f4")}
    tabs = []
    for h in parts:                                          # offset tables, part after part
        x0, y0, x1, y1 = struct.unpack("<4i", h["dataWindow"])
        lpb = {0: 1, 2: 1, 3: 16}[h["compression"][0]]
        n = struct.unpack("<i", h["chunkCount"])[0] if "chunkCount" in h else -(-(y1 - y0 + 1) // lpb)
        tabs.append(np.frombuffer(b, "<u8", n, pos))
        pos += 8 * n
    out = {}
    for pi, (h, offs) in enumerate(zip(parts, tabs)):
        ch, d, p = [], h["channels"], 0
        while d[p] != 0:
            e = d.index(b"\0", p)
            ch.append((d[p:e].decode(), struct.unpack_from("<i", d, e + 1)[0]))
            p = e + 1 + 16
        comp = h["compression"][0]
        x0, y0, x1, y1 = struct.unpack("<4i", h["dataWindow"])
        W, H = x1 - x0 + 1, y1 - y0 + 1
        lpb = {0: 1, 2: 1, 3: 16}[comp]
        arr = {nm: np.empty((H, W), np.float32) for nm, _ in ch}
        for off in offs:
            o = int(off) + (4 if multipart else 0)
            y, sz = struct.unpack_from("<ii", b, o)
            data = b[o + 8:o + 8 + sz]
            n = min(lpb, H - (y - y0))
            raw = n * sum(W * dt[t].itemsize for _, t in ch)
            if comp != 0 and sz < raw:
                a = np.frombuffer(zlib.decompress(data), np.uint8).astype(np.int64)
                a = np.concatenate([a[:1], (a[0] + np.cumsum(a[1:] - 128)) & 255]).astype(np.uint8)   # undo the delta predictor
                r = np.empty_like(a)
                r[0::2], r[1::2] = a[:(len(a) + 1) // 2], a[(len(a) + 1) // 2:]                     # undo the byte reorder
                data = r.tobytes()
            q = 0
            for j in range(n):
                for nm, t in ch:
                    arr[nm][y - y0 + j] = np.frombuffer(data, dt[t], W, q)
                    q += W * dt[t].itemsize
        out.update(arr)
    return out

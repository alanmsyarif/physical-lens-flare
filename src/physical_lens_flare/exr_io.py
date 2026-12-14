"""Minimal zero-dependency 32-bit float linear OpenEXR writer and reader for RGBA/RGB arrays.

Writes standard uncompressed scanline OpenEXR 2.0 files (FLOAT pixel type, B/G/R/A channel order)
natively readable by Blender 5.0+ with full 32-bit linear float precision.
"""

from __future__ import annotations

import struct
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

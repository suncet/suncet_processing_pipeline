"""DSPS checksum verification without publishing the private packet layout.

The v6.09 firmware checksums native instrument memory before transport converts
telemetry scalars to big endian. Its CCSDS primary header is already big endian;
the stored checksum remains little endian. Derive scalar widths from the selected
private codegen, never from packet contents or a search for a passing checksum.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


DSPS_APID = 35
DSPS_PACKET_BYTES = 124
DSPS_CHECKSUM_ALGORITHM = "fletcher32_dsps_v6_09_native_stored_le"


@dataclass(frozen=True)
class DSPSChecksumLayout:
    # Full-packet offsets; no engineering field names are retained here.
    scalar_spans: tuple[tuple[int, int], ...]

    def __post_init__(self):
        end = 6
        for start, stop in self.scalar_spans:
            if start != end or stop - start not in (1, 2, 4):
                raise ValueError("DSPS scalar layout must cover the body exactly once")
            end = stop
        if end != DSPS_PACKET_BYTES - 4:
            raise ValueError("DSPS scalar layout must end immediately before the checksum")

    def checksum(self, packet: bytes) -> int:
        """Reproduce firmware crc4_calculate over its native protected bytes."""
        if len(packet) != DSPS_PACKET_BYTES:
            raise ValueError("Unexpected DSPS packet size")
        native = bytearray(packet[:-4])
        for start, stop in self.scalar_spans:
            if stop - start > 1:
                native[start:stop] = packet[start:stop][::-1]
        # The four-byte instrument sync is not present in our bare CCSDS packet.
        # Header and padding participate; checksum itself does not. The short
        # fixed packet cannot overflow the firmware's uint32 accumulators.
        sum1 = sum2 = 0
        for offset in range(0, len(native), 2):
            sum1 += (native[offset] << 8) | native[offset + 1]
            sum2 += sum1
        return ((sum2 % 65535) << 16) | (sum1 % 65535)

    def validates(self, packet: bytes) -> bool:
        if (
            len(packet) != DSPS_PACKET_BYTES
            or int.from_bytes(packet[:2], "big") != 0x0800 | DSPS_APID
            or int.from_bytes(packet[4:6], "big") != DSPS_PACKET_BYTES - 7
        ):
            return False
        return self.checksum(packet) == int.from_bytes(packet[-4:], "little")


def layout_from_codegen(source: str) -> DSPSChecksumLayout:
    """Read a complete scalar layout from corrected DSPS_PASS codegen, not execute it.

    Unknown expressions, gaps, overlaps, bit fields, and the old truncated
    checksum layout are rejected. Only this reviewed v6.09 packet is supported.
    """
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DSPS_PASS"]
    if len(classes) != 1:
        raise ValueError("Expected one DSPS_PASS decoder")
    spans = []
    checksum_span = None
    for node in ast.walk(classes[0]):
        if not isinstance(node, ast.Call):
            continue
        packet_slices = [
            arg for arg in node.args
            if isinstance(arg, ast.Subscript)
            and isinstance(arg.value, ast.Name) and arg.value.id == "packet"
        ]
        if not packet_slices:
            continue
        if (
            len(packet_slices) != 1 or not node.args or node.args[0] is not packet_slices[0]
            or not isinstance(node.func, ast.Name)
            or node.func.id not in {"getUnsigned", "getSigned", "getFloat"}
        ):
            raise ValueError("Unsupported DSPS scalar expression")
        part = packet_slices[0].slice
        if not isinstance(part, ast.Slice) or part.step is not None:
            raise ValueError("Expected fixed DSPS scalar slices")
        start, stop = ast.literal_eval(part.lower), ast.literal_eval(part.upper)
        if type(start) is not int or type(stop) is not int or stop - start not in (1, 2, 4):
            raise ValueError("Unsupported DSPS scalar width")
        if node.func.id != "getFloat":
            if len(node.args) != 4 or ast.literal_eval(node.args[2]) != 0:
                raise ValueError("DSPS checksum layout does not support bit fields")
            if ast.literal_eval(node.args[3]) != (1 << (8 * (stop - start))) - 1:
                raise ValueError("DSPS scalar mask does not cover its bytes")
        if ast.literal_eval(node.args[1]).lower() != "big":
            raise ValueError("Expected big-endian transported DSPS scalars")
        span = (start + 6, stop + 6)
        if span == (DSPS_PACKET_BYTES - 4, DSPS_PACKET_BYTES):
            if checksum_span is not None:
                raise ValueError("Duplicate DSPS checksum slice")
            checksum_span = span
        else:
            spans.append(span)
    if checksum_span is None:
        raise ValueError("Corrected DSPS checksum trailer is missing")
    return DSPSChecksumLayout(tuple(sorted(spans)))


def read_dsps_checksum_layout(config) -> DSPSChecksumLayout | None:
    """Return the selected private layout; fail closed for unsupported codegen."""
    if getattr(config, "version_dsps", None) != "6.09":
        return None
    root = getattr(config, "dsps_ctdb_path", None)
    if root is None:
        return None
    try:
        return layout_from_codegen((Path(root) / "decoders/gen_pkts.py").read_text())
    except (OSError, SyntaxError, ValueError, TypeError, IndexError) as exc:
        print(f"WARNING: DSPS checksum validation unavailable: {type(exc).__name__}; private codegen is missing or unsupported")
        return None

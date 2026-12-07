"""Synthetic checksum contracts; no private layouts or flight packets are embedded."""
import struct
from types import SimpleNamespace

import pytest

from ..dsps_checksum import (
    DSPS_CHECKSUM_ALGORITHM, DSPSChecksumLayout, layout_from_codegen,
    read_dsps_checksum_layout,
)
from ..make_level0_5 import (
    fletcher32_words_be, packetize_checksum_valid_ccsds, validate_packet_checksum,
)


@pytest.fixture
def example():
    # Deliberately synthetic mixed-width layout, unrelated to instrument fields.
    widths = [2, 4, 1, 1] + [4] * 26 + [2]
    native = bytes.fromhex('0823c1550075') + bytes((i * 37 + 19) % 256 for i in range(114))
    a = b = 0
    for word in struct.unpack('>60H', native):
        a = (a + word) % 65535
        b = (b + a) % 65535
    checksum = (b << 16) | a
    wire = bytearray(native)
    spans = []
    lines = ['class DSPS_PASS:', '    def __init__(self, packet, header, file_origin):']
    start = 6
    for index, width in enumerate(widths):
        end = start + width
        wire[start:end] = native[start:end][::-1]
        spans.append((start, end))
        lines.append(f"        self.field_{index} = getUnsigned(packet[{start-6}:{end-6}], 'big', 0, {(1 << (8*width))-1})")
        start = end
    lines.append("        self.dsps_pass_checksum = getUnsigned(packet[114:118], 'big', 0, 4294967295)")
    wire.extend(checksum.to_bytes(4, 'little'))
    return bytes(wire), DSPSChecksumLayout(tuple(spans)), '\n'.join(lines), checksum


def test_layout_from_private_codegen_and_native_checksum(example):
    packet, expected_layout, source, expected_checksum = example
    layout = layout_from_codegen(source)
    assert layout == expected_layout
    assert layout.checksum(packet) == expected_checksum
    assert validate_packet_checksum(packet, 35, dsps_checksum_layout=layout) == DSPS_CHECKSUM_ALGORITHM
    # The prior generic check over transmitted bytes cannot verify this packet.
    assert fletcher32_words_be(packet[:-4]) != expected_checksum
    assert validate_packet_checksum(packet, 35) is None


def test_each_byte_corruption_is_rejected_without_mutation(example):
    packet, layout, _, _ = example
    for index in range(len(packet)):
        corrupted = bytearray(packet)
        corrupted[index] ^= 1
        before = bytes(corrupted)
        assert validate_packet_checksum(corrupted, 35, dsps_checksum_layout=layout) is None
        assert bytes(corrupted) == before
    assert validate_packet_checksum(packet[:-1], 35, dsps_checksum_layout=layout) is None
    assert validate_packet_checksum(packet + b'\x00', 35, dsps_checksum_layout=layout) is None


def test_no_generic_fallback_or_checksum_endian_guess(example):
    packet, layout, _, _ = example
    assert not layout.validates(packet[:-4] + packet[-4:][::-1])
    generic = packet[:-4] + fletcher32_words_be(packet[:-4]).to_bytes(4, 'big')
    assert validate_packet_checksum(generic, 35, dsps_checksum_layout=layout) is None


@pytest.mark.parametrize('wrapped', [False, True])
def test_packet_recovery_requires_correct_checksum(example, wrapped):
    packet, layout, _, _ = example
    corrupted = bytearray(packet)
    corrupted[25] ^= 1
    def wrap(p):
        if not wrapped:
            return bytes(p)
        body = b'\x00' * 10 + p
        return b'\x08\x44\xc0\x01' + (len(body)-1).to_bytes(2, 'big') + body
    stream, stats = packetize_checksum_valid_ccsds(
        wrap(packet) + wrap(corrupted), {35}, {35: 124},
        bypass_packet_checksums=False, dsps_checksum_layout=layout,
    )
    assert stream == packet
    assert len(stats.records) == 1
    assert stats.records[0].checksum_validated
    assert stats.records[0].acceptance_mode == DSPS_CHECKSUM_ALGORITHM
    assert stats.checksum_bypassed_packets == 0


@pytest.mark.parametrize('change', ['old_trailer', 'overlap', 'gap', 'mask', 'endian', 'shift'])
def test_unrecognized_codegen_fails_closed(example, change):
    _, _, source, _ = example
    source = {
        'old_trailer': lambda s: s.replace('packet[114:118]', 'packet[112:116]'),
        'overlap': lambda s: s.replace('packet[2:6]', 'packet[0:4]'),
        'gap': lambda s: s.replace('packet[0:2]', 'packet[1:2]').replace("'big', 0, 65535", "'big', 0, 255", 1),
        'mask': lambda s: s.replace("'big', 0, 65535", "'big', 0, 15", 1),
        'endian': lambda s: s.replace("'big'", "'little'", 1),
        'shift': lambda s: s.replace("'big', 0, 65535", "'big', 1, 65535", 1),
    }[change](source)
    with pytest.raises(ValueError):
        layout_from_codegen(source)


def test_selected_version_missing_definition_and_refresh(example, tmp_path):
    _, layout, source, _ = example
    cfg = SimpleNamespace(version_dsps='6.09', dsps_ctdb_path=str(tmp_path))
    assert read_dsps_checksum_layout(cfg) is None
    path = tmp_path / 'decoders/gen_pkts.py'
    path.parent.mkdir()
    path.write_text(source)
    assert read_dsps_checksum_layout(cfg) == layout
    path.write_text(source.replace('packet[114:118]', 'packet[112:116]'))
    assert read_dsps_checksum_layout(cfg) is None  # no stale cached layout
    path.write_text(source)
    cfg.version_dsps = 'future-unknown'
    assert read_dsps_checksum_layout(cfg) is None

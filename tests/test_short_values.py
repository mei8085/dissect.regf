"""Integration tests for short value storage in registry hives.

Short values (up to 4 bytes) can be stored inline in the ``Data`` field of a
``vk`` cell (signalled by the high bit of ``DataLength``) or in an external
data cell referenced by ``Data``. These tests chain hive value location, raw
data reads and typed decoding into a regression suite for both layouts, using
only the registry format and the public read contract of the library as
expectations.
"""

from __future__ import annotations

import struct
from io import BytesIO

import pytest

from dissect.regf import regf
from dissect.regf.c_regf import REG_BINARY, REG_DWORD, REG_SZ
from dissect.regf.exceptions import RegistryValueNotFoundError

HBASE_BLOCK_SIZE = 0x1000
HBIN_HEADER_SIZE = 0x20
CHECKSUM_OFFSET = 508

INLINE_DATA_FLAG = 0x80000000

KEY_HIVE_ENTRY = 0x0004
KEY_COMP_NAME = 0x0020
VALUE_COMP_NAME = 0x0001

DWORD_DATA = struct.pack("<I", 0x11223344)
SZ_DATA = "A".encode("utf-16-le")
DEFAULT_DATA = "D".encode("utf-16-le") + b"\x00\x00"
LARGE_PATTERN = bytes(range(256)) * 64  # 0x4000 bytes, just over CM_KEY_VALUE_BIG (0x3FD8)


def _align8(size: int) -> int:
    return (size + 7) & ~7


def _align4096(size: int) -> int:
    return (size + 4095) & ~4095


def vk_cell(name: bytes, data_length: int, data: int, value_type: int, flags: int = VALUE_COMP_NAME) -> bytes:
    """Build a ``vk`` (CM_KEY_VALUE) cell body."""
    return struct.pack("<2sHIIIHH", b"vk", len(name), data_length, data, value_type, flags, 0) + name


def nk_cell(
    name: bytes,
    flags: int,
    parent: int,
    subkey_count: int,
    subkey_list: int,
    value_count: int,
    value_list: int,
) -> bytes:
    """Build an ``nk`` (CM_KEY_NODE) cell body."""
    return (
        struct.pack(
            "<2sHQIIIIIIIIIIIIIIIHH",
            b"nk",
            flags,
            0,  # LastWriteTime
            0,  # Spare
            parent,
            subkey_count,
            0,  # volatile subkey count
            subkey_list,
            0xFFFFFFFF,  # volatile subkey list
            value_count,
            value_list,
            0xFFFFFFFF,  # Security
            0xFFFFFFFF,  # Class
            0,  # MaxNameLen
            0,  # MaxClassLen
            0,  # MaxValueNameLen
            0,  # MaxValueDataLen
            0,  # WorkVar
            len(name),  # NameLength
            0,  # ClassLength
        )
        + name
    )


def li_cell(offsets: list[int]) -> bytes:
    """Build an ``li`` (CM_KEY_INDEX) cell body."""
    return struct.pack(f"<2sH{len(offsets)}I", b"li", len(offsets), *offsets)


class HiveBuilder:
    """Assemble minimal but well-formed offline registry hives for testing."""

    def __init__(self, minor: int = 5) -> None:
        self.minor = minor
        self.cells = bytearray()

    def add_cell(self, data: bytes, allocated: bool = True) -> int:
        """Append a cell and return its hive-relative offset."""
        offset = HBIN_HEADER_SIZE + len(self.cells)
        size = _align8(len(data) + 4)
        self.cells += struct.pack("<i", -size if allocated else size)
        self.cells += data.ljust(size - 4, b"\x00")
        return offset

    def patch_cell(self, offset: int, position: int, data: bytes) -> None:
        """Patch bytes inside the body of an already added cell."""
        start = offset - HBIN_HEADER_SIZE + 4 + position
        self.cells[start : start + len(data)] = data

    def build(self, root_cell: int) -> bytes:
        """Assemble the hbin and base block into a complete hive."""
        cells = bytearray(self.cells)

        hbin_size = max(HBASE_BLOCK_SIZE, _align4096(HBIN_HEADER_SIZE + len(cells)))
        # Fill the rest of the hbin with a single free cell, like real hives do
        if free_size := hbin_size - HBIN_HEADER_SIZE - len(cells):
            cells += struct.pack("<i", free_size)
            cells += b"\x00" * (free_size - 4)

        hbin = bytearray(hbin_size)
        struct.pack_into("<4sII", hbin, 0, b"hbin", 0, hbin_size)
        hbin[HBIN_HEADER_SIZE : HBIN_HEADER_SIZE + len(cells)] = cells

        header = bytearray(HBASE_BLOCK_SIZE)
        struct.pack_into(
            "<4sIIQIIIIIII",
            header,
            0,
            b"regf",  # Signature
            1,  # Sequence1
            1,  # Sequence2
            0,  # TimeStamp
            1,  # Major
            self.minor,  # Minor
            0,  # Type
            1,  # Format
            root_cell,  # RootCell
            hbin_size,  # Length
            1,  # Cluster
        )
        struct.pack_into("<I", header, CHECKSUM_OFFSET, regf.xor32_crc(bytes(header[:CHECKSUM_OFFSET])))
        return bytes(header + hbin)


def build_short_value_hive(minor: int = 5) -> tuple[bytes, dict[str, int]]:
    """Build a hive with one subkey holding short values in both storage layouts.

    Returns the hive bytes and a map of notable cell offsets so tests can
    reason about the physical evidence behind each value.
    """
    builder = HiveBuilder(minor=minor)

    dword_data = builder.add_cell(DWORD_DATA)
    sz_data = builder.add_cell(SZ_DATA)
    padded_binary = builder.add_cell(b"\xde\xad\xbe")
    short_binary = builder.add_cell(b"\x01\x02\x03\x04")
    builder.add_cell(b"\xaa" * 8)  # neighbour cell, must never leak into short_binary
    default_data = builder.add_cell(DEFAULT_DATA)

    values = [
        # (name, DataLength, Data, Type)
        (b"InlineDword", INLINE_DATA_FLAG | 4, 0x11223344, REG_DWORD),
        (b"ExternalDword", 4, dword_data, REG_DWORD),
        # The inline Data field physically holds b"A\x00ZZ", only 2 bytes are declared
        (b"InlineSz", INLINE_DATA_FLAG | 2, struct.unpack("<I", b"A\x00ZZ")[0], REG_SZ),
        (b"ExternalSz", 2, sz_data, REG_SZ),
        # Declared 3 bytes, the cell physically stores 4 (padding)
        (b"PaddedBinary", 3, padded_binary, REG_BINARY),
        # Declared 16 bytes, the cell physically stores only 4
        (b"OversizedBinary", 16, short_binary, REG_BINARY),
        # Inline bytes that numerically equal the offset of the dword data cell
        (b"AmbiguousInline", INLINE_DATA_FLAG | 4, dword_data, REG_DWORD),
        # Default value (empty name)
        (b"", 4, default_data, REG_SZ),
        # Inline flag with a declared length larger than the 4-byte Data field
        (b"InlineOversized", INLINE_DATA_FLAG | 8, 0xAABBCCDD, REG_BINARY),
    ]
    vk_offsets = [
        builder.add_cell(vk_cell(name, data_length, data, value_type)) for name, data_length, data, value_type in values
    ]

    value_list = builder.add_cell(struct.pack(f"<{len(vk_offsets)}I", *vk_offsets))
    subkey = builder.add_cell(
        nk_cell(b"TestKey", KEY_COMP_NAME, 0xFFFFFFFF, 0, 0xFFFFFFFF, len(vk_offsets), value_list)
    )
    index = builder.add_cell(li_cell([subkey]))
    root = builder.add_cell(nk_cell(b"ROOT", KEY_HIVE_ENTRY | KEY_COMP_NAME, 0xFFFFFFFF, 1, index, 0, 0xFFFFFFFF))

    # The subkey's Parent field (offset 16 in CM_KEY_NODE) points back to the root
    builder.patch_cell(subkey, 16, struct.pack("<I", root))

    return builder.build(root), {"dword_data": dword_data, "short_binary": short_binary}


def build_truncated_hive() -> bytes:
    """Build a hive whose last data cell is cut off right after its size header."""
    builder = HiveBuilder(minor=5)

    sz_data = builder.add_cell("OK".encode("utf-16-le") + b"\x00\x00")
    stable_inline = builder.add_cell(vk_cell(b"StableInline", INLINE_DATA_FLAG | 4, 0xDEADBEEF, REG_DWORD))
    stable_sz = builder.add_cell(vk_cell(b"StableSz", 6, sz_data, REG_SZ))
    broken_vk = builder.add_cell(vk_cell(b"BrokenData", 12, 0xFFFFFFFF, REG_BINARY))
    value_list = builder.add_cell(struct.pack("<3I", stable_inline, stable_sz, broken_vk))
    root = builder.add_cell(nk_cell(b"ROOT", KEY_HIVE_ENTRY | KEY_COMP_NAME, 0xFFFFFFFF, 0, 0xFFFFFFFF, 3, value_list))

    # The broken value's data cell is the physically last cell in the hbin
    broken_data = builder.add_cell(b"\xff" * 12)
    builder.patch_cell(broken_vk, 8, struct.pack("<I", broken_data))  # Data field, offset 8 in CM_KEY_VALUE

    hive = builder.build(root)
    # Keep the broken cell's size header but drop its content
    return hive[: HBASE_BLOCK_SIZE + broken_data + 4]


def build_legacy_hive(minor: int = 3) -> bytes:
    """Build an old-version hive with an inline value and a large plain external value."""
    builder = HiveBuilder(minor=minor)

    large_data = builder.add_cell(LARGE_PATTERN)
    inline_vk = builder.add_cell(vk_cell(b"LegacyInline", INLINE_DATA_FLAG | 4, 0xCAFEBABE, REG_DWORD))
    large_vk = builder.add_cell(vk_cell(b"LegacyLarge", len(LARGE_PATTERN), large_data, REG_BINARY))
    value_list = builder.add_cell(struct.pack("<2I", inline_vk, large_vk))
    root = builder.add_cell(nk_cell(b"ROOT", KEY_HIVE_ENTRY | KEY_COMP_NAME, 0xFFFFFFFF, 0, 0xFFFFFFFF, 2, value_list))

    return builder.build(root)


@pytest.fixture
def short_value_material() -> tuple[bytes, dict[str, int]]:
    return build_short_value_hive()


@pytest.fixture
def short_value_key(short_value_material: tuple[bytes, dict[str, int]]) -> regf.KeyNode:
    data, _ = short_value_material
    hive = regf.RegistryHive(BytesIO(data))
    return hive.open("TestKey")


def test_inline_and_external_layouts_decode_identically(short_value_key: regf.KeyNode) -> None:
    """The same bytes in inline and external layout decode to the same typed value."""
    inline_dword = short_value_key.value("InlineDword")
    external_dword = short_value_key.value("ExternalDword")

    assert inline_dword.type == external_dword.type == REG_DWORD
    assert inline_dword.data == external_dword.data == DWORD_DATA
    assert inline_dword.value == external_dword.value == 0x11223344

    inline_sz = short_value_key.value("InlineSz")
    external_sz = short_value_key.value("ExternalSz")

    assert inline_sz.type == external_sz.type == REG_SZ
    assert inline_sz.data == external_sz.data == SZ_DATA
    assert inline_sz.value == external_sz.value == "A"


def test_inline_data_field_is_not_a_cell_offset(
    short_value_material: tuple[bytes, dict[str, int]], short_value_key: regf.KeyNode
) -> None:
    """With the inline flag set, the Data field is data, never a cell offset."""
    data, offsets = short_value_material
    hive = regf.RegistryHive(BytesIO(data))

    # The cell at this offset genuinely stores different bytes
    assert hive.cell_data(offsets["dword_data"]) == DWORD_DATA

    value = short_value_key.value("AmbiguousInline")
    assert value.data == struct.pack("<I", offsets["dword_data"])
    assert value.value == offsets["dword_data"]
    assert value.value != 0x11223344

    # InlineDword's Data field (0x11223344) is far beyond the end of the hive;
    # decoding it proves the inline bytes were used and no cell read happened
    assert short_value_key.value("InlineDword").value == 0x11223344


def test_inline_declared_length_bounds_stored_bytes(short_value_key: regf.KeyNode) -> None:
    """Only the declared number of inline bytes is value evidence."""
    inline_sz = short_value_key.value("InlineSz")
    assert inline_sz.size == 2
    assert inline_sz.data == SZ_DATA  # the "ZZ" filler in the Data field is not evidence

    oversized = short_value_key.value("InlineOversized")
    assert oversized.size == 8  # declared length survives ...
    assert oversized.data == struct.pack("<I", 0xAABBCCDD)  # ... but inline storage is capped at 4 bytes
    assert len(oversized.data) == 4


def test_external_declared_length_bounds_stored_bytes(short_value_key: regf.KeyNode) -> None:
    """External reads are bounded by the declared length and the real cell storage."""
    padded = short_value_key.value("PaddedBinary")
    assert padded.size == 3
    assert padded.data == b"\xde\xad\xbe"  # cell padding is not part of the value

    oversized = short_value_key.value("OversizedBinary")
    assert oversized.size == 16  # declared length exceeds real storage ...
    assert oversized.data == b"\x01\x02\x03\x04"  # ... but the value is not completed from the neighbour cell
    assert b"\xaa" not in oversized.data


def test_enumeration_and_named_access_yield_same_evidence(short_value_key: regf.KeyNode) -> None:
    """Enumerating values and accessing them by name return the same value evidence."""
    enumerated = {value.name: value for value in short_value_key.values()}
    assert len(enumerated) == 9

    for name, enum_value in enumerated.items():
        named_value = short_value_key.value(name)
        assert named_value.name == enum_value.name
        assert named_value.type == enum_value.type
        assert named_value.size == enum_value.size
        assert named_value.data == enum_value.data
        assert named_value.value == enum_value.value


def test_value_location_chain(short_value_material: tuple[bytes, dict[str, int]]) -> None:
    """Values are located through hive, key path and value name."""
    data, _ = short_value_material
    hive = regf.RegistryHive(BytesIO(data))

    root = hive.root()
    assert root.name == "ROOT"

    key = hive.open("TestKey")
    assert key is root.subkey("TestKey")
    assert key.path == "TestKey"

    default = key.value("(Default)")
    assert default.name == "(Default)"
    assert default.type == REG_SZ
    assert default.value == "D"

    with pytest.raises(RegistryValueNotFoundError):
        key.value("Missing")


def test_synthetic_hive_walks_all_cells(short_value_material: tuple[bytes, dict[str, int]]) -> None:
    """The synthetic hive material itself is well formed and fully walkable."""
    data, _ = short_value_material
    hive = regf.RegistryHive(BytesIO(data))

    walked = list(hive.walk())
    assert walked

    # Only the trailing free cell filling the hbin is unallocated
    cells = [cell for _, allocated, cell in walked if allocated]
    assert len(cells) == len(walked) - 1

    assert sum(isinstance(cell, regf.KeyNode) for cell in cells) == 2
    assert sum(isinstance(cell, regf.KeyValue) for cell in cells) == 9
    assert sum(isinstance(cell, regf.IndexLeaf) for cell in cells) == 1


def test_truncated_data_cell_yields_no_fabricated_value() -> None:
    """Incomplete input yields no value from neighbouring cells and breaks nothing else."""
    hive = regf.RegistryHive(BytesIO(build_truncated_hive()))
    root = hive.root()

    # Value location still works for every value, including the broken one
    values = {value.name: value for value in root.values()}
    assert set(values) == {"StableInline", "StableSz", "BrokenData"}

    broken = values["BrokenData"]
    assert broken.size == 12  # the declared length survives ...
    assert broken.data == b""  # ... but no bytes are fabricated from elsewhere in the hive
    assert broken.value == b""

    # Independent values are unaffected, before and after reading the broken one
    assert values["StableInline"].value == 0xDEADBEEF
    assert values["StableSz"].value == "OK"
    assert root.value("StableSz").value == "OK"


def test_legacy_hive_version_reads_plain_large_value() -> None:
    """Legitimate old-version hives keep their existing readability."""
    hive = regf.RegistryHive(BytesIO(build_legacy_hive(minor=3)))
    root = hive.root()

    assert hive.version == 3

    inline = root.value("LegacyInline")
    assert inline.type == REG_DWORD
    assert inline.value == 0xCAFEBABE

    # On version <= 4 hives a large value is a plain external cell, not big data
    large = root.value("LegacyLarge")
    assert not large.is_big_value
    assert large.size == len(LARGE_PATTERN)
    assert large.data == LARGE_PATTERN
    assert large.value == LARGE_PATTERN


def test_hive_version_selects_value_layout() -> None:
    """The hive version selects the storage layout; the layouts are never mixed."""
    legacy = regf.RegistryHive(BytesIO(build_legacy_hive(minor=3)))
    modern = regf.RegistryHive(BytesIO(build_legacy_hive(minor=5)))

    assert not legacy.root().value("LegacyLarge").is_big_value
    assert modern.root().value("LegacyLarge").is_big_value

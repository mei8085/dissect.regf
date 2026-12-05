"""Unit tests for cell evidence classification in offline registry hives.

A hive is a cell store: keys, values, index lists and value data live in
allocation units ("cells") inside allocation blocks ("hbins"). Forensic
review of an offline hive has to distinguish three kinds of cells:

* allocated and reachable from the root key - the live configuration;
* allocated but no longer referenced from the root key - deleted keys and
  values whose contents may still be recoverable;
* free (unallocated) cells - space the allocator has given back.

The classification must be derived from two independent observations of the
same image: a physical scan of the cell grid (allocation bit from each cell
size header) and a traversal from the root key (subkey lists, value lists,
index lists and value data references). Keeping those independent is the
point: a cell is only "lost" when the physical scan sees it allocated but the
key tree cannot reach it, which cannot be concluded from either view alone.

Every evidence record keeps its raw file offset so a reviewer can re-read the
same bytes. A reference from a reachable cell to a free cell is reported as
an allocation conflict instead of silently collapsing the two views.
"""

from __future__ import annotations

import gzip
import struct
from io import BytesIO
from pathlib import Path

import pytest

from dissect.regf import regf

HBASE_BLOCK_SIZE = 0x1000
HBIN_HEADER_SIZE = 0x20
CHECKSUM_OFFSET = 508

KEY_HIVE_ENTRY = 0x0004
KEY_COMP_NAME = 0x0020
VALUE_COMP_NAME = 0x0001

#: CM_KEY_VALUE_SPECIAL_SIZE / inline data flag in a ``vk`` DataLength field.
INLINE_DATA_FLAG = 0x80000000

DATA_DIR = Path(__file__).parent / "_data"


def load_gz(name: str) -> bytes:
    with gzip.GzipFile(DATA_DIR / name, "rb") as fh:
        return fh.read()


def _align8(size: int) -> int:
    return (size + 7) & ~7


def _align4096(size: int) -> int:
    return (size + 4095) & ~4095


def nk_cell(
    name: bytes,
    *,
    flags: int = KEY_COMP_NAME,
    parent: int = 0xFFFFFFFF,
    subkey_count: int = 0,
    subkey_list: int = 0xFFFFFFFF,
    value_count: int = 0,
    value_list: int = 0xFFFFFFFF,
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


def lf_cell(entries: list[tuple[int, bytes]]) -> bytes:
    """Build an ``lf`` (CM_KEY_FAST_INDEX) cell body."""
    body = struct.pack("<2sH", b"lf", len(entries))
    for cell, hint in entries:
        body += struct.pack("<I4s", cell, hint.ljust(4, b"\x00")[:4])
    return body


def vk_cell(name: bytes, data_length: int, data: int, value_type: int = 1) -> bytes:
    """Build a ``vk`` (CM_KEY_VALUE) cell body."""
    return struct.pack("<2sHIIIHH", b"vk", len(name), data_length, data, value_type, VALUE_COMP_NAME, 0) + name


class HiveBuilder:
    """Assemble a minimal but well-formed offline hive from cell bodies."""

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
        """Assemble the hbin and base block into a complete hive image."""
        cells = bytearray(self.cells)

        hbin_size = max(HBASE_BLOCK_SIZE, _align4096(HBIN_HEADER_SIZE + len(cells)))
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


def build_classification_hive() -> tuple[bytes, dict[str, int]]:
    """Build a hive deliberately containing each evidence class.

    The live tree is ``ROOT`` -> ``Live`` with a value whose data cell is
    allocated and reachable. Then three allocated but unreachable artefacts
    (_lost_) are appended, mirroring what a deleted key, a deleted value and
    an orphaned value-data cell look like. A single trailing free cell fills
    the hbin, as real hives do.
    """
    builder = HiveBuilder()

    live_data = builder.add_cell(b"\xde\xad\xbe\xef")
    live_value = builder.add_cell(vk_cell(b"LiveValue", 4, live_data, 3))
    value_list = builder.add_cell(struct.pack("<I", live_value))
    index = builder.add_cell(lf_cell([(0, b"Live")]))
    live_key = builder.add_cell(nk_cell(b"Live", subkey_count=0, value_count=1, value_list=value_list))
    root = builder.add_cell(nk_cell(b"ROOT", flags=KEY_HIVE_ENTRY | KEY_COMP_NAME, subkey_count=1, subkey_list=index))

    # Allocated but unreachable: a deleted key with its own value.
    lost_data = builder.add_cell(b"\x01\x02\x03\x04")
    lost_value = builder.add_cell(vk_cell(b"DeletedValue", 4, lost_data, 3))
    lost_value_list = builder.add_cell(struct.pack("<I", lost_value))
    lost_key = builder.add_cell(nk_cell(b"DeletedKey", value_count=1, value_list=lost_value_list))

    offsets = {
        "root": root,
        "live_key": live_key,
        "live_value": live_value,
        "live_data": live_data,
        "lost_key": lost_key,
        "lost_value": lost_value,
        "lost_value_list": lost_value_list,
        "lost_data": lost_data,
    }

    # The index entry points at the Live key; patch the list once the key exists.
    builder.patch_cell(index, 4, struct.pack("<I", live_key))
    # Keep the parent links consistent for path construction.
    builder.patch_cell(live_key, 16, struct.pack("<I", root))
    builder.patch_cell(lost_key, 16, struct.pack("<I", root))

    return builder.build(root), offsets


def build_free_reference_hive() -> tuple[bytes, dict[str, int]]:
    """Build a hive whose live value points at a *free* data cell.

    This models allocator bookkeeping that disagrees with the key tree: the
    reference is real, so it must be kept and flagged, never silently dropped.
    """
    builder = HiveBuilder()

    # A free data cell, followed by a similarly sized allocated neighbour.
    free_data = builder.add_cell(b"\xaa" * 8, allocated=False)
    neighbour = builder.add_cell(b"\xbb" * 8)
    value = builder.add_cell(vk_cell(b"ConflictValue", 8, free_data, 3))
    value_list = builder.add_cell(struct.pack("<I", value))
    root = builder.add_cell(
        nk_cell(b"ROOT", flags=KEY_HIVE_ENTRY | KEY_COMP_NAME, value_count=1, value_list=value_list)
    )

    return builder.build(root), {"free_data": free_data, "neighbour": neighbour, "value": value}


def build_dangling_reference_hive() -> tuple[bytes, dict[str, int]]:
    """Build a hive whose root key claims subkeys, but whose index cell is absent.

    This models a truncated or partially overwritten image: the key tree is
    honest about having children, but the index cell the reference points at
    was never written. The unresolvable reference must be reported, not
    silently treated as "no subkeys".
    """
    builder = HiveBuilder()

    value = builder.add_cell(vk_cell(b"PresentValue", 8, 0xDEADBEEF, 3))
    value_list = builder.add_cell(struct.pack("<I", value))
    # subkey_count is 2 but the referenced list index (0xABC) is never created
    root = builder.add_cell(
        nk_cell(
            b"ROOT",
            flags=KEY_HIVE_ENTRY | KEY_COMP_NAME,
            subkey_count=2,
            subkey_list=0xABC,
            value_count=1,
            value_list=value_list,
        )
    )

    return builder.build(root), {"root": root, "value": value, "missing_list": 0xABC}


@pytest.fixture
def classification_hive() -> tuple[bytes, dict[str, int]]:
    return build_classification_hive()


@pytest.fixture
def free_reference_hive() -> tuple[bytes, dict[str, int]]:
    return build_free_reference_hive()


@pytest.fixture
def dangling_reference_hive() -> tuple[bytes, dict[str, int]]:
    return build_dangling_reference_hive()


@pytest.fixture
def system_hive() -> BytesIO:
    return BytesIO(load_gz("SYSTEM.gz"))


def test_classes_split_by_allocation_and_reachability(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """A single hive yields all three evidence classes from the two views."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    reachable = {record.offset for record in classification.by_class(regf.CellEvidenceClass.REACHABLE)}
    lost = {record.offset for record in classification.by_class(regf.CellEvidenceClass.LOST)}
    free = {record.offset for record in classification.by_class(regf.CellEvidenceClass.FREE)}

    assert {offsets["root"], offsets["live_key"], offsets["live_value"], offsets["live_data"]} <= reachable
    assert {offsets["lost_key"], offsets["lost_value"], offsets["lost_value_list"], offsets["lost_data"]} <= lost
    assert offsets["lost_key"] not in reachable
    assert len(free) == 1  # the trailing filler cell of the hbin

    # The three buckets must not overlap and must cover every physical cell
    assert not (reachable & lost)
    assert not (reachable & free)
    assert not (lost & free)
    assert len(reachable) + len(lost) + len(free) == len(classification.cells)


def test_physical_scan_reports_allocation_independent_of_reachability(
    classification_hive: tuple[bytes, dict[str, int]],
) -> None:
    """The physical view decides allocation; reachability is a separate fact."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))

    # Physical scan sees every cell, including the unreachable ones, as allocated
    for name in ("root", "live_key", "lost_key", "lost_value", "lost_data"):
        record = hive.classify_cells().evidence(offsets[name])
        assert record.allocated is True, name
        assert record.size >= 4

    # The trailing filler is the only unallocated cell
    filler = hive.classify_cells().by_class(regf.CellEvidenceClass.FREE)
    assert len(filler) == 1
    assert filler[0].allocated is False


def test_reachability_traversal_follows_root_key_only(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Root-key traversal must not accidentally pick up the orphaned subtree."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))

    live = hive.open("Live")
    assert [value.name for value in live.values()] == ["LiveValue"]

    # The deleted key is not part of the live view ...
    with pytest.raises(regf.RegistryKeyNotFoundError):
        hive.root().subkey("DeletedKey")

    # ... but its cells are still physically present and recoverable.
    lost = {record.offset for record in hive.classify_cells().by_class(regf.CellEvidenceClass.LOST)}
    assert offsets["lost_key"] in lost


def test_each_evidence_keeps_reviewable_file_offset(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Every class keeps the raw file offset that re-reads the same bytes."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    for record in classification.cells:
        assert record.file_offset == HBASE_BLOCK_SIZE + record.offset
        header = struct.unpack("<i", data[record.file_offset : record.file_offset + 4])[0]
        assert abs(header) == record.size

        # Re-reading the cell body from the recorded offset yields the signature
        body = data[record.file_offset + 4 : record.file_offset + record.size]
        assert body[:2] == record.signature

    lost_key = classification.evidence(offsets["lost_key"])
    assert data[lost_key.file_offset + 4 : lost_key.file_offset + 6] == b"nk"


def test_referrer_attributes_reachable_cells(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Reachable evidence is attributed to the cell that references it."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    root = classification.evidence(offsets["root"])
    assert root.referrer is None  # the root key references itself

    live_key = classification.evidence(offsets["live_key"])
    assert live_key.referrer is not None
    assert classification.evidence(live_key.referrer).signature == b"lf"

    lost_key = classification.evidence(offsets["lost_key"])
    assert lost_key.referrer is None


def test_reference_to_free_cell_is_kept_and_flagged(free_reference_hive: tuple[bytes, dict[str, int]]) -> None:
    """A real reference to a free cell is evidence, never silently dropped."""
    data, offsets = free_reference_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    conflict = classification.evidence(offsets["free_data"])
    assert conflict.class_ is regf.CellEvidenceClass.FREE
    assert conflict.allocation_conflict is True
    assert conflict.reachable is False  # not traversed through: its bytes are untrusted

    # The neighbour is allocated but unreferenced, so it is unaffected by the
    # conflict: it stays lost rather than inheriting the free cell's status.
    neighbour = classification.evidence(offsets["neighbour"])
    assert neighbour.class_ is regf.CellEvidenceClass.LOST
    assert neighbour.allocation_conflict is False
    assert classification.evidence(offsets["value"]).class_ is regf.CellEvidenceClass.REACHABLE


def test_dangling_reference_is_reported_not_invented(
    dangling_reference_hive: tuple[bytes, dict[str, int]],
) -> None:
    """A reference into absent space is counted as dangling, never fabricated as a cell."""
    data, offsets = dangling_reference_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    assert classification.dangling_references == {"subkey_list": 1}

    # No evidence record is invented for the missing index cell
    assert offsets["missing_list"] not in {record.offset for record in classification.cells}

    # The root key and its present value remain reachable evidence
    assert classification.evidence(offsets["root"]).class_ is regf.CellEvidenceClass.REACHABLE
    assert classification.evidence(offsets["value"]).class_ is regf.CellEvidenceClass.REACHABLE


def test_lost_cell_contents_are_recoverable(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Lost cells can still be parsed from the image for recovery."""
    data, offsets = classification_hive
    hive = regf.RegistryHive(BytesIO(data))

    lost_value = hive.classify_cells().evidence(offsets["lost_value"])
    body = data[lost_value.file_offset + 4 : lost_value.file_offset + lost_value.size]

    deleted = regf.KeyValue(hive, body)
    assert deleted.name == "DeletedValue"
    assert deleted.value == b"\x01\x02\x03\x04"


def test_classification_is_stable_across_repeated_runs(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Classification is a pure function of the image; calling it twice agrees."""
    data, _ = classification_hive
    hive = regf.RegistryHive(BytesIO(data))

    first = hive.classify_cells()
    second = hive.classify_cells()

    assert first.cells == second.cells
    assert first.dangling_references == second.dangling_references


def test_evidence_records_are_frozen_and_hashable(classification_hive: tuple[bytes, dict[str, int]]) -> None:
    """Evidence records follow the project's evidence-object convention."""
    data, _ = classification_hive
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    assert isinstance(classification, regf.CellClassification)
    assert classification.cells == tuple(sorted(classification.cells, key=lambda record: record.offset))

    record = classification.cells[0]
    assert isinstance(record, regf.CellEvidence)
    assert hash(record) == hash(record)
    assert record.kind is record.class_

    with pytest.raises(AttributeError):
        record.offset = 0  # type: ignore[misc]


def test_system_hive_three_views_agree(system_hive: BytesIO) -> None:
    """On the real SYSTEM hive the physical scan and traversal cover all cells."""
    hive = regf.RegistryHive(system_hive)

    walked = {offset - HBASE_BLOCK_SIZE: allocated for offset, allocated, _ in hive.walk()}
    classification = hive.classify_cells()

    assert {record.offset for record in classification.cells} == set(walked)

    for record in classification.cells:
        assert record.allocated == walked[record.offset]

    # Every reachable cell is allocated; free cells are never traversed through
    for record in classification.cells:
        if record.class_ is regf.CellEvidenceClass.REACHABLE:
            assert record.allocated
        if record.class_ is regf.CellEvidenceClass.FREE:
            assert not record.allocated


def test_system_hive_free_cells_keep_offsets(system_hive: BytesIO) -> None:
    """Free cells in the SYSTEM hive are reported with reviewable offsets."""
    hive = regf.RegistryHive(system_hive)
    classification = hive.classify_cells()

    free = classification.by_class(regf.CellEvidenceClass.FREE)
    assert free

    data = load_gz("SYSTEM.gz")
    for record in free:
        header = struct.unpack("<i", data[record.file_offset : record.file_offset + 4])[0]
        assert header >= 0  # positive size header marks a free cell
        assert header == record.size
        assert record.allocation_conflict is False  # nothing live points at them


def test_system_hive_reachable_follows_walk_allocated_cells(system_hive: BytesIO) -> None:
    """The root-key traversal visits the same allocated cells as the walk."""
    hive = regf.RegistryHive(system_hive)
    classification = hive.classify_cells()

    reached = {record.offset for record in classification.by_class(regf.CellEvidenceClass.REACHABLE)}
    walked_allocated = {offset - HBASE_BLOCK_SIZE for offset, allocated, _ in hive.walk() if allocated}

    # Every allocated cell in this healthy hive is reachable from the root key
    assert reached == walked_allocated
    assert classification.by_class(regf.CellEvidenceClass.LOST) == ()


@pytest.mark.parametrize("gz_name", ["BadKeyValueCell.gz", "FastLeaf.gz"])
def test_fixture_hives_have_no_lost_cells(gz_name: str) -> None:
    """The existing small fixtures are internally consistent (apart from free space)."""
    data = load_gz(gz_name)
    hive = regf.RegistryHive(BytesIO(data))
    classification = hive.classify_cells()

    assert classification.by_class(regf.CellEvidenceClass.LOST) == ()
    assert len(classification.by_class(regf.CellEvidenceClass.FREE)) == 1
    assert classification.dangling_references == {}


def test_truncated_image_reports_present_cells_only() -> None:
    """Cells past the (truncated) end of the image are not evidence, the rest is."""
    data = load_gz("FastLeaf.gz")

    # Cut the image just after the root key body, before the two subkey nodes
    cut = HBASE_BLOCK_SIZE + 0x88 + 112
    truncated = data[:cut]

    hive = regf.RegistryHive(BytesIO(truncated))
    classification = hive.classify_cells()

    present = {record.offset for record in classification.cells}
    # Root key and index list are present, nothing beyond the cut is invented
    assert {0x20, 0x70} <= present
    assert all(record.file_offset < cut for record in classification.cells)

    # The claimed subkeys cannot be resolved, which is reported as dangling
    assert classification.dangling_references == {"subkey": 1}

    # No cell is lost: everything present is reachable from the root key
    assert classification.by_class(regf.CellEvidenceClass.LOST) == ()

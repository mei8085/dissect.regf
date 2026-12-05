from __future__ import annotations

import logging
import os
import struct
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, lru_cache
from io import BytesIO
from typing import TYPE_CHECKING, BinaryIO, TypeAlias

from dissect.util.ts import wintimestamp

from dissect.regf.c_regf import (
    KEY,
    REG_BINARY,
    REG_DWORD,
    REG_DWORD_BIG_ENDIAN,
    REG_EXPAND_SZ,
    REG_FULL_RESOURCE_DESCRIPTOR,
    REG_MULTI_SZ,
    REG_NONE,
    REG_QWORD,
    REG_RESOURCE_REQUIREMENTS_LIST,
    REG_SZ,
    VALUE,
    c_regf,
)
from dissect.regf.exceptions import (
    Error,
    RegistryKeyNotFoundError,
    RegistryValueNotFoundError,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from datetime import datetime

log = logging.getLogger(__name__)
log.setLevel(os.getenv("DISSECT_LOG_REGF", "CRITICAL"))


CellType: TypeAlias = "IndexLeaf | FastLeaf | HashLeaf | IndexRoot | KeyNode | KeyValue"

STABLE = 0
VOLATILE = 1

#: Sentinel cell index used throughout the registry format to mean "no cell".
HIVE_END = 0xFFFFFFFF

#: High bit that marks a cell index as pointing into the volatile store instead
#: of the stable (on-disk) cell store.
VOLATILE_CELL = 0x80000000

#: Maximum size of a value stored directly in a ``vk`` data cell before it is
#: split into big data segments (``CM_KEY_VALUE_BIG``).
CM_KEY_VALUE_BIG = 0x3FD8


class CellEvidenceClass(Enum):
    """Forensic classification of a single physical hive cell.

    The classification combines two independent observations:

    * whether the cell is marked allocated in its own size header, and
    * whether the cell is reachable from the hive root key through the
      subkey, value and data references the format defines.

    A cell that a reachable cell references but is marked free stays
    :attr:`FREE` (its contents are not trusted enough to traverse through),
    but the conflict is kept on the evidence record through
    :attr:`CellEvidence.allocation_conflict`.
    """

    #: Allocated and reachable from the root key.
    REACHABLE = "reachable"
    #: Allocated but not reachable from any root key reference (orphaned data
    #: that an examiner may still be able to recover).
    LOST = "lost"
    #: Marked free (unallocated) in its size header.
    FREE = "free"


@dataclass(frozen=True)
class CellEvidence:
    """Standalone evidence record for one physically present hive cell.

    Every record keeps the raw file offset of the cell so the classification
    can be re-checked byte-for-byte against the image. ``file_offset`` points
    at the cell's size header; ``offset`` is the hive-relative cell index used
    by the format.

    ``class_`` is named with a trailing underscore because ``class`` is a
    Python keyword; :attr:`kind` is the readable alias.
    """

    #: Absolute offset of the cell size header in the hive file.
    file_offset: int
    #: Hive-relative cell index, as stored in ``HCELL_INDEX`` references.
    offset: int
    #: Size of the cell in bytes, including the 4-byte size header.
    size: int
    #: Whether the size header marks the cell as allocated.
    allocated: bool
    #: Two byte signature at the start of the cell body (``nk``, ``vk``, ...).
    signature: bytes
    #: The evidence classification of this cell.
    class_: CellEvidenceClass
    #: The cell index that references this cell, ``None`` for the root key.
    referrer: int | None = None
    #: Whether the cell is reachable from the root key at all.
    reachable: bool = False
    #: Set when a reachable cell references a cell that is physically present
    #: but marked free; the reference is kept as evidence of a conflict.
    allocation_conflict: bool = False

    @property
    def kind(self) -> CellEvidenceClass:
        """Alias for :attr:`class_`."""
        return self.class_


@dataclass(frozen=True)
class CellClassification:
    """The complete cell classification for one hive.

    ``cells`` holds one :class:`CellEvidence` per physically present cell, in
    ascending ``offset`` order. ``dangling_references`` counts references
    found in reachable cells that point outside the physically present cells,
    grouped by the kind of reference (``subkey``, ``value``, ...). They are
    kept because a dangling reference is itself evidence of corruption.
    """

    #: Per-cell evidence records, ordered by ascending cell offset.
    cells: tuple[CellEvidence, ...]
    #: Counts of references that do not resolve to an allocated cell.
    dangling_references: dict[str, int]

    def by_class(self, classification: CellEvidenceClass) -> tuple[CellEvidence, ...]:
        """Return the evidence records for one classification."""
        return tuple(record for record in self.cells if record.class_ is classification)

    def evidence(self, offset: int) -> CellEvidence:
        """Return the evidence record for a hive-relative cell offset."""
        for record in self.cells:
            if record.offset == offset:
                return record
        raise KeyError(offset)


def _field_unpack(body: bytes, struct_type: type, field_name: str, fmt: str) -> tuple:
    """Unpack a struct field by name using its parsed field offset.

    Using the parsed offset keeps the traversal in sync with ``c_regf.py``
    instead of duplicating hard-coded field positions.
    """
    offset = struct_type.fields[field_name].offset
    return struct.unpack_from(fmt, body, offset)


class RegistryHive:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

        self.fh.seek(0)
        data = self.fh.read(len(c_regf._HBASE_BLOCK))
        self.header = c_regf._HBASE_BLOCK(data)
        self.version = self.header.Minor
        self.filename = self.header.FileName.rstrip("\x00")

        self.dirty = xor32_crc(data[:508]) == self.header.CheckSum
        if self.dirty:
            log.warning(
                "Checksum failed, the %r hive is dirty, recovery needed, "
                "may not be able to read keys and values properly",
                self.filename,
            )
        else:
            log.debug("Hive %r checksum OK", self.filename)

        self.in_transaction = self.header.Sequence1 != self.header.Sequence2
        if self.in_transaction:
            log.warning(
                "The hive %r is undergoing a transaction, may not be able to read keys and values properly",
                self.filename,
            )
        else:
            log.debug("Hive %r is not undergoing any transactions", self.filename)

        self._hbin_offset = len(c_regf._HBASE_BLOCK)
        self._root = self.cell(self.header.RootCell)

        self.cell = lru_cache(4096)(self.cell)

    def root(self) -> KeyNode:
        return self._root

    def cell(self, offset: int) -> CellType:
        return self.parse_cell_data(self.cell_data(offset))

    def _cell_data(self, offset: int) -> tuple[bool, bytes]:
        self.fh.seek(self._hbin_offset + offset)

        allocated = False
        if (size := struct.unpack("<i", self.fh.read(4))[0]) < 0:
            size = -size
            allocated = True

        return allocated, self.fh.read(size - 4)

    def cell_data(self, offset: int) -> bytes:
        _, data = self._cell_data(offset)
        return data

    def parse_cell_data(self, data: bytes) -> CellType:
        sig = data[:2]

        if cls := _CELL_CLASSES.get(sig):
            return cls(self, data)

        raise NotImplementedError(repr(sig))

    def open(self, path: str) -> CellType:
        path = path.strip("\\")
        parts = path.split("\\") if path else []

        realpath = []
        node = self._root
        for part in parts:
            subkey = node.subkey(part)
            realpath.append(subkey.name)

            node = subkey

        return node

    def walk(self) -> Iterator[tuple[int, bool, CellType | bytes]]:
        next_hbin = self._hbin_offset
        hive_size = self.header.Length + self._hbin_offset

        while next_hbin < hive_size:
            self.fh.seek(next_hbin)
            header = c_regf._HBIN(self.fh)
            if header.Signature != 0x6E696268:
                break

            next_hbin += header.Size

            offset = self.fh.tell()
            while offset < next_hbin:
                allocated, data = self._cell_data(offset - self._hbin_offset)
                cell = _CELL_CLASSES.get(data[:2], lambda hive, buf: buf)(self, data)

                yield offset, allocated, cell
                offset += 4 + len(data)

    def _scan_physical_cells(self) -> list[tuple[int, int, bool, int, bytes]]:
        """Scan every hbin and return the physically present cells.

        Each entry is ``(offset, file_offset, allocated, size, signature)`` where
        ``offset`` is the hive-relative cell index, ``file_offset`` the
        absolute offset of the cell size header, ``allocated`` the allocation
        bit of the size header and ``signature`` the first two body bytes.

        The scan walks the cell grid independently of the key tree and also
        reports cells that are marked free. A malformed size header abandons
        the rest of that hbin, but not the scan as a whole. An image that is
        truncated before the header's declared length is scanned only up to
        its real end; cells past EOF are simply not physically present.
        """
        self.fh.seek(0, os.SEEK_END)
        file_size = self.fh.tell()

        cells = []
        next_hbin = self._hbin_offset
        hive_size = self.header.Length + self._hbin_offset
        hbin_header_size = len(c_regf._HBIN)

        while next_hbin < hive_size and next_hbin < file_size:
            self.fh.seek(next_hbin)
            header = self.fh.read(hbin_header_size)
            if len(header) < hbin_header_size or c_regf._HBIN(header).Signature != 0x6E696268:
                break

            hbin_size = c_regf._HBIN(header).Size
            if hbin_size < hbin_header_size:
                break

            hbin_end = min(next_hbin + hbin_size, file_size)
            offset = next_hbin + hbin_header_size

            while offset + 4 <= hbin_end:
                self.fh.seek(offset)
                raw = struct.unpack("<i", self.fh.read(4))[0]
                size = abs(raw)
                if size < 4 or offset + size > hbin_end:
                    log.warning("Invalid cell size %d at offset 0x%x, skipping rest of hbin", size, offset)
                    break

                self.fh.seek(offset + 4)
                signature = self.fh.read(2)

                cells.append((offset - self._hbin_offset, offset, raw < 0, size, signature))
                offset += size

            next_hbin += hbin_size

        return cells

    def _read_cell(self, file_offset: int) -> tuple[int, bytes]:
        """Read a cell's signed size and body from the hive file."""
        self.fh.seek(file_offset)
        header = self.fh.read(4)
        if len(header) < 4:
            return 0, b""

        raw = struct.unpack("<i", header)[0]
        return raw, self.fh.read(abs(raw) - 4)

    def _reachable_cells(
        self,
        physical: dict[int, tuple[int, bool, int, bytes]],
    ) -> tuple[dict[int, tuple[str, int | None]], dict[int, bool], dict[str, int]]:
        """Traverse the key tree from the root key and return reachable cell indices.

        Returns the provenance of every visited cell as ``offset -> (kind,
        referrer)``, a set of cells that are referenced but marked free, and a
        count of references that do not resolve to a physically present cell.
        """
        reached: dict[int, tuple[str, int | None]] = {}
        referenced_free: dict[int, bool] = {}
        dangling: dict[str, int] = {}
        value_list_counts: dict[int, int] = {}
        pending: list[int] = []

        def body_of(offset: int) -> bytes:
            return self._read_cell(physical[offset][0])[1]

        def entries(offset: int, count: int, width: int, start: int) -> list[int]:
            body = body_of(offset)
            capacity = (len(body) - start) // width
            return [struct.unpack_from("<I", body, start + i * width)[0] for i in range(min(count, capacity))]

        def push(target: int, kind: str, referrer: int | None) -> None:
            if target in (0, HIVE_END) or target & VOLATILE_CELL:
                return

            if target not in physical:
                dangling[kind] = dangling.get(kind, 0) + 1
                return

            if not physical[target][1]:
                # Physically present but marked free: the reference is real
                # evidence of a conflict, but its contents are not trustworthy
                # enough to keep traversing through.
                referenced_free[target] = True
                return

            if target not in reached:
                reached[target] = (kind, referrer)
                pending.append(target)

        push(self.header.RootCell, "root", None)

        while pending:
            offset = pending.pop()
            body = body_of(offset)
            signature = body[:2]
            kind, _ = reached[offset]

            if kind == "value_list":
                for entry in entries(offset, value_list_counts.get(offset, 0), 4, 0):
                    push(entry, "value", offset)
                continue

            if signature == b"nk":
                subkey_counts = _field_unpack(body, c_regf._CM_KEY_NODE, "SubKeyCounts", "<II")
                subkey_lists = _field_unpack(body, c_regf._CM_KEY_NODE, "SubKeyLists", "<II")
                value_list = _field_unpack(body, c_regf._CM_KEY_NODE, "ValueList", "<II")
                for index in (0, 1):
                    if subkey_counts[index]:
                        push(subkey_lists[index], "subkey_list", offset)
                if value_list[0]:
                    value_list_counts[value_list[1]] = value_list[0]
                    push(value_list[1], "value_list", offset)
                if (security := _field_unpack(body, c_regf._CM_KEY_NODE, "Security", "<I")[0]) != HIVE_END:
                    push(security, "security", offset)
                if (class_name := _field_unpack(body, c_regf._CM_KEY_NODE, "Class", "<I")[0]) != HIVE_END:
                    push(class_name, "class", offset)

            elif signature in (b"li", b"lh", b"lf", b"ri"):
                count = struct.unpack_from("<H", body, 2)[0]
                width = 8 if signature in (b"lh", b"lf") else 4
                child_kind = "subkey_list" if signature == b"ri" else "subkey"
                for entry in entries(offset, count, width, 4):
                    push(entry, child_kind, offset)

            elif signature == b"vk":
                data_length = _field_unpack(body, c_regf._CM_KEY_VALUE, "DataLength", "<I")[0]
                data = _field_unpack(body, c_regf._CM_KEY_VALUE, "Data", "<I")[0]
                if data_length & VOLATILE_CELL:
                    # Inline data: the Data field holds bytes, not a cell index
                    continue
                if self.version > 4 and data_length > CM_KEY_VALUE_BIG:
                    push(data, "big_data", offset)
                else:
                    push(data, "value_data", offset)

            elif signature == b"db":
                count = _field_unpack(body, c_regf._CM_BIG_DATA, "Count", "<H")[0]
                data_list = _field_unpack(body, c_regf._CM_BIG_DATA, "List", "<I")[0]
                push(data_list, "big_data_list", offset)
                if data_list in physical:
                    for entry in entries(data_list, count, 4, 0):
                        push(entry, "big_data_segment", offset)

        return reached, referenced_free, dangling

    def classify_cells(self) -> CellClassification:
        """Classify every physically present cell as reachable, lost or free.

        This combines an independent physical scan of the hbin cell grid with
        a traversal from the root key, so that cells which are allocated but
        no longer attached to the key tree (for example left behind by a
        deleted key or value) are reported as :attr:`CellEvidenceClass.LOST`
        instead of silently disappearing. Every :class:`CellEvidence` keeps
        the raw file offset needed to re-examine the cell in the image.
        """
        physical: dict[int, tuple[int, bool, int, bytes]] = {
            offset: (file_offset, allocated, size, signature)
            for offset, file_offset, allocated, size, signature in self._scan_physical_cells()
        }

        reached, referenced_free, dangling = self._reachable_cells(physical)

        records = []
        for offset in sorted(physical):
            file_offset, allocated, size, signature = physical[offset]
            if not allocated:
                classification = CellEvidenceClass.FREE
            elif offset in reached:
                classification = CellEvidenceClass.REACHABLE
            else:
                classification = CellEvidenceClass.LOST

            provenance = reached.get(offset)
            referrer = provenance[1] if provenance else None

            records.append(
                CellEvidence(
                    file_offset=file_offset,
                    offset=offset,
                    size=size,
                    allocated=allocated,
                    signature=signature,
                    class_=classification,
                    referrer=referrer,
                    reachable=offset in reached,
                    allocation_conflict=offset in referenced_free,
                )
            )

        return CellClassification(cells=tuple(records), dangling_references=dangling)


class Cell:
    __signature__ = b""
    __struct__ = None

    def __init__(self, hive: RegistryHive, data: bytes, strict: bool = True):
        self.hive = hive

        if data[:2] != self.__signature__:
            raise Error(f"Invalid {self.__class__.__name__} signature {data[:2]!r}, expected {self.__signature__!r}")

        self.cell = self.__struct__(data)


class KeyNode(Cell):
    __signature__ = b"nk"
    __struct__ = c_regf._CM_KEY_NODE

    def __init__(self, hive: RegistryHive, data: bytes):
        super().__init__(hive, data)
        self._cache = {}

        self.class_name = None
        if (class_idx := self.cell.Class) != 0xFFFFFFFF:
            self.class_name = self.hive.cell_data(class_idx)[: self.cell.ClassLength].decode("utf-16-le")

        name_length = self.cell.NameLength
        name_blob = data[len(self.__struct__) :][:name_length]
        self.name = decode_name(name_blob, name_length, KEY.COMP_NAME in self.cell.Flags)

    def __repr__(self) -> str:
        return f"<KeyNode {self.name}>"

    @cached_property
    def timestamp(self) -> datetime:
        return wintimestamp(self.cell.LastWriteTime)

    @property
    def path(self) -> str:
        # As long as we are not the ROOT key, we add our name to the stack.
        #
        # The path is relative to the hive of this key. Adding a name for the
        # ROOT key will lead to issues when this hive is mapped on a subkey of
        # another hive. The full path to this key is constructed using both the
        # path of the subkey in the other hive and this key's path.
        #
        # If ROOT would be part of that path, that part (and thus the whole
        # path) would not be accesible, nor is the presence of the ROOT part in
        # the path expected by the user (it is never visible in e.g. regedit).
        parts = []

        current = self
        parent = self.hive.cell(current.cell.Parent) if KEY.HIVE_ENTRY not in current.cell.Flags else None
        while parent is not None:
            parts.append(current.name)
            current = parent
            parent = self.hive.cell(current.cell.Parent) if KEY.HIVE_ENTRY not in current.cell.Flags else None

        return "\\".join(list(reversed(parts)))

    @cached_property
    def _subkey_list(self) -> IndexLeaf | FastLeaf | HashLeaf | IndexRoot | None:
        num_sk = self.cell.SubKeyCounts[STABLE]
        if not num_sk:
            return None

        subkey_list: KeyIndex = self.hive.cell(self.cell.SubKeyLists[STABLE])
        if num_sk != subkey_list.count:
            log.debug(
                "KeyNode %s has %d subkeys, while the %s has %d elements",
                self.name,
                num_sk,
                subkey_list.__class__.__name__,
                subkey_list.count,
            )

        return subkey_list

    def subkeys(self) -> Iterator[KeyNode]:
        if self._subkey_list:
            yield from self._subkey_list

    def subkey(self, name: str) -> KeyNode:
        lname = name.lower()

        try:
            return self._cache[lname]
        except KeyError:
            pass

        if self._subkey_list and (sk := self._subkey_list.subkey(name)):
            self._cache[lname] = sk
            return sk

        raise RegistryKeyNotFoundError(name)

    def values(self) -> Iterator[KeyValue]:
        if num_values := self.cell.ValueList.Count:
            data = self.hive.cell_data(self.cell.ValueList.List)

            # Possible slack values
            if len(data) // 4 < num_values:
                num_values = len(data) // 4
                bytes_short = num_values * 4 - len(data)
                if bytes_short:
                    log.debug(
                        "Value list of key %r is %d bytes short reading %d values instead of %d, "
                        "the difference could be due to slack values",
                        self.name,
                        bytes_short,
                        num_values,
                        num_values,
                    )

            yield from ValueList(self.hive, data, num_values)

    def value(self, name: str) -> KeyValue:
        for value in self.values():
            if value.name.lower() == name.lower():
                return value

        raise RegistryValueNotFoundError(name)


class ValueList:
    def __init__(self, hive: RegistryHive, data: bytes, count: int):
        self.hive = hive
        self._values = c_regf.int32[count](data)

    def __iter__(self) -> Iterator[KeyValue]:
        for entry in self._values:
            if entry <= 2:
                continue

            data = self.hive.cell_data(entry)
            if data[:2] != KeyValue.__signature__:
                log.warning("Invalid cell signature %r at offset 0x%x", data[:2], entry)
                continue

            yield KeyValue(self.hive, data)


class KeyValue(Cell):
    __signature__ = b"vk"
    __struct__ = c_regf._CM_KEY_VALUE

    def __init__(self, hive: RegistryHive, data: bytes):
        super().__init__(hive, data)

        if (name_length := self.cell.NameLength) == 0:
            self.name = "(Default)"
        else:
            name_blob = data[len(self.__struct__) :][:name_length]
            self.name = decode_name(name_blob, name_length, VALUE.COMP_NAME in self.cell.Flags)

    def __repr__(self) -> str:
        return f"<KeyValue {self.name}={self.value!r}>"

    @cached_property
    def type(self) -> int:
        return self.cell.Type

    @cached_property
    def size(self) -> int:
        return self.cell.DataLength & ~0x80000000

    @cached_property
    def is_big_value(self) -> bool:
        # HSYS_WHISTLER_BETA1, CM_KEY_VALUE_SPECIAL_SIZE, CM_KEY_VALUE_BIG
        return self.hive.version > 4 and self.cell.DataLength < 0x80000000 and self.cell.DataLength > 0x3FD8

    @cached_property
    def data(self) -> bytes:
        data_size = self.size
        if self.cell.DataLength & 0x80000000:
            return struct.pack("<I", self.cell.Data)[:data_size]

        if self.is_big_value:
            bd = self.hive.cell(self.cell.Data)
            if not isinstance(bd, BigData):
                raise Error(f"Expected BigData, got {bd.__class__.__name__}")

            return bd.data[:data_size]

        return self.hive.cell_data(self.cell.Data)[:data_size]

    @cached_property
    def value(self) -> int | str | list[str] | bytes:
        return parse_value(self.type, self.data)


class KeyIndex(Cell):
    def __len__(self) -> int:
        raise NotImplementedError

    def __iter__(self) -> Iterator[KeyNode]:
        raise NotImplementedError

    @cached_property
    def count(self) -> int:
        raise NotImplementedError

    def subkey(self, name: str) -> KeyNode | None:
        raise NotImplementedError


class IndexRoot(KeyIndex):
    __signature__ = b"ri"
    __struct__ = c_regf._CM_KEY_INDEX

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[KeyNode]:
        for entry in self.cell.List:
            yield from self.hive.cell(entry)

    @cached_property
    def count(self) -> int:
        return self.cell.Count

    def subkey(self, name: str) -> KeyNode | None:
        for entry in self.cell.List:
            if sk := self.hive.cell(entry).subkey(name):
                return sk
        return None


class IndexLeaf(KeyIndex):
    __signature__ = b"li"
    __struct__ = c_regf._CM_KEY_INDEX

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[KeyNode]:
        for entry in self.cell.List:
            yield self.hive.cell(entry)

    @cached_property
    def count(self) -> int:
        return self.cell.Count

    def subkey(self, name: str) -> KeyNode | None:
        for entry in self.cell.List:
            if (sk := self.hive.cell(entry)).name == name:
                return sk
        return None


class HashLeaf(KeyIndex):
    __signature__ = b"lh"
    __struct__ = c_regf._CM_KEY_HASH_INDEX

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[KeyNode]:
        for entry in self.cell.List:
            yield self.hive.cell(entry.Cell)

    @cached_property
    def count(self) -> int:
        return self.cell.Count

    def subkey(self, name: str) -> KeyNode | None:
        name_hash = hashname(name)
        name = name.lower()

        for entry in self.cell.List:
            if name_hash == entry.HashKey and (sk := self.hive.cell(entry.Cell)).name.lower() == name:
                return sk

        return None


class FastLeaf(KeyIndex):
    __signature__ = b"lf"
    __struct__ = c_regf._CM_KEY_FAST_INDEX

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[KeyNode]:
        for entry in self.cell.List:
            yield self.hive.cell(entry.Cell)

    @cached_property
    def count(self) -> int:
        return self.cell.Count

    def subkey(self, name: str) -> KeyNode | None:
        name = name.lower()
        name_hint = name[:4]

        for entry in self.cell.List:
            # If names are < 4 characters, the name hint is padded with
            # 0-bytes, the characters are stored from the lowest byte number
            # up.
            # Note that names of keys are only supposed to contain "printable
            # characters except the `\' character", which probably is the
            # printable subset of ascii (MS documentation is inconclusive on
            # this).
            # For non-ASCII names name hint is filled with zeroes, for these cases
            # we need to fall back to regular name comparison
            hint = entry.NameHint.rstrip(b"\x00").decode("ascii").lower()
            if not hint or name_hint == hint:
                sk = self.hive.cell(entry.Cell)
                if sk.name.lower() == name:
                    return sk

        return None


class KeySecurity(Cell):
    __signature__ = b"sk"
    __struct__ = c_regf._CM_KEY_SECURITY


class BigData(Cell):
    __signature__ = b"db"
    __struct__ = c_regf._CM_BIG_DATA

    @property
    def data(self) -> bytes:
        parts = []
        segment_list = self.hive.cell_data(self.cell.List)
        for segment in c_regf.int32[self.cell.Count](segment_list):
            part = self.hive.cell_data(segment)
            parts.append(part[:16344])  # CM_KEY_VALUE_BIG

        return b"".join(parts)


_CELL_CLASSES = {
    KeyNode.__signature__: KeyNode,
    KeyValue.__signature__: KeyValue,
    IndexRoot.__signature__: IndexRoot,
    IndexLeaf.__signature__: IndexLeaf,
    FastLeaf.__signature__: FastLeaf,
    HashLeaf.__signature__: HashLeaf,
    KeySecurity.__signature__: KeySecurity,
    BigData.__signature__: BigData,
}


def decode_name(blob: bytes, size: int, is_comp_name: bool) -> str:
    if is_comp_name:
        try:
            return blob.decode()
        except UnicodeDecodeError:
            pass

        try:
            return blob.decode("latin1")
        except UnicodeDecodeError:
            pass
    else:
        try:
            return c_regf.wchar[size // 2](blob)
        except UnicodeDecodeError:
            pass

    return repr(blob)


def try_decode_sz(data: bytes) -> str:
    if not len(data):
        return ""

    try:
        if (data.isascii() or data.endswith(b"\x00")) and data[1:2] != b"\x00":
            # This will return the string latin1 decoded up until the first
            # NULL byte.
            return data.split(b"\x00")[0].decode("latin1")

        if len(data) % 2 != 0:
            data = data.ljust(len(data) + 1, b"\x00")

        # This will return the string utf-16-le decoded up until the first
        # double NULL byte.
        # A naive split on two NULL bytes will not work as the possibility
        # exists that the first NULL byte is the high byte of the first
        # character and the second NULL byte the low byte of the second
        # character. So the first NULL byte should start at an even index in
        # the data.
        idx = -1
        while (idx := data.find(b"\x00\x00", idx + 1)) & 1:
            if idx == -1:
                idx = len(data)
                break
        return data[:idx].decode("utf-16-le")

    except UnicodeDecodeError:
        # Last ditch effort, decode the whole bytestring as if it were utf-16,
        # any decoding errors, which incase of utf-16 will be invalid utf-16
        # surrogates, will be ignored.
        return data.decode("utf-16-le", "ignore").strip("\x00")


def parse_value(data_type: int, data: bytes) -> int | str | list[str] | bytes:
    if data_type in (REG_DWORD, REG_DWORD_BIG_ENDIAN):
        if len(data) == 0:
            return 0

        if data_type == REG_DWORD:
            return c_regf.uint32(data[:4])

        if data_type == REG_DWORD_BIG_ENDIAN:
            return struct.unpack(">I", data[:4])[0]

    if data_type == REG_QWORD:
        return c_regf.uint64(data) if len(data) else 0

    if data_type in (REG_SZ, REG_EXPAND_SZ):
        return try_decode_sz(data)

    if data_type in (REG_BINARY, REG_NONE):
        return data

    if data_type == REG_MULTI_SZ:
        data_len = len(data)
        data = BytesIO(data)

        multi_string = []
        while data.tell() < data_len:
            string = read_null_terminated_wstring(data)
            if string == "":
                break

            multi_string.append(string)

        return multi_string

    if data_type == REG_FULL_RESOURCE_DESCRIPTOR:
        log.warning("Unimplemented REG_FULL_RESOURCE_DESCRIPTOR")
        return data

    if data_type == REG_RESOURCE_REQUIREMENTS_LIST:
        log.warning("Unimplemented REG_RESOURCE_REQUIREMENTS_LIST")
        return data

    log.warning("Data type 0x%x not supported", data_type)
    return data


def read_null_terminated_wstring(stream: BinaryIO, encoding: str = "utf-16-le") -> str:
    """Adapted function to read null terminated wide strings.

    The cstruct way raises EOFError when the end of the stream is reached.
    This is fine, but not what we want for this particular implementation.
    """
    wide_string = b""
    while True:
        wide_char = stream.read(2)

        if len(wide_char) != 2 or wide_char == b"\x00\x00":
            break

        wide_string += wide_char

    return wide_string.decode(encoding)


def hashname(name: str) -> int:
    # Note that `name' is a python str(), which means the ord() used to
    # calculate name_hash works (it wouldn't for byte()).
    # Also note that names of keys are only supposed to contain "printable
    # characters except the `\' character", which probably is the printable
    # subset of ascii (MS documentation is inconclusive on this).
    name_hash = 0
    for char in name.upper():
        name_hash = (name_hash * 37 + ord(char)) & 0xFFFFFFFF

    return name_hash


def xor32_crc(data: bytes) -> int:
    crc = 0
    for ii in c_regf.uint32[len(data) // 4](data):
        crc ^= ii

    return crc

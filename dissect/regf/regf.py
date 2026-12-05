from __future__ import annotations

import enum
import logging
import os
import struct
from functools import cached_property, lru_cache
from io import BytesIO
from typing import TYPE_CHECKING, BinaryIO, NamedTuple, TypeAlias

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
    from collections.abc import Iterator, Sequence
    from datetime import datetime

log = logging.getLogger(__name__)
log.setLevel(os.getenv("DISSECT_LOG_REGF", "CRITICAL"))


CellType: TypeAlias = "IndexLeaf | FastLeaf | HashLeaf | IndexRoot | KeyNode | KeyValue"

STABLE = 0
VOLATILE = 1

#: Magic signature of a registry hive base block, stored as the ASCII ``regf``
#: (little-endian ``ULONG`` ``0x66676572``).
HBASE_MAGIC = b"regf"
HBASE_SIGNATURE = 0x66676572

#: Number of leading base-block bytes covered by the header XOR checksum.
#: The ``CheckSum`` field itself starts at offset 0x1FC (508).
HBASE_CHECKSUM_BYTES = 508


class HeaderTrustStatus(enum.Enum):
    """Trust verdict for a registry hive base block header.

    The verdict only describes whether the header's integrity information
    verifies. It is deliberately kept separate from readability: a header
    that fails validation can still describe a hive whose keys a reviewer
    needs to inspect, but those contents must not be treated as trusted.
    """

    TRUSTED = "trusted"
    """The magic signature, checksum and sequence numbers all verify."""

    DIRTY = "dirty"
    """The header checksum does not match; the hive is dirty and needs recovery."""

    TRANSACTION = "transaction"
    """Sequence1 and Sequence2 differ; the hive may be undergoing a transaction."""

    INVALID = "invalid"
    """The header magic signature is wrong or the base block cannot be validated."""


#: Alternative names for :class:`HeaderTrustStatus`.
HeaderTrust = HeaderTrustStatus
HeaderTrustState = HeaderTrustStatus


class HeaderReadability(enum.Enum):
    """Whether a hive image can still be parsed and inspected."""

    READABLE = "readable"
    """The header parsed and key/value traversal can be attempted."""

    UNREADABLE = "unreadable"
    """The header could not be parsed; reliable traversal is not possible."""


class HeaderIssue(NamedTuple):
    """A single header validation finding."""

    code: str
    """Machine-readable issue code, e.g. ``checksum_mismatch``."""

    message: str
    """Human-readable, log-ready description of the finding."""

    level: int = logging.WARNING
    """Log level associated with the finding."""


class HeaderStatus:
    """Detailed result of validating a registry hive base block header.

    Combines the structural signature check, the XOR checksum (the source of
    the legacy ``dirty`` attribute), the sequence/transaction state and the
    validation findings that were emitted to the logger.

    ``trusted`` and ``readable`` answer different questions and are never
    derived from each other: *trusted* means the header integrity checks pass,
    while *readable* means the parser can still walk the hive. A reviewer may
    read every key of an untrusted hive, but must not write that readability
    off as trustworthiness.
    """

    def __init__(
        self,
        *,
        filename: str,
        signature_valid: bool,
        checksum_valid: bool,
        sequence_valid: bool,
        readable: bool = True,
        issues: Sequence[HeaderIssue] = (),
    ) -> None:
        self.filename = filename
        self.signature_valid = signature_valid
        self.checksum_valid = checksum_valid
        self.sequence_valid = sequence_valid
        self._readable = readable
        self.issues: tuple[HeaderIssue, ...] = tuple(issues)

    @property
    def dirty(self) -> bool:
        """Whether the header checksum verification failed (the hive is dirty)."""
        return not self.checksum_valid

    @property
    def in_transaction(self) -> bool:
        """Whether the sequence numbers differ (a transaction may be open)."""
        return not self.sequence_valid

    @property
    def trusted(self) -> bool:
        """Whether every header integrity check passed.

        This is intentionally independent of :attr:`readable`.
        """
        return self.signature_valid and self.checksum_valid and self.sequence_valid

    @property
    def is_trusted(self) -> bool:
        """Alias for :attr:`trusted`."""
        return self.trusted

    @property
    def trustworthy(self) -> bool:
        """Alias for :attr:`trusted`."""
        return self.trusted

    @property
    def trust_status(self) -> HeaderTrustStatus:
        """Coarse trust state; the most severe failed check takes priority."""
        if not self.signature_valid:
            return HeaderTrustStatus.INVALID
        if not self.checksum_valid:
            return HeaderTrustStatus.DIRTY
        if not self.sequence_valid:
            return HeaderTrustStatus.TRANSACTION
        return HeaderTrustStatus.TRUSTED

    @property
    def trust(self) -> HeaderTrustStatus:
        """Alias for :attr:`trust_status`."""
        return self.trust_status

    @property
    def readable(self) -> bool:
        """Whether the hive remains readable despite any header problems."""
        return self._readable

    @property
    def readability(self) -> HeaderReadability:
        """Readability state derived from :attr:`readable`."""
        return HeaderReadability.READABLE if self._readable else HeaderReadability.UNREADABLE

    @property
    def messages(self) -> tuple[str, ...]:
        """Rendered validation messages in check order."""
        return tuple(issue.message for issue in self.issues)

    @property
    def warnings(self) -> tuple[str, ...]:
        """Rendered messages logged at ``WARNING`` level or above."""
        return tuple(issue.message for issue in self.issues if issue.level >= logging.WARNING)

    def __repr__(self) -> str:
        return (
            f"<HeaderStatus filename={self.filename!r} trust={self.trust_status.value} "
            f"readable={self.readable} issues={len(self.issues)}>"
        )


def validate_hbase_header(
    data: bytes,
    header: c_regf._HBASE_BLOCK,
    filename: str,
) -> HeaderStatus:
    """Validate a hive base block header and log any findings.

    The checksum is the XOR of the 32-bit words in the first
    :data:`HBASE_CHECKSUM_BYTES` bytes of the base block, compared against the
    ``CheckSum`` field at offset 0x1FC. The magic signature and the sequence
    numbers are checked as well.

    Validation failures are logged but do not raise: the resulting
    :class:`HeaderStatus` keeps the hive readable so a reviewer can still
    inspect its keys and values.
    """
    signature = data[:4]
    signature_valid = signature == HBASE_MAGIC

    checksum = xor32_crc(data[:HBASE_CHECKSUM_BYTES])
    checksum_valid = checksum == header.CheckSum

    sequence_valid = header.Sequence1 == header.Sequence2

    issues: list[HeaderIssue] = []

    if not signature_valid:
        message = (
            f"Invalid registry hive signature {signature!r} for hive {filename!r}, "
            f"expected {HBASE_MAGIC!r} (0x{HBASE_SIGNATURE:08x})"
        )
        issues.append(HeaderIssue("invalid_signature", message, logging.WARNING))
        log.warning(
            "Invalid registry hive signature %r for hive %r, expected %r",
            signature,
            filename,
            HBASE_MAGIC,
        )

    if checksum_valid:
        log.debug("Hive %r checksum OK", filename)
    else:
        message = (
            f"Checksum failed, the {filename!r} hive is dirty, recovery needed, "
            "may not be able to read keys and values properly"
        )
        issues.append(HeaderIssue("checksum_mismatch", message, logging.WARNING))
        log.warning(
            "Checksum failed, the %r hive is dirty, recovery needed, may not be able to read keys and values properly",
            filename,
        )

    if sequence_valid:
        log.debug("Hive %r is not undergoing any transactions", filename)
    else:
        message = f"The hive {filename!r} is undergoing a transaction, may not be able to read keys and values properly"
        issues.append(HeaderIssue("transaction_in_progress", message, logging.WARNING))
        log.warning(
            "The hive %r is undergoing a transaction, may not be able to read keys and values properly",
            filename,
        )

    return HeaderStatus(
        filename=filename,
        signature_valid=signature_valid,
        checksum_valid=checksum_valid,
        sequence_valid=sequence_valid,
        readable=True,
        issues=issues,
    )


class RegistryHive:
    def __init__(self, fh: BinaryIO):
        self.fh = fh

        self.fh.seek(0)
        data = self.fh.read(len(c_regf._HBASE_BLOCK))
        self.header = c_regf._HBASE_BLOCK(data)
        self.version = self.header.Minor
        self.filename = self.header.FileName.rstrip("\x00")

        # The header trust status combines validation, logging and the dirty
        # state. It does not gate parsing: an untrusted header still leaves the
        # hive readable for a reviewer.
        self.header_status = validate_hbase_header(data, self.header, self.filename)

        # Legacy attributes retained for backwards compatibility. ``dirty`` is
        # True when the header checksum verification failed, i.e. the hive is
        # dirty and may require recovery.
        self.dirty = self.header_status.dirty
        self.in_transaction = self.header_status.in_transaction

        self._hbin_offset = len(c_regf._HBASE_BLOCK)
        self._root = self.cell(self.header.RootCell)

        self.cell = lru_cache(4096)(self.cell)

    def root(self) -> KeyNode:
        return self._root

    @property
    def header_trust_status(self) -> HeaderTrustStatus:
        """The validated header trust state."""
        return self.header_status.trust_status

    @property
    def header_trust(self) -> HeaderTrustStatus:
        """Alias for :attr:`header_trust_status`."""
        return self.header_status.trust_status

    @property
    def header_state(self) -> HeaderTrustStatus:
        """Alias for :attr:`header_trust_status`."""
        return self.header_status.trust_status

    @property
    def trust(self) -> HeaderTrustStatus:
        """Alias for :attr:`header_trust_status`."""
        return self.header_status.trust_status

    @property
    def trust_status(self) -> HeaderStatus:
        """Detailed header validation and trust status."""
        return self.header_status

    @property
    def header_validation(self) -> HeaderStatus:
        """Alias for :attr:`trust_status`."""
        return self.header_status

    @property
    def trusted(self) -> bool:
        """Whether the header passed all integrity checks.

        Readability (:attr:`readable`) is a separate property; a hive can be
        readable without being trusted.
        """
        return self.header_status.trusted

    @property
    def is_trusted(self) -> bool:
        """Alias for :attr:`trusted`."""
        return self.trusted

    @property
    def trustworthy(self) -> bool:
        """Alias for :attr:`trusted`."""
        return self.trusted

    @property
    def is_trustworthy(self) -> bool:
        """Alias for :attr:`trusted`."""
        return self.trusted

    @property
    def readable(self) -> bool:
        """Whether keys and values can still be read from this hive."""
        return self.header_status.readable

    @property
    def is_readable(self) -> bool:
        """Alias for :attr:`readable`."""
        return self.readable

    @property
    def readability(self) -> HeaderReadability:
        """Readability state of the hive image, independent of trust."""
        return self.header_status.readability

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

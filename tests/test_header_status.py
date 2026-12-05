from __future__ import annotations

import gzip
import logging
import struct
from io import BytesIO
from pathlib import Path

import pytest

from dissect.regf import regf
from dissect.regf.regf import (
    HeaderReadability,
    HeaderStatus,
    HeaderTrustStatus,
    RegistryHive,
    xor32_crc,
)

DATA_DIR = Path(__file__).parent / "_data"

HBASE_BLOCK_SIZE = len(regf.c_regf._HBASE_BLOCK)


def load_hive_bytes(name: str) -> bytes:
    with gzip.GzipFile(DATA_DIR / name, "rb") as fh:
        return fh.read()


@pytest.fixture
def system_hive_bytes() -> bytes:
    return load_hive_bytes("SYSTEM.gz")


@pytest.mark.parametrize("gz_name", ["SYSTEM.gz", "BadKeyValueCell.gz", "FastLeaf.gz"])
def test_clean_headers_are_trusted_and_readable(gz_name: str, caplog: pytest.LogCaptureFixture) -> None:
    data = load_hive_bytes(gz_name)

    with caplog.at_level(logging.DEBUG, regf.log.name):
        hive = RegistryHive(BytesIO(data))

    status = hive.header_status
    assert isinstance(status, HeaderStatus)
    assert status.filename == hive.filename
    assert status.signature_valid is True
    assert status.checksum_valid is True
    assert status.sequence_valid is True
    assert status.dirty is False
    assert status.in_transaction is False
    assert status.trusted is True
    assert status.trust_status is HeaderTrustStatus.TRUSTED
    assert status.trust is HeaderTrustStatus.TRUSTED
    assert status.readable is True
    assert status.readability is HeaderReadability.READABLE
    assert status.issues == ()
    assert status.messages == ()

    assert hive.dirty is False
    assert hive.in_transaction is False
    assert hive.trusted is True
    assert hive.is_trusted is True
    assert hive.trustworthy is True
    assert hive.readable is True
    assert hive.is_readable is True
    assert hive.readability is HeaderReadability.READABLE
    assert hive.header_trust is HeaderTrustStatus.TRUSTED
    assert hive.header_trust_status is HeaderTrustStatus.TRUSTED
    assert hive.trust_status is status

    assert "checksum OK" in caplog.text
    assert "not undergoing any transactions" in caplog.text


def test_checksum_mismatch_is_dirty_and_untrusted_but_still_readable(
    system_hive_bytes: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    corrupted = bytearray(system_hive_bytes)
    # Offset 256 is inside the unused Reserved1 area but covered by the
    # checksum (first 508 bytes), so only checksum verification fails.
    corrupted[256] ^= 0xFF

    with caplog.at_level(logging.WARNING, regf.log.name):
        hive = RegistryHive(BytesIO(bytes(corrupted)))

    status = hive.header_status
    assert status.signature_valid is True
    assert status.checksum_valid is False
    assert status.sequence_valid is True
    assert status.dirty is True
    assert status.in_transaction is False
    assert status.trusted is False
    assert status.trust_status is HeaderTrustStatus.DIRTY
    assert status.readable is True
    assert status.readability is HeaderReadability.READABLE

    assert hive.dirty is True
    assert hive.trusted is False
    assert hive.header_trust == HeaderTrustStatus.DIRTY
    assert hive.readable is True

    assert [issue.code for issue in status.issues] == ["checksum_mismatch"]
    assert "Checksum failed" in caplog.text
    assert "dirty" in caplog.text.lower()
    assert any("Checksum failed" in message for message in status.messages)
    assert status.warnings == status.messages

    # Readability is preserved: the reviewer can still traverse the keys.
    root = hive.root()
    assert len(list(root.subkeys())) == 17
    assert hive.open("Software").name == "Software"
    assert hive.open("ControlSet001\\Control\\Lsa").name == "Lsa"


def test_invalid_signature_is_invalid_and_still_readable(
    system_hive_bytes: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    corrupted = bytearray(system_hive_bytes)
    corrupted[0:4] = b"XXXX"

    with caplog.at_level(logging.WARNING, regf.log.name):
        hive = RegistryHive(BytesIO(bytes(corrupted)))

    assert hive.header_status.signature_valid is False
    # The magic is part of the checksummed region, so the checksum fails too.
    assert hive.header_status.checksum_valid is False
    assert hive.dirty is True
    assert hive.trusted is False
    assert hive.header_trust == HeaderTrustStatus.INVALID
    assert hive.header_status.trust_status is HeaderTrustStatus.INVALID
    assert hive.readable is True

    codes = [issue.code for issue in hive.header_status.issues]
    assert "invalid_signature" in codes
    assert "checksum_mismatch" in codes
    assert "Invalid registry hive signature" in caplog.text

    # RootCell and the rest of the image are untouched, so keys remain readable.
    assert len(list(hive.root().subkeys())) == 17
    assert hive.open("ControlSet001\\Services\\Tcpip\\Parameters\\DNSRegisteredAdapters").class_name == "DynDRootClass"


def test_sequence_mismatch_is_transaction_state_with_valid_checksum(
    system_hive_bytes: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    corrupted = bytearray(system_hive_bytes)

    # Sequence2 lives at offset 8; diverge it from Sequence1 (offset 4).
    sequence2 = struct.unpack_from("<I", corrupted, 8)[0]
    struct.pack_into("<I", corrupted, 8, sequence2 + 1)

    # Recompute the header checksum so the only abnormal signal is the
    # sequence/transaction state.
    checksum = xor32_crc(bytes(corrupted[:508]))
    struct.pack_into("<I", corrupted, 508, checksum)

    with caplog.at_level(logging.WARNING, regf.log.name):
        hive = RegistryHive(BytesIO(bytes(corrupted)))

    assert hive.header_status.signature_valid is True
    assert hive.header_status.checksum_valid is True
    assert hive.header_status.sequence_valid is False
    assert hive.dirty is False
    assert hive.in_transaction is True
    assert hive.header_trust == HeaderTrustStatus.TRANSACTION
    assert hive.trusted is False
    assert hive.readable is True

    assert [issue.code for issue in hive.header_status.issues] == ["transaction_in_progress"]
    assert "undergoing a transaction" in caplog.text
    assert len(list(hive.root().subkeys())) == 17


def test_header_status_does_not_equate_readable_with_trusted(system_hive_bytes: bytes) -> None:
    corrupted = bytearray(system_hive_bytes)
    corrupted[128] ^= 0x01

    hive = RegistryHive(BytesIO(bytes(corrupted)))

    # The exact distinction the feature exists to provide.
    assert hive.readable is True
    assert hive.trusted is False
    assert hive.header_status.readable is True
    assert hive.header_status.trusted is False
    assert hive.header_trust is not HeaderTrustStatus.TRUSTED


def test_validate_hbase_header_directly(system_hive_bytes: bytes) -> None:
    header_data = system_hive_bytes[:HBASE_BLOCK_SIZE]
    header = regf.c_regf._HBASE_BLOCK(header_data)

    status = regf.validate_hbase_header(system_hive_bytes, header, "SYSTEM")
    assert isinstance(status, HeaderStatus)
    assert status.filename == "SYSTEM"
    assert status.trust_status is HeaderTrustStatus.TRUSTED

    corrupted = bytearray(system_hive_bytes)
    corrupted[0:4] = b"nope"
    bad_header = regf.c_regf._HBASE_BLOCK(bytes(corrupted[:HBASE_BLOCK_SIZE]))
    bad_status = regf.validate_hbase_header(bytes(corrupted), bad_header, "BAD")
    assert bad_status.trust_status is HeaderTrustStatus.INVALID
    assert bad_status.readable is True
    assert bad_status.issues[0].code == "invalid_signature"


def test_package_exports_header_status_api() -> None:
    import dissect.regf as package

    assert package.HeaderTrustStatus is regf.HeaderTrustStatus
    assert package.HeaderTrust is regf.HeaderTrust
    assert package.HeaderTrustState is regf.HeaderTrustState
    assert package.HeaderStatus is regf.HeaderStatus
    assert package.HeaderReadability is regf.HeaderReadability
    assert package.HeaderIssue is regf.HeaderIssue
    assert package.RegistryHive is RegistryHive
    assert callable(package.validate_hbase_header)


def test_hive_status_aliases_are_consistent(system_hive_bytes: bytes) -> None:
    hive = RegistryHive(BytesIO(system_hive_bytes))

    assert hive.trust is HeaderTrustStatus.TRUSTED
    assert hive.header_state is HeaderTrustStatus.TRUSTED
    assert hive.header_validation is hive.header_status
    assert hive.is_trustworthy is True
    assert hive.header_status.is_trusted is True
    assert hive.header_status.trustworthy is True

    corrupted = bytearray(system_hive_bytes)
    corrupted[256] ^= 0xFF
    bad = RegistryHive(BytesIO(bytes(corrupted)))
    assert bad.trust is HeaderTrustStatus.DIRTY
    assert bad.header_state is HeaderTrustStatus.DIRTY
    assert bad.is_trustworthy is False
    assert bad.header_status.is_trusted is False


def test_corrupt_header_hive_preserves_value_reading(system_hive_bytes: bytes) -> None:
    corrupted = bytearray(system_hive_bytes)
    corrupted[300] ^= 0x80

    hive = RegistryHive(BytesIO(bytes(corrupted)))
    assert hive.header_trust == HeaderTrustStatus.DIRTY

    lsa = hive.open("ControlSet001\\Control\\Lsa")
    assert lsa.subkey("JD").class_name == "cdebfed5"
    assert lsa.subkey("Skew1").class_name == "7db4e11c"

    values = list(lsa.values())
    assert values
    assert all(isinstance(value.name, str) and value.name for value in values)

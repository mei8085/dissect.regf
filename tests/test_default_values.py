"""Integration tests for registry default-value semantics.

The tests thread together three entry points:

* locating the parent key (path based ``hive.open``, chained ``subkey`` traversal and
  an independent :meth:`RegistryHive.walk` scan),
* enumerating the values of that key (``KeyNode.values()``),
* accessing values by name (``KeyNode.value()``).

Expectations are expressed as the identity of the raw value record
(``NameLength``, value ``Type``, ``DataLength``/size and the raw data bytes), never
as the display string alone.  In a regf hive an unnamed value (``NameLength == 0``)
is the default value; a value literally *named* ``"(Default)"`` has
``NameLength != 0`` and is a different record.  The display string is only used to
locate candidates while querying; it is not treated as evidence of what a record is.

The contracts under test are:

1. The existence of a default value is a property of the raw record
   (``NameLength == 0``).  Empty data does not mean the default is absent, and an
   equal display name does not mean a record is the unnamed default.
2. Default existence and the value data type agree across parent-key location,
   enumeration and access by name.
3. When records in the same key share the display name ``"(Default)"`` a name lookup
   must not silently resolve the conflict by returning whichever record the value
   list happens to list first.  When the records differ in kind (one unnamed, one
   literally named) the lookup must resolve to the unnamed record, independently of
   listing order.  When two records share both display name and kind the conflict is
   unresolvable and the lookup must raise.
4. A failed name lookup must not fall back to the default value of a parent or
   sibling key.
5. Unambiguous legacy calls (path opening, subkey traversal, case-insensitive
   access to ordinary named values and to an unambiguous default value) keep
   working.

Contracts 1, 2, 4 and 5 hold for the current implementation.  The name-access side
of contract 1 and every rule of contract 3 currently fail: ``KeyNode.value()``
returns the first display-name match, so a display-name collision is silently
resolved by listing order and a literally named record can stand in for an absent
unnamed default.  Those tests are expected to fail loudly against the current
implementation and are intentional regression markers, not environment artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO

import pytest

from dissect.regf import regf
from dissect.regf.c_regf import REG_DWORD, REG_SZ
from dissect.regf.exceptions import RegistryValueNotFoundError

DEFAULT_ALIAS = "(Default)"


@dataclass(frozen=True)
class RawValueIdentity:
    """Identity of a raw key value record, independent of any display name."""

    name_length: int
    value_type: int
    size: int
    data: bytes

    def __repr__(self) -> str:
        return (
            f"RawValueIdentity(name_length={self.name_length}, value_type=0x{self.value_type:x}, "
            f"size={self.size}, data={self.data!r})"
        )


def _utf16z(text: str) -> bytes:
    return text.encode("utf-16-le") + b"\x00\x00"


def _identity(value: regf.KeyValue) -> RawValueIdentity:
    return RawValueIdentity(
        name_length=value.cell.NameLength,
        value_type=int(value.cell.Type),
        size=value.size,
        data=value.data,
    )


def _with_display_name(key: regf.KeyNode, name: str) -> list[regf.KeyValue]:
    """Return values by display name, only to locate candidates; expectations use raw identity."""
    lowered = name.lower()
    return [value for value in key.values() if value.name.lower() == lowered]


def _unnamed(values: list[regf.KeyValue]) -> list[regf.KeyValue]:
    """Unnamed (default) records: raw ``NameLength`` is zero, regardless of display name."""
    return [value for value in values if value.cell.NameLength == 0]


def _named_literally_default(values: list[regf.KeyValue]) -> list[regf.KeyValue]:
    """Records literally named "(Default)": raw ``NameLength`` is non-zero and display name matches."""
    return [value for value in values if value.cell.NameLength != 0 and value.name == DEFAULT_ALIAS]


def _lookup_identity(key: regf.KeyNode, name: str = DEFAULT_ALIAS) -> RawValueIdentity | None:
    """Perform a name lookup; return the raw identity if a record is returned, ``None`` on a registry error."""
    try:
        return _identity(key.value(name))
    except regf.Error:
        return None


def _walk_key(hive: regf.RegistryHive, path: str) -> regf.KeyNode:
    """Locate a key through the independent cell walk instead of the index structures."""
    for _, _, cell in hive.walk():
        if isinstance(cell, regf.KeyNode) and cell.path == path:
            return cell
    raise AssertionError(f"key {path!r} was not found by RegistryHive.walk()")


def _assert_located_by_all_routes(hive: regf.RegistryHive, path: str) -> None:
    """Assert that path opening, chained subkey traversal and the cell walk locate the same key."""
    opened = hive.open(path)
    traversed = hive.root()
    for part in path.split("\\"):
        traversed = traversed.subkey(part)

    walked = _walk_key(hive, path)

    assert isinstance(opened, regf.KeyNode)
    for located in (opened, traversed, walked):
        assert located.path == path
        assert located.name == opened.name
        assert [_identity(value) for value in located.values()] == [_identity(value) for value in opened.values()]


def _assert_default_is_single_unnamed(key: regf.KeyNode, expected: RawValueIdentity) -> None:
    """Assert default existence, type and identity via enumeration and access by name."""
    unnamed = _unnamed(list(key.values()))
    assert len(unnamed) == 1, (
        f"{key.path!r} must contain exactly one unnamed (default) value, "
        f"found {[_identity(value) for value in unnamed]}"
    )
    assert _identity(unnamed[0]) == expected

    looked_up = _identity(key.value(DEFAULT_ALIAS))
    assert looked_up == expected, (
        f"{key.path!r}: name lookup returned {looked_up}, expected the unnamed raw record {expected}"
    )
    assert looked_up.value_type == unnamed[0].type
    assert looked_up.size == unnamed[0].size


def _assert_kind_conflict_resolves_to_unnamed(
    key: regf.KeyNode,
    expected_default: RawValueIdentity,
) -> None:
    """One unnamed and one literally named record: lookup must choose the unnamed one by raw identity."""
    values = list(key.values())
    unnamed = _unnamed(values)
    literal = _named_literally_default(values)
    assert len(unnamed) == 1, f"{key.path!r}: expected exactly one unnamed default, found {unnamed}"
    assert len(literal) == 1, f"{key.path!r}: expected exactly one literally named '(Default)' record, found {literal}"
    assert _identity(unnamed[0]) == expected_default

    resolved = _lookup_identity(key)
    assert resolved is not None, (
        f"{key.path!r}: lookup of the default alias raised even though enumeration shows exactly one "
        f"unnamed default {expected_default}"
    )
    assert resolved != _identity(literal[0]), (
        f"{key.path!r}: lookup silently returned the literally named record {_identity(literal[0])} "
        f"instead of the unnamed default {expected_default}"
    )
    assert resolved == expected_default, (
        f"{key.path!r}: lookup returned {resolved} instead of the unnamed default {expected_default}"
    )


def _assert_default_lookup_fails(key: regf.KeyNode, reason: str) -> None:
    """A lookup that cannot identify an unnamed default must fail instead of returning a candidate."""
    resolved = _lookup_identity(key)
    assert resolved is None, f"{key.path!r}: lookup of the default alias returned {resolved} although {reason}"


# ------------------------------------------------------------------------------------------------------------------
# Synthetic offline hive: tests/_data/DefaultValues.gz
#
# Layout (all raw identities are pinned in the hive by the test data):
#   Software
#   |- Parent                       unnamed default only
#   |- SiblingDefault               unnamed default only
#   |- Parent\CollisionLiteralFirst literally named "(Default)" listed before the unnamed default
#   |- Parent\CollisionUnnamedFirst unnamed default listed before the literally named "(Default)" record
#   |- Parent\LiteralOnly           only a literally named "(Default)" record, no unnamed default
#   |- Parent\NoDefault             ordinary named values only, no default
#   |- Parent\EmptyDefault          unnamed REG_SZ default with zero data
#   |- Parent\EmptyDwordDefault     unnamed REG_DWORD default with zero data
#   |- Parent\TypedDefault          unnamed REG_DWORD default with data
#   |- Parent\CollisionTypeMismatch literal record is REG_DWORD, unnamed default is REG_SZ
#   |- Parent\CollisionTwoUnnamed   two unnamed defaults (unresolvable)
#   |- Parent\CollisionTwoLiteral   two literally named "(Default)" records (unresolvable)
# ------------------------------------------------------------------------------------------------------------------

PARENT_DEFAULT = RawValueIdentity(0, REG_SZ, 30, _utf16z("parent-default"))
SIBLING_DEFAULT = RawValueIdentity(0, REG_SZ, 32, _utf16z("sibling-default"))
EMPTY_SZ_DEFAULT = RawValueIdentity(0, REG_SZ, 0, b"")
EMPTY_DWORD_DEFAULT = RawValueIdentity(0, REG_DWORD, 0, b"")
TYPED_DWORD_DEFAULT = RawValueIdentity(0, REG_DWORD, 4, b"*\x00\x00\x00")

CLF_LITERAL = RawValueIdentity(9, REG_SZ, 28, _utf16z("literal-first"))
CLF_UNNAMED = RawValueIdentity(0, REG_SZ, 30, _utf16z("unnamed-second"))
CUF_UNNAMED = RawValueIdentity(0, REG_SZ, 28, _utf16z("unnamed-first"))
CUF_LITERAL = RawValueIdentity(9, REG_SZ, 30, _utf16z("literal-second"))
LO_LITERAL = RawValueIdentity(9, REG_SZ, 50, _utf16z("literal-only-not-default"))
TM_LITERAL = RawValueIdentity(9, REG_DWORD, 4, b"\x44\x33\x22\x11")
TM_UNNAMED = RawValueIdentity(0, REG_SZ, 36, _utf16z("collision-unnamed"))
TU_A = RawValueIdentity(0, REG_SZ, 28, _utf16z("two-unnamed-a"))
TU_B = RawValueIdentity(0, REG_SZ, 28, _utf16z("two-unnamed-b"))
TL_A = RawValueIdentity(9, REG_SZ, 28, _utf16z("two-literal-a"))
TL_B = RawValueIdentity(9, REG_DWORD, 28, _utf16z("two-literal-b"))

NORMAL_VALUE = RawValueIdentity(6, REG_SZ, 14, _utf16z("normal"))
ALPHA_VALUE = RawValueIdentity(5, REG_SZ, 12, _utf16z("alpha"))
BETA_VALUE = RawValueIdentity(4, REG_DWORD, 4, b"\t\x00\x00\x00")


@pytest.fixture
def synthetic_hive(default_values_hive: BinaryIO) -> regf.RegistryHive:
    return regf.RegistryHive(default_values_hive)


def test_default_identity_consistent_across_location_enumeration_and_name(
    synthetic_hive: regf.RegistryHive,
) -> None:
    """The default of an unambiguous key has the same raw identity through every entry point."""
    _assert_located_by_all_routes(synthetic_hive, "Software\\Parent")
    _assert_default_is_single_unnamed(synthetic_hive.open("Software\\Parent"), PARENT_DEFAULT)

    _assert_located_by_all_routes(synthetic_hive, "Software\\SiblingDefault")
    _assert_default_is_single_unnamed(synthetic_hive.open("Software\\SiblingDefault"), SIBLING_DEFAULT)


@pytest.mark.parametrize("name", [DEFAULT_ALIAS, "(default)", "(DEFAULT)"])
def test_unambiguous_default_lookup_keeps_legacy_alias(synthetic_hive: regf.RegistryHive, name: str) -> None:
    """The historical case-insensitive "(Default)" alias still finds the unnamed record."""
    key = synthetic_hive.open("Software\\Parent")
    assert _identity(key.value(name)) == PARENT_DEFAULT


def test_empty_default_still_exists_and_keeps_its_data_type(synthetic_hive: regf.RegistryHive) -> None:
    """Empty data does not prove the default value is absent; existence and type come from the record."""
    _assert_located_by_all_routes(synthetic_hive, "Software\\Parent\\EmptyDefault")
    empty_sz = synthetic_hive.open("Software\\Parent\\EmptyDefault")
    _assert_default_is_single_unnamed(empty_sz, EMPTY_SZ_DEFAULT)
    default_sz = empty_sz.value(DEFAULT_ALIAS)
    assert default_sz.type == REG_SZ
    assert default_sz.value == ""

    _assert_located_by_all_routes(synthetic_hive, "Software\\Parent\\EmptyDwordDefault")
    empty_dword = synthetic_hive.open("Software\\Parent\\EmptyDwordDefault")
    _assert_default_is_single_unnamed(empty_dword, EMPTY_DWORD_DEFAULT)
    default_dword = empty_dword.value(DEFAULT_ALIAS)
    assert default_dword.type == REG_DWORD
    assert default_dword.value == 0


def test_typed_default_keeps_its_data_type(synthetic_hive: regf.RegistryHive) -> None:
    """A typed default value reports the same data type through enumeration and name access."""
    _assert_located_by_all_routes(synthetic_hive, "Software\\Parent\\TypedDefault")
    key = synthetic_hive.open("Software\\Parent\\TypedDefault")
    _assert_default_is_single_unnamed(key, TYPED_DWORD_DEFAULT)
    assert key.value(DEFAULT_ALIAS).type == REG_DWORD
    assert key.value(DEFAULT_ALIAS).value == 42


def test_display_name_equality_is_not_evidence_of_an_unnamed_default(
    synthetic_hive: regf.RegistryHive,
) -> None:
    """A record literally named "(Default)" is enumerated, but it is not the unnamed default."""
    key = synthetic_hive.open("Software\\Parent\\LiteralOnly")
    values = list(key.values())
    literal = _named_literally_default(values)

    # Enumeration must not drop the literally named record.
    assert [_identity(value) for value in literal] == [LO_LITERAL]
    assert literal[0].name == DEFAULT_ALIAS
    assert literal[0].cell.NameLength == 9

    # There is no unnamed record, so the default is absent: display-name equality is not evidence.
    assert _unnamed(values) == []
    _assert_default_lookup_fails(
        key,
        "the only '(Default)'-displayed record has NameLength=9 (a named record), so there is no unnamed default",
    )


def test_display_name_conflict_resolves_by_raw_identity_not_listing_order(
    synthetic_hive: regf.RegistryHive,
) -> None:
    """Ordering of the value list must not decide which "(Default)" record a lookup returns."""
    literal_first = synthetic_hive.open("Software\\Parent\\CollisionLiteralFirst")
    unnamed_first = synthetic_hive.open("Software\\Parent\\CollisionUnnamedFirst")

    assert [_identity(value) for value in _with_display_name(literal_first, DEFAULT_ALIAS)] == [
        CLF_LITERAL,
        CLF_UNNAMED,
    ]
    assert [_identity(value) for value in _with_display_name(unnamed_first, DEFAULT_ALIAS)] == [
        CUF_UNNAMED,
        CUF_LITERAL,
    ]

    _assert_kind_conflict_resolves_to_unnamed(literal_first, CLF_UNNAMED)
    _assert_kind_conflict_resolves_to_unnamed(unnamed_first, CUF_UNNAMED)


def test_type_mismatched_display_name_conflict_resolves_to_unnamed_record(
    synthetic_hive: regf.RegistryHive,
) -> None:
    """When a literal "(Default)" and the unnamed default carry different types, the unnamed one wins."""
    key = synthetic_hive.open("Software\\Parent\\CollisionTypeMismatch")
    assert [_identity(value) for value in _with_display_name(key, DEFAULT_ALIAS)] == [TM_LITERAL, TM_UNNAMED]

    _assert_kind_conflict_resolves_to_unnamed(key, TM_UNNAMED)


def test_display_name_conflict_of_two_unnamed_records_raises(synthetic_hive: regf.RegistryHive) -> None:
    """Two raw unnamed records cannot be disambiguated by identity, so the lookup must raise."""
    key = synthetic_hive.open("Software\\Parent\\CollisionTwoUnnamed")
    assert [_identity(value) for value in _unnamed(list(key.values()))] == [TU_A, TU_B]
    _assert_default_lookup_fails(
        key,
        "two unnamed records share the display name '(Default)', so raw identity cannot pick one",
    )


def test_display_name_conflict_of_two_literal_records_raises(synthetic_hive: regf.RegistryHive) -> None:
    """A key whose only "(Default)"-displayed records are literally named has no default lookup."""
    key = synthetic_hive.open("Software\\Parent\\CollisionTwoLiteral")
    assert _unnamed(list(key.values())) == []
    assert [_identity(value) for value in _named_literally_default(list(key.values()))] == [TL_A, TL_B]
    _assert_default_lookup_fails(
        key,
        "both '(Default)'-displayed records have a non-zero NameLength and no unnamed default exists",
    )


def test_missing_default_does_not_borrow_parent_or_sibling_default(
    synthetic_hive: regf.RegistryHive,
) -> None:
    """A failed default lookup is a failure; it must not fall back to another key's default."""
    parent = synthetic_hive.open("Software\\Parent")
    sibling = synthetic_hive.open("Software\\SiblingDefault")
    key = synthetic_hive.open("Software\\Parent\\NoDefault")

    # Guard rails: the surrounding keys really do have defaults of their own.
    assert _identity(parent.value(DEFAULT_ALIAS)) == PARENT_DEFAULT
    assert _identity(sibling.value(DEFAULT_ALIAS)) == SIBLING_DEFAULT
    assert [_identity(value) for value in key.values()] == [ALPHA_VALUE, BETA_VALUE]

    for name in (DEFAULT_ALIAS, "(default)"):
        with pytest.raises(RegistryValueNotFoundError):
            key.value(name)


def test_unambiguous_legacy_calls_keep_working(synthetic_hive: regf.RegistryHive) -> None:
    """Ordinary path, subkey and named-value access keep their previous behavior."""
    parent = synthetic_hive.open("Software\\Parent")
    assert parent is synthetic_hive.root().subkey("Software").subkey("Parent")
    assert parent.name == "Parent"
    assert parent.path == "Software\\Parent"
    assert _identity(parent.value(DEFAULT_ALIAS)) == PARENT_DEFAULT

    literal_only = synthetic_hive.open("Software\\Parent\\LiteralOnly")
    normal = literal_only.value("Normal")
    assert _identity(normal) == NORMAL_VALUE
    assert _identity(literal_only.value("normal")) == NORMAL_VALUE

    no_default = synthetic_hive.open("Software\\Parent\\NoDefault")
    assert _identity(no_default.value("Alpha")) == ALPHA_VALUE
    assert _identity(no_default.value("beta")) == BETA_VALUE

    with pytest.raises(regf.RegistryKeyNotFoundError):
        synthetic_hive.root().subkey("Missing")
    with pytest.raises(RegistryValueNotFoundError):
        no_default.value("Missing")


# ------------------------------------------------------------------------------------------------------------------
# SYSTEM hive: tests/_data/SYSTEM.gz
# -----------------------------------------------------------------------------------------------------------------

SYSTEM_LOCALE_PATH = "ControlSet001\\Control\\Nls\\Locale"
SYSTEM_COMPUTER_NAME_PATH = "ControlSet001\\Control\\ComputerName\\ComputerName"
SYSTEM_NO_DEFAULT_PATH = "ControlSet001\\Services\\Tcpip\\Parameters"

# Both records in the Locale key decode to the same data; only the raw NameLength distinguishes them.
LOCALE_UNNAMED = RawValueIdentity(0, REG_SZ, 18, _utf16z("00000409"))
LOCALE_LITERAL = RawValueIdentity(9, REG_SZ, 18, _utf16z("00000409"))
COMPUTER_NAME_DEFAULT = RawValueIdentity(0, REG_SZ, 16, _utf16z("mnmsrvc"))
COMPUTER_NAME_VALUE = RawValueIdentity(12, REG_SZ, 32, _utf16z("DESKTOP-M3OSHQU"))
TCPIP_HOSTNAME_VALUE = RawValueIdentity(8, REG_SZ, 32, _utf16z("DESKTOP-M3OSHQU"))


@pytest.fixture
def system_default_hive(system_hive: BinaryIO) -> regf.RegistryHive:
    return regf.RegistryHive(system_hive)


def test_system_unambiguous_default_is_consistent_across_entry_points(
    system_default_hive: regf.RegistryHive,
) -> None:
    """A real hive default is located, enumerated and looked up identically."""
    key = system_default_hive.open(SYSTEM_COMPUTER_NAME_PATH)
    assert key.path == SYSTEM_COMPUTER_NAME_PATH
    assert _identity(key.value("ComputerName")) == COMPUTER_NAME_VALUE

    _assert_default_is_single_unnamed(key, COMPUTER_NAME_DEFAULT)

    assert key.value(DEFAULT_ALIAS).type == REG_SZ
    assert key.value(DEFAULT_ALIAS).value == "mnmsrvc"


def test_system_display_name_conflict_resolves_to_unnamed_record(
    system_default_hive: regf.RegistryHive,
) -> None:
    """The real Locale key contains both an unnamed default and a literally named "(Default)" record."""
    key = system_default_hive.open(SYSTEM_LOCALE_PATH)
    values = _with_display_name(key, DEFAULT_ALIAS)
    identities = [_identity(value) for value in values]

    assert identities == [LOCALE_UNNAMED, LOCALE_LITERAL]
    assert len(_unnamed(values)) == 1

    _assert_kind_conflict_resolves_to_unnamed(key, LOCALE_UNNAMED)


def test_system_missing_default_does_not_borrow_other_defaults(
    system_default_hive: regf.RegistryHive,
) -> None:
    """A key without an unnamed default must raise instead of borrowing a default elsewhere in the hive."""
    assert _unnamed(_with_display_name(system_default_hive.open(SYSTEM_LOCALE_PATH), DEFAULT_ALIAS))
    computer_name = system_default_hive.open(SYSTEM_COMPUTER_NAME_PATH)
    assert _identity(computer_name.value(DEFAULT_ALIAS)) == COMPUTER_NAME_DEFAULT

    tcpip = system_default_hive.open(SYSTEM_NO_DEFAULT_PATH)
    assert _identity(tcpip.value("Hostname")) == TCPIP_HOSTNAME_VALUE
    _assert_default_lookup_fails(
        tcpip,
        "the key has no unnamed value at all, so no default can be returned",
    )
